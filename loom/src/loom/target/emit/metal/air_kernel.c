// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/emit/metal/air_kernel.h"

#include <stdio.h>
#include <string.h>

#include "loom/codegen/low/function.h"
#include "loom/codegen/low/immediate_fields.h"
#include "loom/codegen/low/representation_binding.h"
#include "loom/ir/local_value_domain.h"
#include "loom/ir/module.h"
#include "loom/ops/global/ops.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/metal/descriptors/descriptors.h"
#include "loom/target/arch/metal/records/target_records.h"
#include "loom/target/artifact_diagnostics.h"
#include "loom/target/registers.h"

//===----------------------------------------------------------------------===//
// Kernel parameters
//===----------------------------------------------------------------------===//

// Kernel parameter order. The push block is buffer(0); the remaining
// parameters are thread-position builtins.
enum loom_metal_air_param_e {
  LOOM_METAL_AIR_PARAM_PUSH = 0,
  LOOM_METAL_AIR_PARAM_THREADGROUP_POSITION_IN_GRID,
  LOOM_METAL_AIR_PARAM_THREAD_POSITION_IN_THREADGROUP,
  LOOM_METAL_AIR_PARAM_THREAD_POSITION_IN_GRID,
  LOOM_METAL_AIR_PARAM_THREADGROUPS_PER_GRID,
  LOOM_METAL_AIR_PARAM_THREADS_PER_THREADGROUP,
  LOOM_METAL_AIR_PARAM_THREAD_INDEX_IN_SIMDGROUP,
  LOOM_METAL_AIR_PARAM_THREADS_PER_SIMDGROUP,
  LOOM_METAL_AIR_PARAM_SIMDGROUP_INDEX_IN_THREADGROUP,
  LOOM_METAL_AIR_PARAM_SIMDGROUPS_PER_THREADGROUP,
  LOOM_METAL_AIR_PARAM_COUNT_,
};

typedef struct loom_metal_air_builtin_param_t {
  // AIR builtin key written to the kernel argument metadata.
  const char* key;
  // MSL type spelling; uint3 parameters are <3 x i32>, uint parameters i32.
  const char* type_name;
  // Parameter name.
  const char* name;
} loom_metal_air_builtin_param_t;

static const loom_metal_air_builtin_param_t
    kLoomMetalAirBuiltinParams[LOOM_METAL_AIR_PARAM_COUNT_] = {
        [LOOM_METAL_AIR_PARAM_THREADGROUP_POSITION_IN_GRID] =
            {"air.threadgroup_position_in_grid", "uint3", "workgroup_id"},
        [LOOM_METAL_AIR_PARAM_THREAD_POSITION_IN_THREADGROUP] =
            {"air.thread_position_in_threadgroup", "uint3", "local_id"},
        [LOOM_METAL_AIR_PARAM_THREAD_POSITION_IN_GRID] =
            {"air.thread_position_in_grid", "uint3", "global_id"},
        [LOOM_METAL_AIR_PARAM_THREADGROUPS_PER_GRID] =
            {"air.threadgroups_per_grid", "uint3", "workgroup_count"},
        [LOOM_METAL_AIR_PARAM_THREADS_PER_THREADGROUP] =
            {"air.threads_per_threadgroup", "uint3", "workgroup_size"},
        [LOOM_METAL_AIR_PARAM_THREAD_INDEX_IN_SIMDGROUP] =
            {"air.thread_index_in_simdgroup", "uint", "lane"},
        [LOOM_METAL_AIR_PARAM_THREADS_PER_SIMDGROUP] =
            {"air.threads_per_simdgroup", "uint", "subgroup_size"},
        [LOOM_METAL_AIR_PARAM_SIMDGROUP_INDEX_IN_THREADGROUP] =
            {"air.simdgroup_index_in_threadgroup", "uint", "subgroup_id"},
        [LOOM_METAL_AIR_PARAM_SIMDGROUPS_PER_THREADGROUP] =
            {"air.simdgroups_per_threadgroup", "uint", "subgroup_count"},
};

static bool loom_metal_air_param_is_vector(uint32_t param) {
  return param >= LOOM_METAL_AIR_PARAM_THREADGROUP_POSITION_IN_GRID &&
         param <= LOOM_METAL_AIR_PARAM_THREADS_PER_THREADGROUP;
}

//===----------------------------------------------------------------------===//
// Emission state
//===----------------------------------------------------------------------===//

// One direct kernel argument loaded from the inline-constant block.
typedef struct loom_metal_air_direct_arg_t {
  // Offset of the argument in 32-bit words from the first inline constant.
  uint16_t word_offset;
  // Number of 32-bit words the argument occupies.
  uint8_t word_count;
  // HAL-visible logical byte length of the argument.
  uint8_t byte_length;
} loom_metal_air_direct_arg_t;

typedef enum loom_metal_air_attrs_e {
  // Pure math: nounwind readnone willreturn.
  LOOM_METAL_AIR_ATTRS_PURE = 0,
  // SIMD-group collectives: convergent nounwind willreturn.
  LOOM_METAL_AIR_ATTRS_CONVERGENT,
  // Barriers: convergent nounwind.
  LOOM_METAL_AIR_ATTRS_BARRIER,
  // Atomics: nounwind.
  LOOM_METAL_AIR_ATTRS_ATOMIC,
  LOOM_METAL_AIR_ATTRS_COUNT_,
} loom_metal_air_attrs_t;

typedef struct loom_metal_air_typed_pointer_entry_t {
  loom_metal_air_type_t type;
  loom_metal_air_value_t value;
} loom_metal_air_typed_pointer_entry_t;

typedef struct loom_metal_air_kernel_state_t {
  loom_module_t* module;
  const loom_op_t* function_op;
  const loom_metal_air_kernel_options_t* options;
  iree_arena_allocator_t* arena;
  loom_metal_air_module_t* air;
  // False after a diagnostic rejected the kernel.
  bool accepted;

  loom_local_value_domain_t value_domain;
  // AIR value of every local value ordinal; NONE until defined.
  loom_metal_air_value_t* values;
  // Phi of every low block argument, by value ordinal; NONE elsewhere. An i1
  // argument is carried by an i8 phi and redefined by a trunc in its block.
  loom_metal_air_value_t* phis;
  // AIR block of every low block, by region index. blocks[0] is the AIR entry.
  loom_metal_air_block_t* blocks;
  // AIR block receiving the low entry block's operations: blocks[0], or the
  // block where a prologue with control flow continues.
  loom_metal_air_block_t body_entry;
  // True for blocks entered by a back edge.
  bool* loop_headers;
  // Number of threadgroup globals emitted, for unique names.
  uint32_t threadgroup_global_count;
  // Bytes of each slot of the device memory pool backing workgroup storage
  // when the kernel's workgroup storage exceeds threadgroup memory, or zero
  // when its reservations are addrspace(3) globals.
  uint32_t workgroup_storage_bytes;
  // Push block byte offset of the pool descriptor (64-bit base address, then
  // 32-bit slot count); valid when |workgroup_storage_bytes| is nonzero.
  uint32_t workgroup_storage_offset;
  // Largest reservation alignment in device-memory-backed workgroup storage.
  uint32_t workgroup_storage_alignment;
  // Occupancy word (device i32) of the pool slot this workgroup holds, and the
  // threadgroup i32 counting its work-items that have not yet exited; NONE
  // unless |workgroup_storage_bytes| is nonzero.
  loom_metal_air_value_t workgroup_slot_word;
  loom_metal_air_value_t workgroup_live_count;
  const loom_region_t* body;

  loom_metal_air_value_t function;
  // True for a low.kernel.def; false for a callee low.func.def, whose Low
  // arguments are its parameters and which has no kernel parameters.
  bool is_kernel;
  // Device-addressed binding table, or NONE when the kernel has no bindings.
  loom_metal_air_value_t binding_table;

  // Interned AIR types.
  loom_metal_air_type_t i1_type;
  loom_metal_air_type_t i8_type;
  loom_metal_air_type_t i16_type;
  loom_metal_air_type_t i32_type;
  loom_metal_air_type_t i64_type;
  loom_metal_air_type_t device_pointer_type;
  loom_metal_air_type_t threadgroup_pointer_type;
  loom_metal_air_type_t thread_pointer_type;
  loom_metal_air_type_t push_pointer_type;
  // Number of read-only data globals emitted, for unique names.
  uint32_t rodata_global_count;
  // Most recent typed view of each byte pointer, by AIR value handle.
  loom_metal_air_typed_pointer_entry_t* typed_pointers;
  uint32_t typed_pointer_capacity;
  // Private i32 slot passing the expected word to AIR compare-exchange,
  // allocated in the entry block on first use; NONE until then.
  loom_metal_air_value_t cmpxchg_expected_slot;

  loom_metal_air_attribute_list_t attrs[LOOM_METAL_AIR_ATTRS_COUNT_];
} loom_metal_air_kernel_state_t;

static iree_status_t loom_metal_air_reject(loom_metal_air_kernel_state_t* state,
                                           const loom_op_t* op,
                                           const char* requirement) {
  state->accepted = false;
  return loom_target_artifact_emit_requirement(
      state->options->diagnostic_emitter, op, IREE_SV("Metal"),
      iree_make_cstring_view(requirement));
}

//===----------------------------------------------------------------------===//
// Types
//===----------------------------------------------------------------------===//

static iree_status_t loom_metal_air_scalar_type(
    loom_metal_air_kernel_state_t* state, loom_scalar_type_t scalar_type,
    loom_metal_air_type_t* out_type) {
  *out_type = LOOM_METAL_AIR_NONE;
  switch (scalar_type) {
    case LOOM_SCALAR_TYPE_I1:
      *out_type = state->i1_type;
      return iree_ok_status();
    case LOOM_SCALAR_TYPE_I8:
    // Apple GPUs have no FP8 type: FP8 values are byte payloads.
    case LOOM_SCALAR_TYPE_F8E4M3:
    case LOOM_SCALAR_TYPE_F8E5M2:
      *out_type = state->i8_type;
      return iree_ok_status();
    case LOOM_SCALAR_TYPE_I16:
      *out_type = state->i16_type;
      return iree_ok_status();
    case LOOM_SCALAR_TYPE_I32:
    case LOOM_SCALAR_TYPE_INDEX:
      *out_type = state->i32_type;
      return iree_ok_status();
    case LOOM_SCALAR_TYPE_I64:
    case LOOM_SCALAR_TYPE_OFFSET:
      *out_type = state->i64_type;
      return iree_ok_status();
    case LOOM_SCALAR_TYPE_F16:
      return loom_metal_air_type_get(state->air, LOOM_METAL_AIR_TYPE_HALF,
                                     out_type);
    case LOOM_SCALAR_TYPE_BF16:
      // bf16 values travel as their i16 encoding. Apple's GPU compiler moves
      // bfloat registers (select, vector lanes, phis) through a float path
      // that flushes subnormals and rewrites NaN payloads; loads and stores
      // alone preserve them. Float computation widens at the operation
      // (loom_metal_air_widen_bfloat_operands).
      *out_type = state->i16_type;
      return iree_ok_status();
    case LOOM_SCALAR_TYPE_F32:
      return loom_metal_air_type_get(state->air, LOOM_METAL_AIR_TYPE_FLOAT,
                                     out_type);
    default:
      return iree_ok_status();
  }
}

// Maps a semantic scalar or vector value type to its AIR type, or NONE.
static iree_status_t loom_metal_air_value_type_of(
    loom_metal_air_kernel_state_t* state, loom_type_t value_type,
    loom_metal_air_type_t* out_type) {
  *out_type = LOOM_METAL_AIR_NONE;
  if (loom_type_is_scalar(value_type)) {
    return loom_metal_air_scalar_type(state, loom_type_element_type(value_type),
                                      out_type);
  }
  if (loom_type_is_vector(value_type) && loom_type_rank(value_type) == 1) {
    loom_metal_air_type_t element_type = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_scalar_type(
        state, loom_type_element_type(value_type), &element_type));
    if (element_type == LOOM_METAL_AIR_NONE) {
      return iree_ok_status();
    }
    const uint64_t lane_count = loom_type_dim(value_type, 0);
    if (lane_count == 1) {
      *out_type = element_type;
      return iree_ok_status();
    }
    return loom_metal_air_type_vector(state->air, element_type,
                                      (uint32_t)lane_count, out_type);
  }
  return iree_ok_status();
}

// Returns the AIR type of low value |value_id|: the pointer type of pointer
// registers, the semantic type of typed value registers, and NONE for untyped
// value registers whose type follows from their operands.
static iree_status_t loom_metal_air_low_value_type(
    loom_metal_air_kernel_state_t* state, loom_value_id_t value_id,
    loom_metal_air_type_t* out_type) {
  *out_type = LOOM_METAL_AIR_NONE;
  const loom_type_t type = loom_module_value_type(state->module, value_id);
  if (!loom_type_is_register(type)) {
    return iree_ok_status();
  }
  switch (loom_low_register_type_class_id(type)) {
    case METAL_AIR_CORE_REG_CLASS_ID_PTR_DEVICE:
      *out_type = state->device_pointer_type;
      return iree_ok_status();
    case METAL_AIR_CORE_REG_CLASS_ID_PTR_THREADGROUP:
      *out_type = state->threadgroup_pointer_type;
      return iree_ok_status();
    case METAL_AIR_CORE_REG_CLASS_ID_PTR_THREAD:
      *out_type = state->thread_pointer_type;
      return iree_ok_status();
    case METAL_AIR_CORE_REG_CLASS_ID_VALUE:
      if (!loom_type_register_has_value_type(type)) {
        return iree_ok_status();
      }
      return loom_metal_air_value_type_of(
          state, *loom_type_register_value_type(type), out_type);
    default:
      return iree_ok_status();
  }
}

static bool loom_metal_air_type_is_floating(
    loom_metal_air_kernel_state_t* state, loom_metal_air_type_t type) {
  if (loom_metal_air_type_kind(state->air, type) ==
      LOOM_METAL_AIR_TYPE_VECTOR) {
    type = loom_metal_air_type_element(state->air, type);
  }
  switch (loom_metal_air_type_kind(state->air, type)) {
    case LOOM_METAL_AIR_TYPE_HALF:
    case LOOM_METAL_AIR_TYPE_BFLOAT:
    case LOOM_METAL_AIR_TYPE_FLOAT:
    case LOOM_METAL_AIR_TYPE_DOUBLE:
      return true;
    default:
      return false;
  }
}

static loom_metal_air_type_t loom_metal_air_scalar_of(
    loom_metal_air_kernel_state_t* state, loom_metal_air_type_t type) {
  return loom_metal_air_type_kind(state->air, type) ==
                 LOOM_METAL_AIR_TYPE_VECTOR
             ? loom_metal_air_type_element(state->air, type)
             : type;
}

static uint32_t loom_metal_air_scalar_bit_width(
    loom_metal_air_kernel_state_t* state, loom_metal_air_type_t type) {
  type = loom_metal_air_scalar_of(state, type);
  switch (loom_metal_air_type_kind(state->air, type)) {
    case LOOM_METAL_AIR_TYPE_INTEGER:
      return (uint32_t)loom_metal_air_type_count(state->air, type);
    case LOOM_METAL_AIR_TYPE_HALF:
    case LOOM_METAL_AIR_TYPE_BFLOAT:
      return 16;
    case LOOM_METAL_AIR_TYPE_FLOAT:
      return 32;
    case LOOM_METAL_AIR_TYPE_DOUBLE:
      return 64;
    default:
      return 0;
  }
}

// Appends the AIR intrinsic type suffix of |type| (f32, i32, v4f32, f16).
static void loom_metal_air_append_type_suffix(
    loom_metal_air_kernel_state_t* state, loom_metal_air_type_t type,
    char* buffer, size_t capacity) {
  size_t length = strlen(buffer);
  if (loom_metal_air_type_kind(state->air, type) ==
      LOOM_METAL_AIR_TYPE_VECTOR) {
    length +=
        (size_t)snprintf(buffer + length, capacity - length, "v%u",
                         (unsigned)loom_metal_air_type_count(state->air, type));
    type = loom_metal_air_type_element(state->air, type);
  }
  switch (loom_metal_air_type_kind(state->air, type)) {
    case LOOM_METAL_AIR_TYPE_INTEGER:
      snprintf(buffer + length, capacity - length, "i%u",
               (unsigned)loom_metal_air_type_count(state->air, type));
      break;
    case LOOM_METAL_AIR_TYPE_HALF:
      snprintf(buffer + length, capacity - length, "f16");
      break;
    case LOOM_METAL_AIR_TYPE_BFLOAT:
      snprintf(buffer + length, capacity - length, "bf16");
      break;
    case LOOM_METAL_AIR_TYPE_FLOAT:
      snprintf(buffer + length, capacity - length, "f32");
      break;
    default:
      snprintf(buffer + length, capacity - length, "f64");
      break;
  }
}

//===----------------------------------------------------------------------===//
// Values
//===----------------------------------------------------------------------===//

static loom_value_ordinal_t loom_metal_air_ordinal(
    loom_metal_air_kernel_state_t* state, loom_value_id_t value_id) {
  return loom_local_value_domain_ordinal(&state->value_domain, value_id);
}

static void loom_metal_air_define(loom_metal_air_kernel_state_t* state,
                                  loom_value_id_t value_id,
                                  loom_metal_air_value_t value) {
  state->values[loom_metal_air_ordinal(state, value_id)] = value;
}

// Returns the AIR value of |value_id|, or NONE when it has not been defined in
// emission order.
static loom_metal_air_value_t loom_metal_air_lookup(
    loom_metal_air_kernel_state_t* state, loom_value_id_t value_id) {
  return state->values[loom_metal_air_ordinal(state, value_id)];
}

static iree_status_t loom_metal_air_operands(
    loom_metal_air_kernel_state_t* state, const loom_op_t* op,
    loom_metal_air_value_t* out_values, uint16_t capacity) {
  const loom_value_id_t* operands = loom_op_const_operands(op);
  if (op->operand_count > capacity) {
    return loom_metal_air_reject(state, op, "AIR operations of known arity");
  }
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    out_values[i] = loom_metal_air_lookup(state, operands[i]);
    if (out_values[i] == LOOM_METAL_AIR_NONE) {
      return loom_metal_air_reject(
          state, op, "operands defined before their uses in block order");
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_metal_air_const_i32(
    loom_metal_air_kernel_state_t* state, uint32_t value,
    loom_metal_air_value_t* out_value) {
  return loom_metal_air_const_int(state->air, state->i32_type, value,
                                  out_value);
}

//===----------------------------------------------------------------------===//
// Intrinsic calls
//===----------------------------------------------------------------------===//

static iree_status_t loom_metal_air_attrs(
    loom_metal_air_kernel_state_t* state, loom_metal_air_attrs_t kind,
    loom_metal_air_attribute_list_t* out) {
  if (state->attrs[kind] != LOOM_METAL_AIR_NONE) {
    *out = state->attrs[kind];
    return iree_ok_status();
  }
  loom_metal_air_attribute_t attributes[4];
  iree_host_size_t count = 0;
  switch (kind) {
    case LOOM_METAL_AIR_ATTRS_PURE:
      attributes[count++] =
          loom_metal_air_attribute_enum(LOOM_METAL_AIR_ATTRIBUTE_NO_UNWIND);
      attributes[count++] =
          loom_metal_air_attribute_enum(LOOM_METAL_AIR_ATTRIBUTE_READ_NONE);
      attributes[count++] =
          loom_metal_air_attribute_enum(LOOM_METAL_AIR_ATTRIBUTE_WILL_RETURN);
      break;
    case LOOM_METAL_AIR_ATTRS_CONVERGENT:
      attributes[count++] =
          loom_metal_air_attribute_enum(LOOM_METAL_AIR_ATTRIBUTE_CONVERGENT);
      attributes[count++] =
          loom_metal_air_attribute_enum(LOOM_METAL_AIR_ATTRIBUTE_NO_UNWIND);
      attributes[count++] =
          loom_metal_air_attribute_enum(LOOM_METAL_AIR_ATTRIBUTE_WILL_RETURN);
      break;
    case LOOM_METAL_AIR_ATTRS_BARRIER:
      attributes[count++] =
          loom_metal_air_attribute_enum(LOOM_METAL_AIR_ATTRIBUTE_CONVERGENT);
      attributes[count++] =
          loom_metal_air_attribute_enum(LOOM_METAL_AIR_ATTRIBUTE_NO_UNWIND);
      break;
    default:
      attributes[count++] =
          loom_metal_air_attribute_enum(LOOM_METAL_AIR_ATTRIBUTE_NO_UNWIND);
      break;
  }
  loom_metal_air_attribute_set_t set = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_attribute_set(state->air, attributes, count, &set));
  IREE_RETURN_IF_ERROR(loom_metal_air_attribute_list(
      state->air, set, LOOM_METAL_AIR_NONE, NULL, 0, &state->attrs[kind]));
  *out = state->attrs[kind];
  return iree_ok_status();
}

// Calls intrinsic |name| returning |result_type| (NONE for void) with |args|.
// A `tail` call promises the callee reads no caller allocas, so a call passing
// a private slot must not be one.
static iree_status_t loom_metal_air_call_with_tail(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    const char* name, loom_metal_air_type_t result_type,
    const loom_metal_air_value_t* args, iree_host_size_t arg_count,
    loom_metal_air_attrs_t attrs_kind, bool tail,
    loom_metal_air_value_t* out_value) {
  loom_metal_air_type_t param_types[8];
  IREE_ASSERT(arg_count <= IREE_ARRAYSIZE(param_types));
  for (iree_host_size_t i = 0; i < arg_count; ++i) {
    param_types[i] = loom_metal_air_value_type(state->air, args[i]);
  }
  if (result_type == LOOM_METAL_AIR_NONE) {
    IREE_RETURN_IF_ERROR(loom_metal_air_type_get(
        state->air, LOOM_METAL_AIR_TYPE_VOID, &result_type));
  }
  loom_metal_air_type_t function_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_function(
      state->air, result_type, param_types, arg_count, &function_type));
  loom_metal_air_attribute_list_t attrs = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_attrs(state, attrs_kind, &attrs));
  loom_metal_air_value_t callee = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_module_get_or_declare_function(
      state->air, iree_make_cstring_view(name), function_type, attrs, &callee));
  const loom_metal_air_call_options_t options = {
      .attributes = LOOM_METAL_AIR_NONE,
      .fast_math_flags = 0,
      .tail = tail,
  };
  return loom_metal_air_build_call(state->air, block, callee, args, arg_count,
                                   &options, out_value);
}

static iree_status_t loom_metal_air_call(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    const char* name, loom_metal_air_type_t result_type,
    const loom_metal_air_value_t* args, iree_host_size_t arg_count,
    loom_metal_air_attrs_t attrs_kind, loom_metal_air_value_t* out_value) {
  return loom_metal_air_call_with_tail(state, block, name, result_type, args,
                                       arg_count, attrs_kind, /*tail=*/true,
                                       out_value);
}

// Calls `<prefix>.<suffix(type of args[0])>` returning the type of args[0].
static iree_status_t loom_metal_air_call_overloaded(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    const char* prefix, const loom_metal_air_value_t* args,
    iree_host_size_t arg_count, loom_metal_air_attrs_t attrs_kind,
    loom_metal_air_value_t* out_value) {
  char name[96];
  const loom_metal_air_type_t type =
      loom_metal_air_value_type(state->air, args[0]);
  snprintf(name, sizeof(name), "%s.", prefix);
  loom_metal_air_append_type_suffix(state, type, name, sizeof(name));
  return loom_metal_air_call(state, block, name, type, args, arg_count,
                             attrs_kind, out_value);
}

// Selects the `.s`/`.u` spelling of an integer intrinsic, or none for floats.
static void loom_metal_air_prefix(loom_metal_air_kernel_state_t* state,
                                  const char* base, loom_metal_air_type_t type,
                                  bool is_signed, char* buffer,
                                  size_t capacity) {
  if (loom_metal_air_type_is_floating(state, type)) {
    snprintf(buffer, capacity, "%s", base);
  } else {
    snprintf(buffer, capacity, "%s.%s", base, is_signed ? "s" : "u");
  }
}

//===----------------------------------------------------------------------===//
// Memory
//===----------------------------------------------------------------------===//

// Reinterprets the byte pointer |pointer| as a pointer to |element_type| in
// its address space. The cast sits at the pointer's definition and is reused
// by later accesses: Apple's GPU compiler fails on threadgroup accesses inside
// loops whose typed pointer is recomputed in the loop from an invariant base.
static iree_status_t loom_metal_air_typed_pointer(
    loom_metal_air_kernel_state_t* state, loom_metal_air_value_t pointer,
    loom_metal_air_type_t element_type, loom_metal_air_value_t* out_pointer) {
  const loom_metal_air_type_t pointer_type =
      loom_metal_air_value_type(state->air, pointer);
  const uint32_t address_space =
      (uint32_t)loom_metal_air_type_count(state->air, pointer_type);
  loom_metal_air_type_t typed_pointer_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_pointer(
      state->air, element_type, address_space, &typed_pointer_type));
  if (typed_pointer_type == pointer_type) {
    *out_pointer = pointer;
    return iree_ok_status();
  }
  if (pointer >= state->typed_pointer_capacity) {
    uint32_t capacity = state->typed_pointer_capacity
                            ? state->typed_pointer_capacity * 2
                            : 1024;
    while (capacity <= pointer) {
      capacity *= 2;
    }
    loom_metal_air_typed_pointer_entry_t* entries = NULL;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        state->arena, capacity, sizeof(*entries), (void**)&entries));
    memset(entries, 0, capacity * sizeof(*entries));
    if (state->typed_pointer_capacity) {
      memcpy(entries, state->typed_pointers,
             state->typed_pointer_capacity * sizeof(*entries));
    }
    state->typed_pointers = entries;
    state->typed_pointer_capacity = capacity;
  }
  loom_metal_air_typed_pointer_entry_t* entry = &state->typed_pointers[pointer];
  if (entry->value == LOOM_METAL_AIR_NONE || entry->type != typed_pointer_type) {
    entry->type = typed_pointer_type;
    IREE_RETURN_IF_ERROR(loom_metal_air_build_cast_after_definition(
        state->air, state->blocks[0], LOOM_METAL_AIR_CAST_BITCAST, pointer,
        typed_pointer_type, &entry->value));
  }
  *out_pointer = entry->value;
  return iree_ok_status();
}

static uint32_t loom_metal_air_alignment(loom_attribute_t attribute) {
  if (attribute.kind == LOOM_ATTR_ABSENT || attribute.i64 <= 0) {
    return 1;
  }
  return (uint32_t)attribute.i64;
}

//===----------------------------------------------------------------------===//
// Kernel prologue
//===----------------------------------------------------------------------===//

// Loads a value of |type| at byte |offset| of the push block.
static iree_status_t loom_metal_air_load_push(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    uint32_t offset, loom_metal_air_type_t type, uint32_t alignment,
    loom_metal_air_value_t* out_value) {
  loom_metal_air_value_t pointer = loom_metal_air_function_parameter(
      state->air, state->function, LOOM_METAL_AIR_PARAM_PUSH);
  if (offset != 0) {
    loom_metal_air_value_t index = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, offset, &index));
    IREE_RETURN_IF_ERROR(loom_metal_air_build_gep(
        state->air, block, /*inbounds=*/true, pointer, &index, 1, &pointer));
  }
  loom_metal_air_value_t typed_pointer = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_typed_pointer(state, pointer, type,
                                                    &typed_pointer));
  return loom_metal_air_build_load(state->air, block, typed_pointer, alignment,
                                   out_value);
}

static bool loom_metal_air_is_workgroup_reserve(const loom_module_t* module,
                                                const loom_op_t* op) {
  return loom_low_storage_reserve_isa(op) &&
         loom_type_storage_space(loom_module_value_type(
             module, loom_low_storage_reserve_storage(op))) ==
             LOOM_STORAGE_SPACE_WORKGROUP;
}

// Returns the byte length of one layout of all workgroup reservations in
// program order, each at its alignment, and their largest alignment.
static uint64_t loom_metal_air_workgroup_storage_length(
    const loom_module_t* module, const loom_region_t* body,
    uint64_t* out_max_alignment) {
  uint64_t byte_length = 0;
  *out_max_alignment = 1;
  for (uint16_t i = 0; i < body->block_count; ++i) {
    const loom_block_t* block = loom_region_const_block(body, i);
    for (const loom_op_t* op = block->first_op; op; op = op->next_op) {
      if (!loom_metal_air_is_workgroup_reserve(module, op)) {
        continue;
      }
      const int64_t alignment = loom_low_storage_reserve_byte_alignment(op);
      const uint64_t byte_alignment = alignment > 0 ? (uint64_t)alignment : 1;
      *out_max_alignment = iree_max(*out_max_alignment, byte_alignment);
      byte_length = iree_host_align(byte_length, byte_alignment);
      byte_length +=
          (uint64_t)iree_max(1, loom_low_storage_reserve_byte_length(op));
    }
  }
  return byte_length;
}

// Apple GPUs provide 32 KiB of threadgroup memory. A kernel needing more keeps
// every reservation in a slot of a device memory pool the dispatch provides:
// workgroup pointers become device pointers and its barriers also order device
// memory.
static void loom_metal_air_plan_workgroup_storage(
    loom_metal_air_kernel_state_t* state) {
  uint64_t max_alignment = 1;
  const uint64_t byte_length = loom_metal_air_workgroup_storage_length(
      state->module, state->body, &max_alignment);
  if (byte_length <= LOOM_METAL_THREADGROUP_MEMORY_BYTE_LIMIT ||
      byte_length > UINT32_MAX / 2) {
    return;
  }
  // Slots start at multiples of the stride from a base the dispatch aligns
  // to LOOM_METAL_AIR_WORKGROUP_STORAGE_ALIGNMENT.
  state->workgroup_storage_alignment = (uint32_t)iree_max(16, max_alignment);
  state->workgroup_storage_bytes = (uint32_t)iree_host_align(
      byte_length, state->workgroup_storage_alignment);
  state->threadgroup_pointer_type = state->device_pointer_type;
}

// Adds an internal addrspace(3) i32 named <export>.<suffix>.
static iree_status_t loom_metal_air_add_threadgroup_word(
    loom_metal_air_kernel_state_t* state, const char* suffix,
    loom_metal_air_value_t* out_global) {
  loom_metal_air_value_t initializer = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_undef(state->air, state->i32_type, &initializer));
  char name[160];
  snprintf(name, sizeof(name), "%.*s.%s", (int)state->options->export_name.size,
           state->options->export_name.data, suffix);
  const loom_metal_air_global_options_t options = {
      .name = iree_make_cstring_view(name),
      .value_type = state->i32_type,
      .address_space = LOOM_METAL_AIR_ADDRESS_SPACE_THREADGROUP,
      .initializer = initializer,
      .alignment = 4,
      .is_constant = false,
      .linkage = LOOM_METAL_AIR_LINKAGE_INTERNAL,
  };
  return loom_metal_air_module_add_global(state->air, &options, out_global);
}

// air.atomic.fence ordering device memory with sequential consistency at
// |scope| (1 threadgroup, 2 device).
static iree_status_t loom_metal_air_fence_device_memory(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    uint32_t scope) {
  loom_metal_air_value_t args[3];
  IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, 1, &args[0]));
  IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, 5, &args[1]));
  IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, scope, &args[2]));
  return loom_metal_air_call(state, block, "air.atomic.fence",
                             LOOM_METAL_AIR_NONE, args, 3,
                             LOOM_METAL_AIR_ATTRS_ATOMIC, NULL);
}

// Returns |base| + |index| * |stride| (i64 values) as |pointer_type|.
static iree_status_t loom_metal_air_scaled_address(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    loom_metal_air_value_t base, loom_metal_air_value_t index, uint64_t stride,
    loom_metal_air_type_t pointer_type, loom_metal_air_value_t* out_pointer) {
  loom_metal_air_value_t scale = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int(state->air, state->i64_type, stride, &scale));
  loom_metal_air_value_t address = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      state->air, block, LOOM_METAL_AIR_BINOP_MUL, 0, index, scale, &address));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      state->air, block, LOOM_METAL_AIR_BINOP_ADD, 0, base, address, &address));
  return loom_metal_air_build_cast(state->air, block,
                                   LOOM_METAL_AIR_CAST_INTTOPTR, address,
                                   pointer_type, out_pointer);
}

// Acquires a slot of the dispatch's workgroup storage pool and defines every
// workgroup reservation as an offset into it. The pool descriptor in the push
// block holds the base address and the slot count N; the pool is N slots of
// workgroup_storage_bytes followed by N i32 occupancy words, zero when free.
// The first work-item claims a free slot by exchanging 1 into occupancy words
// from linear_workgroup_id % N onward and publishes it through threadgroup
// memory; the last work-item to exit frees it
// (loom_metal_air_emit_workgroup_storage_exit). The runtime sizes N to at
// least the resident threadgroup capacity, so the scan only passes slots held
// by other resident workgroups and never waits for one that is not resident.
// The prologue continues in |*inout_block|.
static iree_status_t loom_metal_air_define_workgroup_storage(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t* inout_block) {
  if (state->workgroup_storage_alignment >
      LOOM_METAL_AIR_WORKGROUP_STORAGE_ALIGNMENT) {
    return loom_metal_air_reject(
        state, state->function_op,
        "workgroup storage beyond threadgroup memory aligned to at most 256 "
        "bytes");
  }
  const loom_metal_air_block_t entry = *inout_block;
  loom_metal_air_value_t base = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_load_push(state, entry,
                                                state->workgroup_storage_offset,
                                                state->i64_type, 8, &base));
  loom_metal_air_value_t slot_count = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_load_push(
      state, entry, state->workgroup_storage_offset + 8, state->i32_type, 8,
      &slot_count));
  const loom_metal_air_value_t position = loom_metal_air_function_parameter(
      state->air, state->function,
      LOOM_METAL_AIR_PARAM_THREADGROUP_POSITION_IN_GRID);
  const loom_metal_air_value_t count = loom_metal_air_function_parameter(
      state->air, state->function, LOOM_METAL_AIR_PARAM_THREADGROUPS_PER_GRID);
  const loom_metal_air_value_t local_position =
      loom_metal_air_function_parameter(
          state->air, state->function,
          LOOM_METAL_AIR_PARAM_THREAD_POSITION_IN_THREADGROUP);
  const loom_metal_air_value_t size = loom_metal_air_function_parameter(
      state->air, state->function,
      LOOM_METAL_AIR_PARAM_THREADS_PER_THREADGROUP);
  // linear = x + count.x * (y + count.y * z), in 64 bits; the first work-item
  // has local position (0, 0, 0); |threads| = size.x * size.y * size.z.
  loom_metal_air_value_t linear = LOOM_METAL_AIR_NONE;
  loom_metal_air_value_t local_bits = LOOM_METAL_AIR_NONE;
  loom_metal_air_value_t threads = LOOM_METAL_AIR_NONE;
  for (int dim = 2; dim >= 0; --dim) {
    loom_metal_air_value_t lane = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, (uint32_t)dim, &lane));
    loom_metal_air_value_t local = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_build_extract_element(
        state->air, entry, local_position, lane, &local));
    loom_metal_air_value_t extent = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_build_extract_element(
        state->air, entry, size, lane, &extent));
    if (local_bits == LOOM_METAL_AIR_NONE) {
      local_bits = local;
      threads = extent;
    } else {
      IREE_RETURN_IF_ERROR(
          loom_metal_air_build_binop(state->air, entry, LOOM_METAL_AIR_BINOP_OR,
                                     0, local_bits, local, &local_bits));
      IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
          state->air, entry, LOOM_METAL_AIR_BINOP_MUL, 0, threads, extent,
          &threads));
    }
    loom_metal_air_value_t component = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_build_extract_element(
        state->air, entry, position, lane, &component));
    IREE_RETURN_IF_ERROR(
        loom_metal_air_build_cast(state->air, entry, LOOM_METAL_AIR_CAST_ZEXT,
                                  component, state->i64_type, &component));
    if (linear == LOOM_METAL_AIR_NONE) {
      linear = component;
      continue;
    }
    loom_metal_air_value_t grid_extent = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_build_extract_element(
        state->air, entry, count, lane, &grid_extent));
    IREE_RETURN_IF_ERROR(
        loom_metal_air_build_cast(state->air, entry, LOOM_METAL_AIR_CAST_ZEXT,
                                  grid_extent, state->i64_type, &grid_extent));
    IREE_RETURN_IF_ERROR(
        loom_metal_air_build_binop(state->air, entry, LOOM_METAL_AIR_BINOP_MUL,
                                   0, linear, grid_extent, &linear));
    IREE_RETURN_IF_ERROR(
        loom_metal_air_build_binop(state->air, entry, LOOM_METAL_AIR_BINOP_ADD,
                                   0, linear, component, &linear));
  }
  loom_metal_air_value_t slot_count64 = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_cast(state->air, entry, LOOM_METAL_AIR_CAST_ZEXT,
                                slot_count, state->i64_type, &slot_count64));
  loom_metal_air_value_t start = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_binop(state->air, entry, LOOM_METAL_AIR_BINOP_UREM,
                                 0, linear, slot_count64, &start));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_cast(state->air, entry, LOOM_METAL_AIR_CAST_TRUNC,
                                start, state->i32_type, &start));
  // The occupancy words follow the N slots.
  loom_metal_air_value_t stride = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_const_int(
      state->air, state->i64_type, state->workgroup_storage_bytes, &stride));
  loom_metal_air_value_t table = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_binop(state->air, entry, LOOM_METAL_AIR_BINOP_MUL, 0,
                                 slot_count64, stride, &table));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      state->air, entry, LOOM_METAL_AIR_BINOP_ADD, 0, base, table, &table));
  loom_metal_air_type_t word_pointer_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_pointer(
      state->air, state->i32_type, LOOM_METAL_AIR_ADDRESS_SPACE_DEVICE,
      &word_pointer_type));
  loom_metal_air_value_t zero = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, 0, &zero));
  loom_metal_air_value_t one = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, 1, &one));
  loom_metal_air_value_t is_first = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cmp(state->air, entry,
                                                LOOM_METAL_AIR_ICMP_EQ, 0,
                                                local_bits, zero, &is_first));
  loom_metal_air_value_t published_slot = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_add_threadgroup_word(
      state, "workgroup_slot", &published_slot));
  IREE_RETURN_IF_ERROR(loom_metal_air_add_threadgroup_word(
      state, "workgroup_live", &state->workgroup_live_count));

  loom_metal_air_block_t scan = LOOM_METAL_AIR_NONE;
  loom_metal_air_block_t claimed = LOOM_METAL_AIR_NONE;
  loom_metal_air_block_t join = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_function_append_block(state->air, state->function, &scan));
  IREE_RETURN_IF_ERROR(loom_metal_air_function_append_block(
      state->air, state->function, &claimed));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_function_append_block(state->air, state->function, &join));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_cond_br(state->air, entry, is_first, scan, join));

  // scan: slot = phi [start, next]; claim the slot whose word was zero.
  loom_metal_air_value_t slot = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_phi(state->air, scan, state->i32_type, &slot));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_phi_add_incoming(state->air, slot, start, entry));
  loom_metal_air_value_t slot64 = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(state->air, scan,
                                                 LOOM_METAL_AIR_CAST_ZEXT, slot,
                                                 state->i64_type, &slot64));
  loom_metal_air_value_t exchange_args[5] = {LOOM_METAL_AIR_NONE, one};
  IREE_RETURN_IF_ERROR(loom_metal_air_scaled_address(
      state, scan, table, slot64, 4, word_pointer_type, &exchange_args[0]));
  IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, 0, &exchange_args[2]));
  IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, 2, &exchange_args[3]));
  IREE_RETURN_IF_ERROR(loom_metal_air_const_int(state->air, state->i1_type, 1,
                                                &exchange_args[4]));
  loom_metal_air_value_t previous = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_call(
      state, scan, "air.atomic.global.xchg.i32", state->i32_type, exchange_args,
      5, LOOM_METAL_AIR_ATTRS_ATOMIC, &previous));
  loom_metal_air_value_t following = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      state->air, scan, LOOM_METAL_AIR_BINOP_ADD, 0, slot, one, &following));
  loom_metal_air_value_t wraps = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cmp(state->air, scan,
                                                LOOM_METAL_AIR_ICMP_EQ, 0,
                                                following, slot_count, &wraps));
  loom_metal_air_value_t next = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_select(state->air, scan, 0, wraps,
                                                   zero, following, &next));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_phi_add_incoming(state->air, slot, next, scan));
  loom_metal_air_value_t was_free = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cmp(
      state->air, scan, LOOM_METAL_AIR_ICMP_EQ, 0, previous, zero, &was_free));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_cond_br(state->air, scan, was_free, claimed, scan));

  // claimed: order the previous holder's accesses before this workgroup's,
  // then publish the slot and the number of work-items that will exit.
  IREE_RETURN_IF_ERROR(loom_metal_air_fence_device_memory(state, claimed, 2));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_store(state->air, claimed, slot, published_slot, 4));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_store(
      state->air, claimed, threads, state->workgroup_live_count, 4));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_br(state->air, claimed, join));

  // join: every work-item reads the slot after the barrier.
  loom_metal_air_value_t barrier_args[2];
  IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, 2, &barrier_args[0]));
  IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, 1, &barrier_args[1]));
  IREE_RETURN_IF_ERROR(loom_metal_air_call(state, join, "air.wg.barrier",
                                           LOOM_METAL_AIR_NONE, barrier_args, 2,
                                           LOOM_METAL_AIR_ATTRS_BARRIER, NULL));
  loom_metal_air_value_t held = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_load(state->air, join, published_slot, 4, &held));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(state->air, join,
                                                 LOOM_METAL_AIR_CAST_ZEXT, held,
                                                 state->i64_type, &held));
  IREE_RETURN_IF_ERROR(loom_metal_air_scaled_address(
      state, join, table, held, 4, word_pointer_type,
      &state->workgroup_slot_word));
  loom_metal_air_value_t slice = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_scaled_address(
      state, join, base, held, state->workgroup_storage_bytes,
      state->device_pointer_type, &slice));

  uint64_t offset = 0;
  for (uint16_t i = 0; i < state->body->block_count; ++i) {
    const loom_block_t* block = loom_region_const_block(state->body, i);
    for (const loom_op_t* op = block->first_op; op; op = op->next_op) {
      if (!loom_metal_air_is_workgroup_reserve(state->module, op)) {
        continue;
      }
      const loom_value_id_t storage_id = loom_low_storage_reserve_storage(op);
      const int64_t alignment = loom_low_storage_reserve_byte_alignment(op);
      offset = iree_host_align(offset, alignment > 0 ? (uint64_t)alignment : 1);
      loom_metal_air_value_t pointer = slice;
      if (offset != 0) {
        loom_metal_air_value_t index = LOOM_METAL_AIR_NONE;
        IREE_RETURN_IF_ERROR(loom_metal_air_const_int(
            state->air, state->i64_type, offset, &index));
        IREE_RETURN_IF_ERROR(loom_metal_air_build_gep(
            state->air, join, /*inbounds=*/true, slice, &index, 1, &pointer));
      }
      loom_metal_air_define(state, storage_id, pointer);
      offset += (uint64_t)iree_max(1, loom_low_storage_reserve_byte_length(op));
    }
  }
  *inout_block = join;
  return iree_ok_status();
}

// Frees the pool slot when the last work-item of the workgroup exits. Each
// work-item orders its accesses to the slot before decrementing the live
// count, and the one that observes 1 stores zero to the occupancy word after a
// device-scope fence. Counting rather than a barrier keeps exits from
// divergent control flow correct. The return continues in |*inout_block|.
static iree_status_t loom_metal_air_emit_workgroup_storage_exit(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t* inout_block) {
  const loom_metal_air_block_t block = *inout_block;
  IREE_RETURN_IF_ERROR(loom_metal_air_fence_device_memory(state, block, 1));
  loom_metal_air_value_t zero = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, 0, &zero));
  loom_metal_air_value_t one = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, 1, &one));
  loom_metal_air_value_t device_scope = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, 2, &device_scope));
  loom_metal_air_value_t is_volatile = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int(state->air, state->i1_type, 1, &is_volatile));
  // Relaxed threadgroup-scope decrement; the fences carry the ordering.
  const loom_metal_air_value_t decrement_args[5] = {
      state->workgroup_live_count, one, zero, one, is_volatile,
  };
  loom_metal_air_value_t remaining = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_call(
      state, block, "air.atomic.local.sub.u.i32", state->i32_type,
      decrement_args, 5, LOOM_METAL_AIR_ATTRS_ATOMIC, &remaining));
  loom_metal_air_value_t is_last = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cmp(
      state->air, block, LOOM_METAL_AIR_ICMP_EQ, 0, remaining, one, &is_last));
  loom_metal_air_block_t release = LOOM_METAL_AIR_NONE;
  loom_metal_air_block_t done = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_function_append_block(
      state->air, state->function, &release));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_function_append_block(state->air, state->function, &done));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_cond_br(state->air, block, is_last, release, done));
  IREE_RETURN_IF_ERROR(loom_metal_air_fence_device_memory(state, release, 2));
  const loom_metal_air_value_t store_args[5] = {
      state->workgroup_slot_word, zero, zero, device_scope, is_volatile,
  };
  IREE_RETURN_IF_ERROR(loom_metal_air_call(
      state, release, "air.atomic.global.store.i32", LOOM_METAL_AIR_NONE,
      store_args, 5, LOOM_METAL_AIR_ATTRS_ATOMIC, NULL));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_br(state->air, release, done));
  *inout_block = done;
  return iree_ok_status();
}

// Returns the per-binding alignments the ABI layout publishes, in binding
// order, or an empty attribute when no binding states one.
static loom_attribute_t loom_metal_air_binding_alignments(
    const loom_module_t* module, const loom_op_t* function_op) {
  const loom_named_attr_slice_t layout =
      loom_low_function_abi_layout(function_op);
  for (iree_host_size_t i = 0; i < layout.count; ++i) {
    if (layout.entries[i].value.kind == LOOM_ATTR_I64_ARRAY &&
        iree_string_view_equal(
            loom_string_table_get(&module->strings, layout.entries[i].name_id),
            IREE_SV("binding_alignments"))) {
      return layout.entries[i].value;
    }
  }
  return loom_attr_absent();
}

static const loom_func_type_data_t* loom_metal_air_logical_signature(
    const loom_module_t* module, const loom_op_t* function_op) {
  const loom_named_attr_slice_t layout =
      loom_low_function_abi_layout(function_op);
  for (iree_host_size_t i = 0; i < layout.count; ++i) {
    if (layout.entries[i].value.kind != LOOM_ATTR_TYPE) {
      continue;
    }
    if (!iree_string_view_equal(
            loom_string_table_get(&module->strings, layout.entries[i].name_id),
            IREE_SV("signature"))) {
      continue;
    }
    const loom_type_t signature =
        loom_type_table_get(&module->types, layout.entries[i].value.type_id);
    return loom_type_is_function(signature) ? loom_type_func_data(signature)
                                            : NULL;
  }
  return NULL;
}

static uint8_t loom_metal_air_direct_byte_length(loom_type_t logical_type,
                                                 uint8_t word_count) {
  const loom_scalar_type_t element_type = loom_type_element_type(logical_type);
  if (element_type == LOOM_SCALAR_TYPE_INDEX ||
      element_type == LOOM_SCALAR_TYPE_OFFSET) {
    return (uint8_t)(word_count * 4u);
  }
  const int32_t bit_width = loom_scalar_type_bitwidth(element_type);
  return (uint8_t)iree_max(1, bit_width / 8);
}

// Defines the direct kernel arguments, the binding table and the dispatch
// metadata records, starting in |entry| and continuing in state->body_entry.
static iree_status_t loom_metal_air_emit_prologue(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t entry,
    iree_string_builder_t* metadata) {
  const loom_block_t* entry_block = loom_region_const_entry_block(state->body);
  loom_metal_air_direct_arg_t* direct_args = NULL;
  if (entry_block->arg_count != 0) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(state->arena, entry_block->arg_count,
                                  sizeof(*direct_args), (void**)&direct_args));
  }
  uint16_t word_count = 0;
  for (uint16_t i = 0; i < entry_block->arg_count; ++i) {
    const loom_value_id_t arg_id = loom_block_arg_id(entry_block, i);
    loom_metal_air_type_t type = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_low_value_type(state, arg_id, &type));
    if (type == LOOM_METAL_AIR_NONE ||
        loom_metal_air_type_kind(state->air, type) ==
            LOOM_METAL_AIR_TYPE_VECTOR ||
        loom_metal_air_type_kind(state->air, type) ==
            LOOM_METAL_AIR_TYPE_POINTER) {
      return loom_metal_air_reject(state, state->function_op,
                                   "scalar typed direct kernel arguments");
    }
    const uint32_t bit_width = loom_metal_air_scalar_bit_width(state, type);
    direct_args[i].word_offset = word_count;
    direct_args[i].word_count = bit_width > 32 ? 2 : 1;
    word_count = (uint16_t)(word_count + direct_args[i].word_count);
    const uint32_t offset = LOOM_METAL_AIR_DISPATCH_ROOT_BYTE_LENGTH +
                            direct_args[i].word_offset * 4u;
    loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
    if (bit_width == 1) {
      loom_metal_air_value_t word = LOOM_METAL_AIR_NONE;
      IREE_RETURN_IF_ERROR(loom_metal_air_load_push(state, entry, offset,
                                                    state->i32_type, 4, &word));
      loom_metal_air_value_t zero = LOOM_METAL_AIR_NONE;
      IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, 0, &zero));
      IREE_RETURN_IF_ERROR(loom_metal_air_build_cmp(
          state->air, entry, LOOM_METAL_AIR_ICMP_NE, 0, word, zero, &value));
    } else {
      IREE_RETURN_IF_ERROR(
          loom_metal_air_load_push(state, entry, offset, type, 4, &value));
    }
    loom_metal_air_define(state, arg_id, value);
  }
  if (state->workgroup_storage_bytes != 0) {
    state->workgroup_storage_offset = (uint32_t)iree_host_align(
        LOOM_METAL_AIR_DISPATCH_ROOT_BYTE_LENGTH + word_count * 4u, 8);
    IREE_RETURN_IF_ERROR(
        loom_metal_air_define_workgroup_storage(state, &entry));
    state->body_entry = entry;
  }

  const loom_func_type_data_t* signature =
      loom_metal_air_logical_signature(state->module, state->function_op);
  uint16_t binding_count = 0;
  if (signature != NULL) {
    for (uint16_t i = 0; i < signature->arg_count; ++i) {
      binding_count += loom_type_is_buffer(signature->types[i]);
    }
  } else {
    for (const loom_op_t* op = entry_block->first_op; op; op = op->next_op) {
      if (!loom_low_resource_isa(op)) {
        continue;
      }
      const int64_t index = loom_low_resource_index(op);
      if (index >= 0 && index + 1 > binding_count) {
        binding_count = (uint16_t)(index + 1);
      }
    }
  }

  if (binding_count != 0) {
    // root.binding_table_address is the first word of the dispatch root.
    loom_metal_air_value_t table_address = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_load_push(
        state, entry, 0, state->i64_type, 8, &table_address));
    loom_metal_air_type_t table_type = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_type_pointer(
        state->air, state->i64_type, LOOM_METAL_AIR_ADDRESS_SPACE_DEVICE,
        &table_type));
    IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(
        state->air, entry, LOOM_METAL_AIR_CAST_INTTOPTR, table_address,
        table_type, &state->binding_table));
  }

  // Dispatch reflection records.
  const iree_string_view_t name = state->options->export_name;
  uint32_t size[3] = {1, 1, 1};
  const int64_t sizes[3] = {
      loom_low_kernel_def_workgroup_size_x(state->function_op),
      loom_low_kernel_def_workgroup_size_y(state->function_op),
      loom_low_kernel_def_workgroup_size_z(state->function_op),
  };
  for (int i = 0; i < 3; ++i) {
    size[i] = sizes[i] > 0 ? (uint32_t)sizes[i] : 1;
  }
  const char* prefix = "// iree.metal.bda.v1";
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      metadata, "%s[%.*s].workgroup_size=%u,%u,%u\n", prefix, (int)name.size,
      name.data, size[0], size[1], size[2]));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      metadata, "%s[%.*s].root=0,%u\n", prefix, (int)name.size, name.data,
      (unsigned)LOOM_METAL_AIR_DISPATCH_ROOT_BYTE_LENGTH));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      metadata, "%s[%.*s].constant_offset=%u\n", prefix, (int)name.size,
      name.data, (unsigned)LOOM_METAL_AIR_DISPATCH_ROOT_BYTE_LENGTH));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      metadata, "%s[%.*s].constant_length=%u\n", prefix, (int)name.size,
      name.data, (unsigned)word_count * 4u));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      metadata, "%s[%.*s].bindings=%u\n", prefix, (int)name.size, name.data,
      (unsigned)binding_count));
  if (state->workgroup_storage_bytes != 0) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        metadata, "%s[%.*s].workgroup_storage_pool=%u,%u\n", prefix,
        (int)name.size, name.data, state->workgroup_storage_offset,
        state->workgroup_storage_bytes));
  }
  const loom_attribute_t binding_alignments =
      loom_metal_air_binding_alignments(state->module, state->function_op);
  if (binding_alignments.kind == LOOM_ATTR_I64_ARRAY &&
      binding_alignments.count != binding_count) {
    return loom_metal_air_reject(
        state, state->function_op,
        "binding alignments matching the kernel's bindings");
  }
  for (uint16_t i = 0; binding_alignments.kind == LOOM_ATTR_I64_ARRAY &&
                       i < binding_alignments.count;
       ++i) {
    const int64_t alignment = binding_alignments.i64_array[i];
    if (alignment <= 1) {
      continue;
    }
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        metadata, "%s[%.*s].binding.%u=%" PRId64 ",0\n", prefix,
        (int)name.size, name.data, (unsigned)i, alignment));
  }
  if (signature == NULL) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      metadata, "// iree.metal.bda.parameters.v1[%.*s]=", (int)name.size,
      name.data));
  uint16_t binding_ordinal = 0;
  uint16_t direct_ordinal = 0;
  for (uint16_t i = 0; i < signature->arg_count; ++i) {
    if (i) {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(metadata, ";"));
    }
    if (loom_type_is_buffer(signature->types[i])) {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
          metadata, "b%u", (unsigned)binding_ordinal++));
      continue;
    }
    if (direct_ordinal >= entry_block->arg_count) {
      return loom_metal_air_reject(
          state, state->function_op,
          "a logical signature matching the kernel's direct arguments");
    }
    const loom_metal_air_direct_arg_t* arg = &direct_args[direct_ordinal++];
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        metadata, "c%u,%u", (unsigned)(arg->word_offset * 4u),
        (unsigned)loom_metal_air_direct_byte_length(signature->types[i],
                                                    arg->word_count)));
  }
  return iree_string_builder_append_cstring(metadata, "\n");
}

//===----------------------------------------------------------------------===//
// Descriptor packets
//===----------------------------------------------------------------------===//

typedef struct loom_metal_air_packet_t {
  const loom_op_t* op;
  // Descriptor ordinal in the Metal descriptor set (a DESCRIPTOR_REF value).
  uint32_t ref;
  loom_metal_air_block_t block;
  // Operand values in descriptor operand order.
  loom_metal_air_value_t operands[4];
  // Declared result type, or NONE for an untyped result register.
  loom_metal_air_type_t result_type;
  loom_named_attr_slice_t attrs;
  // True when an operand is a bf16 value (carried as i16).
  bool bfloat_operands;
  // True when the bf16 result was computed in float and rounds back to i16.
  bool narrow_bfloat_result;
  // True when every float result is exactly representable in bf16, so the
  // narrowing keeps the upper half of the float encoding without rounding.
  bool exact_bfloat_result;
} loom_metal_air_packet_t;

static iree_status_t loom_metal_air_bfloat_narrow(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    loom_metal_air_value_t value, loom_metal_air_value_t* out_value);

static iree_status_t loom_metal_air_bfloat_truncate(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    loom_metal_air_value_t value, loom_metal_air_value_t* out_value);

static iree_status_t loom_metal_air_finish(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    loom_metal_air_value_t value) {
  if (packet->exact_bfloat_result) {
    IREE_RETURN_IF_ERROR(
        loom_metal_air_bfloat_truncate(state, packet->block, value, &value));
  } else if (packet->narrow_bfloat_result) {
    IREE_RETURN_IF_ERROR(
        loom_metal_air_bfloat_narrow(state, packet->block, value, &value));
  }
  if (packet->op->result_count != 0) {
    loom_metal_air_define(state, loom_op_const_results(packet->op)[0], value);
  }
  return iree_ok_status();
}

static iree_status_t loom_metal_air_emit_binop(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    loom_metal_air_binop_t binop) {
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(state->air, packet->block,
                                                  binop, 0, packet->operands[0],
                                                  packet->operands[1], &value));
  return loom_metal_air_finish(state, packet, value);
}

// Splits the i64 |value| into its i32 halves.
static iree_status_t loom_metal_air_split_i64(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    loom_metal_air_value_t value, loom_metal_air_value_t* out_low,
    loom_metal_air_value_t* out_high) {
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_cast(state->air, block, LOOM_METAL_AIR_CAST_TRUNC,
                                value, state->i32_type, out_low));
  loom_metal_air_value_t shift = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int(state->air, state->i64_type, 32, &shift));
  loom_metal_air_value_t high = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      state->air, block, LOOM_METAL_AIR_BINOP_LSHR, 0, value, shift, &high));
  return loom_metal_air_build_cast(state->air, block, LOOM_METAL_AIR_CAST_TRUNC,
                                   high, state->i32_type, out_high);
}

// Apple's GPU compiler rewrites a 64-bit `a - 2^n * x` to `a + x * -2^n` and,
// when that addresses memory and x fits 32 bits, zero-extends the low half of
// the negative product: the access lands 4 GiB too high. Subtracting the halves
// with an explicit borrow leaves it no 64-bit subtraction to rewrite.
static iree_status_t loom_metal_air_emit_sub(
    loom_metal_air_kernel_state_t* state,
    const loom_metal_air_packet_t* packet) {
  const loom_value_t* subtrahend =
      loom_module_value(state->module, loom_op_const_operands(packet->op)[1]);
  const loom_op_t* subtrahend_op = loom_value_is_block_arg(subtrahend)
                                       ? NULL
                                       : loom_value_def_op(subtrahend);
  if (loom_metal_air_value_type(state->air, packet->operands[0]) !=
          state->i64_type ||
      (subtrahend_op && loom_low_const_isa(subtrahend_op))) {
    return loom_metal_air_emit_binop(state, packet, LOOM_METAL_AIR_BINOP_SUB);
  }
  loom_metal_air_module_t* air = state->air;
  const loom_metal_air_block_t block = packet->block;
  loom_metal_air_value_t lhs_low = LOOM_METAL_AIR_NONE;
  loom_metal_air_value_t lhs_high = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_split_i64(
      state, block, packet->operands[0], &lhs_low, &lhs_high));
  loom_metal_air_value_t rhs_low = LOOM_METAL_AIR_NONE;
  loom_metal_air_value_t rhs_high = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_split_i64(
      state, block, packet->operands[1], &rhs_low, &rhs_high));
  loom_metal_air_value_t borrow = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cmp(
      air, block, LOOM_METAL_AIR_ICMP_ULT, 0, lhs_low, rhs_low, &borrow));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(
      air, block, LOOM_METAL_AIR_CAST_ZEXT, borrow, state->i32_type, &borrow));
  loom_metal_air_value_t low = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      air, block, LOOM_METAL_AIR_BINOP_SUB, 0, lhs_low, rhs_low, &low));
  loom_metal_air_value_t high = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      air, block, LOOM_METAL_AIR_BINOP_SUB, 0, lhs_high, rhs_high, &high));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      air, block, LOOM_METAL_AIR_BINOP_SUB, 0, high, borrow, &high));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(
      air, block, LOOM_METAL_AIR_CAST_ZEXT, low, state->i64_type, &low));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(
      air, block, LOOM_METAL_AIR_CAST_ZEXT, high, state->i64_type, &high));
  loom_metal_air_value_t shift = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int(air, state->i64_type, 32, &shift));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      air, block, LOOM_METAL_AIR_BINOP_SHL, 0, high, shift, &high));
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      air, block, LOOM_METAL_AIR_BINOP_OR, 0, high, low, &value));
  return loom_metal_air_finish(state, packet, value);
}

static iree_status_t loom_metal_air_emit_cmp(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    loom_metal_air_predicate_t predicate) {
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cmp(
      state->air, packet->block, predicate, 0, packet->operands[0],
      packet->operands[1], &value));
  return loom_metal_air_finish(state, packet, value);
}

// Integer constant |bits| of |type|, splatted when |type| is a vector.
static iree_status_t loom_metal_air_const_int_like(
    loom_metal_air_kernel_state_t* state, loom_metal_air_type_t type,
    uint64_t bits, loom_metal_air_value_t* out_value) {
  const loom_metal_air_type_t scalar_type =
      loom_metal_air_scalar_of(state, type);
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int(state->air, scalar_type, bits, out_value));
  if (type != scalar_type) {
    IREE_RETURN_IF_ERROR(
        loom_metal_air_const_splat(state->air, type, *out_value, out_value));
  }
  return iree_ok_status();
}

// Returns |element| with the lane count of |shape| (scalar or vector).
static iree_status_t loom_metal_air_type_like(
    loom_metal_air_kernel_state_t* state, loom_metal_air_type_t shape,
    loom_metal_air_type_t element, loom_metal_air_type_t* out_type) {
  *out_type = element;
  if (loom_metal_air_type_kind(state->air, shape) !=
      LOOM_METAL_AIR_TYPE_VECTOR) {
    return iree_ok_status();
  }
  return loom_metal_air_type_vector(
      state->air, element,
      (uint32_t)loom_metal_air_type_count(state->air, shape), out_type);
}

// Returns true when low value |value_id| is a bf16 scalar or vector.
// Returns the semantic element type a low register value carries, or NONE.
// Several element types share one AIR type (bf16 travels as i16, FP8 as i8).
static loom_scalar_type_t loom_metal_air_low_value_element_type(
    loom_metal_air_kernel_state_t* state, loom_value_id_t value_id) {
  const loom_type_t type = loom_module_value_type(state->module, value_id);
  if (!loom_type_is_register(type)) {
    return LOOM_SCALAR_TYPE_NONE;
  }
  const loom_type_t* value_type = loom_type_register_value_type(type);
  if (value_type == NULL || (!loom_type_is_scalar(*value_type) &&
                             !loom_type_is_vector(*value_type))) {
    return LOOM_SCALAR_TYPE_NONE;
  }
  return loom_type_element_type(*value_type);
}

static bool loom_metal_air_low_value_is_bfloat(
    loom_metal_air_kernel_state_t* state, loom_value_id_t value_id) {
  return loom_metal_air_low_value_element_type(state, value_id) ==
         LOOM_SCALAR_TYPE_BF16;
}

// Widens an i16-carried bf16 value to float exactly: the encoding is the upper
// half of the float encoding, so no float operation (and no flush) is involved.
static iree_status_t loom_metal_air_bfloat_widen(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    loom_metal_air_value_t value, loom_metal_air_value_t* out_value) {
  const loom_metal_air_type_t type =
      loom_metal_air_value_type(state->air, value);
  loom_metal_air_type_t word_type = LOOM_METAL_AIR_NONE;
  loom_metal_air_type_t float_type = LOOM_METAL_AIR_NONE;
  loom_metal_air_type_t float_element = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_type_like(state, type, state->i32_type, &word_type));
  IREE_RETURN_IF_ERROR(loom_metal_air_type_get(
      state->air, LOOM_METAL_AIR_TYPE_FLOAT, &float_element));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_type_like(state, type, float_element, &float_type));
  loom_metal_air_value_t shift = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int_like(state, word_type, 16u, &shift));
  loom_metal_air_value_t word = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(
      state->air, block, LOOM_METAL_AIR_CAST_ZEXT, value, word_type, &word));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      state->air, block, LOOM_METAL_AIR_BINOP_SHL, 0, word, shift, &word));
  return loom_metal_air_build_cast(state->air, block,
                                   LOOM_METAL_AIR_CAST_BITCAST, word,
                                   float_type, out_value);
}

// Rounds a float value to bf16 (nearest, ties to even) and returns its i16
// encoding. The rounding runs on the float encoding as integers:
// air.convert.f.bf16.f.f32 flushes subnormal results to zero.
static iree_status_t loom_metal_air_bfloat_narrow(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    loom_metal_air_value_t value, loom_metal_air_value_t* out_value) {
  loom_metal_air_module_t* air = state->air;
  const loom_metal_air_type_t type = loom_metal_air_value_type(air, value);
  loom_metal_air_type_t word_type = LOOM_METAL_AIR_NONE;
  loom_metal_air_type_t bits_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_type_like(state, type, state->i32_type, &word_type));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_type_like(state, type, state->i16_type, &bits_type));
  loom_metal_air_value_t magnitude_mask = LOOM_METAL_AIR_NONE;
  loom_metal_air_value_t infinity = LOOM_METAL_AIR_NONE;
  loom_metal_air_value_t quiet = LOOM_METAL_AIR_NONE;
  loom_metal_air_value_t half_shift = LOOM_METAL_AIR_NONE;
  loom_metal_air_value_t one = LOOM_METAL_AIR_NONE;
  loom_metal_air_value_t bias = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_const_int_like(
      state, word_type, 0x7FFFFFFFu, &magnitude_mask));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int_like(state, word_type, 0x7F800000u, &infinity));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int_like(state, word_type, 0x00400000u, &quiet));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int_like(state, word_type, 16u, &half_shift));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int_like(state, word_type, 1u, &one));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int_like(state, word_type, 0x7FFFu, &bias));
  loom_metal_air_value_t bits = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(
      air, block, LOOM_METAL_AIR_CAST_BITCAST, value, word_type, &bits));
  loom_metal_air_value_t magnitude = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_binop(air, block, LOOM_METAL_AIR_BINOP_AND, 0, bits,
                                 magnitude_mask, &magnitude));
  loom_metal_air_value_t is_nan = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cmp(
      air, block, LOOM_METAL_AIR_ICMP_UGT, 0, magnitude, infinity, &is_nan));
  loom_metal_air_value_t lsb = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      air, block, LOOM_METAL_AIR_BINOP_LSHR, 0, bits, half_shift, &lsb));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      air, block, LOOM_METAL_AIR_BINOP_AND, 0, lsb, one, &lsb));
  loom_metal_air_value_t rounded = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      air, block, LOOM_METAL_AIR_BINOP_ADD, 0, bits, bias, &rounded));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      air, block, LOOM_METAL_AIR_BINOP_ADD, 0, rounded, lsb, &rounded));
  loom_metal_air_value_t quieted = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      air, block, LOOM_METAL_AIR_BINOP_OR, 0, bits, quiet, &quieted));
  loom_metal_air_value_t chosen = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_select(air, block, 0, is_nan,
                                                   quieted, rounded, &chosen));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      air, block, LOOM_METAL_AIR_BINOP_LSHR, 0, chosen, half_shift, &chosen));
  return loom_metal_air_build_cast(air, block, LOOM_METAL_AIR_CAST_TRUNC,
                                   chosen, bits_type, out_value);
}

// Returns the i16 encoding of a float value known to be exactly representable
// in bf16: its low 16 encoding bits are zero, so no rounding is needed.
static iree_status_t loom_metal_air_bfloat_truncate(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    loom_metal_air_value_t value, loom_metal_air_value_t* out_value) {
  loom_metal_air_module_t* air = state->air;
  const loom_metal_air_type_t type = loom_metal_air_value_type(air, value);
  loom_metal_air_type_t word_type = LOOM_METAL_AIR_NONE;
  loom_metal_air_type_t bits_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_type_like(state, type, state->i32_type, &word_type));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_type_like(state, type, state->i16_type, &bits_type));
  loom_metal_air_value_t half_shift = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int_like(state, word_type, 16u, &half_shift));
  loom_metal_air_value_t bits = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(
      air, block, LOOM_METAL_AIR_CAST_BITCAST, value, word_type, &bits));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      air, block, LOOM_METAL_AIR_BINOP_LSHR, 0, bits, half_shift, &bits));
  return loom_metal_air_build_cast(air, block, LOOM_METAL_AIR_CAST_TRUNC, bits,
                                   bits_type, out_value);
}

// True when |packet| converts integers that bf16 represents exactly: every
// value of an integer of at most 8 bits fits the 8-bit bf16 significand.
static bool loom_metal_air_converts_bfloat_exact_integer(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet) {
  if (packet->ref != METAL_AIR_CORE_DESCRIPTOR_REF_SITOFP &&
      packet->ref != METAL_AIR_CORE_DESCRIPTOR_REF_UITOFP) {
    return false;
  }
  const loom_type_t type = loom_module_value_type(
      state->module, loom_op_const_operands(packet->op)[0]);
  if (!loom_type_is_register(type)) {
    return false;
  }
  const loom_type_t* value_type = loom_type_register_value_type(type);
  if (value_type == NULL ||
      !(loom_type_is_scalar(*value_type) || loom_type_is_vector(*value_type))) {
    return false;
  }
  const int32_t bit_width =
      loom_scalar_type_bitwidth(loom_type_element_type(*value_type));
  return bit_width > 0 && bit_width <= 8;
}

// Number minimum or maximum of two i16-carried bf16 operands, computed on
// their encodings. MSL has no bfloat fmin/fmax, so Apple's compiler never
// produces air.fmin.bf16/air.fmax.bf16 and its GPU backend crashes translating
// them. Widening to float is not exact either: float extrema flush the
// subnormals every bfloat shares with float. Mapping sign-magnitude encodings
// to a two's complement key orders every non-NaN value, with -0 below +0; a
// NaN operand yields the other operand, and two NaNs yield the first quieted.
static iree_status_t loom_metal_air_bfloat_extremum(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    const loom_metal_air_value_t* operands, bool is_maximum,
    loom_metal_air_value_t* out_value) {
  loom_metal_air_module_t* air = state->air;
  const loom_metal_air_type_t integer_type =
      loom_metal_air_value_type(air, operands[0]);
  loom_metal_air_value_t magnitude_mask = LOOM_METAL_AIR_NONE;
  loom_metal_air_value_t infinity = LOOM_METAL_AIR_NONE;
  loom_metal_air_value_t sign_shift = LOOM_METAL_AIR_NONE;
  loom_metal_air_value_t quiet = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_const_int_like(state, integer_type,
                                                     0x7FFFu, &magnitude_mask));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int_like(state, integer_type, 0x7F80u, &infinity));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int_like(state, integer_type, 15u, &sign_shift));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int_like(state, integer_type, 0x0040u, &quiet));
  loom_metal_air_value_t bits[2];
  loom_metal_air_value_t is_nan[2];
  loom_metal_air_value_t key[2];
  for (int i = 0; i < 2; ++i) {
    bits[i] = operands[i];
    loom_metal_air_value_t magnitude = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(
        loom_metal_air_build_binop(air, block, LOOM_METAL_AIR_BINOP_AND, 0,
                                   bits[i], magnitude_mask, &magnitude));
    IREE_RETURN_IF_ERROR(
        loom_metal_air_build_cmp(air, block, LOOM_METAL_AIR_ICMP_UGT, 0,
                                 magnitude, infinity, &is_nan[i]));
    loom_metal_air_value_t sign = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
        air, block, LOOM_METAL_AIR_BINOP_ASHR, 0, bits[i], sign_shift, &sign));
    IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
        air, block, LOOM_METAL_AIR_BINOP_AND, 0, sign, magnitude_mask, &sign));
    IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
        air, block, LOOM_METAL_AIR_BINOP_XOR, 0, bits[i], sign, &key[i]));
  }
  loom_metal_air_value_t take_first = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cmp(
      air, block,
      is_maximum ? LOOM_METAL_AIR_ICMP_SGE : LOOM_METAL_AIR_ICMP_SLE, 0, key[0],
      key[1], &take_first));
  loom_metal_air_value_t result = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_select(air, block, 0, take_first,
                                                   bits[0], bits[1], &result));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_select(air, block, 0, is_nan[1],
                                                   bits[0], result, &result));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_select(air, block, 0, is_nan[0],
                                                   bits[1], result, &result));
  loom_metal_air_value_t quieted = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      air, block, LOOM_METAL_AIR_BINOP_OR, 0, bits[0], quiet, &quieted));
  loom_metal_air_value_t both_nan = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_binop(air, block, LOOM_METAL_AIR_BINOP_AND, 0,
                                 is_nan[0], is_nan[1], &both_nan));
  return loom_metal_air_build_select(air, block, 0, both_nan, quieted, result,
                                     out_value);
}

static iree_status_t loom_metal_air_emit_overloaded(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    const char* prefix, iree_host_size_t arg_count,
    loom_metal_air_attrs_t attrs_kind) {
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_call_overloaded(
      state, packet->block, prefix, packet->operands, arg_count, attrs_kind,
      &value));
  return loom_metal_air_finish(state, packet, value);
}

// Selects |result| with its quiet bit set over |*inout_value| when |result| is
// a NaN. AIR minnum/maxnum forms can return a signaling NaN operand unchanged.
static iree_status_t loom_metal_air_quiet_nan_result(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    loom_metal_air_value_t result, loom_metal_air_value_t* inout_value) {
  const loom_metal_air_type_t type =
      loom_metal_air_value_type(state->air, result);
  loom_metal_air_type_t integer_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_integer(
      state->air, loom_metal_air_scalar_bit_width(state, type), &integer_type));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_type_like(state, type, integer_type, &integer_type));
  uint64_t quiet_bit = 0;
  switch (loom_metal_air_type_kind(state->air,
                                   loom_metal_air_scalar_of(state, type))) {
    case LOOM_METAL_AIR_TYPE_HALF:
      quiet_bit = UINT64_C(1) << 9;
      break;
    case LOOM_METAL_AIR_TYPE_BFLOAT:
      quiet_bit = UINT64_C(1) << 6;
      break;
    case LOOM_METAL_AIR_TYPE_FLOAT:
      quiet_bit = UINT64_C(1) << 22;
      break;
    case LOOM_METAL_AIR_TYPE_DOUBLE:
      quiet_bit = UINT64_C(1) << 51;
      break;
    default:
      return loom_metal_air_reject(state, packet->op,
                                   "floating NaN-quieting operands");
  }
  loom_metal_air_value_t quiet = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_const_int(
      state->air, loom_metal_air_scalar_of(state, integer_type), quiet_bit,
      &quiet));
  if (integer_type != loom_metal_air_scalar_of(state, integer_type)) {
    IREE_RETURN_IF_ERROR(
        loom_metal_air_const_splat(state->air, integer_type, quiet, &quiet));
  }
  loom_metal_air_value_t quieted = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(
      state->air, packet->block, LOOM_METAL_AIR_CAST_BITCAST, result,
      integer_type, &quieted));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(state->air, packet->block,
                                                  LOOM_METAL_AIR_BINOP_OR, 0,
                                                  quieted, quiet, &quieted));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(state->air, packet->block,
                                                 LOOM_METAL_AIR_CAST_BITCAST,
                                                 quieted, type, &quieted));
  loom_metal_air_value_t unordered = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cmp(state->air, packet->block,
                                                LOOM_METAL_AIR_FCMP_UNO, 0,
                                                result, result, &unordered));
  return loom_metal_air_build_select(state->air, packet->block, 0, unordered,
                                     quieted, *inout_value, inout_value);
}

// air.fmin/air.fmax with number-extremum semantics: equal operands take the
// bitwise OR (minimum) or AND (maximum) of their encodings, which only differs
// from either operand for opposite signed zeros, and a NaN result (both
// operands NaN) gets its quiet bit because the intrinsic can return a
// signaling operand unchanged.
static iree_status_t loom_metal_air_emit_ordered_extremum(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    const char* prefix, bool is_maximum) {
  loom_metal_air_value_t extremum = LOOM_METAL_AIR_NONE;
  if (packet->bfloat_operands) {
    // The bit-ordered form already resolves signed zeros and quiets NaNs.
    IREE_RETURN_IF_ERROR(loom_metal_air_bfloat_extremum(
        state, packet->block, packet->operands, is_maximum, &extremum));
    return loom_metal_air_finish(state, packet, extremum);
  }
  IREE_RETURN_IF_ERROR(loom_metal_air_call_overloaded(
      state, packet->block, prefix, packet->operands, 2,
      LOOM_METAL_AIR_ATTRS_PURE, &extremum));
  const loom_metal_air_type_t type =
      loom_metal_air_value_type(state->air, extremum);
  loom_metal_air_type_t integer_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_integer(
      state->air, loom_metal_air_scalar_bit_width(state, type), &integer_type));
  if (loom_metal_air_type_kind(state->air, type) ==
      LOOM_METAL_AIR_TYPE_VECTOR) {
    IREE_RETURN_IF_ERROR(loom_metal_air_type_vector(
        state->air, integer_type,
        (uint32_t)loom_metal_air_type_count(state->air, type), &integer_type));
  }
  loom_metal_air_value_t bits[2];
  for (int i = 0; i < 2; ++i) {
    IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(
        state->air, packet->block, LOOM_METAL_AIR_CAST_BITCAST,
        packet->operands[i], integer_type, &bits[i]));
  }
  loom_metal_air_value_t tie = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      state->air, packet->block,
      is_maximum ? LOOM_METAL_AIR_BINOP_AND : LOOM_METAL_AIR_BINOP_OR, 0,
      bits[0], bits[1], &tie));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(
      state->air, packet->block, LOOM_METAL_AIR_CAST_BITCAST, tie, type, &tie));
  loom_metal_air_value_t equal = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cmp(
      state->air, packet->block, LOOM_METAL_AIR_FCMP_OEQ, 0,
      packet->operands[0], packet->operands[1], &equal));
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_select(
      state->air, packet->block, 0, equal, tie, extremum, &value));

  IREE_RETURN_IF_ERROR(
      loom_metal_air_quiet_nan_result(state, packet, extremum, &value));
  return loom_metal_air_finish(state, packet, value);
}

// ORs the sign bit of |sign_source| into |magnitude|.
static iree_status_t loom_metal_air_apply_sign(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    loom_metal_air_value_t magnitude, loom_metal_air_value_t sign_source,
    loom_metal_air_value_t* out_value) {
  const loom_metal_air_type_t type =
      loom_metal_air_value_type(state->air, magnitude);
  const uint32_t bit_width = loom_metal_air_scalar_bit_width(state, type);
  loom_metal_air_type_t integer_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_type_integer(state->air, bit_width, &integer_type));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_type_like(state, type, integer_type, &integer_type));
  loom_metal_air_value_t sign_mask = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_const_int_like(
      state, integer_type, UINT64_C(1) << (bit_width - 1), &sign_mask));
  loom_metal_air_value_t sign = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_cast(state->air, block, LOOM_METAL_AIR_CAST_BITCAST,
                                sign_source, integer_type, &sign));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      state->air, block, LOOM_METAL_AIR_BINOP_AND, 0, sign, sign_mask, &sign));
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_cast(state->air, block, LOOM_METAL_AIR_CAST_BITCAST,
                                magnitude, integer_type, &value));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      state->air, block, LOOM_METAL_AIR_BINOP_OR, 0, value, sign, &value));
  return loom_metal_air_build_cast(
      state->air, block, LOOM_METAL_AIR_CAST_BITCAST, value, type, out_value);
}

// air.round returns +0 for negative inputs that round to zero. A nonzero
// result already carries the input's sign, so ORing in the input sign bit
// restores -0 without masking the result.
static iree_status_t loom_metal_air_emit_round(
    loom_metal_air_kernel_state_t* state,
    const loom_metal_air_packet_t* packet) {
  loom_metal_air_value_t rounded = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_call_overloaded(
      state, packet->block, "air.round", packet->operands, 1,
      LOOM_METAL_AIR_ATTRS_PURE, &rounded));
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_apply_sign(state, packet->block, rounded,
                                                 packet->operands[0], &value));
  return loom_metal_air_finish(state, packet, value);
}

static iree_status_t loom_metal_air_emit_signed_overloaded(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    const char* base, bool is_signed, iree_host_size_t arg_count,
    loom_metal_air_attrs_t attrs_kind) {
  char prefix[64];
  loom_metal_air_prefix(
      state, base, loom_metal_air_value_type(state->air, packet->operands[0]),
      is_signed, prefix, sizeof(prefix));
  return loom_metal_air_emit_overloaded(state, packet, prefix, arg_count,
                                        attrs_kind);
}

// Calls the AIR math library |function|, in its fast form when the packet
// grants approximate functions and the element type has one.
static iree_status_t loom_metal_air_call_math(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    const char* function, const loom_metal_air_value_t* args,
    iree_host_size_t arg_count, loom_metal_air_value_t* out_value) {
  const loom_attribute_t fast =
      loom_low_optional_immediate_attr(packet->attrs, 0);
  const bool is_fast = fast.kind != LOOM_ATTR_ABSENT && (fast.i64 & 1) != 0;
  const loom_metal_air_type_t scalar_type = loom_metal_air_scalar_of(
      state, loom_metal_air_value_type(state->air, args[0]));
  char prefix[64];
  snprintf(prefix, sizeof(prefix), "air.%s%s",
           is_fast && loom_metal_air_type_kind(state->air, scalar_type) ==
                          LOOM_METAL_AIR_TYPE_FLOAT
               ? "fast_"
               : "",
           function);
  return loom_metal_air_call_overloaded(state, packet->block, prefix, args,
                                        arg_count, LOOM_METAL_AIR_ATTRS_PURE,
                                        out_value);
}

static iree_status_t loom_metal_air_emit_math(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    const char* function, iree_host_size_t arg_count) {
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_call_math(
      state, packet, function, packet->operands, arg_count, &value));
  return loom_metal_air_finish(state, packet, value);
}

// Builds an f16 or f32 constant of |type|, splatted over its lanes.
static iree_status_t loom_metal_air_const_float_like(
    loom_metal_air_kernel_state_t* state, loom_metal_air_type_t type,
    uint16_t half_bits, uint32_t float_bits,
    loom_metal_air_value_t* out_value) {
  const loom_metal_air_type_t scalar_type =
      loom_metal_air_scalar_of(state, type);
  const bool is_half = loom_metal_air_type_kind(state->air, scalar_type) ==
                       LOOM_METAL_AIR_TYPE_HALF;
  IREE_RETURN_IF_ERROR(loom_metal_air_const_float_bits(
      state->air, scalar_type, is_half ? half_bits : float_bits, out_value));
  if (type == scalar_type) {
    return iree_ok_status();
  }
  return loom_metal_air_const_splat(state->air, type, *out_value, out_value);
}

// air.fast_tanh returns NaN for large positive arguments (57, not 33). tanh is
// +-1 in f16 and f32 from |x| = 16 on. The ordered comparisons leave a NaN
// operand as it is.
static iree_status_t loom_metal_air_emit_tanh(
    loom_metal_air_kernel_state_t* state,
    const loom_metal_air_packet_t* packet) {
  const loom_metal_air_type_t type =
      loom_metal_air_value_type(state->air, packet->operands[0]);
  loom_metal_air_value_t limited = packet->operands[0];
  for (int i = 0; i < 2; ++i) {
    loom_metal_air_value_t limit = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_const_float_like(
        state, type, i == 0 ? 0x4D00 : 0xCD00, i == 0 ? 0x41800000 : 0xC1800000,
        &limit));
    loom_metal_air_value_t exceeds = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_build_cmp(
        state->air, packet->block,
        i == 0 ? LOOM_METAL_AIR_FCMP_OGT : LOOM_METAL_AIR_FCMP_OLT, 0, limited,
        limit, &exceeds));
    IREE_RETURN_IF_ERROR(loom_metal_air_build_select(
        state->air, packet->block, 0, exceeds, limit, limited, &limited));
  }
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_call_math(state, packet, "tanh", &limited, 1, &value));
  return loom_metal_air_finish(state, packet, value);
}

// The f32 air.sinh and air.cosh overflow with exp(|x|), at 88.7 instead of
// 89.4. Above 80 both are exp(|x|) / 2, here from the square of exp(|x| / 2).
static iree_status_t loom_metal_air_emit_hyperbolic(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    const char* function, bool is_odd) {
  const loom_metal_air_block_t block = packet->block;
  const loom_metal_air_value_t input = packet->operands[0];
  const loom_metal_air_type_t type =
      loom_metal_air_value_type(state->air, input);
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_call_math(state, packet, function, &input, 1, &value));
  if (loom_metal_air_type_kind(state->air,
                               loom_metal_air_scalar_of(state, type)) !=
      LOOM_METAL_AIR_TYPE_FLOAT) {
    return loom_metal_air_finish(state, packet, value);
  }
  loom_metal_air_value_t magnitude = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_call_overloaded(state, block, "air.fabs", &input, 1,
                                     LOOM_METAL_AIR_ATTRS_PURE, &magnitude));
  loom_metal_air_value_t half = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_float_like(state, type, 0x3800, 0x3F000000, &half));
  loom_metal_air_value_t root = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      state->air, block, LOOM_METAL_AIR_BINOP_FMUL, 0, magnitude, half, &root));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_call_math(state, packet, "exp", &root, 1, &root));
  loom_metal_air_value_t large = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      state->air, block, LOOM_METAL_AIR_BINOP_FMUL, 0, root, half, &large));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      state->air, block, LOOM_METAL_AIR_BINOP_FMUL, 0, large, root, &large));
  if (is_odd) {
    IREE_RETURN_IF_ERROR(
        loom_metal_air_apply_sign(state, block, large, input, &large));
  }
  loom_metal_air_value_t limit = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_float_like(state, type, 0x5500, 0x42A00000, &limit));
  loom_metal_air_value_t exceeds = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cmp(state->air, block,
                                                LOOM_METAL_AIR_FCMP_OGT, 0,
                                                magnitude, limit, &exceeds));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_select(
      state->air, block, 0, exceeds, large, value, &value));
  return loom_metal_air_finish(state, packet, value);
}

// air.atan2 is NaN at the origin and for two infinities, and ignores the sign
// of a zero. This is the arctangent of |y| / |x| moved to the quadrant of the
// sign bits; equal magnitudes have the quotient 1, or 0 at the origin.
static iree_status_t loom_metal_air_emit_atan2(
    loom_metal_air_kernel_state_t* state,
    const loom_metal_air_packet_t* packet) {
  const loom_metal_air_block_t block = packet->block;
  const loom_metal_air_type_t type =
      loom_metal_air_value_type(state->air, packet->operands[0]);
  loom_metal_air_value_t magnitudes[2];
  for (int i = 0; i < 2; ++i) {
    IREE_RETURN_IF_ERROR(loom_metal_air_call_overloaded(
        state, block, "air.fabs", &packet->operands[i], 1,
        LOOM_METAL_AIR_ATTRS_PURE, &magnitudes[i]));
  }
  loom_metal_air_value_t zero = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_float_like(state, type, 0, 0, &zero));
  loom_metal_air_value_t one = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_float_like(state, type, 0x3C00, 0x3F800000, &one));
  loom_metal_air_value_t pi = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_float_like(state, type, 0x4248, 0x40490FDB, &pi));
  loom_metal_air_value_t is_zero = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cmp(state->air, block,
                                                LOOM_METAL_AIR_FCMP_OEQ, 0,
                                                magnitudes[0], zero, &is_zero));
  loom_metal_air_value_t equal_quotient = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_select(
      state->air, block, 0, is_zero, zero, one, &equal_quotient));
  loom_metal_air_value_t quotient = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_binop(state->air, block, LOOM_METAL_AIR_BINOP_FDIV,
                                 0, magnitudes[0], magnitudes[1], &quotient));
  loom_metal_air_value_t is_equal = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_cmp(state->air, block, LOOM_METAL_AIR_FCMP_OEQ, 0,
                               magnitudes[0], magnitudes[1], &is_equal));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_select(
      state->air, block, 0, is_equal, equal_quotient, quotient, &quotient));
  loom_metal_air_value_t angle = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_call_math(state, packet, "atan", &quotient, 1, &angle));
  loom_metal_air_value_t supplement = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      state->air, block, LOOM_METAL_AIR_BINOP_FSUB, 0, pi, angle, &supplement));
  loom_metal_air_type_t integer_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_integer(
      state->air, loom_metal_air_scalar_bit_width(state, type), &integer_type));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_type_like(state, type, integer_type, &integer_type));
  loom_metal_air_value_t x_bits = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_cast(state->air, block, LOOM_METAL_AIR_CAST_BITCAST,
                                packet->operands[1], integer_type, &x_bits));
  loom_metal_air_value_t zero_bits = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int_like(state, integer_type, 0, &zero_bits));
  loom_metal_air_value_t is_left = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cmp(state->air, block,
                                                LOOM_METAL_AIR_ICMP_SLT, 0,
                                                x_bits, zero_bits, &is_left));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_select(
      state->air, block, 0, is_left, supplement, angle, &angle));
  IREE_RETURN_IF_ERROR(loom_metal_air_apply_sign(state, block, angle,
                                                 packet->operands[0], &angle));
  return loom_metal_air_finish(state, packet, angle);
}

static iree_status_t loom_metal_air_emit_cast(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    loom_metal_air_cast_op_t cast_op) {
  loom_metal_air_type_t result_type = packet->result_type;
  const loom_metal_air_value_t input = packet->operands[0];
  const loom_metal_air_type_t input_type =
      loom_metal_air_value_type(state->air, input);
  if (result_type == LOOM_METAL_AIR_NONE) {
    // Untyped extensions and bitcasts are address terms converted to the
    // 64-bit offset carrier by the shared memory-address materializer; i64
    // terms convert by bitcast.
    if (cast_op == LOOM_METAL_AIR_CAST_SEXT ||
        cast_op == LOOM_METAL_AIR_CAST_ZEXT ||
        (cast_op == LOOM_METAL_AIR_CAST_BITCAST &&
         input_type == state->i64_type)) {
      result_type = state->i64_type;
    } else {
      return loom_metal_air_reject(state, packet->op,
                                   "typed conversion results");
    }
  }
  if (result_type == input_type) {
    return loom_metal_air_finish(state, packet, input);
  }
  if (cast_op == LOOM_METAL_AIR_CAST_FPEXT ||
      cast_op == LOOM_METAL_AIR_CAST_FPTRUNC) {
    // bf16 operands arrive widened to float and bf16 results narrow from
    // float in loom_metal_air_finish, so the remaining step may run either way.
    cast_op = loom_metal_air_scalar_bit_width(state, result_type) >
                      loom_metal_air_scalar_bit_width(state, input_type)
                  ? LOOM_METAL_AIR_CAST_FPEXT
                  : LOOM_METAL_AIR_CAST_FPTRUNC;
  }
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(
      state->air, packet->block, cast_op, input, result_type, &value));
  return loom_metal_air_finish(state, packet, value);
}

// fptosi/fptoui through the saturating AIR conversion, as MSL spells them.
static iree_status_t loom_metal_air_emit_float_to_int(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    bool is_signed) {
  const loom_metal_air_type_t result_type = packet->result_type;
  if (result_type == LOOM_METAL_AIR_NONE) {
    return loom_metal_air_reject(state, packet->op, "typed conversion results");
  }
  const loom_metal_air_value_t input = packet->operands[0];
  const loom_metal_air_type_t input_type =
      loom_metal_air_value_type(state->air, input);
  // Narrow integer results convert through i32 and truncate.
  loom_metal_air_type_t convert_type = result_type;
  const uint32_t result_bits =
      loom_metal_air_scalar_bit_width(state, result_type);
  if (result_bits < 32) {
    if (loom_metal_air_type_kind(state->air, result_type) ==
        LOOM_METAL_AIR_TYPE_VECTOR) {
      IREE_RETURN_IF_ERROR(loom_metal_air_type_vector(
          state->air, state->i32_type,
          (uint32_t)loom_metal_air_type_count(state->air, result_type),
          &convert_type));
    } else {
      convert_type = state->i32_type;
    }
  }
  char name[96];
  snprintf(name, sizeof(name), "air.convert.%s.", is_signed ? "s" : "u");
  loom_metal_air_append_type_suffix(state, convert_type, name, sizeof(name));
  strncat(name, ".f.", sizeof(name) - strlen(name) - 1);
  loom_metal_air_append_type_suffix(state, input_type, name, sizeof(name));
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_call(state, packet->block, name,
                                           convert_type, &input, 1,
                                           LOOM_METAL_AIR_ATTRS_PURE, &value));
  if (convert_type != result_type) {
    IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(state->air, packet->block,
                                                   LOOM_METAL_AIR_CAST_TRUNC,
                                                   value, result_type, &value));
  }
  return loom_metal_air_finish(state, packet, value);
}

static iree_status_t loom_metal_air_emit_const(
    loom_metal_air_kernel_state_t* state,
    const loom_metal_air_packet_t* packet) {
  // Untyped constants are address arithmetic from the shared memory-address
  // materializer and use the 64-bit offset carrier.
  const loom_metal_air_type_t result_type =
      packet->result_type != LOOM_METAL_AIR_NONE ? packet->result_type
                                                 : state->i64_type;
  const uint64_t bits =
      (uint64_t)loom_metal_air_core_const__bits(packet->attrs).i64;
  const loom_metal_air_type_t scalar_type =
      loom_metal_air_scalar_of(state, result_type);
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  if (loom_metal_air_type_is_floating(state, scalar_type)) {
    IREE_RETURN_IF_ERROR(
        loom_metal_air_const_float_bits(state->air, scalar_type, bits, &value));
  } else {
    IREE_RETURN_IF_ERROR(
        loom_metal_air_const_int(state->air, scalar_type, bits, &value));
  }
  if (scalar_type != result_type) {
    IREE_RETURN_IF_ERROR(
        loom_metal_air_const_splat(state->air, result_type, value, &value));
  }
  return loom_metal_air_finish(state, packet, value);
}

static iree_status_t loom_metal_air_emit_splat(
    loom_metal_air_kernel_state_t* state,
    const loom_metal_air_packet_t* packet) {
  const loom_metal_air_type_t result_type = packet->result_type;
  if (result_type == LOOM_METAL_AIR_NONE ||
      loom_metal_air_type_kind(state->air, result_type) !=
          LOOM_METAL_AIR_TYPE_VECTOR) {
    if (result_type != LOOM_METAL_AIR_NONE &&
        result_type ==
            loom_metal_air_value_type(state->air, packet->operands[0])) {
      return loom_metal_air_finish(state, packet, packet->operands[0]);
    }
    return loom_metal_air_reject(state, packet->op, "typed vector splats");
  }
  loom_metal_air_value_t undef = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_undef(state->air, result_type, &undef));
  loom_metal_air_value_t zero = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, 0, &zero));
  loom_metal_air_value_t inserted = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_insert_element(
      state->air, packet->block, undef, packet->operands[0], zero, &inserted));
  // The broadcast mask is all zeros and must cover every result lane; 32-lane
  // matrix operands overran a 16-entry mask.
  int32_t mask[64] = {0};
  const uint32_t lane_count =
      (uint32_t)loom_metal_air_type_count(state->air, result_type);
  if (lane_count > IREE_ARRAYSIZE(mask)) {
    return loom_metal_air_reject(state, packet->op,
                                 "vector splats wider than 64 lanes");
  }
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_shuffle_vector(
      state->air, packet->block, inserted, undef, mask, lane_count, &value));
  return loom_metal_air_finish(state, packet, value);
}

static iree_status_t loom_metal_air_emit_builtin(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    uint32_t param, uint32_t component) {
  if (!state->is_kernel) {
    return loom_metal_air_reject(
        state, packet->op,
        "thread-position builtins in kernels; callees receive them as "
        "arguments");
  }
  loom_metal_air_value_t value =
      loom_metal_air_function_parameter(state->air, state->function, param);
  if (loom_metal_air_param_is_vector(param)) {
    loom_metal_air_value_t lane = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, component, &lane));
    IREE_RETURN_IF_ERROR(loom_metal_air_build_extract_element(
        state->air, packet->block, value, lane, &value));
  }
  const loom_metal_air_type_t result_type = packet->result_type;
  if (result_type != LOOM_METAL_AIR_NONE && result_type != state->i32_type) {
    const uint32_t bits = loom_metal_air_scalar_bit_width(state, result_type);
    IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(
        state->air, packet->block,
        bits > 32 ? LOOM_METAL_AIR_CAST_ZEXT : LOOM_METAL_AIR_CAST_TRUNC, value,
        result_type, &value));
  }
  return loom_metal_air_finish(state, packet, value);
}

static iree_status_t loom_metal_air_emit_load(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    uint32_t alignment) {
  if (packet->result_type == LOOM_METAL_AIR_NONE) {
    return loom_metal_air_reject(state, packet->op, "typed loads");
  }
  loom_metal_air_value_t pointer = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_typed_pointer(state, packet->operands[0],
                                   packet->result_type, &pointer));
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_load(state->air, packet->block,
                                                 pointer, alignment, &value));
  return loom_metal_air_finish(state, packet, value);
}

static iree_status_t loom_metal_air_emit_store(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    uint32_t alignment) {
  const loom_metal_air_value_t value = packet->operands[1];
  loom_metal_air_value_t pointer = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_typed_pointer(
      state, packet->operands[0],
      loom_metal_air_value_type(state->air, value), &pointer));
  return loom_metal_air_build_store(state->air, packet->block, value, pointer,
                                    alignment);
}

static iree_status_t loom_metal_air_emit_ptr_offset(
    loom_metal_air_kernel_state_t* state,
    const loom_metal_air_packet_t* packet) {
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_gep(
      state->air, packet->block, /*inbounds=*/false, packet->operands[0],
      &packet->operands[1], 1, &value));
  return loom_metal_air_finish(state, packet, value);
}

//===----------------------------------------------------------------------===//
// Atomics
//===----------------------------------------------------------------------===//

// Source atomic orderings, as the contract forwards them in the ordering
// immediate.
enum loom_metal_air_atomic_ordering_e {
  LOOM_METAL_AIR_ATOMIC_RELAXED = 0,
  LOOM_METAL_AIR_ATOMIC_ACQUIRE = 1,
  LOOM_METAL_AIR_ATOMIC_RELEASE = 2,
  LOOM_METAL_AIR_ATOMIC_ACQ_REL = 3,
  LOOM_METAL_AIR_ATOMIC_SEQ_CST = 4,
};

// Ordering of one atomic packet. AIR atomics are relaxed; a release half is a
// sequentially consistent fence before the access and an acquire half one
// after it. The fences order device and threadgroup memory both, since a flag
// in one space commonly publishes payloads in the other.
typedef struct loom_metal_air_atomic_order_t {
  uint32_t ordering;
  // AIR fence scope: 1 threadgroup, 2 device.
  uint32_t fence_scope;
  // AIR memory scope of the access itself: 1 threadgroup, 2 device.
  uint32_t access_scope;
  // True when the access addresses threadgroup memory (air.atomic.local.*).
  bool is_threadgroup;
} loom_metal_air_atomic_order_t;

// |ordering| and |scope| are the packet's ordering and scope immediates; the
// dictionary position of each depends on the descriptor's other immediates.
static loom_metal_air_atomic_order_t loom_metal_air_atomic_order(
    loom_metal_air_kernel_state_t* state, loom_metal_air_value_t address,
    loom_attribute_t ordering, loom_attribute_t scope) {
  // Workgroup storage backed by the device memory pool is addressed through
  // device pointers, so the address space selects the intrinsic family.
  const bool is_threadgroup =
      loom_metal_air_type_count(
          state->air, loom_metal_air_value_type(state->air, address)) ==
      LOOM_METAL_AIR_ADDRESS_SPACE_THREADGROUP;
  return (loom_metal_air_atomic_order_t){
      .ordering = (uint32_t)ordering.i64,
      .fence_scope = (uint32_t)scope.i64,
      .access_scope = is_threadgroup ? 1u : 2u,
      .is_threadgroup = is_threadgroup,
  };
}

static iree_status_t loom_metal_air_atomic_fence(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    uint32_t scope) {
  loom_metal_air_value_t args[3];
  IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, 3, &args[0]));
  IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, 5, &args[1]));
  IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, scope, &args[2]));
  return loom_metal_air_call(state, block, "air.atomic.fence",
                             LOOM_METAL_AIR_NONE, args, 3,
                             LOOM_METAL_AIR_ATTRS_ATOMIC, NULL);
}

static iree_status_t loom_metal_air_atomic_fence_before(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    const loom_metal_air_atomic_order_t* order) {
  if (order->ordering < LOOM_METAL_AIR_ATOMIC_RELEASE) {
    return iree_ok_status();
  }
  return loom_metal_air_atomic_fence(state, block, order->fence_scope);
}

static iree_status_t loom_metal_air_atomic_fence_after(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    const loom_metal_air_atomic_order_t* order) {
  if (order->ordering == LOOM_METAL_AIR_ATOMIC_RELAXED ||
      order->ordering == LOOM_METAL_AIR_ATOMIC_RELEASE) {
    return iree_ok_status();
  }
  return loom_metal_air_atomic_fence(state, block, order->fence_scope);
}

// Calls air.atomic.<local|global>.<operation>.<suffix of |type|> with |args|
// followed by the relaxed ordering, the access scope and the volatile flag.
static iree_status_t loom_metal_air_atomic_call(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    const loom_metal_air_atomic_order_t* order, const char* operation,
    loom_metal_air_type_t type, loom_metal_air_type_t result_type,
    const loom_metal_air_value_t* args, iree_host_size_t arg_count,
    loom_metal_air_value_t* out_value) {
  loom_metal_air_value_t call_args[8];
  IREE_ASSERT(arg_count + 3 <= IREE_ARRAYSIZE(call_args));
  memcpy(call_args, args, arg_count * sizeof(*args));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_i32(state, 0, &call_args[arg_count]));
  IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, order->access_scope,
                                                &call_args[arg_count + 1]));
  IREE_RETURN_IF_ERROR(loom_metal_air_const_int(state->air, state->i1_type, 1,
                                                &call_args[arg_count + 2]));
  char name[96];
  snprintf(name, sizeof(name), "air.atomic.%s.%s.",
           order->is_threadgroup ? "local" : "global", operation);
  loom_metal_air_append_type_suffix(state, type, name, sizeof(name));
  return loom_metal_air_call(state, block, name, result_type, call_args,
                             arg_count + 3, LOOM_METAL_AIR_ATTRS_ATOMIC,
                             out_value);
}

static iree_status_t loom_metal_air_word_load(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    const loom_metal_air_atomic_order_t* order,
    loom_metal_air_value_t word_pointer, loom_metal_air_value_t* out_word) {
  return loom_metal_air_atomic_call(state, block, order, "load",
                                    state->i32_type, state->i32_type,
                                    &word_pointer, 1, out_word);
}

static iree_status_t loom_metal_air_word_store(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    const loom_metal_air_atomic_order_t* order,
    loom_metal_air_value_t word_pointer, loom_metal_air_value_t word) {
  const loom_metal_air_value_t args[2] = {word_pointer, word};
  return loom_metal_air_atomic_call(state, block, order, "store",
                                    state->i32_type, LOOM_METAL_AIR_NONE, args,
                                    2, NULL);
}

// One compare-exchange of the i32 at |word_pointer|, returning the observed
// word. AIR passes the expected word through a private slot. Apple reports
// success exactly when the observed word equals the expected one, so a single
// attempt has strong semantics.
static iree_status_t loom_metal_air_word_cmpxchg(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    const loom_metal_air_atomic_order_t* order,
    loom_metal_air_value_t word_pointer, loom_metal_air_value_t expected,
    loom_metal_air_value_t desired, loom_metal_air_value_t* out_observed) {
  if (state->cmpxchg_expected_slot == LOOM_METAL_AIR_NONE) {
    IREE_RETURN_IF_ERROR(loom_metal_air_build_alloca(
        state->air, state->blocks[0], state->i32_type, 4,
        &state->cmpxchg_expected_slot));
  }
  IREE_RETURN_IF_ERROR(loom_metal_air_build_store(
      state->air, block, expected, state->cmpxchg_expected_slot, 4));
  // (pointer, expected slot, desired, success ordering, failure ordering,
  // scope, volatile), both orderings relaxed.
  loom_metal_air_value_t call_args[7] = {word_pointer,
                                         state->cmpxchg_expected_slot, desired};
  IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, 0, &call_args[3]));
  IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, 0, &call_args[4]));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_i32(state, order->access_scope, &call_args[5]));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int(state->air, state->i1_type, 1, &call_args[6]));
  return loom_metal_air_call_with_tail(
      state, block,
      order->is_threadgroup ? "air.atomic.local.cmpxchg.weak.i32"
                            : "air.atomic.global.cmpxchg.weak.i32",
      state->i32_type, call_args, 7, LOOM_METAL_AIR_ATTRS_ATOMIC,
      /*tail=*/false, out_observed);
}

// Bitcasts |value| to or from its same-width integer when the types differ.
static iree_status_t loom_metal_air_bits_as(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    loom_metal_air_value_t value, loom_metal_air_type_t type,
    loom_metal_air_value_t* out_value) {
  if (loom_metal_air_value_type(state->air, value) == type) {
    *out_value = value;
    return iree_ok_status();
  }
  return loom_metal_air_build_cast(
      state->air, block, LOOM_METAL_AIR_CAST_BITCAST, value, type, out_value);
}

// The i32 word containing a byte or halfword at the byte pointer |address|:
// its typed pointer, the payload's bit offset within it, the shifted payload
// mask and its complement.
typedef struct loom_metal_air_subword_t {
  loom_metal_air_value_t word_pointer;
  loom_metal_air_value_t shift;
  loom_metal_air_value_t mask;
  loom_metal_air_value_t inverse_mask;
  loom_metal_air_type_t bits_type;
} loom_metal_air_subword_t;

static iree_status_t loom_metal_air_subword_locate(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    loom_metal_air_value_t address, uint32_t bit_width,
    loom_metal_air_subword_t* out_subword) {
  loom_metal_air_value_t integer = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_cast(state->air, block, LOOM_METAL_AIR_CAST_PTRTOINT,
                                address, state->i64_type, &integer));
  loom_metal_air_value_t three = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int(state->air, state->i64_type, 3, &three));
  loom_metal_air_value_t byte = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      state->air, block, LOOM_METAL_AIR_BINOP_AND, 0, integer, three, &byte));
  loom_metal_air_value_t zero = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int(state->air, state->i64_type, 0, &zero));
  loom_metal_air_value_t back = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      state->air, block, LOOM_METAL_AIR_BINOP_SUB, 0, zero, byte, &back));
  loom_metal_air_value_t word_bytes = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_gep(state->air, block,
                                                /*inbounds=*/false, address,
                                                &back, 1, &word_bytes));
  loom_metal_air_type_t word_pointer_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_pointer(
      state->air, state->i32_type,
      (uint32_t)loom_metal_air_type_count(
          state->air, loom_metal_air_value_type(state->air, address)),
      &word_pointer_type));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(
      state->air, block, LOOM_METAL_AIR_CAST_BITCAST, word_bytes,
      word_pointer_type, &out_subword->word_pointer));
  loom_metal_air_value_t byte32 = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_cast(state->air, block, LOOM_METAL_AIR_CAST_TRUNC,
                                byte, state->i32_type, &byte32));
  IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, 3, &three));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_binop(state->air, block, LOOM_METAL_AIR_BINOP_SHL, 0,
                                 byte32, three, &out_subword->shift));
  loom_metal_air_value_t payload_mask = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(
      state, bit_width == 8 ? 0xFFu : 0xFFFFu, &payload_mask));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      state->air, block, LOOM_METAL_AIR_BINOP_SHL, 0, payload_mask,
      out_subword->shift, &out_subword->mask));
  loom_metal_air_value_t ones = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, 0xFFFFFFFFu, &ones));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      state->air, block, LOOM_METAL_AIR_BINOP_XOR, 0, out_subword->mask, ones,
      &out_subword->inverse_mask));
  return loom_metal_air_type_integer(state->air, bit_width,
                                     &out_subword->bits_type);
}

// Places the |bits| payload (an iN value) at the subword's position.
static iree_status_t loom_metal_air_subword_place(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    const loom_metal_air_subword_t* subword, loom_metal_air_value_t bits,
    loom_metal_air_value_t* out_word) {
  loom_metal_air_value_t word = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(state->air, block,
                                                 LOOM_METAL_AIR_CAST_ZEXT, bits,
                                                 state->i32_type, &word));
  return loom_metal_air_build_binop(state->air, block, LOOM_METAL_AIR_BINOP_SHL,
                                    0, word, subword->shift, out_word);
}

// Extracts the subword's iN payload from |word|.
static iree_status_t loom_metal_air_subword_extract(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    const loom_metal_air_subword_t* subword, loom_metal_air_value_t word,
    loom_metal_air_value_t* out_bits) {
  loom_metal_air_value_t shifted = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_binop(state->air, block, LOOM_METAL_AIR_BINOP_LSHR,
                                 0, word, subword->shift, &shifted));
  return loom_metal_air_build_cast(state->air, block, LOOM_METAL_AIR_CAST_TRUNC,
                                   shifted, subword->bits_type, out_bits);
}

// Replaces the subword payload of |word| with the placed payload |placed|.
static iree_status_t loom_metal_air_subword_merge(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    const loom_metal_air_subword_t* subword, loom_metal_air_value_t word,
    loom_metal_air_value_t placed, loom_metal_air_value_t* out_word) {
  loom_metal_air_value_t kept = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_binop(state->air, block, LOOM_METAL_AIR_BINOP_AND, 0,
                                 word, subword->inverse_mask, &kept));
  return loom_metal_air_build_binop(state->air, block, LOOM_METAL_AIR_BINOP_OR,
                                    0, kept, placed, out_word);
}

// A compare-exchange retry loop on one i32 word. |loop| holds the current
// word as a phi seeded by a relaxed atomic load; |done| follows a successful
// exchange (or any other exit the caller branches to).
typedef struct loom_metal_air_word_loop_t {
  loom_metal_air_block_t loop;
  loom_metal_air_block_t done;
  loom_metal_air_value_t current;
} loom_metal_air_word_loop_t;

static iree_status_t loom_metal_air_word_loop_begin(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    const loom_metal_air_atomic_order_t* order,
    loom_metal_air_value_t word_pointer, loom_metal_air_word_loop_t* out_loop) {
  loom_metal_air_value_t initial = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_word_load(state, block, order, word_pointer, &initial));
  IREE_RETURN_IF_ERROR(loom_metal_air_function_append_block(
      state->air, state->function, &out_loop->loop));
  IREE_RETURN_IF_ERROR(loom_metal_air_function_append_block(
      state->air, state->function, &out_loop->done));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_br(state->air, block, out_loop->loop));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_phi(
      state->air, out_loop->loop, state->i32_type, &out_loop->current));
  return loom_metal_air_phi_add_incoming(state->air, out_loop->current, initial,
                                         block);
}

// Attempts to replace the loop's current word with |desired| from |block|,
// exiting on success and retrying with the observed word otherwise.
static iree_status_t loom_metal_air_word_loop_attempt(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    const loom_metal_air_atomic_order_t* order,
    loom_metal_air_value_t word_pointer, const loom_metal_air_word_loop_t* loop,
    loom_metal_air_value_t desired) {
  loom_metal_air_value_t observed = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_word_cmpxchg(
      state, block, order, word_pointer, loop->current, desired, &observed));
  IREE_RETURN_IF_ERROR(loom_metal_air_phi_add_incoming(
      state->air, loop->current, observed, block));
  loom_metal_air_value_t succeeded = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_cmp(state->air, block, LOOM_METAL_AIR_ICMP_EQ, 0,
                               observed, loop->current, &succeeded));
  return loom_metal_air_build_cond_br(state->air, block, succeeded, loop->done,
                                      loop->loop);
}

// Exchange of a threadgroup f32 through its i32 carrier: AIR for macOS 26 has
// no threadgroup floating atomics, and exchange only moves bits. The contract
// admits no other threadgroup floating atomic. Returns the old value.
static iree_status_t loom_metal_air_emit_threadgroup_float_exchange(
    loom_metal_air_kernel_state_t* state, loom_metal_air_packet_t* packet,
    const loom_metal_air_atomic_order_t* order,
    loom_metal_air_value_t* out_old) {
  const loom_metal_air_value_t value = packet->operands[1];
  const loom_metal_air_type_t type =
      loom_metal_air_value_type(state->air, value);
  loom_metal_air_value_t args[2] = {LOOM_METAL_AIR_NONE, LOOM_METAL_AIR_NONE};
  IREE_RETURN_IF_ERROR(loom_metal_air_typed_pointer(
      state, packet->operands[0], state->i32_type, &args[0]));
  IREE_RETURN_IF_ERROR(loom_metal_air_bits_as(state, packet->block, value,
                                              state->i32_type, &args[1]));
  loom_metal_air_value_t old_word = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_atomic_call(
      state, packet->block, order, "xchg", state->i32_type, state->i32_type,
      args, 2, &old_word));
  return loom_metal_air_bits_as(state, packet->block, old_word, type, out_old);
}

static iree_status_t loom_metal_air_emit_atomic(
    loom_metal_air_kernel_state_t* state, loom_metal_air_packet_t* packet,
    const char* operation, bool is_signed) {
  const loom_metal_air_value_t value = packet->operands[1];
  const loom_metal_air_type_t type =
      loom_metal_air_value_type(state->air, value);
  const bool is_float = loom_metal_air_type_is_floating(state, type);
  const loom_metal_air_atomic_order_t order = loom_metal_air_atomic_order(
      state, packet->operands[0],
      loom_metal_air_core_atomic_add_device_ordering(packet->attrs),
      loom_metal_air_core_atomic_add_device_scope(packet->attrs));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_atomic_fence_before(state, packet->block, &order));
  loom_metal_air_value_t result = LOOM_METAL_AIR_NONE;
  if (is_float && order.is_threadgroup) {
    IREE_ASSERT(strcmp(operation, "xchg") == 0);
    IREE_RETURN_IF_ERROR(loom_metal_air_emit_threadgroup_float_exchange(
        state, packet, &order, &result));
  } else {
    loom_metal_air_value_t args[2] = {LOOM_METAL_AIR_NONE, value};
    IREE_RETURN_IF_ERROR(loom_metal_air_typed_pointer(
        state, packet->operands[0], type, &args[0]));
    char name[32];
    if (is_float || strcmp(operation, "xchg") == 0) {
      snprintf(name, sizeof(name), "%s", operation);
    } else {
      snprintf(name, sizeof(name), "%s.%s", operation, is_signed ? "s" : "u");
    }
    // air.atomic.global.{min,max}.u.i64, the only 64-bit AIR atomics, return
    // void; the contract admits them only as reductions with no old value.
    const bool returns_old = type != state->i64_type;
    IREE_RETURN_IF_ERROR(
        loom_metal_air_atomic_call(state, packet->block, &order, name, type,
                                   returns_old ? type : LOOM_METAL_AIR_NONE,
                                   args, 2, returns_old ? &result : NULL));
  }
  IREE_RETURN_IF_ERROR(
      loom_metal_air_atomic_fence_after(state, packet->block, &order));
  return loom_metal_air_finish(state, packet, result);
}

static iree_status_t loom_metal_air_emit_atomic_cmpxchg(
    loom_metal_air_kernel_state_t* state, loom_metal_air_packet_t* packet) {
  const loom_metal_air_value_t expected = packet->operands[1];
  const loom_metal_air_value_t desired = packet->operands[2];
  const loom_metal_air_type_t type =
      loom_metal_air_value_type(state->air, expected);
  const uint32_t bit_width = loom_metal_air_scalar_bit_width(state, type);
  if (bit_width > 32) {
    return loom_metal_air_reject(state, packet->op,
                                 "compare-exchange of at most 32 bits");
  }
  loom_metal_air_atomic_order_t order = loom_metal_air_atomic_order(
      state, packet->operands[0],
      loom_metal_air_core_atomic_cmpxchg_device_ordering(packet->attrs),
      loom_metal_air_core_atomic_cmpxchg_device_scope(packet->attrs));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_atomic_fence_before(state, packet->block, &order));
  // A failed comparison may acquire even when the exchange only releases.
  const uint32_t failure_ordering =
      (uint32_t)loom_metal_air_core_atomic_cmpxchg_device_failure_ordering(
          packet->attrs)
          .i64;
  if (failure_ordering != LOOM_METAL_AIR_ATOMIC_RELAXED) {
    if (order.ordering == LOOM_METAL_AIR_ATOMIC_RELAXED) {
      order.ordering = LOOM_METAL_AIR_ATOMIC_ACQUIRE;
    } else if (order.ordering == LOOM_METAL_AIR_ATOMIC_RELEASE) {
      order.ordering = LOOM_METAL_AIR_ATOMIC_ACQ_REL;
    }
  }
  loom_metal_air_value_t old = LOOM_METAL_AIR_NONE;
  if (bit_width == 32) {
    loom_metal_air_value_t word_pointer = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_typed_pointer(
        state, packet->operands[0], state->i32_type, &word_pointer));
    loom_metal_air_value_t expected_word = LOOM_METAL_AIR_NONE;
    loom_metal_air_value_t desired_word = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_bits_as(
        state, packet->block, expected, state->i32_type, &expected_word));
    IREE_RETURN_IF_ERROR(loom_metal_air_bits_as(
        state, packet->block, desired, state->i32_type, &desired_word));
    IREE_RETURN_IF_ERROR(
        loom_metal_air_word_cmpxchg(state, packet->block, &order, word_pointer,
                                    expected_word, desired_word, &old));
  } else {
    // The containing word is replaced only while its payload equals the
    // expected bits; neighboring bytes may change between attempts.
    loom_metal_air_subword_t subword;
    IREE_RETURN_IF_ERROR(loom_metal_air_subword_locate(
        state, packet->block, packet->operands[0], bit_width, &subword));
    loom_metal_air_value_t expected_bits = LOOM_METAL_AIR_NONE;
    loom_metal_air_value_t desired_bits = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_bits_as(
        state, packet->block, expected, subword.bits_type, &expected_bits));
    IREE_RETURN_IF_ERROR(loom_metal_air_bits_as(
        state, packet->block, desired, subword.bits_type, &desired_bits));
    loom_metal_air_value_t expected_placed = LOOM_METAL_AIR_NONE;
    loom_metal_air_value_t desired_placed = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_subword_place(
        state, packet->block, &subword, expected_bits, &expected_placed));
    IREE_RETURN_IF_ERROR(loom_metal_air_subword_place(
        state, packet->block, &subword, desired_bits, &desired_placed));
    loom_metal_air_word_loop_t loop;
    IREE_RETURN_IF_ERROR(loom_metal_air_word_loop_begin(
        state, packet->block, &order, subword.word_pointer, &loop));
    loom_metal_air_value_t current_payload = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
        state->air, loop.loop, LOOM_METAL_AIR_BINOP_AND, 0, loop.current,
        subword.mask, &current_payload));
    loom_metal_air_value_t matches = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_build_cmp(
        state->air, loop.loop, LOOM_METAL_AIR_ICMP_EQ, 0, current_payload,
        expected_placed, &matches));
    loom_metal_air_block_t attempt = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_function_append_block(
        state->air, state->function, &attempt));
    IREE_RETURN_IF_ERROR(loom_metal_air_build_cond_br(
        state->air, loop.loop, matches, attempt, loop.done));
    loom_metal_air_value_t replacement = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_subword_merge(
        state, attempt, &subword, loop.current, desired_placed, &replacement));
    IREE_RETURN_IF_ERROR(loom_metal_air_word_loop_attempt(
        state, attempt, &order, subword.word_pointer, &loop, replacement));
    packet->block = loop.done;
    IREE_RETURN_IF_ERROR(loom_metal_air_subword_extract(
        state, packet->block, &subword, loop.current, &old));
  }
  IREE_RETURN_IF_ERROR(
      loom_metal_air_bits_as(state, packet->block, old, type, &old));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_atomic_fence_after(state, packet->block, &order));
  return loom_metal_air_finish(state, packet, old);
}

static iree_status_t loom_metal_air_emit_atomic_load(
    loom_metal_air_kernel_state_t* state, loom_metal_air_packet_t* packet) {
  const loom_metal_air_type_t type = packet->result_type;
  const uint32_t bit_width = type == LOOM_METAL_AIR_NONE
                                 ? 0
                                 : loom_metal_air_scalar_bit_width(state, type);
  if (bit_width == 0 || bit_width > 32) {
    return loom_metal_air_reject(state, packet->op,
                                 "typed atomic loads of at most 32 bits");
  }
  const loom_metal_air_atomic_order_t order = loom_metal_air_atomic_order(
      state, packet->operands[0],
      loom_metal_air_core_atomic_load_device_ordering(packet->attrs),
      loom_metal_air_core_atomic_load_device_scope(packet->attrs));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_atomic_fence_before(state, packet->block, &order));
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  if (bit_width == 32) {
    loom_metal_air_value_t word_pointer = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_typed_pointer(
        state, packet->operands[0], state->i32_type, &word_pointer));
    IREE_RETURN_IF_ERROR(loom_metal_air_word_load(state, packet->block, &order,
                                                  word_pointer, &value));
  } else {
    loom_metal_air_subword_t subword;
    IREE_RETURN_IF_ERROR(loom_metal_air_subword_locate(
        state, packet->block, packet->operands[0], bit_width, &subword));
    loom_metal_air_value_t word = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_word_load(state, packet->block, &order,
                                                  subword.word_pointer, &word));
    IREE_RETURN_IF_ERROR(loom_metal_air_subword_extract(
        state, packet->block, &subword, word, &value));
  }
  IREE_RETURN_IF_ERROR(
      loom_metal_air_bits_as(state, packet->block, value, type, &value));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_atomic_fence_after(state, packet->block, &order));
  return loom_metal_air_finish(state, packet, value);
}

static iree_status_t loom_metal_air_emit_atomic_store(
    loom_metal_air_kernel_state_t* state, loom_metal_air_packet_t* packet) {
  const loom_metal_air_value_t value = packet->operands[1];
  const uint32_t bit_width = loom_metal_air_scalar_bit_width(
      state, loom_metal_air_value_type(state->air, value));
  if (bit_width == 0 || bit_width > 32) {
    return loom_metal_air_reject(state, packet->op,
                                 "atomic stores of at most 32 bits");
  }
  const loom_metal_air_atomic_order_t order = loom_metal_air_atomic_order(
      state, packet->operands[0],
      loom_metal_air_core_atomic_store_device_ordering(packet->attrs),
      loom_metal_air_core_atomic_store_device_scope(packet->attrs));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_atomic_fence_before(state, packet->block, &order));
  if (bit_width == 32) {
    loom_metal_air_value_t word_pointer = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_typed_pointer(
        state, packet->operands[0], state->i32_type, &word_pointer));
    loom_metal_air_value_t word = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_bits_as(state, packet->block, value,
                                                state->i32_type, &word));
    IREE_RETURN_IF_ERROR(loom_metal_air_word_store(state, packet->block, &order,
                                                   word_pointer, word));
  } else {
    // Neighboring bytes stay intact: the payload replaces its bits in the
    // containing word through a compare-exchange loop.
    loom_metal_air_subword_t subword;
    IREE_RETURN_IF_ERROR(loom_metal_air_subword_locate(
        state, packet->block, packet->operands[0], bit_width, &subword));
    loom_metal_air_value_t bits = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_bits_as(state, packet->block, value,
                                                subword.bits_type, &bits));
    loom_metal_air_value_t placed = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_subword_place(state, packet->block,
                                                      &subword, bits, &placed));
    loom_metal_air_word_loop_t loop;
    IREE_RETURN_IF_ERROR(loom_metal_air_word_loop_begin(
        state, packet->block, &order, subword.word_pointer, &loop));
    loom_metal_air_value_t replacement = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_subword_merge(
        state, loop.loop, &subword, loop.current, placed, &replacement));
    IREE_RETURN_IF_ERROR(loom_metal_air_word_loop_attempt(
        state, loop.loop, &order, subword.word_pointer, &loop, replacement));
    packet->block = loop.done;
  }
  return loom_metal_air_atomic_fence_after(state, packet->block, &order);
}

// SIMD-group reduction or scan: air.simd_<op>[.s|.u].<T>.
// Calls the float reduction or scan air.simd_|operation| on the packet operand.
//
// Apple's compiler moves these calls out of the branch that selects their
// lanes: an f16 call always, an f32 call when the same one dominates it. Where
// some lanes may be inactive, the call therefore takes f32 operands that depend
// on the active lanes. No running lane sees an empty mask, so the select always
// yields the operand.
static iree_status_t loom_metal_air_call_simd_float(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    const char* operation, loom_metal_air_value_t* out_value) {
  char name[64];
  snprintf(name, sizeof(name), "air.simd_%s", operation);
  const loom_metal_air_block_t block = packet->block;
  loom_metal_air_value_t value = packet->operands[0];
  const loom_metal_air_type_t type =
      loom_metal_air_value_type(state->air, value);
  if (state->is_kernel && block == state->body_entry) {
    return loom_metal_air_call_overloaded(state, block, name, &value, 1,
                                          LOOM_METAL_AIR_ATTRS_CONVERGENT,
                                          out_value);
  }
  loom_metal_air_type_t float_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_get(
      state->air, LOOM_METAL_AIR_TYPE_FLOAT, &float_type));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_type_like(state, type, float_type, &float_type));
  if (type != float_type) {
    IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(state->air, block,
                                                   LOOM_METAL_AIR_CAST_FPEXT,
                                                   value, float_type, &value));
  }
  loom_metal_air_value_t active = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int(state->air, state->i1_type, 1, &active));
  loom_metal_air_value_t mask = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_call(state, block, "air.simd_ballot.i64", state->i64_type,
                          &active, 1, LOOM_METAL_AIR_ATTRS_CONVERGENT, &mask));
  loom_metal_air_value_t empty = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int(state->air, state->i64_type, 0, &empty));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cmp(
      state->air, block, LOOM_METAL_AIR_ICMP_EQ, 0, mask, empty, &empty));
  loom_metal_air_value_t zero = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_null(state->air, float_type, &zero));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_select(state->air, block, 0, empty,
                                                   zero, value, &value));
  IREE_RETURN_IF_ERROR(loom_metal_air_call_overloaded(
      state, block, name, &value, 1, LOOM_METAL_AIR_ATTRS_CONVERGENT, &value));
  if (type != float_type) {
    IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(
        state->air, block, LOOM_METAL_AIR_CAST_FPTRUNC, value, type, &value));
  }
  *out_value = value;
  return iree_ok_status();
}

static iree_status_t loom_metal_air_emit_simd(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    const char* operation, bool is_signed) {
  if (loom_metal_air_type_is_floating(
          state, loom_metal_air_value_type(state->air, packet->operands[0]))) {
    loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(
        loom_metal_air_call_simd_float(state, packet, operation, &value));
    return loom_metal_air_finish(state, packet, value);
  }
  char base[64];
  snprintf(base, sizeof(base), "air.simd_%s", operation);
  return loom_metal_air_emit_signed_overloaded(
      state, packet, base, is_signed, 1, LOOM_METAL_AIR_ATTRS_CONVERGENT);
}

// air.simd_min/air.simd_max. A float result that is NaN (every participant
// NaN) gets its quiet bit: the reduction can return a signaling NaN unchanged.
static iree_status_t loom_metal_air_emit_simd_extremum(
    loom_metal_air_kernel_state_t* state,
    const loom_metal_air_packet_t* packet) {
  const bool is_maximum = packet->ref == METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_MAX;
  const loom_metal_air_type_kind_t kind = loom_metal_air_type_kind(
      state->air,
      loom_metal_air_scalar_of(
          state, loom_metal_air_value_type(state->air, packet->operands[0])));
  if (kind != LOOM_METAL_AIR_TYPE_HALF && kind != LOOM_METAL_AIR_TYPE_FLOAT) {
    return loom_metal_air_emit_simd(state, packet, is_maximum ? "max" : "min",
                                    true);
  }
  loom_metal_air_value_t extremum = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_call_simd_float(
      state, packet, is_maximum ? "max" : "min", &extremum));
  loom_metal_air_value_t value = extremum;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_quiet_nan_result(state, packet, extremum, &value));
  return loom_metal_air_finish(state, packet, value);
}

// Metal SIMD-group functions accept 8- to 32-bit integers, half and float
// (MSL rejects long and bfloat). Lane exchanges only move bits, so i64 lanes
// travel as two i32 lanes and bfloat lanes as i16. Returns |type| when it is
// accepted as is.
static iree_status_t loom_metal_air_simd_bit_carrier(
    loom_metal_air_kernel_state_t* state, loom_metal_air_type_t type,
    loom_metal_air_type_t* out_carrier) {
  *out_carrier = type;
  const bool is_vector =
      loom_metal_air_type_kind(state->air, type) == LOOM_METAL_AIR_TYPE_VECTOR;
  const loom_metal_air_type_t element =
      is_vector ? loom_metal_air_type_element(state->air, type) : type;
  uint32_t count =
      is_vector ? (uint32_t)loom_metal_air_type_count(state->air, type) : 1u;
  loom_metal_air_type_t carrier_element = LOOM_METAL_AIR_NONE;
  if (element == state->i64_type) {
    carrier_element = state->i32_type;
    count *= 2u;
  } else if (loom_metal_air_type_kind(state->air, element) ==
             LOOM_METAL_AIR_TYPE_BFLOAT) {
    carrier_element = state->i16_type;
  } else {
    return iree_ok_status();
  }
  if (count == 1u) {
    *out_carrier = carrier_element;
    return iree_ok_status();
  }
  return loom_metal_air_type_vector(state->air, carrier_element, count,
                                    out_carrier);
}

// SIMD-group functions accept scalars and 2- to 4-lane vectors. A wider value
// exchanges each 4-lane part (a 1-lane tail as a scalar) with the same
// trailing arguments and reassembles the lanes.
static iree_status_t loom_metal_air_call_simd_parts(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    const char* prefix, const loom_metal_air_value_t* args,
    iree_host_size_t arg_count, loom_metal_air_value_t* out_value) {
  const loom_metal_air_type_t type =
      loom_metal_air_value_type(state->air, args[0]);
  if (loom_metal_air_type_kind(state->air, type) !=
          LOOM_METAL_AIR_TYPE_VECTOR ||
      loom_metal_air_type_count(state->air, type) <= 4) {
    return loom_metal_air_call_overloaded(state, block, prefix, args, arg_count,
                                          LOOM_METAL_AIR_ATTRS_CONVERGENT,
                                          out_value);
  }
  const uint32_t lane_count = (uint32_t)loom_metal_air_type_count(state->air,
                                                                  type);
  loom_metal_air_value_t result = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_const_poison(state->air, type, &result));
  loom_metal_air_value_t part_args[2] = {LOOM_METAL_AIR_NONE,
                                         LOOM_METAL_AIR_NONE};
  for (iree_host_size_t i = 1; i < arg_count; ++i) part_args[i] = args[i];
  for (uint32_t offset = 0; offset < lane_count; offset += 4) {
    const uint32_t part_lane_count = iree_min(4u, lane_count - offset);
    if (part_lane_count == 1) {
      loom_metal_air_value_t index = LOOM_METAL_AIR_NONE;
      IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, offset, &index));
      IREE_RETURN_IF_ERROR(loom_metal_air_build_extract_element(
          state->air, block, args[0], index, &part_args[0]));
    } else {
      int32_t mask[4];
      for (uint32_t j = 0; j < part_lane_count; ++j) {
        mask[j] = (int32_t)(offset + j);
      }
      IREE_RETURN_IF_ERROR(loom_metal_air_build_shuffle_vector(
          state->air, block, args[0], args[0], mask, part_lane_count,
          &part_args[0]));
    }
    loom_metal_air_value_t part = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_call_overloaded(
        state, block, prefix, part_args, arg_count,
        LOOM_METAL_AIR_ATTRS_CONVERGENT, &part));
    for (uint32_t j = 0; j < part_lane_count; ++j) {
      loom_metal_air_value_t lane = part;
      if (part_lane_count != 1) {
        loom_metal_air_value_t index = LOOM_METAL_AIR_NONE;
        IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, j, &index));
        IREE_RETURN_IF_ERROR(loom_metal_air_build_extract_element(
            state->air, block, part, index, &lane));
      }
      loom_metal_air_value_t index = LOOM_METAL_AIR_NONE;
      IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, offset + j, &index));
      IREE_RETURN_IF_ERROR(loom_metal_air_build_insert_element(
          state->air, block, result, lane, index, &result));
    }
  }
  *out_value = result;
  return iree_ok_status();
}

// air.simd_<op>[.s].<T>(value[, i16 lane]) with the value carried in a type
// SIMD-group functions accept.
static iree_status_t loom_metal_air_emit_simd_bits(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    const char* operation, bool has_lane) {
  const loom_metal_air_block_t block = packet->block;
  loom_metal_air_value_t args[2] = {packet->operands[0], LOOM_METAL_AIR_NONE};
  const loom_metal_air_type_t value_type =
      loom_metal_air_value_type(state->air, args[0]);
  loom_metal_air_type_t carrier = value_type;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_simd_bit_carrier(state, value_type, &carrier));
  if (carrier != value_type) {
    IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(state->air, block,
                                                   LOOM_METAL_AIR_CAST_BITCAST,
                                                   args[0], carrier, &args[0]));
  }
  if (has_lane) {
    args[1] = packet->operands[1];
    if (loom_metal_air_value_type(state->air, args[1]) != state->i16_type) {
      IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(
          state->air, block, LOOM_METAL_AIR_CAST_TRUNC, args[1],
          state->i16_type, &args[1]));
    }
  }
  char prefix[64];
  char base[64];
  snprintf(base, sizeof(base), "air.simd_%s", operation);
  loom_metal_air_prefix(state, base, carrier, /*is_signed=*/true, prefix,
                        sizeof(prefix));
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_call_simd_parts(
      state, block, prefix, args, has_lane ? 2 : 1, &value));
  if (carrier != value_type) {
    IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(state->air, block,
                                                   LOOM_METAL_AIR_CAST_BITCAST,
                                                   value, value_type, &value));
  }
  return loom_metal_air_finish(state, packet, value);
}

// SIMD-group lane exchange: air.simd_<op>[.s].<T>(value, i16 lane).
static iree_status_t loom_metal_air_emit_simd_lane(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    const char* operation) {
  return loom_metal_air_emit_simd_bits(state, packet, operation,
                                       /*has_lane=*/true);
}

static iree_status_t loom_metal_air_emit_simd_predicate(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    const char* name) {
  loom_metal_air_value_t predicate = packet->operands[0];
  if (loom_metal_air_value_type(state->air, predicate) != state->i1_type) {
    return loom_metal_air_reject(state, packet->op, "i1 SIMD-group predicates");
  }
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_call(
      state, packet->block, name, state->i1_type, &predicate, 1,
      LOOM_METAL_AIR_ATTRS_CONVERGENT, &value));
  return loom_metal_air_finish(state, packet, value);
}

// Ballot of the packet predicate, or of true for the active-lane mask.
static iree_status_t loom_metal_air_emit_ballot(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    bool is_active_mask) {
  loom_metal_air_value_t predicate = LOOM_METAL_AIR_NONE;
  if (is_active_mask) {
    IREE_RETURN_IF_ERROR(
        loom_metal_air_const_int(state->air, state->i1_type, 1, &predicate));
  } else {
    predicate = packet->operands[0];
  }
  if (loom_metal_air_value_type(state->air, predicate) != state->i1_type) {
    return loom_metal_air_reject(state, packet->op, "i1 SIMD-group ballots");
  }
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_call(
      state, packet->block, "air.simd_ballot.i64", state->i64_type, &predicate,
      1, LOOM_METAL_AIR_ATTRS_CONVERGENT, &value));
  const loom_metal_air_type_t result_type = packet->result_type;
  if (result_type != LOOM_METAL_AIR_NONE && result_type != state->i64_type) {
    IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(state->air, packet->block,
                                                   LOOM_METAL_AIR_CAST_TRUNC,
                                                   value, result_type, &value));
  }
  return loom_metal_air_finish(state, packet, value);
}

typedef enum loom_metal_air_shuffle_mode_e {
  LOOM_METAL_AIR_SHUFFLE_INDEX = 0,
  LOOM_METAL_AIR_SHUFFLE_XOR,
  LOOM_METAL_AIR_SHUFFLE_UP,
  LOOM_METAL_AIR_SHUFFLE_DOWN,
} loom_metal_air_shuffle_mode_t;

// True when the source lane a shuffle of |mode| reads is below the active
// width and is an active lane of the SIMD-group.
static iree_status_t loom_metal_air_emit_shuffle_valid(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    loom_metal_air_shuffle_mode_t mode) {
  const loom_metal_air_block_t block = packet->block;
  const loom_metal_air_value_t offset = packet->operands[0];
  const loom_metal_air_value_t width = packet->operands[1];
  if (loom_metal_air_value_type(state->air, offset) != state->i32_type ||
      loom_metal_air_value_type(state->air, width) != state->i32_type) {
    return loom_metal_air_reject(state, packet->op, "i32 shuffle lanes");
  }
  const loom_metal_air_value_t lane = loom_metal_air_function_parameter(
      state->air, state->function,
      LOOM_METAL_AIR_PARAM_THREAD_INDEX_IN_SIMDGROUP);
  loom_metal_air_value_t source = offset;
  switch (mode) {
    case LOOM_METAL_AIR_SHUFFLE_XOR: {
      IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
          state->air, block, LOOM_METAL_AIR_BINOP_XOR, 0, lane, offset,
          &source));
      break;
    }
    case LOOM_METAL_AIR_SHUFFLE_UP: {
      IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
          state->air, block, LOOM_METAL_AIR_BINOP_SUB, 0, lane, offset,
          &source));
      break;
    }
    case LOOM_METAL_AIR_SHUFFLE_DOWN: {
      IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
          state->air, block, LOOM_METAL_AIR_BINOP_ADD, 0, lane, offset,
          &source));
      break;
    }
    default:
      break;
  }
  loom_metal_air_value_t in_range = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cmp(
      state->air, block, LOOM_METAL_AIR_ICMP_ULT, 0, offset, width, &in_range));
  if (source != offset) {
    loom_metal_air_value_t source_in_range = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(
        loom_metal_air_build_cmp(state->air, block, LOOM_METAL_AIR_ICMP_ULT, 0,
                                 source, width, &source_in_range));
    IREE_RETURN_IF_ERROR(
        loom_metal_air_build_binop(state->air, block, LOOM_METAL_AIR_BINOP_AND,
                                   0, in_range, source_in_range, &in_range));
  }
  // Out-of-range sources test the current lane's bit, which the range check
  // already rejects.
  loom_metal_air_value_t safe_source = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_select(
      state->air, block, 0, in_range, source, lane, &safe_source));
  loom_metal_air_value_t active = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int(state->air, state->i1_type, 1, &active));
  loom_metal_air_value_t mask = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_call(state, block, "air.simd_ballot.i64", state->i64_type,
                          &active, 1, LOOM_METAL_AIR_ATTRS_CONVERGENT, &mask));
  loom_metal_air_value_t shift = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_cast(state->air, block, LOOM_METAL_AIR_CAST_ZEXT,
                                safe_source, state->i64_type, &shift));
  loom_metal_air_value_t bits = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      state->air, block, LOOM_METAL_AIR_BINOP_LSHR, 0, mask, shift, &bits));
  loom_metal_air_value_t source_active = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_cast(state->air, block, LOOM_METAL_AIR_CAST_TRUNC,
                                bits, state->i1_type, &source_active));
  loom_metal_air_value_t valid = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_build_binop(state->air, block, LOOM_METAL_AIR_BINOP_AND, 0,
                                 in_range, source_active, &valid));
  return loom_metal_air_finish(state, packet, valid);
}

static iree_status_t loom_metal_air_emit_barrier(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    const char* name, uint32_t scope) {
  // Memory flags follow Metal mem_flags: 1 device, 2 threadgroup.
  uint32_t memory_flags =
      (uint32_t)loom_low_immediate_attr(packet->attrs, 0).i64;
  if (state->workgroup_storage_bytes != 0 && (memory_flags & 2u)) {
    memory_flags |= 1u;
  }
  loom_metal_air_value_t args[2];
  IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, memory_flags, &args[0]));
  IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, scope, &args[1]));
  return loom_metal_air_call(state, packet->block, name, LOOM_METAL_AIR_NONE,
                             args, 2, LOOM_METAL_AIR_ATTRS_BARRIER, NULL);
}

// Sum of the four signed or unsigned byte products of |lhs| and |rhs| plus
// |accumulator|.
static iree_status_t loom_metal_air_emit_dot4(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    bool is_signed) {
  if (loom_metal_air_value_type(state->air, packet->operands[0]) !=
      state->i32_type) {
    return loom_metal_air_reject(state, packet->op, "packed i32 dot4 operands");
  }
  loom_metal_air_type_t bytes_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_type_vector(state->air, state->i8_type, 4, &bytes_type));
  loom_metal_air_type_t words_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_type_vector(state->air, state->i32_type, 4, &words_type));
  const loom_metal_air_cast_op_t extend =
      is_signed ? LOOM_METAL_AIR_CAST_SEXT : LOOM_METAL_AIR_CAST_ZEXT;
  loom_metal_air_value_t lanes[2];
  for (int i = 0; i < 2; ++i) {
    loom_metal_air_value_t bytes = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(
        state->air, packet->block, LOOM_METAL_AIR_CAST_BITCAST,
        packet->operands[i], bytes_type, &bytes));
    IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(
        state->air, packet->block, extend, bytes, words_type, &lanes[i]));
  }
  loom_metal_air_value_t products = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(
      state->air, packet->block, LOOM_METAL_AIR_BINOP_MUL, 0, lanes[0],
      lanes[1], &products));
  loom_metal_air_value_t sum = packet->operands[2];
  for (uint32_t lane = 0; lane < 4; ++lane) {
    loom_metal_air_value_t index = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, lane, &index));
    loom_metal_air_value_t product = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_build_extract_element(
        state->air, packet->block, products, index, &product));
    IREE_RETURN_IF_ERROR(loom_metal_air_build_binop(state->air, packet->block,
                                                    LOOM_METAL_AIR_BINOP_ADD, 0,
                                                    sum, product, &sum));
  }
  return loom_metal_air_finish(state, packet, sum);
}

//===----------------------------------------------------------------------===//
// simdgroup_matrix
//===----------------------------------------------------------------------===//

// AIR simdgroup_matrix intrinsics take a <64 x T> value whose lanes 0 and 1
// are the calling lane's two elements of the 8x8 tile; the rest is unused.
#define LOOM_METAL_AIR_SIMDGROUP_MATRIX_VALUE_LANES 64u
#define LOOM_METAL_AIR_SIMDGROUP_MATRIX_LANE_ELEMENTS 2u
#define LOOM_METAL_AIR_SIMDGROUP_MATRIX_SIZE 8u

static iree_status_t loom_metal_air_simdgroup_matrix_type(
    loom_metal_air_kernel_state_t* state, loom_metal_air_type_t fragment_type,
    loom_metal_air_type_t* out_type) {
  return loom_metal_air_type_vector(
      state->air, loom_metal_air_scalar_of(state, fragment_type),
      LOOM_METAL_AIR_SIMDGROUP_MATRIX_VALUE_LANES, out_type);
}

// Copies lanes [0, 2) of |source| into a new undefined value of |type|.
static iree_status_t loom_metal_air_simdgroup_matrix_copy_lanes(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    loom_metal_air_value_t source, loom_metal_air_type_t type,
    loom_metal_air_value_t* out_value) {
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_const_undef(state->air, type, &value));
  for (uint32_t lane = 0; lane < LOOM_METAL_AIR_SIMDGROUP_MATRIX_LANE_ELEMENTS;
       ++lane) {
    loom_metal_air_value_t index = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, lane, &index));
    loom_metal_air_value_t element = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_build_extract_element(
        state->air, block, source, index, &element));
    IREE_RETURN_IF_ERROR(loom_metal_air_build_insert_element(
        state->air, block, value, element, index, &value));
  }
  *out_value = value;
  return iree_ok_status();
}

static iree_status_t loom_metal_air_simdgroup_matrix_widen(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    loom_metal_air_value_t fragment, loom_metal_air_value_t* out_matrix) {
  loom_metal_air_type_t matrix_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_simdgroup_matrix_type(
      state, loom_metal_air_value_type(state->air, fragment), &matrix_type));
  return loom_metal_air_simdgroup_matrix_copy_lanes(state, block, fragment,
                                                    matrix_type, out_matrix);
}

static bool loom_metal_air_simdgroup_matrix_fragment(
    loom_metal_air_kernel_state_t* state, loom_metal_air_type_t type) {
  return loom_metal_air_type_kind(state->air, type) ==
             LOOM_METAL_AIR_TYPE_VECTOR &&
         loom_metal_air_type_count(state->air, type) ==
             LOOM_METAL_AIR_SIMDGROUP_MATRIX_LANE_ELEMENTS;
}

// Builds the {extent, stride} argument pairs of one 8x8 tile whose rows (or
// columns when |transpose|) are |stride| elements apart, then the origin.
static iree_status_t loom_metal_air_simdgroup_matrix_geometry(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    loom_metal_air_value_t stride, bool transpose,
    loom_metal_air_value_t out_args[3]) {
  if (loom_metal_air_value_type(state->air, stride) != state->i64_type) {
    IREE_RETURN_IF_ERROR(
        loom_metal_air_build_cast(state->air, block, LOOM_METAL_AIR_CAST_ZEXT,
                                  stride, state->i64_type, &stride));
  }
  loom_metal_air_type_t pair_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_type_vector(state->air, state->i64_type, 2, &pair_type));
  loom_metal_air_value_t size = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int(state->air, state->i64_type,
                               LOOM_METAL_AIR_SIMDGROUP_MATRIX_SIZE, &size));
  loom_metal_air_value_t unit = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int(state->air, state->i64_type, 1, &unit));
  const loom_metal_air_value_t pairs[2][2] = {
      {transpose ? size : stride, transpose ? stride : size},
      {transpose ? stride : unit, transpose ? unit : stride},
  };
  for (int pair = 0; pair < 2; ++pair) {
    loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(
        loom_metal_air_const_undef(state->air, pair_type, &value));
    for (uint32_t lane = 0; lane < 2; ++lane) {
      loom_metal_air_value_t index = LOOM_METAL_AIR_NONE;
      IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, lane, &index));
      IREE_RETURN_IF_ERROR(loom_metal_air_build_insert_element(
          state->air, block, value, pairs[pair][lane], index, &value));
    }
    out_args[pair] = value;
  }
  return loom_metal_air_const_null(state->air, pair_type, &out_args[2]);
}

// Appends `.v64<T>.p<space><T>` for a tile of |fragment_type| at |pointer|.
static void loom_metal_air_simdgroup_matrix_memory_name(
    loom_metal_air_kernel_state_t* state, const char* prefix,
    loom_metal_air_type_t matrix_type, loom_metal_air_value_t pointer,
    char* name, size_t capacity) {
  snprintf(name, capacity, "%s.", prefix);
  loom_metal_air_append_type_suffix(state, matrix_type, name, capacity);
  const size_t length = strlen(name);
  snprintf(name + length, capacity - length, ".p%u",
           (unsigned)loom_metal_air_type_count(
               state->air, loom_metal_air_value_type(state->air, pointer)));
  loom_metal_air_append_type_suffix(
      state, loom_metal_air_type_element(state->air, matrix_type), name,
      capacity);
}

static iree_status_t loom_metal_air_emit_simdgroup_matrix_load(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    bool transpose) {
  if (!loom_metal_air_simdgroup_matrix_fragment(state, packet->result_type)) {
    return loom_metal_air_reject(state, packet->op,
                                 "two-element simdgroup_matrix fragments");
  }
  loom_metal_air_type_t matrix_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_simdgroup_matrix_type(
      state, packet->result_type, &matrix_type));
  loom_metal_air_value_t args[4];
  IREE_RETURN_IF_ERROR(loom_metal_air_typed_pointer(
      state, packet->operands[0],
      loom_metal_air_scalar_of(state, packet->result_type), &args[0]));
  IREE_RETURN_IF_ERROR(loom_metal_air_simdgroup_matrix_geometry(
      state, packet->block, packet->operands[1], transpose, &args[1]));
  char name[96];
  loom_metal_air_simdgroup_matrix_memory_name(
      state, "air.simdgroup_matrix_8x8_load", matrix_type, args[0], name,
      sizeof(name));
  loom_metal_air_value_t matrix = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_call(
      state, packet->block, name, matrix_type, args, IREE_ARRAYSIZE(args),
      LOOM_METAL_AIR_ATTRS_CONVERGENT, &matrix));
  loom_metal_air_value_t fragment = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_simdgroup_matrix_copy_lanes(
      state, packet->block, matrix, packet->result_type, &fragment));
  return loom_metal_air_finish(state, packet, fragment);
}

static iree_status_t loom_metal_air_emit_simdgroup_matrix_store(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    bool transpose) {
  const loom_metal_air_value_t fragment = packet->operands[2];
  const loom_metal_air_type_t fragment_type =
      loom_metal_air_value_type(state->air, fragment);
  if (!loom_metal_air_simdgroup_matrix_fragment(state, fragment_type)) {
    return loom_metal_air_reject(state, packet->op,
                                 "two-element simdgroup_matrix fragments");
  }
  loom_metal_air_value_t args[5];
  IREE_RETURN_IF_ERROR(loom_metal_air_simdgroup_matrix_widen(
      state, packet->block, fragment, &args[0]));
  IREE_RETURN_IF_ERROR(loom_metal_air_typed_pointer(
      state, packet->operands[0],
      loom_metal_air_scalar_of(state, fragment_type), &args[1]));
  IREE_RETURN_IF_ERROR(loom_metal_air_simdgroup_matrix_geometry(
      state, packet->block, packet->operands[1], transpose, &args[2]));
  char name[96];
  loom_metal_air_simdgroup_matrix_memory_name(
      state, "air.simdgroup_matrix_8x8_store",
      loom_metal_air_value_type(state->air, args[0]), args[1], name,
      sizeof(name));
  return loom_metal_air_call(state, packet->block, name, LOOM_METAL_AIR_NONE,
                             args, IREE_ARRAYSIZE(args),
                             LOOM_METAL_AIR_ATTRS_CONVERGENT, NULL);
}

// Read-only data becomes a program-scope global in the constant address space,
// where Metal places program-scope data. Loads take the address space from the
// pointer, so the global is used directly rather than cast to device memory.
static iree_status_t loom_metal_air_emit_global_address(
    loom_metal_air_kernel_state_t* state,
    const loom_metal_air_packet_t* packet) {
  const loom_symbol_ref_t ref =
      loom_attr_as_symbol(loom_low_immediate_attr(packet->attrs, 0));
  const loom_op_t* definition =
      state->module->symbols.entries[ref.symbol_id].defining_op;
  if (!definition || !loom_global_rodata_def_isa(definition)) {
    return loom_metal_air_reject(state, packet->op,
                                 "read-only data defined in the module");
  }
  const iree_const_byte_span_t contents =
      loom_global_rodata_def_contents(definition);
  const uint64_t byte_length = iree_max(1, contents.data_length);
  loom_metal_air_type_t array_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_array(state->air, state->i8_type,
                                                 byte_length, &array_type));
  loom_metal_air_value_t* bytes = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      state->arena, byte_length * sizeof(*bytes), (void**)&bytes));
  for (uint64_t i = 0; i < byte_length; ++i) {
    const uint8_t byte = i < contents.data_length ? contents.data[i] : 0;
    IREE_RETURN_IF_ERROR(
        loom_metal_air_const_int(state->air, state->i8_type, byte, &bytes[i]));
  }
  loom_metal_air_value_t initializer = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_const_aggregate(
      state->air, array_type, bytes, byte_length, &initializer));
  char name[160];
  snprintf(name, sizeof(name), "%.*s.rodata.%u",
           (int)state->options->export_name.size,
           state->options->export_name.data, state->rodata_global_count++);
  const int64_t alignment = loom_global_rodata_def_has_alignment(definition)
                                ? loom_global_rodata_def_alignment(definition)
                                : 1;
  const loom_metal_air_global_options_t options = {
      .name = iree_make_cstring_view(name),
      .value_type = array_type,
      .address_space = LOOM_METAL_AIR_ADDRESS_SPACE_CONSTANT,
      .initializer = initializer,
      .alignment = alignment > 0 ? (uint32_t)alignment : 1,
      .is_constant = true,
      .linkage = LOOM_METAL_AIR_LINKAGE_INTERNAL,
  };
  loom_metal_air_value_t global = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_module_add_global(state->air, &options, &global));
  loom_metal_air_type_t pointer_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_pointer(
      state->air, state->i8_type, LOOM_METAL_AIR_ADDRESS_SPACE_CONSTANT,
      &pointer_type));
  loom_metal_air_value_t pointer = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(
      state->air, packet->block, LOOM_METAL_AIR_CAST_BITCAST, global,
      pointer_type, &pointer));
  return loom_metal_air_finish(state, packet, pointer);
}

static iree_status_t loom_metal_air_emit_simdgroup_matrix_mma(
    loom_metal_air_kernel_state_t* state,
    const loom_metal_air_packet_t* packet) {
  loom_metal_air_value_t args[3];
  for (int i = 0; i < 3; ++i) {
    if (!loom_metal_air_simdgroup_matrix_fragment(
            state,
            loom_metal_air_value_type(state->air, packet->operands[i]))) {
      return loom_metal_air_reject(state, packet->op,
                                   "two-element simdgroup_matrix fragments");
    }
    IREE_RETURN_IF_ERROR(loom_metal_air_simdgroup_matrix_widen(
        state, packet->block, packet->operands[i], &args[i]));
    // bf16 travels as its i16 encoding; the intrinsic takes <64 x bfloat>.
    if (loom_metal_air_low_value_is_bfloat(
            state, loom_op_const_operands(packet->op)[i])) {
      loom_metal_air_type_t bfloat_type = LOOM_METAL_AIR_NONE;
      loom_metal_air_type_t matrix_type = LOOM_METAL_AIR_NONE;
      IREE_RETURN_IF_ERROR(loom_metal_air_type_get(
          state->air, LOOM_METAL_AIR_TYPE_BFLOAT, &bfloat_type));
      IREE_RETURN_IF_ERROR(loom_metal_air_type_vector(
          state->air, bfloat_type, LOOM_METAL_AIR_SIMDGROUP_MATRIX_VALUE_LANES,
          &matrix_type));
      IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(
          state->air, packet->block, LOOM_METAL_AIR_CAST_BITCAST, args[i],
          matrix_type, &args[i]));
    }
  }
  const loom_metal_air_type_t result_type =
      loom_metal_air_value_type(state->air, args[2]);
  char name[128] = "air.simdgroup_matrix_8x8_multiply_accumulate.";
  loom_metal_air_append_type_suffix(state, result_type, name, sizeof(name));
  for (int i = 0; i < 3; ++i) {
    const size_t length = strlen(name);
    snprintf(name + length, sizeof(name) - length, ".");
    loom_metal_air_append_type_suffix(
        state, loom_metal_air_value_type(state->air, args[i]), name,
        sizeof(name));
  }
  loom_metal_air_value_t matrix = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_call(
      state, packet->block, name, result_type, args, IREE_ARRAYSIZE(args),
      LOOM_METAL_AIR_ATTRS_CONVERGENT, &matrix));
  loom_metal_air_value_t fragment = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_simdgroup_matrix_copy_lanes(
      state, packet->block, matrix,
      loom_metal_air_value_type(state->air, packet->operands[2]), &fragment));
  return loom_metal_air_finish(state, packet, fragment);
}

//===----------------------------------------------------------------------===//
// Metal 4 tensor operations
//===----------------------------------------------------------------------===//

// A register matmul2d (MetalPerformancePrimitives execution_simdgroup over
// cooperative tensors) is emitted as the 16x16x16 neural-accelerator
// intrinsics its run helper reduces to on apple10 (libTensorOps.rtlib,
// __tensorops_impl_matmul2d_op_run_cooperative_*). Every operand is a
// row-major grid of 16x16 blocks, block b in lanes [8b, 8b+8), which is also
// the intrinsics' operand layout. For each K block in ascending order the
// helper updates every accumulator block (N outer, M inner); a 16-bit
// accumulator widens to float once before the first product and rounds once
// after the last. The helper ABI instead routed every element through a
// private cooperative-tensor array that Apple's compiler did not promote:
// 17,844 vs 878 bytes of GPU code for one f16 32x32x32 op (bd-28z.8.21.19).

typedef struct loom_metal_air_tensor_ops_operand_t {
  loom_scalar_type_t element_type;
  // Elements per lane: R*C/32 for an RxC operand.
  uint32_t element_count;
} loom_metal_air_tensor_ops_operand_t;

// Describes the operand |value| of element type |element_type|; false unless
// it is a vector of f16, bf16 (carried as i16), f32, i8 or i32.
static bool loom_metal_air_tensor_ops_operand(
    loom_metal_air_kernel_state_t* state, loom_metal_air_value_t value,
    loom_scalar_type_t element_type,
    loom_metal_air_tensor_ops_operand_t* out_operand) {
  const loom_metal_air_type_t type =
      loom_metal_air_value_type(state->air, value);
  if (loom_metal_air_type_kind(state->air, type) !=
      LOOM_METAL_AIR_TYPE_VECTOR) {
    return false;
  }
  switch (element_type) {
    case LOOM_SCALAR_TYPE_F16:
    case LOOM_SCALAR_TYPE_BF16:
    case LOOM_SCALAR_TYPE_F32:
    case LOOM_SCALAR_TYPE_I8:
    case LOOM_SCALAR_TYPE_I32:
      break;
    default:
      return false;
  }
  loom_metal_air_type_t expected = LOOM_METAL_AIR_NONE;
  iree_status_t status =
      loom_metal_air_scalar_type(state, element_type, &expected);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return false;
  }
  if (loom_metal_air_scalar_of(state, type) != expected) {
    return false;
  }
  *out_operand = (loom_metal_air_tensor_ops_operand_t){
      .element_type = element_type,
      .element_count = (uint32_t)loom_metal_air_type_count(state->air, type),
  };
  return true;
}

// Recovers M, N and K of a register matmul2d (records/matrix.c
// kLoomMetalTensorOpsShapes) from the per-lane element counts: an RxC operand
// holds R*C/32 elements per lane, and M, N and K are each 16 or 32.
static bool loom_metal_air_tensor_ops_shape(uint32_t lhs, uint32_t rhs,
                                            uint32_t accumulator,
                                            uint32_t out_mnk[3]) {
  for (uint32_t m = 16; m <= 32; m += 16) {
    for (uint32_t n = 16; n <= 32; n += 16) {
      for (uint32_t k = 16; k <= 32; k += 16) {
        if (m * k / 32 == lhs && k * n / 32 == rhs &&
            m * n / 32 == accumulator) {
          out_mnk[0] = m, out_mnk[1] = n, out_mnk[2] = k;
          return m == 32 || n == 32 || k == 32;
        }
      }
    }
  }
  return false;
}

// Returns the 8 lanes [8 * block, 8 * block + 8) of |value|.
static iree_status_t loom_metal_air_tensor_ops_block(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    loom_metal_air_value_t value, uint32_t index,
    loom_metal_air_value_t* out_value) {
  int32_t mask[8];
  for (int32_t i = 0; i < 8; ++i) {
    mask[i] = (int32_t)(8 * index) + i;
  }
  return loom_metal_air_build_shuffle_vector(
      state->air, block, value, value, mask, IREE_ARRAYSIZE(mask), out_value);
}

// Bitcasts the integer-carried vector |value| to the float vector of
// |element_kind| the intrinsics take, at the point of use: bf16 travels as i16
// (see loom_metal_air_scalar_type) and TF32 as i32.
static iree_status_t loom_metal_air_tensor_ops_as_float(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    loom_metal_air_type_kind_t element_kind, loom_metal_air_value_t value,
    loom_metal_air_value_t* out_value) {
  loom_metal_air_type_t element_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_type_get(state->air, element_kind, &element_type));
  loom_metal_air_type_t vector_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_like(
      state, loom_metal_air_value_type(state->air, value), element_type,
      &vector_type));
  return loom_metal_air_build_cast(state->air, block,
                                   LOOM_METAL_AIR_CAST_BITCAST, value,
                                   vector_type, out_value);
}

// Returns input block |value| in the intrinsics' input type.
static iree_status_t loom_metal_air_tensor_ops_input(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    loom_scalar_type_t element_type, loom_metal_air_value_t value,
    loom_metal_air_value_t* out_value) {
  switch (element_type) {
    case LOOM_SCALAR_TYPE_BF16:
      return loom_metal_air_tensor_ops_as_float(
          state, block, LOOM_METAL_AIR_TYPE_BFLOAT, value, out_value);
    case LOOM_SCALAR_TYPE_I32:
      return loom_metal_air_tensor_ops_as_float(
          state, block, LOOM_METAL_AIR_TYPE_FLOAT, value, out_value);
    default:
      *out_value = value;
      return iree_ok_status();
  }
}

// Returns accumulator block |value| in the intrinsics' accumulator type:
// float for f16, bf16 and f32 accumulators, i32 for i32.
static iree_status_t loom_metal_air_tensor_ops_widen(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    loom_scalar_type_t element_type, loom_metal_air_value_t value,
    loom_metal_air_value_t* out_value) {
  if (element_type == LOOM_SCALAR_TYPE_F32 ||
      element_type == LOOM_SCALAR_TYPE_I32) {
    *out_value = value;
    return iree_ok_status();
  }
  if (element_type == LOOM_SCALAR_TYPE_BF16) {
    IREE_RETURN_IF_ERROR(loom_metal_air_tensor_ops_as_float(
        state, block, LOOM_METAL_AIR_TYPE_BFLOAT, value, &value));
  }
  loom_metal_air_type_t float_element = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_get(
      state->air, LOOM_METAL_AIR_TYPE_FLOAT, &float_element));
  loom_metal_air_type_t float_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_like(
      state, loom_metal_air_value_type(state->air, value), float_element,
      &float_type));
  return loom_metal_air_build_cast(state->air, block, LOOM_METAL_AIR_CAST_FPEXT,
                                   value, float_type, out_value);
}

// Inverse of loom_metal_air_tensor_ops_widen: rounds a float accumulator
// block back to f16 or bf16 (the bf16 result as its i16 encoding).
static iree_status_t loom_metal_air_tensor_ops_narrow(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    loom_scalar_type_t element_type, loom_metal_air_value_t value,
    loom_metal_air_value_t* out_value) {
  if (element_type == LOOM_SCALAR_TYPE_F32 ||
      element_type == LOOM_SCALAR_TYPE_I32) {
    *out_value = value;
    return iree_ok_status();
  }
  loom_metal_air_type_t narrow_element = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_get(
      state->air,
      element_type == LOOM_SCALAR_TYPE_BF16 ? LOOM_METAL_AIR_TYPE_BFLOAT
                                            : LOOM_METAL_AIR_TYPE_HALF,
      &narrow_element));
  loom_metal_air_type_t narrow_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_like(
      state, loom_metal_air_value_type(state->air, value), narrow_element,
      &narrow_type));
  IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(state->air, block,
                                                 LOOM_METAL_AIR_CAST_FPTRUNC,
                                                 value, narrow_type, &value));
  if (element_type != LOOM_SCALAR_TYPE_BF16) {
    *out_value = value;
    return iree_ok_status();
  }
  loom_metal_air_type_t bits_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_like(state, narrow_type,
                                                state->i16_type, &bits_type));
  return loom_metal_air_build_cast(state->air, block,
                                   LOOM_METAL_AIR_CAST_BITCAST, value,
                                   bits_type, out_value);
}

// Concatenates |count| (1, 2 or 4) 8-lane blocks in order.
static iree_status_t loom_metal_air_tensor_ops_concat(
    loom_metal_air_kernel_state_t* state, loom_metal_air_block_t block,
    loom_metal_air_value_t* blocks, uint32_t count,
    loom_metal_air_value_t* out_value) {
  int32_t mask[32];
  for (int32_t i = 0; i < 32; ++i) {
    mask[i] = i;
  }
  for (uint32_t width = 8; count > 1; width *= 2, count /= 2) {
    for (uint32_t i = 0; i < count / 2; ++i) {
      IREE_RETURN_IF_ERROR(loom_metal_air_build_shuffle_vector(
          state->air, block, blocks[2 * i], blocks[2 * i + 1], mask, 2 * width,
          &blocks[i]));
    }
  }
  *out_value = blocks[0];
  return iree_ok_status();
}

// acc += lhs * rhs over register operands, multiply_accumulate mode, no
// transposes.
static iree_status_t loom_metal_air_emit_tensor_ops_matmul2d(
    loom_metal_air_kernel_state_t* state,
    const loom_metal_air_packet_t* packet) {
  loom_metal_air_tensor_ops_operand_t operands[3];
  for (int i = 0; i < 3; ++i) {
    if (!loom_metal_air_tensor_ops_operand(
            state, packet->operands[i],
            loom_metal_air_low_value_element_type(
                state, loom_op_const_operands(packet->op)[i]),
            &operands[i])) {
      return loom_metal_air_reject(
          state, packet->op, "f16, bf16, f32, i8 or i32 cooperative tensors");
    }
  }
  const loom_scalar_type_t lhs_type = operands[0].element_type;
  const loom_scalar_type_t rhs_type = operands[1].element_type;
  const loom_scalar_type_t accumulator_type = operands[2].element_type;
  const bool is_integer = lhs_type == LOOM_SCALAR_TYPE_I8;
  // The hardware truncates f32 inputs to 11 significand bits, so only the TF32
  // encodings a source asks for (i32 inputs) may reach it.
  if (is_integer != (rhs_type == LOOM_SCALAR_TYPE_I8) ||
      lhs_type == LOOM_SCALAR_TYPE_F32 || rhs_type == LOOM_SCALAR_TYPE_F32 ||
      is_integer != (accumulator_type == LOOM_SCALAR_TYPE_I32) ||
      accumulator_type == LOOM_SCALAR_TYPE_I8 ||
      (!is_integer && accumulator_type != LOOM_SCALAR_TYPE_F32 &&
       (accumulator_type != lhs_type || accumulator_type != rhs_type))) {
    return loom_metal_air_reject(state, packet->op,
                                 "i8 inputs with an i32 accumulator, or f16, "
                                 "bf16 or TF32 inputs with an f32 or "
                                 "input-typed accumulator");
  }
  uint32_t mnk[3] = {0};
  if (!loom_metal_air_tensor_ops_shape(operands[0].element_count,
                                       operands[1].element_count,
                                       operands[2].element_count, mnk)) {
    return loom_metal_air_reject(state, packet->op,
                                 "a tensor_ops matmul2d register shape");
  }
  const uint32_t mb_count = mnk[0] / 16;
  const uint32_t nb_count = mnk[1] / 16;
  const uint32_t kb_count = mnk[2] / 16;
  const loom_metal_air_block_t block = packet->block;

  // Operand blocks: lhs (mb, kb) at mb * kb_count + kb, rhs (kb, nb) at
  // kb * nb_count + nb, accumulator (mb, nb) at mb * nb_count + nb.
  loom_metal_air_value_t lhs[4];
  loom_metal_air_value_t rhs[4];
  loom_metal_air_value_t accumulator[4];
  for (uint32_t i = 0; i < mb_count * kb_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_metal_air_tensor_ops_block(
        state, block, packet->operands[0], i, &lhs[i]));
    IREE_RETURN_IF_ERROR(loom_metal_air_tensor_ops_input(
        state, block, lhs_type, lhs[i], &lhs[i]));
  }
  for (uint32_t i = 0; i < kb_count * nb_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_metal_air_tensor_ops_block(
        state, block, packet->operands[1], i, &rhs[i]));
    IREE_RETURN_IF_ERROR(loom_metal_air_tensor_ops_input(
        state, block, rhs_type, rhs[i], &rhs[i]));
  }
  for (uint32_t i = 0; i < mb_count * nb_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_metal_air_tensor_ops_block(
        state, block, packet->operands[2], i, &accumulator[i]));
    IREE_RETURN_IF_ERROR(loom_metal_air_tensor_ops_widen(
        state, block, accumulator_type, accumulator[i], &accumulator[i]));
  }

  // air.simdgroup_matrix_16x16x16_[widening_]multiply_accumulate.<f.f|s.s>.
  //     <acc>.<lhs>.<rhs>.<acc>(lhs, transpose, rhs, transpose, acc)
  const loom_metal_air_type_t accumulator_block_type =
      loom_metal_air_value_type(state->air, accumulator[0]);
  const loom_metal_air_type_t lhs_block_type =
      loom_metal_air_value_type(state->air, lhs[0]);
  const loom_metal_air_type_t rhs_block_type =
      loom_metal_air_value_type(state->air, rhs[0]);
  char name[128];
  snprintf(name, sizeof(name), "air.simdgroup_matrix_16x16x16_%s.",
           is_integer ? "widening_multiply_accumulate.s.s"
                      : "multiply_accumulate.f.f");
  loom_metal_air_append_type_suffix(state, accumulator_block_type, name,
                                    sizeof(name));
  const loom_metal_air_type_t suffix_types[3] = {
      lhs_block_type, rhs_block_type, accumulator_block_type};
  for (int i = 0; i < 3; ++i) {
    const size_t length = strlen(name);
    snprintf(name + length, sizeof(name) - length, ".");
    loom_metal_air_append_type_suffix(state, suffix_types[i], name,
                                      sizeof(name));
  }
  loom_metal_air_type_t param_types[5] = {lhs_block_type, state->i1_type,
                                          rhs_block_type, state->i1_type,
                                          accumulator_block_type};
  loom_metal_air_type_t function_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_function(
      state->air, accumulator_block_type, param_types,
      IREE_ARRAYSIZE(param_types), &function_type));
  loom_metal_air_attribute_list_t attrs = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_attrs(state, LOOM_METAL_AIR_ATTRS_CONVERGENT, &attrs));
  loom_metal_air_value_t callee = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_module_get_or_declare_function(
      state->air, iree_make_cstring_view(name), function_type, attrs, &callee));
  loom_metal_air_value_t no_transpose = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int(state->air, state->i1_type, 0, &no_transpose));
  // The helper's float calls carry `fast`; matching them keeps the backend's
  // view of the products unchanged.
  const loom_metal_air_call_options_t options = {
      .attributes = LOOM_METAL_AIR_NONE,
      .fast_math_flags = is_integer ? 0 : LOOM_METAL_AIR_FMF_FAST,
      .tail = true,
  };
  for (uint32_t kb = 0; kb < kb_count; ++kb) {
    for (uint32_t nb = 0; nb < nb_count; ++nb) {
      for (uint32_t mb = 0; mb < mb_count; ++mb) {
        loom_metal_air_value_t* target = &accumulator[mb * nb_count + nb];
        const loom_metal_air_value_t args[5] = {
            lhs[mb * kb_count + kb], no_transpose, rhs[kb * nb_count + nb],
            no_transpose, *target};
        IREE_RETURN_IF_ERROR(
            loom_metal_air_build_call(state->air, block, callee, args,
                                      IREE_ARRAYSIZE(args), &options, target));
      }
    }
  }

  for (uint32_t i = 0; i < mb_count * nb_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_metal_air_tensor_ops_narrow(
        state, block, accumulator_type, accumulator[i], &accumulator[i]));
  }
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_tensor_ops_concat(
      state, block, accumulator, mb_count * nb_count, &value));
  return loom_metal_air_finish(state, packet, value);
}

static iree_status_t loom_metal_air_emit_bit_count(
    loom_metal_air_kernel_state_t* state, const loom_metal_air_packet_t* packet,
    const char* prefix) {
  loom_metal_air_value_t args[2] = {packet->operands[0], LOOM_METAL_AIR_NONE};
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_int(state->air, state->i1_type, 0, &args[1]));
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_call_overloaded(state, packet->block, prefix, args, 2,
                                     LOOM_METAL_AIR_ATTRS_PURE, &value));
  return loom_metal_air_finish(state, packet, value);
}

static iree_status_t loom_metal_air_emit_packet(
    loom_metal_air_kernel_state_t* state, loom_metal_air_packet_t* packet) {
  const loom_metal_air_value_t* in = packet->operands;
  switch (packet->ref) {
    case METAL_AIR_CORE_DESCRIPTOR_REF_CONST_:
      return loom_metal_air_emit_const(state, packet);

    // Integer arithmetic.
    case METAL_AIR_CORE_DESCRIPTOR_REF_ADD:
      return loom_metal_air_emit_binop(state, packet, LOOM_METAL_AIR_BINOP_ADD);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SUB:
      return loom_metal_air_emit_sub(state, packet);
    case METAL_AIR_CORE_DESCRIPTOR_REF_MUL:
      return loom_metal_air_emit_binop(state, packet, LOOM_METAL_AIR_BINOP_MUL);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SDIV:
      return loom_metal_air_emit_binop(state, packet,
                                       LOOM_METAL_AIR_BINOP_SDIV);
    case METAL_AIR_CORE_DESCRIPTOR_REF_UDIV:
      return loom_metal_air_emit_binop(state, packet,
                                       LOOM_METAL_AIR_BINOP_UDIV);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SREM:
      return loom_metal_air_emit_binop(state, packet,
                                       LOOM_METAL_AIR_BINOP_SREM);
    case METAL_AIR_CORE_DESCRIPTOR_REF_UREM:
      return loom_metal_air_emit_binop(state, packet,
                                       LOOM_METAL_AIR_BINOP_UREM);
    case METAL_AIR_CORE_DESCRIPTOR_REF_AND_:
      return loom_metal_air_emit_binop(state, packet, LOOM_METAL_AIR_BINOP_AND);
    case METAL_AIR_CORE_DESCRIPTOR_REF_OR_:
      return loom_metal_air_emit_binop(state, packet, LOOM_METAL_AIR_BINOP_OR);
    case METAL_AIR_CORE_DESCRIPTOR_REF_XOR_:
      return loom_metal_air_emit_binop(state, packet, LOOM_METAL_AIR_BINOP_XOR);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SHL:
      return loom_metal_air_emit_binop(state, packet, LOOM_METAL_AIR_BINOP_SHL);
    case METAL_AIR_CORE_DESCRIPTOR_REF_LSHR:
      return loom_metal_air_emit_binop(state, packet,
                                       LOOM_METAL_AIR_BINOP_LSHR);
    case METAL_AIR_CORE_DESCRIPTOR_REF_ASHR:
      return loom_metal_air_emit_binop(state, packet,
                                       LOOM_METAL_AIR_BINOP_ASHR);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SMIN:
      return loom_metal_air_emit_overloaded(state, packet, "air.min.s", 2,
                                            LOOM_METAL_AIR_ATTRS_PURE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SMAX:
      return loom_metal_air_emit_overloaded(state, packet, "air.max.s", 2,
                                            LOOM_METAL_AIR_ATTRS_PURE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_UMIN:
      return loom_metal_air_emit_overloaded(state, packet, "air.min.u", 2,
                                            LOOM_METAL_AIR_ATTRS_PURE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_UMAX:
      return loom_metal_air_emit_overloaded(state, packet, "air.max.u", 2,
                                            LOOM_METAL_AIR_ATTRS_PURE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_MULHI_S:
      return loom_metal_air_emit_overloaded(state, packet, "air.mul_hi.s", 2,
                                            LOOM_METAL_AIR_ATTRS_PURE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_MULHI_U:
      return loom_metal_air_emit_overloaded(state, packet, "air.mul_hi.u", 2,
                                            LOOM_METAL_AIR_ATTRS_PURE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_POPCOUNT:
      return loom_metal_air_emit_overloaded(state, packet, "air.popcount", 1,
                                            LOOM_METAL_AIR_ATTRS_PURE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_CLZ:
      return loom_metal_air_emit_bit_count(state, packet, "air.clz");
    case METAL_AIR_CORE_DESCRIPTOR_REF_CTZ:
      return loom_metal_air_emit_bit_count(state, packet, "air.ctz");
    case METAL_AIR_CORE_DESCRIPTOR_REF_BITREVERSE:
      return loom_metal_air_emit_overloaded(state, packet, "air.reverse_bits",
                                            1, LOOM_METAL_AIR_ATTRS_PURE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_ABS:
      return loom_metal_air_emit_overloaded(state, packet, "air.abs.s", 1,
                                            LOOM_METAL_AIR_ATTRS_PURE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_DOT4_S8:
      return loom_metal_air_emit_dot4(state, packet, /*is_signed=*/true);
    case METAL_AIR_CORE_DESCRIPTOR_REF_DOT4_U8:
      return loom_metal_air_emit_dot4(state, packet, /*is_signed=*/false);

    // Floating arithmetic.
    case METAL_AIR_CORE_DESCRIPTOR_REF_FADD:
      return loom_metal_air_emit_binop(state, packet,
                                       LOOM_METAL_AIR_BINOP_FADD);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FSUB:
      return loom_metal_air_emit_binop(state, packet,
                                       LOOM_METAL_AIR_BINOP_FSUB);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FMUL:
      return loom_metal_air_emit_binop(state, packet,
                                       LOOM_METAL_AIR_BINOP_FMUL);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FDIV:
      return loom_metal_air_emit_binop(state, packet,
                                       LOOM_METAL_AIR_BINOP_FDIV);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FREM:
      return loom_metal_air_emit_overloaded(state, packet, "air.fmod", 2,
                                            LOOM_METAL_AIR_ATTRS_PURE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FMIN:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FMAX: {
      const bool is_maximum = packet->ref == METAL_AIR_CORE_DESCRIPTOR_REF_FMAX;
      if (packet->bfloat_operands) {
        loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
        IREE_RETURN_IF_ERROR(loom_metal_air_bfloat_extremum(
            state, packet->block, in, is_maximum, &value));
        return loom_metal_air_finish(state, packet, value);
      }
      return loom_metal_air_emit_overloaded(
          state, packet, is_maximum ? "air.fmax" : "air.fmin", 2,
          LOOM_METAL_AIR_ATTRS_PURE);
    }
    case METAL_AIR_CORE_DESCRIPTOR_REF_FMIN_ORDERED:
      return loom_metal_air_emit_ordered_extremum(state, packet, "air.fmin",
                                                  /*is_maximum=*/false);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FMAX_ORDERED:
      return loom_metal_air_emit_ordered_extremum(state, packet, "air.fmax",
                                                  /*is_maximum=*/true);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FNEG: {
      loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
      IREE_RETURN_IF_ERROR(loom_metal_air_build_fneg(state->air, packet->block,
                                                     0, in[0], &value));
      return loom_metal_air_finish(state, packet, value);
    }
    case METAL_AIR_CORE_DESCRIPTOR_REF_FABS:
      return loom_metal_air_emit_overloaded(state, packet, "air.fabs", 1,
                                            LOOM_METAL_AIR_ATTRS_PURE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FLOOR:
      return loom_metal_air_emit_overloaded(state, packet, "air.floor", 1,
                                            LOOM_METAL_AIR_ATTRS_PURE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_CEIL:
      return loom_metal_air_emit_overloaded(state, packet, "air.ceil", 1,
                                            LOOM_METAL_AIR_ATTRS_PURE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FTRUNC:
      return loom_metal_air_emit_overloaded(state, packet, "air.trunc", 1,
                                            LOOM_METAL_AIR_ATTRS_PURE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_RINT:
      return loom_metal_air_emit_overloaded(state, packet, "air.rint", 1,
                                            LOOM_METAL_AIR_ATTRS_PURE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_ROUND:
      return loom_metal_air_emit_round(state, packet);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FMA:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FMA_EXACT:
      return loom_metal_air_emit_overloaded(state, packet, "air.fma", 3,
                                            LOOM_METAL_AIR_ATTRS_PURE);

    // Comparisons and selection.
    case METAL_AIR_CORE_DESCRIPTOR_REF_ICMP_EQ:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_ICMP_EQ);
    case METAL_AIR_CORE_DESCRIPTOR_REF_ICMP_NE:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_ICMP_NE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_ICMP_SLT:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_ICMP_SLT);
    case METAL_AIR_CORE_DESCRIPTOR_REF_ICMP_SLE:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_ICMP_SLE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_ICMP_SGT:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_ICMP_SGT);
    case METAL_AIR_CORE_DESCRIPTOR_REF_ICMP_SGE:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_ICMP_SGE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_ICMP_ULT:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_ICMP_ULT);
    case METAL_AIR_CORE_DESCRIPTOR_REF_ICMP_ULE:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_ICMP_ULE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_ICMP_UGT:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_ICMP_UGT);
    case METAL_AIR_CORE_DESCRIPTOR_REF_ICMP_UGE:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_ICMP_UGE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_FALSE:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_FCMP_FALSE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_OEQ:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_FCMP_OEQ);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_OGT:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_FCMP_OGT);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_OGE:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_FCMP_OGE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_OLT:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_FCMP_OLT);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_OLE:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_FCMP_OLE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_ONE:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_FCMP_ONE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_ORD:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_FCMP_ORD);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_UEQ:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_FCMP_UEQ);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_UGT:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_FCMP_UGT);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_UGE:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_FCMP_UGE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_ULT:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_FCMP_ULT);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_ULE:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_FCMP_ULE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_UNE:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_FCMP_UNE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_UNO:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_FCMP_UNO);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_TRUE:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_FCMP_TRUE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SELECT:
    case METAL_AIR_CORE_DESCRIPTOR_REF_SELECT_DEVICE:
    case METAL_AIR_CORE_DESCRIPTOR_REF_SELECT_THREADGROUP:
    case METAL_AIR_CORE_DESCRIPTOR_REF_SELECT_THREAD: {
      loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
      IREE_RETURN_IF_ERROR(loom_metal_air_build_select(
          state->air, packet->block, 0, in[0], in[1], in[2], &value));
      return loom_metal_air_finish(state, packet, value);
    }

    // Conversions.
    case METAL_AIR_CORE_DESCRIPTOR_REF_SEXT:
      return loom_metal_air_emit_cast(state, packet, LOOM_METAL_AIR_CAST_SEXT);
    case METAL_AIR_CORE_DESCRIPTOR_REF_ZEXT:
      return loom_metal_air_emit_cast(state, packet, LOOM_METAL_AIR_CAST_ZEXT);
    case METAL_AIR_CORE_DESCRIPTOR_REF_TRUNC:
      return loom_metal_air_emit_cast(state, packet, LOOM_METAL_AIR_CAST_TRUNC);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SITOFP:
      return loom_metal_air_emit_cast(state, packet,
                                      LOOM_METAL_AIR_CAST_SITOFP);
    case METAL_AIR_CORE_DESCRIPTOR_REF_UITOFP:
      return loom_metal_air_emit_cast(state, packet,
                                      LOOM_METAL_AIR_CAST_UITOFP);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FPTOSI:
      return loom_metal_air_emit_float_to_int(state, packet,
                                              /*is_signed=*/true);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FPTOUI:
      return loom_metal_air_emit_float_to_int(state, packet,
                                              /*is_signed=*/false);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FPEXT:
      return loom_metal_air_emit_cast(state, packet, LOOM_METAL_AIR_CAST_FPEXT);
    case METAL_AIR_CORE_DESCRIPTOR_REF_FPTRUNC:
      return loom_metal_air_emit_cast(state, packet,
                                      LOOM_METAL_AIR_CAST_FPTRUNC);
    case METAL_AIR_CORE_DESCRIPTOR_REF_BITCAST:
      return loom_metal_air_emit_cast(state, packet,
                                      LOOM_METAL_AIR_CAST_BITCAST);

    // Vector lanes.
    case METAL_AIR_CORE_DESCRIPTOR_REF_EXTRACTELEMENT:
    case METAL_AIR_CORE_DESCRIPTOR_REF_INSERTELEMENT: {
      const bool is_extract =
          packet->ref == METAL_AIR_CORE_DESCRIPTOR_REF_EXTRACTELEMENT;
      loom_metal_air_value_t lane = LOOM_METAL_AIR_NONE;
      IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(
          state, (uint32_t)loom_low_immediate_attr(packet->attrs, 0).i64,
          &lane));
      loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
      if (loom_metal_air_type_kind(
              state->air, loom_metal_air_value_type(state->air, in[0])) !=
          LOOM_METAL_AIR_TYPE_VECTOR) {
        // A one-lane vector is carried as its scalar.
        return loom_metal_air_finish(state, packet, is_extract ? in[0] : in[1]);
      }
      if (is_extract) {
        IREE_RETURN_IF_ERROR(loom_metal_air_build_extract_element(
            state->air, packet->block, in[0], lane, &value));
      } else {
        IREE_RETURN_IF_ERROR(loom_metal_air_build_insert_element(
            state->air, packet->block, in[0], in[1], lane, &value));
      }
      return loom_metal_air_finish(state, packet, value);
    }
    case METAL_AIR_CORE_DESCRIPTOR_REF_EXTRACTELEMENT_DYNAMIC: {
      loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
      IREE_RETURN_IF_ERROR(loom_metal_air_build_extract_element(
          state->air, packet->block, in[0], in[1], &value));
      return loom_metal_air_finish(state, packet, value);
    }
    case METAL_AIR_CORE_DESCRIPTOR_REF_INSERTELEMENT_DYNAMIC: {
      loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
      IREE_RETURN_IF_ERROR(loom_metal_air_build_insert_element(
          state->air, packet->block, in[0], in[1], in[2], &value));
      return loom_metal_air_finish(state, packet, value);
    }
    case METAL_AIR_CORE_DESCRIPTOR_REF_SPLAT:
      return loom_metal_air_emit_splat(state, packet);

    // Memory.
    case METAL_AIR_CORE_DESCRIPTOR_REF_NULL_DEVICE:
    case METAL_AIR_CORE_DESCRIPTOR_REF_NULL_THREADGROUP:
    case METAL_AIR_CORE_DESCRIPTOR_REF_NULL_THREAD: {
      loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
      IREE_RETURN_IF_ERROR(
          loom_metal_air_const_null(state->air, packet->result_type, &value));
      return loom_metal_air_finish(state, packet, value);
    }
    case METAL_AIR_CORE_DESCRIPTOR_REF_ICMP_EQ_DEVICE:
    case METAL_AIR_CORE_DESCRIPTOR_REF_ICMP_EQ_THREADGROUP:
    case METAL_AIR_CORE_DESCRIPTOR_REF_ICMP_EQ_THREAD:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_ICMP_EQ);
    case METAL_AIR_CORE_DESCRIPTOR_REF_ICMP_NE_DEVICE:
    case METAL_AIR_CORE_DESCRIPTOR_REF_ICMP_NE_THREADGROUP:
    case METAL_AIR_CORE_DESCRIPTOR_REF_ICMP_NE_THREAD:
      return loom_metal_air_emit_cmp(state, packet, LOOM_METAL_AIR_ICMP_NE);
    case METAL_AIR_CORE_DESCRIPTOR_REF_PTR_OFFSET_DEVICE:
    case METAL_AIR_CORE_DESCRIPTOR_REF_PTR_OFFSET_THREADGROUP:
    case METAL_AIR_CORE_DESCRIPTOR_REF_PTR_OFFSET_THREAD:
      return loom_metal_air_emit_ptr_offset(state, packet);
    case METAL_AIR_CORE_DESCRIPTOR_REF_LOAD_DEVICE:
    case METAL_AIR_CORE_DESCRIPTOR_REF_LOAD_THREADGROUP:
    case METAL_AIR_CORE_DESCRIPTOR_REF_LOAD_THREAD:
      return loom_metal_air_emit_load(
          state, packet,
          loom_metal_air_alignment(
              loom_low_optional_immediate_attr(packet->attrs, 0)));
    case METAL_AIR_CORE_DESCRIPTOR_REF_STORE_DEVICE:
    case METAL_AIR_CORE_DESCRIPTOR_REF_STORE_THREADGROUP:
    case METAL_AIR_CORE_DESCRIPTOR_REF_STORE_THREAD:
      return loom_metal_air_emit_store(
          state, packet,
          loom_metal_air_alignment(
              loom_low_optional_immediate_attr(packet->attrs, 0)));
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMDGROUP_MATRIX_LOAD_DEVICE:
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMDGROUP_MATRIX_LOAD_THREADGROUP:
      return loom_metal_air_emit_simdgroup_matrix_load(
          state, packet, loom_low_immediate_attr(packet->attrs, 0).i64 != 0);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMDGROUP_MATRIX_STORE_DEVICE:
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMDGROUP_MATRIX_STORE_THREADGROUP:
      return loom_metal_air_emit_simdgroup_matrix_store(
          state, packet, loom_low_immediate_attr(packet->attrs, 0).i64 != 0);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMDGROUP_MATRIX_MMA:
      return loom_metal_air_emit_simdgroup_matrix_mma(state, packet);
    case METAL_AIR_CORE_DESCRIPTOR_REF_TENSOR_OPS_MATMUL2D:
      return loom_metal_air_emit_tensor_ops_matmul2d(state, packet);
    case METAL_AIR_CORE_DESCRIPTOR_REF_GLOBAL_ADDRESS:
      return loom_metal_air_emit_global_address(state, packet);

#define LOOM_METAL_AIR_ATOMIC_CASES(SPACE)                           \
  case METAL_AIR_CORE_DESCRIPTOR_REF_ATOMIC_ADD_##SPACE:             \
    return loom_metal_air_emit_atomic(state, packet, "add", false);  \
  case METAL_AIR_CORE_DESCRIPTOR_REF_ATOMIC_SUB_##SPACE:             \
    return loom_metal_air_emit_atomic(state, packet, "sub", false);  \
  case METAL_AIR_CORE_DESCRIPTOR_REF_ATOMIC_MIN_##SPACE:             \
    return loom_metal_air_emit_atomic(state, packet, "min", true);   \
  case METAL_AIR_CORE_DESCRIPTOR_REF_ATOMIC_MAX_##SPACE:             \
    return loom_metal_air_emit_atomic(state, packet, "max", true);   \
  case METAL_AIR_CORE_DESCRIPTOR_REF_ATOMIC_UMIN_##SPACE:            \
    return loom_metal_air_emit_atomic(state, packet, "min", false);  \
  case METAL_AIR_CORE_DESCRIPTOR_REF_ATOMIC_UMAX_##SPACE:            \
    return loom_metal_air_emit_atomic(state, packet, "max", false);  \
  case METAL_AIR_CORE_DESCRIPTOR_REF_ATOMIC_AND_##SPACE:             \
    return loom_metal_air_emit_atomic(state, packet, "and", false);  \
  case METAL_AIR_CORE_DESCRIPTOR_REF_ATOMIC_OR_##SPACE:              \
    return loom_metal_air_emit_atomic(state, packet, "or", false);   \
  case METAL_AIR_CORE_DESCRIPTOR_REF_ATOMIC_XOR_##SPACE:             \
    return loom_metal_air_emit_atomic(state, packet, "xor", false);  \
  case METAL_AIR_CORE_DESCRIPTOR_REF_ATOMIC_XCHG_##SPACE:            \
    return loom_metal_air_emit_atomic(state, packet, "xchg", false); \
  case METAL_AIR_CORE_DESCRIPTOR_REF_ATOMIC_CMPXCHG_##SPACE:         \
    return loom_metal_air_emit_atomic_cmpxchg(state, packet);        \
  case METAL_AIR_CORE_DESCRIPTOR_REF_ATOMIC_LOAD_##SPACE:            \
    return loom_metal_air_emit_atomic_load(state, packet);           \
  case METAL_AIR_CORE_DESCRIPTOR_REF_ATOMIC_STORE_##SPACE:           \
    return loom_metal_air_emit_atomic_store(state, packet);
    case METAL_AIR_CORE_DESCRIPTOR_REF_ATOMIC_FENCE:
      return loom_metal_air_atomic_fence(
          state, packet->block,
          (uint32_t)loom_metal_air_core_atomic_fence_scope(packet->attrs).i64);
      LOOM_METAL_AIR_ATOMIC_CASES(DEVICE)
      LOOM_METAL_AIR_ATOMIC_CASES(THREADGROUP)
#undef LOOM_METAL_AIR_ATOMIC_CASES

    // Thread-position builtins.
    case METAL_AIR_CORE_DESCRIPTOR_REF_THREAD_POSITION_IN_GRID_X:
    case METAL_AIR_CORE_DESCRIPTOR_REF_THREAD_POSITION_IN_GRID_Y:
    case METAL_AIR_CORE_DESCRIPTOR_REF_THREAD_POSITION_IN_GRID_Z:
      return loom_metal_air_emit_builtin(
          state, packet, LOOM_METAL_AIR_PARAM_THREAD_POSITION_IN_GRID,
          packet->ref -
              METAL_AIR_CORE_DESCRIPTOR_REF_THREAD_POSITION_IN_GRID_X);
    case METAL_AIR_CORE_DESCRIPTOR_REF_THREAD_POSITION_IN_THREADGROUP_X:
    case METAL_AIR_CORE_DESCRIPTOR_REF_THREAD_POSITION_IN_THREADGROUP_Y:
    case METAL_AIR_CORE_DESCRIPTOR_REF_THREAD_POSITION_IN_THREADGROUP_Z:
      return loom_metal_air_emit_builtin(
          state, packet, LOOM_METAL_AIR_PARAM_THREAD_POSITION_IN_THREADGROUP,
          packet->ref -
              METAL_AIR_CORE_DESCRIPTOR_REF_THREAD_POSITION_IN_THREADGROUP_X);
    case METAL_AIR_CORE_DESCRIPTOR_REF_THREADGROUP_POSITION_IN_GRID_X:
    case METAL_AIR_CORE_DESCRIPTOR_REF_THREADGROUP_POSITION_IN_GRID_Y:
    case METAL_AIR_CORE_DESCRIPTOR_REF_THREADGROUP_POSITION_IN_GRID_Z:
      return loom_metal_air_emit_builtin(
          state, packet, LOOM_METAL_AIR_PARAM_THREADGROUP_POSITION_IN_GRID,
          packet->ref -
              METAL_AIR_CORE_DESCRIPTOR_REF_THREADGROUP_POSITION_IN_GRID_X);
    case METAL_AIR_CORE_DESCRIPTOR_REF_THREADGROUPS_PER_GRID_X:
    case METAL_AIR_CORE_DESCRIPTOR_REF_THREADGROUPS_PER_GRID_Y:
    case METAL_AIR_CORE_DESCRIPTOR_REF_THREADGROUPS_PER_GRID_Z:
      return loom_metal_air_emit_builtin(
          state, packet, LOOM_METAL_AIR_PARAM_THREADGROUPS_PER_GRID,
          packet->ref - METAL_AIR_CORE_DESCRIPTOR_REF_THREADGROUPS_PER_GRID_X);
    case METAL_AIR_CORE_DESCRIPTOR_REF_THREADS_PER_THREADGROUP_X:
    case METAL_AIR_CORE_DESCRIPTOR_REF_THREADS_PER_THREADGROUP_Y:
    case METAL_AIR_CORE_DESCRIPTOR_REF_THREADS_PER_THREADGROUP_Z:
      return loom_metal_air_emit_builtin(
          state, packet, LOOM_METAL_AIR_PARAM_THREADS_PER_THREADGROUP,
          packet->ref -
              METAL_AIR_CORE_DESCRIPTOR_REF_THREADS_PER_THREADGROUP_X);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMDGROUP_INDEX_IN_THREADGROUP:
      return loom_metal_air_emit_builtin(
          state, packet, LOOM_METAL_AIR_PARAM_SIMDGROUP_INDEX_IN_THREADGROUP,
          0);
    case METAL_AIR_CORE_DESCRIPTOR_REF_THREAD_INDEX_IN_SIMDGROUP:
      return loom_metal_air_emit_builtin(
          state, packet, LOOM_METAL_AIR_PARAM_THREAD_INDEX_IN_SIMDGROUP, 0);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMDGROUPS_PER_THREADGROUP:
      return loom_metal_air_emit_builtin(
          state, packet, LOOM_METAL_AIR_PARAM_SIMDGROUPS_PER_THREADGROUP, 0);
    case METAL_AIR_CORE_DESCRIPTOR_REF_THREADS_PER_SIMDGROUP:
      return loom_metal_air_emit_builtin(
          state, packet, LOOM_METAL_AIR_PARAM_THREADS_PER_SIMDGROUP, 0);

    // SIMD-group collectives.
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_SUM:
      return loom_metal_air_emit_simd(state, packet, "sum", true);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_PRODUCT:
      return loom_metal_air_emit_simd(state, packet, "product", true);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_MIN:
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_MAX:
      return loom_metal_air_emit_simd_extremum(state, packet);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_UMIN:
      return loom_metal_air_emit_simd(state, packet, "min", false);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_UMAX:
      return loom_metal_air_emit_simd(state, packet, "max", false);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_AND:
      return loom_metal_air_emit_simd(state, packet, "and", false);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_OR:
      return loom_metal_air_emit_simd(state, packet, "or", false);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_XOR:
      return loom_metal_air_emit_simd(state, packet, "xor", false);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_PREFIX_EXCLUSIVE_SUM:
      return loom_metal_air_emit_simd(state, packet, "prefix_exclusive_sum",
                                      true);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_PREFIX_INCLUSIVE_SUM:
      return loom_metal_air_emit_simd(state, packet, "prefix_inclusive_sum",
                                      true);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_PREFIX_EXCLUSIVE_PRODUCT:
      return loom_metal_air_emit_simd(state, packet, "prefix_exclusive_product",
                                      true);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_PREFIX_INCLUSIVE_PRODUCT:
      return loom_metal_air_emit_simd(state, packet, "prefix_inclusive_product",
                                      true);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_SHUFFLE:
      return loom_metal_air_emit_simd_lane(state, packet, "shuffle");
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_SHUFFLE_XOR:
      return loom_metal_air_emit_simd_lane(state, packet, "shuffle_xor");
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_SHUFFLE_UP:
      return loom_metal_air_emit_simd_lane(state, packet, "shuffle_up");
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_SHUFFLE_DOWN:
      return loom_metal_air_emit_simd_lane(state, packet, "shuffle_down");
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_SHUFFLE_VALID:
      return loom_metal_air_emit_shuffle_valid(state, packet,
                                               LOOM_METAL_AIR_SHUFFLE_INDEX);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_SHUFFLE_XOR_VALID:
      return loom_metal_air_emit_shuffle_valid(state, packet,
                                               LOOM_METAL_AIR_SHUFFLE_XOR);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_SHUFFLE_UP_VALID:
      return loom_metal_air_emit_shuffle_valid(state, packet,
                                               LOOM_METAL_AIR_SHUFFLE_UP);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_SHUFFLE_DOWN_VALID:
      return loom_metal_air_emit_shuffle_valid(state, packet,
                                               LOOM_METAL_AIR_SHUFFLE_DOWN);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_BROADCAST:
      // The source lane may differ per lane; simd_broadcast requires a
      // SIMD-group-uniform lane, simd_shuffle does not.
      return loom_metal_air_emit_simd_lane(state, packet, "shuffle");
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_BROADCAST_UNIFORM:
      return loom_metal_air_emit_simd_lane(state, packet, "broadcast");
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_BROADCAST_FIRST:
      return loom_metal_air_emit_simd_bits(state, packet, "broadcast_first",
                                           /*has_lane=*/false);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_BALLOT:
      return loom_metal_air_emit_ballot(state, packet,
                                        /*is_active_mask=*/false);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_ACTIVE_MASK:
      return loom_metal_air_emit_ballot(state, packet, /*is_active_mask=*/true);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_ANY:
      return loom_metal_air_emit_simd_predicate(state, packet, "air.simd_any");
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_ALL:
      return loom_metal_air_emit_simd_predicate(state, packet, "air.simd_all");

    // Barriers.
    case METAL_AIR_CORE_DESCRIPTOR_REF_THREADGROUP_BARRIER:
      return loom_metal_air_emit_barrier(state, packet, "air.wg.barrier", 1);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMDGROUP_BARRIER:
      return loom_metal_air_emit_barrier(state, packet, "air.simdgroup.barrier",
                                         4);

    // Math library.
    case METAL_AIR_CORE_DESCRIPTOR_REF_EXP:
      return loom_metal_air_emit_math(state, packet, "exp", 1);
    case METAL_AIR_CORE_DESCRIPTOR_REF_EXP2:
      return loom_metal_air_emit_math(state, packet, "exp2", 1);
    case METAL_AIR_CORE_DESCRIPTOR_REF_LOG:
      return loom_metal_air_emit_math(state, packet, "log", 1);
    case METAL_AIR_CORE_DESCRIPTOR_REF_LOG2:
      return loom_metal_air_emit_math(state, packet, "log2", 1);
    case METAL_AIR_CORE_DESCRIPTOR_REF_LOG10:
      return loom_metal_air_emit_math(state, packet, "log10", 1);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SQRT:
      return loom_metal_air_emit_math(state, packet, "sqrt", 1);
    case METAL_AIR_CORE_DESCRIPTOR_REF_RSQRT:
      return loom_metal_air_emit_math(state, packet, "rsqrt", 1);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIN:
      return loom_metal_air_emit_math(state, packet, "sin", 1);
    case METAL_AIR_CORE_DESCRIPTOR_REF_COS:
      return loom_metal_air_emit_math(state, packet, "cos", 1);
    case METAL_AIR_CORE_DESCRIPTOR_REF_TAN:
      return loom_metal_air_emit_math(state, packet, "tan", 1);
    case METAL_AIR_CORE_DESCRIPTOR_REF_ASIN:
      return loom_metal_air_emit_math(state, packet, "asin", 1);
    case METAL_AIR_CORE_DESCRIPTOR_REF_ACOS:
      return loom_metal_air_emit_math(state, packet, "acos", 1);
    case METAL_AIR_CORE_DESCRIPTOR_REF_ATAN:
      return loom_metal_air_emit_math(state, packet, "atan", 1);
    case METAL_AIR_CORE_DESCRIPTOR_REF_SINH:
      return loom_metal_air_emit_hyperbolic(state, packet, "sinh",
                                            /*is_odd=*/true);
    case METAL_AIR_CORE_DESCRIPTOR_REF_COSH:
      return loom_metal_air_emit_hyperbolic(state, packet, "cosh",
                                            /*is_odd=*/false);
    case METAL_AIR_CORE_DESCRIPTOR_REF_TANH:
      return loom_metal_air_emit_tanh(state, packet);
    case METAL_AIR_CORE_DESCRIPTOR_REF_POW:
      return loom_metal_air_emit_math(state, packet, "pow", 2);
    case METAL_AIR_CORE_DESCRIPTOR_REF_ATAN2:
      return loom_metal_air_emit_atan2(state, packet);

    default:
      return loom_metal_air_reject(state, packet->op,
                                   "an AIR lowering for this descriptor");
  }
}

//===----------------------------------------------------------------------===//
// Structure
//===----------------------------------------------------------------------===//

// Returns the phi standing for argument |arg_index| of |target|, creating it
// with |type| on first use.
static iree_status_t loom_metal_air_block_arg(
    loom_metal_air_kernel_state_t* state, const loom_block_t* target,
    uint16_t arg_index, loom_metal_air_type_t type,
    loom_metal_air_value_t* out_phi) {
  const loom_value_id_t arg_id = loom_block_arg_id(target, arg_index);
  const loom_value_ordinal_t ordinal = loom_metal_air_ordinal(state, arg_id);
  if (state->phis[ordinal] == LOOM_METAL_AIR_NONE) {
    // Apple's GPU compiler loses copies among i1 values rotated across a loop
    // back edge; booleans cross block boundaries as i8.
    if (type == state->i1_type) {
      type = state->i8_type;
    }
    IREE_RETURN_IF_ERROR(loom_metal_air_build_phi(
        state->air, state->blocks[target->region_index], type,
        &state->phis[ordinal]));
  }
  *out_phi = state->phis[ordinal];
  return iree_ok_status();
}

static iree_status_t loom_metal_air_emit_branch(
    loom_metal_air_kernel_state_t* state, const loom_op_t* op,
    loom_metal_air_block_t block) {
  const loom_block_t* target = loom_low_br_dest(op);
  if (target->region_index == 0) {
    return loom_metal_air_reject(state, op,
                                 "branches that do not target the entry block");
  }
  const loom_value_slice_t args = loom_low_br_args(op);
  if (args.count != target->arg_count) {
    return loom_metal_air_reject(state, op,
                                 "branches forwarding every block argument");
  }
  for (uint16_t i = 0; i < args.count; ++i) {
    loom_metal_air_value_t value = loom_metal_air_lookup(state, args.values[i]);
    if (value == LOOM_METAL_AIR_NONE) {
      return loom_metal_air_reject(state, op,
                                   "branch operands defined before the branch");
    }
    loom_metal_air_value_t phi = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_block_arg(
        state, target, i, loom_metal_air_value_type(state->air, value), &phi));
    if (loom_metal_air_value_type(state->air, value) == state->i1_type) {
      IREE_RETURN_IF_ERROR(
          loom_metal_air_build_cast(state->air, block, LOOM_METAL_AIR_CAST_ZEXT,
                                    value, state->i8_type, &value));
    }
    IREE_RETURN_IF_ERROR(
        loom_metal_air_phi_add_incoming(state->air, phi, value, block));
  }
  return loom_metal_air_build_br(state->air, block,
                                 state->blocks[target->region_index]);
}

// Workgroup storage is an internal addrspace(3) byte array, as Apple spells
// threadgroup arrays. Private storage is a byte array alloca in addrspace(0),
// as Apple spells thread arrays, at the head of the function's entry block.
static iree_status_t loom_metal_air_emit_storage_reserve(
    loom_metal_air_kernel_state_t* state, const loom_op_t* op) {
  const loom_value_id_t storage_id = loom_low_storage_reserve_storage(op);
  const loom_storage_space_t storage_space = loom_type_storage_space(
      loom_module_value_type(state->module, storage_id));
  if (storage_space != LOOM_STORAGE_SPACE_WORKGROUP &&
      storage_space != LOOM_STORAGE_SPACE_PRIVATE) {
    return loom_metal_air_reject(state, op,
                                 "workgroup or private storage reservations");
  }
  // The prologue already defined device-memory-backed reservations.
  if (storage_space == LOOM_STORAGE_SPACE_WORKGROUP &&
      state->workgroup_storage_bytes != 0) {
    return iree_ok_status();
  }
  const int64_t byte_length = loom_low_storage_reserve_byte_length(op);
  const int64_t byte_alignment = loom_low_storage_reserve_byte_alignment(op);
  loom_metal_air_type_t array_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_array(
      state->air, state->i8_type, (uint64_t)iree_max(1, byte_length),
      &array_type));
  if (storage_space == LOOM_STORAGE_SPACE_PRIVATE) {
    loom_metal_air_value_t alloca = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_build_alloca(
        state->air, state->blocks[0], array_type,
        byte_alignment > 0 ? (uint32_t)byte_alignment : 1, &alloca));
    loom_metal_air_define(state, storage_id, alloca);
    return iree_ok_status();
  }
  loom_metal_air_value_t initializer = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_const_undef(state->air, array_type, &initializer));
  char name[160];
  snprintf(name, sizeof(name), "%.*s.threadgroup.%u",
           (int)state->options->export_name.size,
           state->options->export_name.data, state->threadgroup_global_count++);
  const loom_metal_air_global_options_t options = {
      .name = iree_make_cstring_view(name),
      .value_type = array_type,
      .address_space = LOOM_METAL_AIR_ADDRESS_SPACE_THREADGROUP,
      .initializer = initializer,
      .alignment = byte_alignment > 0 ? (uint32_t)byte_alignment : 1,
      .is_constant = false,
      .linkage = LOOM_METAL_AIR_LINKAGE_INTERNAL,
  };
  loom_metal_air_value_t global = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_module_add_global(state->air, &options, &global));
  loom_metal_air_define(state, storage_id, global);
  return iree_ok_status();
}

// Defines |result_id| as the byte pointer |offset| bytes into storage
// |storage_id|: a storage address, or the base of a storage view, which shares
// its root's AIR pointer.
static iree_status_t loom_metal_air_emit_storage_pointer(
    loom_metal_air_kernel_state_t* state, const loom_op_t* op,
    loom_metal_air_block_t block, loom_value_id_t storage_id, int64_t offset,
    loom_value_id_t result_id) {
  const loom_metal_air_value_t base = loom_metal_air_lookup(state, storage_id);
  if (base == LOOM_METAL_AIR_NONE) {
    return loom_metal_air_reject(state, op,
                                 "storage reserved before its addresses");
  }
  const loom_metal_air_type_t pointer_type =
      loom_type_storage_space(loom_module_value_type(
          state->module, storage_id)) == LOOM_STORAGE_SPACE_PRIVATE
          ? state->thread_pointer_type
          : state->threadgroup_pointer_type;
  loom_metal_air_value_t pointer = base;
  if (loom_metal_air_value_type(state->air, base) != pointer_type) {
    IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(
        state->air, block, LOOM_METAL_AIR_CAST_BITCAST, base, pointer_type,
        &pointer));
  }
  if (offset != 0) {
    loom_metal_air_value_t index = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_const_int(state->air, state->i64_type,
                                                  (uint64_t)offset, &index));
    IREE_RETURN_IF_ERROR(loom_metal_air_build_gep(
        state->air, block, /*inbounds=*/true, pointer, &index, 1, &pointer));
  }
  loom_metal_air_define(state, result_id, pointer);
  return iree_ok_status();
}

// Returns true for descriptors that compute in floating point. A bf16 operand
// of one widens to float and a bf16 result rounds back; every other
// descriptor moves the i16-carried encoding unchanged or handles bf16 itself.
static bool loom_metal_air_descriptor_computes_float(uint32_t ref) {
  switch (ref) {
    case METAL_AIR_CORE_DESCRIPTOR_REF_FADD:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FSUB:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FMUL:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FDIV:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FREM:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FMA:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FMA_EXACT:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FABS:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FLOOR:
    case METAL_AIR_CORE_DESCRIPTOR_REF_CEIL:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FTRUNC:
    case METAL_AIR_CORE_DESCRIPTOR_REF_RINT:
    case METAL_AIR_CORE_DESCRIPTOR_REF_ROUND:
    case METAL_AIR_CORE_DESCRIPTOR_REF_EXP:
    case METAL_AIR_CORE_DESCRIPTOR_REF_EXP2:
    case METAL_AIR_CORE_DESCRIPTOR_REF_LOG:
    case METAL_AIR_CORE_DESCRIPTOR_REF_LOG2:
    case METAL_AIR_CORE_DESCRIPTOR_REF_COS:
    case METAL_AIR_CORE_DESCRIPTOR_REF_POW:
    case METAL_AIR_CORE_DESCRIPTOR_REF_RSQRT:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FPEXT:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FPTRUNC:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FPTOSI:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FPTOUI:
    case METAL_AIR_CORE_DESCRIPTOR_REF_SITOFP:
    case METAL_AIR_CORE_DESCRIPTOR_REF_UITOFP:
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_SUM:
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_PRODUCT:
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_MIN:
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_MAX:
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_PREFIX_EXCLUSIVE_SUM:
    case METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_PREFIX_INCLUSIVE_SUM:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_FALSE:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_OEQ:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_OGT:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_OGE:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_OLT:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_OLE:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_ONE:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_ORD:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_UEQ:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_UGT:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_UGE:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_ULT:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_ULE:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_UNE:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_UNO:
    case METAL_AIR_CORE_DESCRIPTOR_REF_FCMP_TRUE:
      return true;
    default:
      return false;
  }
}

// bf16 values travel as i16 (loom_metal_air_scalar_type). Records which
// operands are bf16 and, for floating computation, widens them to float and
// arranges for a bf16 result to round back in loom_metal_air_finish.
static iree_status_t loom_metal_air_widen_bfloat_operands(
    loom_metal_air_kernel_state_t* state, loom_metal_air_packet_t* packet) {
  const loom_op_t* op = packet->op;
  const loom_value_id_t* operands = loom_op_const_operands(op);
  bool bfloat_operand[IREE_ARRAYSIZE(packet->operands)] = {false};
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    bfloat_operand[i] = loom_metal_air_low_value_is_bfloat(state, operands[i]);
    packet->bfloat_operands |= bfloat_operand[i];
  }
  const bool bfloat_result =
      op->result_count != 0 &&
      loom_metal_air_low_value_is_bfloat(state, loom_op_const_results(op)[0]);
  if ((!packet->bfloat_operands && !bfloat_result) ||
      !loom_metal_air_descriptor_computes_float(packet->ref)) {
    return iree_ok_status();
  }
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    if (bfloat_operand[i]) {
      IREE_RETURN_IF_ERROR(loom_metal_air_bfloat_widen(
          state, packet->block, packet->operands[i], &packet->operands[i]));
    }
  }
  if (bfloat_result && packet->result_type != LOOM_METAL_AIR_NONE) {
    loom_metal_air_type_t float_element = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_type_get(
        state->air, LOOM_METAL_AIR_TYPE_FLOAT, &float_element));
    IREE_RETURN_IF_ERROR(loom_metal_air_type_like(
        state, packet->result_type, float_element, &packet->result_type));
    packet->narrow_bfloat_result = true;
    packet->exact_bfloat_result =
        loom_metal_air_converts_bfloat_exact_integer(state, packet);
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Calls
//===----------------------------------------------------------------------===//

// Returns the AIR function type of a callee taking |arg_ids| and returning
// |result_ids|: void, the single result, or a literal structure of several
// results as Apple's compiler returns aggregates. Apple's zeroext marks i1
// parameters and a single i1 result in |out_attributes|. Leaves |*out_type|
// NONE when a value has no AIR parameter type.
static iree_status_t loom_metal_air_callee_signature(
    loom_metal_air_kernel_state_t* state, const loom_value_id_t* arg_ids,
    uint16_t arg_count, const loom_value_id_t* result_ids,
    uint16_t result_count, loom_metal_air_attribute_set_t function_attributes,
    loom_metal_air_type_t* out_type,
    loom_metal_air_attribute_list_t* out_attributes) {
  *out_type = LOOM_METAL_AIR_NONE;
  *out_attributes = LOOM_METAL_AIR_NONE;
  const loom_metal_air_attribute_t zeroext =
      loom_metal_air_attribute_enum(LOOM_METAL_AIR_ATTRIBUTE_ZERO_EXT);
  loom_metal_air_attribute_set_t zeroext_set = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_attribute_set(state->air, &zeroext, 1, &zeroext_set));
  loom_metal_air_type_t* param_types = NULL;
  loom_metal_air_attribute_set_t* param_sets = NULL;
  if (arg_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        state->arena, arg_count, sizeof(*param_types), (void**)&param_types));
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        state->arena, arg_count, sizeof(*param_sets), (void**)&param_sets));
  }
  for (uint16_t i = 0; i < arg_count; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_metal_air_low_value_type(state, arg_ids[i], &param_types[i]));
    if (param_types[i] == LOOM_METAL_AIR_NONE) {
      return iree_ok_status();
    }
    param_sets[i] =
        param_types[i] == state->i1_type ? zeroext_set : LOOM_METAL_AIR_NONE;
  }
  loom_metal_air_type_t result_type = LOOM_METAL_AIR_NONE;
  loom_metal_air_attribute_set_t result_set = LOOM_METAL_AIR_NONE;
  if (result_count == 1) {
    IREE_RETURN_IF_ERROR(
        loom_metal_air_low_value_type(state, result_ids[0], &result_type));
    if (result_type == LOOM_METAL_AIR_NONE) {
      return iree_ok_status();
    }
    if (result_type == state->i1_type) {
      result_set = zeroext_set;
    }
  } else if (result_count > 1) {
    loom_metal_air_type_t* member_types = NULL;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(state->arena, result_count,
                                                   sizeof(*member_types),
                                                   (void**)&member_types));
    for (uint16_t i = 0; i < result_count; ++i) {
      IREE_RETURN_IF_ERROR(loom_metal_air_low_value_type(state, result_ids[i],
                                                         &member_types[i]));
      if (member_types[i] == LOOM_METAL_AIR_NONE) {
        return iree_ok_status();
      }
    }
    IREE_RETURN_IF_ERROR(loom_metal_air_type_struct(
        state->air, member_types, result_count, &result_type));
  } else {
    IREE_RETURN_IF_ERROR(loom_metal_air_type_get(
        state->air, LOOM_METAL_AIR_TYPE_VOID, &result_type));
  }
  IREE_RETURN_IF_ERROR(loom_metal_air_type_function(
      state->air, result_type, param_types, arg_count, out_type));
  return loom_metal_air_attribute_list(state->air, function_attributes,
                                       result_set, param_sets, arg_count,
                                       out_attributes);
}

// Emits a direct call to a callee low.func.def as an AIR call. Calls are not
// marked `tail`: a callee may receive a pointer into the caller's private
// storage.
static iree_status_t loom_metal_air_emit_function_call(
    loom_metal_air_kernel_state_t* state, const loom_op_t* op,
    loom_metal_air_block_t block) {
  const loom_symbol_ref_t callee = loom_low_func_call_callee(op);
  const loom_metal_air_value_t function =
      state->options->functions && loom_symbol_ref_is_valid(callee) &&
              callee.module_id == 0 &&
              callee.symbol_id < state->module->symbols.count
          ? state->options->functions[callee.symbol_id]
          : LOOM_METAL_AIR_NONE;
  if (function == LOOM_METAL_AIR_NONE || op->tied_result_count != 0) {
    return loom_metal_air_reject(
        state, op,
        "calls to callee functions of this module without tied results");
  }
  const loom_value_slice_t operands = loom_low_func_call_operands(op);
  loom_metal_air_value_t* args = NULL;
  if (operands.count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        state->arena, operands.count, sizeof(*args), (void**)&args));
  }
  for (uint16_t i = 0; i < operands.count; ++i) {
    args[i] = loom_metal_air_lookup(state, operands.values[i]);
    if (args[i] == LOOM_METAL_AIR_NONE) {
      return loom_metal_air_reject(
          state, op, "operands defined before their uses in block order");
    }
  }
  // The call site repeats the callee's zeroext marking so caller and callee
  // agree on how i1 values cross the boundary.
  loom_metal_air_attribute_set_t function_set = LOOM_METAL_AIR_NONE;
  if (loom_low_func_call_inline_policy(op) == LOOM_INLINE_POLICY_NOINLINE) {
    const loom_metal_air_attribute_t noinline =
        loom_metal_air_attribute_enum(LOOM_METAL_AIR_ATTRIBUTE_NO_INLINE);
    IREE_RETURN_IF_ERROR(
        loom_metal_air_attribute_set(state->air, &noinline, 1, &function_set));
  }
  loom_metal_air_type_t call_type = LOOM_METAL_AIR_NONE;
  loom_metal_air_attribute_list_t attributes = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_callee_signature(
      state, operands.values, operands.count, loom_op_const_results(op),
      op->result_count, function_set, &call_type, &attributes));
  if (call_type == LOOM_METAL_AIR_NONE ||
      call_type !=
          loom_metal_air_type_element(
              state->air, loom_metal_air_value_type(state->air, function))) {
    return loom_metal_air_reject(state, op,
                                 "calls matching the callee's signature");
  }
  const loom_metal_air_call_options_t options = {
      .attributes = attributes,
      .fast_math_flags = 0,
      .tail = false,
  };
  loom_metal_air_value_t result = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_build_call(
      state->air, block, function, args, operands.count, &options, &result));
  const loom_value_id_t* results = loom_op_const_results(op);
  if (op->result_count == 1) {
    loom_metal_air_define(state, results[0], result);
  }
  for (uint16_t i = 0; op->result_count > 1 && i < op->result_count; ++i) {
    loom_metal_air_value_t member = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_build_extract_value(
        state->air, block, result, i, &member));
    loom_metal_air_define(state, results[i], member);
  }
  return iree_ok_status();
}

// Returns from a callee function: void, its single result, or a structure of
// its results.
static iree_status_t loom_metal_air_emit_return(
    loom_metal_air_kernel_state_t* state, const loom_op_t* op,
    loom_metal_air_block_t block) {
  const loom_value_id_t* operands = loom_op_const_operands(op);
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  if (op->operand_count > 1) {
    const loom_metal_air_type_t function_type = loom_metal_air_type_element(
        state->air, loom_metal_air_value_type(state->air, state->function));
    IREE_RETURN_IF_ERROR(loom_metal_air_const_undef(
        state->air, loom_metal_air_type_element(state->air, function_type),
        &value));
  }
  for (uint16_t i = 0; i < op->operand_count; ++i) {
    const loom_metal_air_value_t operand =
        loom_metal_air_lookup(state, operands[i]);
    if (operand == LOOM_METAL_AIR_NONE) {
      return loom_metal_air_reject(
          state, op, "operands defined before their uses in block order");
    }
    if (op->operand_count == 1) {
      value = operand;
    } else {
      IREE_RETURN_IF_ERROR(loom_metal_air_build_insert_value(
          state->air, block, value, operand, i, &value));
    }
  }
  return loom_metal_air_build_ret(state->air, block, value);
}

// Emits |op| at the end of |*inout_block|. A packet expanding into control
// flow leaves the block it continues in |*inout_block|.
static iree_status_t loom_metal_air_emit_op(
    loom_metal_air_kernel_state_t* state, const loom_op_t* op,
    loom_metal_air_block_t* inout_block) {
  loom_metal_air_block_t block = *inout_block;
  if (loom_traits_are_compile_time_only(op->traits)) {
    return iree_ok_status();
  }
  if (loom_low_storage_reserve_isa(op)) {
    return loom_metal_air_emit_storage_reserve(state, op);
  }
  if (loom_low_storage_address_isa(op)) {
    return loom_metal_air_emit_storage_pointer(
        state, op, block, loom_low_storage_address_storage(op),
        loom_low_storage_address_offset(op),
        loom_low_storage_address_result(op));
  }
  if (loom_low_storage_view_isa(op)) {
    return loom_metal_air_emit_storage_pointer(
        state, op, block, loom_low_storage_view_source(op),
        loom_low_storage_view_offset(op), loom_low_storage_view_result(op));
  }
  if (loom_low_resource_isa(op)) {
    if (state->binding_table == LOOM_METAL_AIR_NONE) {
      return loom_metal_air_reject(state, op,
                                   "bindings declared by the kernel signature");
    }
    loom_metal_air_value_t index = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(
        state, (uint32_t)loom_low_resource_index(op), &index));
    loom_metal_air_value_t slot = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(
        loom_metal_air_build_gep(state->air, block, /*inbounds=*/true,
                                 state->binding_table, &index, 1, &slot));
    loom_metal_air_value_t address = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(
        loom_metal_air_build_load(state->air, block, slot, 8, &address));
    loom_metal_air_value_t pointer = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(
        state->air, block, LOOM_METAL_AIR_CAST_INTTOPTR, address,
        state->device_pointer_type, &pointer));
    loom_metal_air_define(state, loom_low_resource_result(op), pointer);
    return iree_ok_status();
  }
  if (loom_low_br_isa(op)) {
    return loom_metal_air_emit_branch(state, op, block);
  }
  if (loom_low_cond_br_isa(op)) {
    const loom_metal_air_value_t condition =
        loom_metal_air_lookup(state, loom_low_cond_br_condition(op));
    const loom_block_t* true_dest = loom_low_cond_br_true_dest(op);
    const loom_block_t* false_dest = loom_low_cond_br_false_dest(op);
    if (condition == LOOM_METAL_AIR_NONE || true_dest->region_index == 0 ||
        false_dest->region_index == 0 || true_dest->arg_count != 0 ||
        false_dest->arg_count != 0) {
      return loom_metal_air_reject(
          state, op, "conditional branches to argument-free non-entry blocks");
    }
    return loom_metal_air_build_cond_br(
        state->air, block, condition, state->blocks[true_dest->region_index],
        state->blocks[false_dest->region_index]);
  }
  if (loom_low_return_isa(op)) {
    if (!state->is_kernel) {
      return loom_metal_air_emit_return(state, op, block);
    }
    if (op->operand_count != 0) {
      return loom_metal_air_reject(state, op, "kernels without results");
    }
    if (state->workgroup_storage_bytes != 0) {
      IREE_RETURN_IF_ERROR(
          loom_metal_air_emit_workgroup_storage_exit(state, &block));
    }
    return loom_metal_air_build_ret(state->air, block, LOOM_METAL_AIR_NONE);
  }
  if (loom_low_unreachable_isa(op)) {
    return loom_metal_air_build_unreachable(state->air, block);
  }
  if (loom_low_func_call_isa(op)) {
    return loom_metal_air_emit_function_call(state, op, block);
  }
  if (loom_low_copy_isa(op) || loom_low_move_isa(op)) {
    const loom_metal_air_value_t value =
        loom_metal_air_lookup(state, loom_op_const_operands(op)[0]);
    if (value == LOOM_METAL_AIR_NONE) {
      return loom_metal_air_reject(state, op,
                                   "operands defined before their uses");
    }
    loom_metal_air_define(state, loom_op_const_results(op)[0], value);
    return iree_ok_status();
  }

  loom_low_descriptor_packet_t descriptor_packet = {0};
  loom_low_descriptor_packet_initialize(state->options->descriptor_set, op,
                                        &descriptor_packet);
  if (descriptor_packet.kind == LOOM_LOW_DESCRIPTOR_PACKET_NONE) {
    return loom_metal_air_reject(state, op, "a Metal descriptor packet");
  }
  loom_metal_air_packet_t packet = {
      .op = op,
      .ref = (uint32_t)(descriptor_packet.descriptor -
                        state->options->descriptor_set->descriptors),
      .block = block,
      .attrs = loom_low_op_attrs(op),
  };
  IREE_RETURN_IF_ERROR(loom_metal_air_operands(
      state, op, packet.operands, IREE_ARRAYSIZE(packet.operands)));
  if (!state->accepted) {
    return iree_ok_status();
  }
  if (op->result_count != 0) {
    IREE_RETURN_IF_ERROR(loom_metal_air_low_value_type(
        state, loom_op_const_results(op)[0], &packet.result_type));
  }
  IREE_RETURN_IF_ERROR(loom_metal_air_widen_bfloat_operands(state, &packet));
  IREE_RETURN_IF_ERROR(loom_metal_air_emit_packet(state, &packet));
  *inout_block = packet.block;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Kernel
//===----------------------------------------------------------------------===//

static iree_status_t loom_metal_air_initialize_types(
    loom_metal_air_kernel_state_t* state) {
  IREE_RETURN_IF_ERROR(
      loom_metal_air_type_integer(state->air, 1, &state->i1_type));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_type_integer(state->air, 8, &state->i8_type));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_type_integer(state->air, 16, &state->i16_type));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_type_integer(state->air, 32, &state->i32_type));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_type_integer(state->air, 64, &state->i64_type));
  IREE_RETURN_IF_ERROR(loom_metal_air_type_pointer(
      state->air, state->i8_type, LOOM_METAL_AIR_ADDRESS_SPACE_DEVICE,
      &state->device_pointer_type));
  IREE_RETURN_IF_ERROR(loom_metal_air_type_pointer(
      state->air, state->i8_type, LOOM_METAL_AIR_ADDRESS_SPACE_THREADGROUP,
      &state->threadgroup_pointer_type));
  IREE_RETURN_IF_ERROR(loom_metal_air_type_pointer(
      state->air, state->i8_type, LOOM_METAL_AIR_ADDRESS_SPACE_PRIVATE,
      &state->thread_pointer_type));
  return loom_metal_air_type_pointer(state->air, state->i8_type,
                                     LOOM_METAL_AIR_ADDRESS_SPACE_CONSTANT,
                                     &state->push_pointer_type);
}

static iree_status_t loom_metal_air_define_kernel(
    loom_metal_air_kernel_state_t* state, uint32_t max_threads) {
  loom_metal_air_type_t uint3_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_type_vector(state->air, state->i32_type, 3, &uint3_type));
  loom_metal_air_type_t param_types[LOOM_METAL_AIR_PARAM_COUNT_];
  param_types[LOOM_METAL_AIR_PARAM_PUSH] = state->push_pointer_type;
  for (uint32_t i = 1; i < LOOM_METAL_AIR_PARAM_COUNT_; ++i) {
    param_types[i] =
        loom_metal_air_param_is_vector(i) ? uint3_type : state->i32_type;
  }
  loom_metal_air_type_t void_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_get(
      state->air, LOOM_METAL_AIR_TYPE_VOID, &void_type));
  loom_metal_air_type_t function_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_function(
      state->air, void_type, param_types, LOOM_METAL_AIR_PARAM_COUNT_,
      &function_type));

  char max_threads_text[16];
  snprintf(max_threads_text, sizeof(max_threads_text), "%u", max_threads);
  const loom_metal_air_attribute_t function_attributes[] = {
      loom_metal_air_attribute_enum(LOOM_METAL_AIR_ATTRIBUTE_NO_UNWIND),
      loom_metal_air_attribute_string("max-work-group-size", max_threads_text),
  };
  loom_metal_air_attribute_set_t function_set = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_attribute_set(
      state->air, function_attributes, IREE_ARRAYSIZE(function_attributes),
      &function_set));
  loom_metal_air_attribute_list_t attributes = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_attribute_list(
      state->air, function_set, LOOM_METAL_AIR_NONE, NULL, 0, &attributes));
  return loom_metal_air_module_define_function(
      state->air, state->options->export_name, function_type, attributes,
      &state->function);
}

static iree_status_t loom_metal_air_add_kernel_metadata(
    loom_metal_air_kernel_state_t* state, uint32_t max_threads) {
  loom_metal_air_kernel_argument_t arguments[LOOM_METAL_AIR_PARAM_COUNT_];
  memset(arguments, 0, sizeof(arguments));
  arguments[LOOM_METAL_AIR_PARAM_PUSH] = (loom_metal_air_kernel_argument_t){
      .kind = LOOM_METAL_AIR_KERNEL_ARGUMENT_BUFFER,
      .location_index = 0,
      .access = LOOM_METAL_AIR_BUFFER_ACCESS_READ,
      .address_space = LOOM_METAL_AIR_ADDRESS_SPACE_CONSTANT,
      .type_size = 1,
      .type_align = 1,
      .type_name = IREE_SV("uchar"),
      .name = IREE_SV("iree_push"),
  };
  for (uint32_t i = 1; i < LOOM_METAL_AIR_PARAM_COUNT_; ++i) {
    arguments[i] = (loom_metal_air_kernel_argument_t){
        .kind = LOOM_METAL_AIR_KERNEL_ARGUMENT_BUILTIN,
        .builtin = iree_make_cstring_view(kLoomMetalAirBuiltinParams[i].key),
        .type_name =
            iree_make_cstring_view(kLoomMetalAirBuiltinParams[i].type_name),
        .name = iree_make_cstring_view(kLoomMetalAirBuiltinParams[i].name),
    };
  }
  return loom_metal_air_module_add_kernel(
      state->air, state->function, arguments, LOOM_METAL_AIR_PARAM_COUNT_,
      max_threads);
}

static iree_status_t loom_metal_air_emit_body(
    loom_metal_air_kernel_state_t* state, iree_string_builder_t* metadata) {
  const uint16_t block_count = state->body->block_count;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(state->arena, block_count,
                                                 sizeof(*state->blocks),
                                                 (void**)&state->blocks));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(state->arena, block_count,
                                                 sizeof(*state->loop_headers),
                                                 (void**)&state->loop_headers));
  memset(state->loop_headers, 0, block_count * sizeof(*state->loop_headers));
  for (uint16_t i = 0; i < block_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_metal_air_function_append_block(
        state->air, state->function, &state->blocks[i]));
    // A branch to a block at or before its own is a loop back edge.
    const loom_op_t* terminator =
        loom_block_const_last_op(loom_region_const_block(state->body, i));
    if (terminator == NULL) {
      continue;
    }
    if (loom_low_br_isa(terminator)) {
      const uint16_t target = loom_low_br_dest(terminator)->region_index;
      if (target <= i) {
        state->loop_headers[target] = true;
      }
    } else if (loom_low_cond_br_isa(terminator)) {
      const uint16_t targets[2] = {
          loom_low_cond_br_true_dest(terminator)->region_index,
          loom_low_cond_br_false_dest(terminator)->region_index,
      };
      for (int j = 0; j < 2; ++j) {
        if (targets[j] <= i) {
          state->loop_headers[targets[j]] = true;
        }
      }
    }
  }
  state->body_entry = state->blocks[0];
  if (state->is_kernel) {
    IREE_RETURN_IF_ERROR(
        loom_metal_air_emit_prologue(state, state->blocks[0], metadata));
  } else {
    // A callee's Low arguments are its parameters, in order.
    const loom_block_t* entry_block =
        loom_region_const_entry_block(state->body);
    for (uint16_t i = 0; i < entry_block->arg_count; ++i) {
      loom_metal_air_define(
          state, loom_block_arg_id(entry_block, i),
          loom_metal_air_function_parameter(state->air, state->function, i));
    }
  }
  for (uint16_t i = 0; i < block_count && state->accepted; ++i) {
    const loom_block_t* block = loom_region_const_block(state->body, i);
    loom_metal_air_block_t air_block =
        i == 0 ? state->body_entry : state->blocks[i];
    if (i != 0) {
      // Typed block arguments get their phi before the body uses them;
      // untyped arguments take the type of their first incoming value.
      for (uint16_t j = 0; j < block->arg_count; ++j) {
        const loom_value_id_t arg_id = loom_block_arg_id(block, j);
        loom_metal_air_type_t type = LOOM_METAL_AIR_NONE;
        IREE_RETURN_IF_ERROR(
            loom_metal_air_low_value_type(state, arg_id, &type));
        loom_metal_air_value_t phi =
            state->phis[loom_metal_air_ordinal(state, arg_id)];
        if (phi == LOOM_METAL_AIR_NONE) {
          if (type == LOOM_METAL_AIR_NONE) {
            return loom_metal_air_reject(
                state, state->function_op,
                "block arguments typed before their first use");
          }
          IREE_RETURN_IF_ERROR(
              loom_metal_air_block_arg(state, block, j, type, &phi));
        }
        loom_metal_air_value_t value = phi;
        if (type == state->i1_type &&
            loom_metal_air_value_type(state->air, phi) == state->i8_type) {
          IREE_RETURN_IF_ERROR(loom_metal_air_build_cast(
              state->air, air_block, LOOM_METAL_AIR_CAST_TRUNC, phi,
              state->i1_type, &value));
        }
        loom_metal_air_define(state, arg_id, value);
      }
    }
    if (state->loop_headers[i]) {
      // Apple's GPU compiler miscompiles some loops (stale loads of storage
      // written by an earlier iteration, wrong 64-bit loop-carried offsets);
      // a thread-scope fence ordering no memory blocks those transformations.
      loom_metal_air_value_t args[3];
      for (int j = 0; j < 3; ++j) {
        IREE_RETURN_IF_ERROR(loom_metal_air_const_i32(state, 0, &args[j]));
      }
      IREE_RETURN_IF_ERROR(loom_metal_air_call(
          state, air_block, "air.atomic.fence", LOOM_METAL_AIR_NONE, args, 3,
          LOOM_METAL_AIR_ATTRS_ATOMIC, NULL));
    }
    for (const loom_op_t* op = block->first_op; op && state->accepted;
         op = op->next_op) {
      IREE_RETURN_IF_ERROR(loom_metal_air_emit_op(state, op, &air_block));
    }
  }
  return iree_ok_status();
}

// Acquires the value tables of |state|'s function body.
static iree_status_t loom_metal_air_acquire_values(
    loom_metal_air_kernel_state_t* state) {
  IREE_RETURN_IF_ERROR(loom_local_value_domain_acquire_for_region_tree(
      state->module, state->body, state->arena, &state->value_domain));
  const iree_host_size_t value_count = state->value_domain.value_count;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(state->arena, value_count,
                                                 sizeof(*state->values),
                                                 (void**)&state->values));
  memset(state->values, 0, value_count * sizeof(*state->values));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      state->arena, value_count, sizeof(*state->phis), (void**)&state->phis));
  memset(state->phis, 0, value_count * sizeof(*state->phis));
  return iree_ok_status();
}

iree_status_t loom_metal_air_emit_kernel(
    loom_module_t* module, const loom_op_t* function_op,
    const loom_metal_air_kernel_options_t* options,
    iree_arena_allocator_t* arena, loom_metal_air_module_t* air_module,
    iree_string_builder_t* metadata, bool* out_accepted) {
  *out_accepted = false;
  loom_metal_air_kernel_state_t state = {
      .module = module,
      .function_op = function_op,
      .options = options,
      .arena = arena,
      .air = air_module,
      .accepted = true,
      .is_kernel = true,
      .body = loom_low_function_const_body(function_op),
  };
  if (!loom_low_kernel_def_isa(function_op)) {
    IREE_RETURN_IF_ERROR(
        loom_metal_air_reject(&state, function_op, "kernel definitions"));
    return iree_ok_status();
  }
  uint32_t max_threads = 1;
  const int64_t sizes[3] = {
      loom_low_kernel_def_workgroup_size_x(function_op),
      loom_low_kernel_def_workgroup_size_y(function_op),
      loom_low_kernel_def_workgroup_size_z(function_op),
  };
  for (int i = 0; i < 3; ++i) {
    max_threads *= sizes[i] > 0 ? (uint32_t)sizes[i] : 1;
  }

  IREE_RETURN_IF_ERROR(loom_metal_air_initialize_types(&state));
  loom_metal_air_plan_workgroup_storage(&state);
  iree_status_t status = loom_metal_air_acquire_values(&state);
  if (iree_status_is_ok(status)) {
    status = loom_metal_air_define_kernel(&state, max_threads);
  }
  if (iree_status_is_ok(status)) {
    status = loom_metal_air_emit_body(&state, metadata);
  }
  if (iree_status_is_ok(status) && state.accepted) {
    status = loom_metal_air_add_kernel_metadata(&state, max_threads);
  }
  if (loom_local_value_domain_is_acquired(&state.value_domain)) {
    loom_local_value_domain_release(&state.value_domain);
  }
  *out_accepted = iree_status_is_ok(status) && state.accepted;
  return status;
}

iree_status_t loom_metal_air_declare_function(
    loom_module_t* module, const loom_op_t* function_op,
    const loom_metal_air_kernel_options_t* options,
    iree_arena_allocator_t* arena, loom_metal_air_module_t* air_module,
    loom_metal_air_value_t* out_function, bool* out_accepted) {
  *out_function = LOOM_METAL_AIR_NONE;
  *out_accepted = false;
  loom_metal_air_kernel_state_t state = {
      .module = module,
      .function_op = function_op,
      .options = options,
      .arena = arena,
      .air = air_module,
      .accepted = true,
      .body = loom_low_function_const_body(function_op),
  };
  IREE_RETURN_IF_ERROR(loom_metal_air_initialize_types(&state));
  const loom_block_t* entry_block = loom_region_const_entry_block(state.body);
  const uint16_t arg_count = entry_block->arg_count;
  loom_value_id_t* arg_ids = NULL;
  if (arg_count != 0) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, arg_count, sizeof(*arg_ids), (void**)&arg_ids));
  }
  for (uint16_t i = 0; i < arg_count; ++i) {
    arg_ids[i] = loom_block_arg_id(entry_block, i);
  }

  // Callees are convergent, as Apple's compiler marks every function before
  // optimization: a call may reach SIMD-group operations or barriers.
  loom_metal_air_attribute_t function_attributes[3];
  iree_host_size_t function_attribute_count = 0;
  function_attributes[function_attribute_count++] =
      loom_metal_air_attribute_enum(LOOM_METAL_AIR_ATTRIBUTE_CONVERGENT);
  function_attributes[function_attribute_count++] =
      loom_metal_air_attribute_enum(LOOM_METAL_AIR_ATTRIBUTE_NO_UNWIND);
  if (loom_low_func_def_inline_policy(function_op) ==
      LOOM_INLINE_POLICY_NOINLINE) {
    function_attributes[function_attribute_count++] =
        loom_metal_air_attribute_enum(LOOM_METAL_AIR_ATTRIBUTE_NO_INLINE);
  }
  loom_metal_air_attribute_set_t function_set = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_attribute_set(air_module, function_attributes,
                                   function_attribute_count, &function_set));
  loom_metal_air_type_t function_type = LOOM_METAL_AIR_NONE;
  loom_metal_air_attribute_list_t attributes = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_callee_signature(
      &state, arg_ids, arg_count, loom_op_const_results(function_op),
      function_op->result_count, function_set, &function_type, &attributes));
  if (function_type == LOOM_METAL_AIR_NONE) {
    IREE_RETURN_IF_ERROR(loom_metal_air_reject(
        &state, function_op,
        "callee functions with typed scalar, vector or pointer arguments and "
        "results"));
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_metal_air_module_define_function(
      air_module, options->export_name, function_type, attributes,
      out_function));
  *out_accepted = true;
  return iree_ok_status();
}

iree_status_t loom_metal_air_emit_function(
    loom_module_t* module, const loom_op_t* function_op,
    const loom_metal_air_kernel_options_t* options,
    iree_arena_allocator_t* arena, loom_metal_air_module_t* air_module,
    loom_metal_air_value_t function, bool* out_accepted) {
  *out_accepted = false;
  loom_metal_air_kernel_state_t state = {
      .module = module,
      .function_op = function_op,
      .options = options,
      .arena = arena,
      .air = air_module,
      .accepted = true,
      .body = loom_low_function_const_body(function_op),
      .function = function,
  };
  IREE_RETURN_IF_ERROR(loom_metal_air_initialize_types(&state));
  iree_status_t status = loom_metal_air_acquire_values(&state);
  if (iree_status_is_ok(status)) {
    status = loom_metal_air_emit_body(&state, /*metadata=*/NULL);
  }
  if (loom_local_value_domain_is_acquired(&state.value_domain)) {
    loom_local_value_domain_release(&state.value_domain);
  }
  *out_accepted = iree_status_is_ok(status) && state.accepted;
  return status;
}
