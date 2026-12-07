// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/metal/lower/matrix_fragment.h"

#include "loom/codegen/low/builder.h"
#include "loom/codegen/low/immediate_fields.h"
#include "loom/codegen/low/lower/bindings.h"
#include "loom/codegen/low/lower/matrix_fragment_representation.h"
#include "loom/codegen/low/lower/realization.h"
#include "loom/codegen/low/lower/representation_observer.h"
#include "loom/ir/module.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/low/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/ops/view/ops.h"
#include "loom/target/arch/metal/descriptors/descriptors.h"
#include "loom/target/arch/metal/lower/matrix.h"
#include "loom/target/arch/metal/records/target_records.h"

//===----------------------------------------------------------------------===//
// Representation policy
//===----------------------------------------------------------------------===//

static bool loom_metal_matrix_is_payload(loom_low_lower_context_t* context,
                                         loom_value_id_t value_id);

// WAVE32 presents the source-visible map. A fact-free value records it only
// when it has an accumulator payload type.
static void loom_metal_matrix_representation_constrain_observable(
    loom_low_lower_context_t* context, loom_value_id_t value_id,
    loom_vector_fragment_fact_t fragment,
    loom_low_lower_representation_recorder_t* recorder) {
  if (!loom_vector_fragment_fact_is_accumulator_like(fragment) &&
      !loom_metal_matrix_is_payload(context, value_id)) {
    return;
  }
  static const loom_low_representation_candidate_t kObservable[] = {
      {.representation = LOOM_METAL_MATRIX_REPRESENTATION_WAVE32},
  };
  loom_low_lower_representation_record_candidates(
      recorder, value_id, kObservable, IREE_ARRAYSIZE(kObservable));
}

// Records WAVE32 and NATIVE_8X8 for |value_id| with the given conversion
// costs, each scaled by the execution weight of |op|.
static void loom_metal_matrix_record_realizations(
    loom_low_lower_context_t* context, const loom_op_t* op,
    loom_value_id_t value_id, uint32_t wave32_cost, uint32_t native_cost,
    loom_low_lower_representation_recorder_t* recorder) {
  const uint32_t weight =
      loom_low_lower_matrix_fragment_execution_weight(context, op);
  const loom_low_representation_candidate_t candidates[] = {
      {.representation = LOOM_METAL_MATRIX_REPRESENTATION_WAVE32,
       .cost = {.runtime = wave32_cost * weight, .code_size = wave32_cost}},
      {.representation = LOOM_METAL_MATRIX_REPRESENTATION_NATIVE_8X8,
       .cost = {.runtime = native_cost * weight, .code_size = native_cost}},
  };
  loom_low_lower_representation_record_candidates(recorder, value_id,
                                                  candidates,
                                                  IREE_ARRAYSIZE(candidates));
}

// The native result needs no shuffles; a WAVE32 result converts every tile
// back with eight SIMD-group shuffles. The init is converted by lowering when
// its realization differs, so it is not tied to the result.
static void loom_metal_matrix_representation_observe_mma(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  if (!loom_metal_matrix_is_wave32_mma(
          loom_low_lower_context_module(context),
          loom_low_lower_context_fact_table(context), source_op)) {
    return;
  }
  loom_metal_matrix_record_realizations(context, source_op,
                                        loom_vector_mma_result(source_op),
                                        /*wave32_cost=*/8, /*native_cost=*/0,
                                        recorder);
  // A WAVE32 init converts to native tiles with eight shuffles at the
  // product. A coordinate-invariant init fills the tiles directly.
  const loom_value_id_t init = loom_vector_mma_init(source_op);
  if (!loom_low_lower_matrix_fragment_is_coordinate_invariant(context, init)) {
    loom_metal_matrix_record_realizations(context, source_op, init,
                                          /*wave32_cost=*/8,
                                          /*native_cost=*/0, recorder);
  }
}

// Fragment memory is expanded to per-lane accesses at wave32 coordinates.
static iree_status_t loom_metal_matrix_representation_memory_realizations(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_representation_candidate_t* candidates,
    iree_host_size_t candidate_capacity, iree_host_size_t* out_count) {
  (void)context;
  (void)source_op;
  (void)candidates;
  (void)candidate_capacity;
  *out_count = 0;
  return iree_ok_status();
}

// Returns whether |value_id| has an element type the native accumulator
// conversions carry: f32, or f16.
static bool loom_metal_matrix_is_accumulator_carrier(
    loom_low_lower_context_t* context, loom_value_id_t value_id) {
  const loom_scalar_type_t element = loom_type_element_type(
      loom_module_value_type(loom_low_lower_context_module(context), value_id));
  return element == LOOM_SCALAR_TYPE_F32 || element == LOOM_SCALAR_TYPE_F16;
}

// Returns whether |value_id| has a type the accumulator realizations carry:
// eight f32 or f16 elements.
static bool loom_metal_matrix_is_payload(loom_low_lower_context_t* context,
                                         loom_value_id_t value_id) {
  const loom_type_t type =
      loom_module_value_type(loom_low_lower_context_module(context), value_id);
  uint64_t count = 0;
  return loom_type_is_vector(type) &&
         loom_type_static_element_count(type, &count) && count == 8 &&
         loom_metal_matrix_is_accumulator_carrier(context, value_id);
}

// Returns whether |fragment_op| wraps a wave32 f32 accumulator payload built
// by a vector.from_elements used only here, under subgroup-uniform control.
// Lowering can then convert that payload where it is built.
static bool loom_metal_matrix_fragment_has_convertible_payload(
    loom_low_lower_context_t* context, const loom_op_t* fragment_op) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  if (!loom_metal_matrix_is_wave32_accumulator(
          module, loom_vector_fragment_result(fragment_op))) {
    return false;
  }
  const loom_value_t* data =
      loom_module_value(module, loom_vector_fragment_data(fragment_op));
  if (loom_value_is_block_arg(data) || data->use_count != 1) {
    return false;
  }
  const loom_op_t* definition = loom_value_def_op(data);
  if (definition == NULL || !loom_vector_from_elements_isa(definition) ||
      loom_vector_from_elements_elements(definition).count != 8) {
    return false;
  }
  return loom_low_lower_matrix_fragment_executes_uniformly(context, definition);
}

static const loom_low_lower_matrix_fragment_representation_target_t
    kMetalMatrixFragmentRepresentationTarget;

// A lane-built accumulator payload is in the wave32 coordinate map. Joining a
// native component converts it once with eight SIMD-group shuffles instead of
// pinning every accumulator in that component to wave32.
static void loom_metal_matrix_representation_observe_fragment(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  if (loom_low_lower_matrix_fragment_observe_alias(
          &kMetalMatrixFragmentRepresentationTarget, context, source_op,
          recorder)) {
    return;
  }
  const loom_value_id_t result = loom_vector_fragment_result(source_op);
  if (!loom_metal_matrix_fragment_has_convertible_payload(context,
                                                          source_op)) {
    loom_low_lower_matrix_fragment_pin_value(
        &kMetalMatrixFragmentRepresentationTarget, context, result, recorder);
    return;
  }
  const loom_op_t* payload = loom_value_def_op(loom_module_value(
      loom_low_lower_context_module(context),
      loom_vector_fragment_data(source_op)));
  loom_metal_matrix_record_realizations(context, payload, result,
                                        /*wave32_cost=*/0, /*native_cost=*/8,
                                        recorder);
}

static const loom_low_lower_matrix_fragment_representation_target_t
    kMetalMatrixFragmentRepresentationTarget = {
        .constrain_observable =
            loom_metal_matrix_representation_constrain_observable,
        .observe_mma = loom_metal_matrix_representation_observe_mma,
        .memory_realizations =
            loom_metal_matrix_representation_memory_realizations,
        .capabilities =
            LOOM_LOW_LOWER_MATRIX_FRAGMENT_CAPABILITY_FACT_FREE_PAYLOADS,
};

// Lane extracts of a native accumulator read one shared conversion to WAVE32,
// so they do not constrain the accumulator. The conversion shuffles across
// the SIMD-group, so an extract claims it only where the shared conversion has
// an initialization point every lane executes (see
// loom_metal_matrix_request_conversion); otherwise the extract pins its operand
// like any lane observation.
static void loom_metal_matrix_representation_observe_extract(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  const loom_value_id_t source = loom_vector_extract_source(source_op);
  if (!loom_metal_matrix_is_payload(context, source)) {
    return;
  }
  const loom_low_lower_realization_input_t input = {
      .kind = LOOM_LOW_LOWER_REALIZATION_INPUT_SOURCE,
      .value.identity = source,
  };
  const loom_low_lower_realization_recipe_t recipe = {
      .inputs = &input,
      .input_count = 1,
      .convergent = true,
      .confine_to_use_loop = true,
  };
  if (loom_low_lower_realization_can_place(context, source_op, &recipe)) {
    loom_low_lower_representation_claim_operand(recorder, 0);
  }
}

// Returns the vector.splat defining |value_id| when it splats a lane-varying
// scalar under subgroup-uniform control and every user is a lanewise float
// operation producing an f32 accumulator. Each wave32 lane's scalar then
// covers one column of its half-wave's rows, and the native splat gathers it
// with eight scalar shuffles instead of pinning those accumulators to wave32.
static const loom_op_t* loom_metal_matrix_convertible_splat(
    loom_low_lower_context_t* context, loom_value_id_t value_id) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  const loom_value_t* value = loom_module_value(module, value_id);
  if (loom_value_is_block_arg(value) || value->use_count == 0 ||
      !loom_metal_matrix_is_wave32_accumulator(module, value_id)) {
    return NULL;
  }
  const loom_op_t* definition = loom_value_def_op(value);
  if (definition == NULL || !loom_vector_splat_isa(definition) ||
      loom_low_lower_matrix_fragment_is_coordinate_invariant(context,
                                                             value_id) ||
      !loom_low_lower_matrix_fragment_executes_uniformly(context, definition)) {
    return NULL;
  }
  const loom_use_t* uses = loom_value_uses(value);
  for (uint32_t i = 0; i < value->use_count; ++i) {
    const loom_op_t* user = loom_use_user_op(uses[i]);
    loom_vector_fragment_fact_t fragment;
    if (!loom_low_lower_matrix_fragment_is_lanewise_float(
            (loom_op_kind_t)user->kind) ||
        user->result_count != 1 ||
        !loom_metal_matrix_is_wave32_accumulator(
            module, loom_op_const_results(user)[0]) ||
        !loom_low_lower_matrix_fragment_accumulator_fact(
            context, loom_op_const_results(user)[0], &fragment)) {
      return NULL;
    }
  }
  return definition;
}

bool loom_metal_matrix_representation_relation(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, const loom_value_relation_t* relation,
    loom_low_lower_representation_recorder_t* recorder) {
  (void)user_data;
  bool equal_types = false;
  if (!loom_low_lower_matrix_fragment_relation_admits(context, source_op,
                                                      relation, &equal_types)) {
    return false;
  }
  // Native conversions exist for f32 accumulators and their f16 truncations.
  // A numeric carrier change to another element type keeps both sides wave32.
  if (!equal_types && (!loom_metal_matrix_is_accumulator_carrier(
                           context, relation->source_value_id) ||
                       !loom_metal_matrix_is_accumulator_carrier(
                           context, relation->destination_value_id))) {
    loom_low_lower_matrix_fragment_pin_value(
        &kMetalMatrixFragmentRepresentationTarget, context,
        relation->source_value_id, recorder);
    loom_low_lower_matrix_fragment_pin_value(
        &kMetalMatrixFragmentRepresentationTarget, context,
        relation->destination_value_id, recorder);
    return false;
  }
  if (relation->kind == LOOM_VALUE_RELATION_ELEMENTWISE && equal_types &&
      loom_metal_matrix_convertible_splat(context,
                                          relation->source_value_id) != NULL) {
    const loom_value_t* value = loom_module_value(
        loom_low_lower_context_module(context), relation->source_value_id);
    if (loom_use_user_op(loom_value_uses(value)[0]) == source_op) {
      loom_metal_matrix_record_realizations(
          context, loom_value_def_op(value), relation->source_value_id,
          /*wave32_cost=*/0, /*native_cost=*/8, recorder);
    }
    return true;
  }
  return loom_low_lower_matrix_fragment_relation(
      &kMetalMatrixFragmentRepresentationTarget, context, relation, equal_types,
      recorder);
}

void loom_metal_matrix_representation_observe_boundary(
    void* user_data, uint8_t action,
    loom_low_lower_representation_boundary_flags_t flags,
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  (void)user_data;
  switch (action) {
    case LOOM_METAL_MATRIX_ACTION_FRAGMENT:
      loom_metal_matrix_representation_observe_fragment(context, source_op,
                                                        recorder);
      return;
    case LOOM_METAL_MATRIX_ACTION_EXTRACT:
      loom_metal_matrix_representation_observe_extract(context, source_op,
                                                       recorder);
      return;
    default:
      loom_low_lower_matrix_fragment_observe_boundary(
          &kMetalMatrixFragmentRepresentationTarget, action, flags, context,
          source_op, recorder);
      return;
  }
}

void loom_metal_matrix_representation_observe_callable_boundary(
    void* user_data,
    loom_low_lower_representation_callable_boundary_kind_t kind,
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_representation_recorder_t* recorder) {
  (void)user_data;
  loom_low_lower_matrix_fragment_observe_callable_boundary(
      &kMetalMatrixFragmentRepresentationTarget, kind, context, source_op,
      recorder);
}

void loom_metal_matrix_representation_observe_unclaimed_operand(
    void* user_data, loom_low_lower_context_t* context,
    const loom_op_t* source_op, uint16_t source_operand_index,
    loom_low_lower_representation_recorder_t* recorder) {
  (void)user_data;
  loom_low_lower_matrix_fragment_observe_unclaimed_operand(
      &kMetalMatrixFragmentRepresentationTarget, context, source_op,
      source_operand_index, recorder);
}

//===----------------------------------------------------------------------===//
// Low emission
//===----------------------------------------------------------------------===//

typedef enum loom_metal_matrix_type_e {
  LOOM_METAL_MATRIX_TYPE_I1 = 0,
  LOOM_METAL_MATRIX_TYPE_I32,
  LOOM_METAL_MATRIX_TYPE_F16,
  LOOM_METAL_MATRIX_TYPE_F32,
  LOOM_METAL_MATRIX_TYPE_F16X2,
  LOOM_METAL_MATRIX_TYPE_F16X4,
  LOOM_METAL_MATRIX_TYPE_F32X2,
  LOOM_METAL_MATRIX_TYPE_F32X4,
  LOOM_METAL_MATRIX_TYPE_F16X8,
  LOOM_METAL_MATRIX_TYPE_F32X8,
  LOOM_METAL_MATRIX_TYPE_I32X4,
  LOOM_METAL_MATRIX_TYPE_F16X16,
  LOOM_METAL_MATRIX_TYPE_BF16,
  LOOM_METAL_MATRIX_TYPE_BF16X2,
  LOOM_METAL_MATRIX_TYPE_BF16X4,
  LOOM_METAL_MATRIX_TYPE_BF16X8,
  LOOM_METAL_MATRIX_TYPE_BF16X16,
  LOOM_METAL_MATRIX_TYPE_COUNT_,
} loom_metal_matrix_type_t;

typedef struct loom_metal_matrix_emitter_t {
  loom_low_lower_context_t* context;
  const loom_low_descriptor_set_t* descriptor_set;
  loom_location_id_t location;
  loom_string_id_t lane_name;
  loom_string_id_t bits_name;
  loom_type_t types[LOOM_METAL_MATRIX_TYPE_COUNT_];
  // thread_index_in_simdgroup, materialized on first use.
  loom_value_id_t lane;
  // Products run on the neural accelerators' 16x16x16 instruction.
  bool has_tensor_ops;
} loom_metal_matrix_emitter_t;

static iree_status_t loom_metal_matrix_emitter_initialize(
    loom_low_lower_context_t* context, loom_location_id_t location,
    loom_metal_matrix_emitter_t* out_emitter) {
  *out_emitter = (loom_metal_matrix_emitter_t){
      .context = context,
      .descriptor_set = loom_low_lower_context_descriptor_set(context),
      .location = location,
      .lane = LOOM_VALUE_ID_INVALID,
  };
  const loom_target_facts_t* target_facts =
      loom_low_lower_context_target_facts(context);
  out_emitter->has_tensor_ops =
      target_facts != NULL &&
      iree_all_bits_set(
          loom_metal_target_matrix_features(target_facts->selector),
          LOOM_METAL_MATRIX_FEATURE_TENSOR_OPS);
  loom_builder_t* builder = loom_low_lower_context_builder(context);
  IREE_RETURN_IF_ERROR(loom_builder_intern_string(builder, IREE_SV("lane"),
                                                  &out_emitter->lane_name));
  IREE_RETURN_IF_ERROR(loom_builder_intern_string(builder, IREE_SV("bits"),
                                                  &out_emitter->bits_name));
  static const struct {
    loom_scalar_type_t element;
    uint8_t lanes;
  } kTypes[LOOM_METAL_MATRIX_TYPE_COUNT_] = {
      [LOOM_METAL_MATRIX_TYPE_I1] = {LOOM_SCALAR_TYPE_I1, 0},
      [LOOM_METAL_MATRIX_TYPE_I32] = {LOOM_SCALAR_TYPE_I32, 0},
      [LOOM_METAL_MATRIX_TYPE_F16] = {LOOM_SCALAR_TYPE_F16, 0},
      [LOOM_METAL_MATRIX_TYPE_F32] = {LOOM_SCALAR_TYPE_F32, 0},
      [LOOM_METAL_MATRIX_TYPE_F16X2] = {LOOM_SCALAR_TYPE_F16, 2},
      [LOOM_METAL_MATRIX_TYPE_F16X4] = {LOOM_SCALAR_TYPE_F16, 4},
      [LOOM_METAL_MATRIX_TYPE_F32X2] = {LOOM_SCALAR_TYPE_F32, 2},
      [LOOM_METAL_MATRIX_TYPE_F32X4] = {LOOM_SCALAR_TYPE_F32, 4},
      [LOOM_METAL_MATRIX_TYPE_F16X8] = {LOOM_SCALAR_TYPE_F16, 8},
      [LOOM_METAL_MATRIX_TYPE_F32X8] = {LOOM_SCALAR_TYPE_F32, 8},
      [LOOM_METAL_MATRIX_TYPE_I32X4] = {LOOM_SCALAR_TYPE_I32, 4},
      [LOOM_METAL_MATRIX_TYPE_F16X16] = {LOOM_SCALAR_TYPE_F16, 16},
      [LOOM_METAL_MATRIX_TYPE_BF16] = {LOOM_SCALAR_TYPE_BF16, 0},
      [LOOM_METAL_MATRIX_TYPE_BF16X2] = {LOOM_SCALAR_TYPE_BF16, 2},
      [LOOM_METAL_MATRIX_TYPE_BF16X4] = {LOOM_SCALAR_TYPE_BF16, 4},
      [LOOM_METAL_MATRIX_TYPE_BF16X8] = {LOOM_SCALAR_TYPE_BF16, 8},
      [LOOM_METAL_MATRIX_TYPE_BF16X16] = {LOOM_SCALAR_TYPE_BF16, 16},
  };
  for (int i = 0; i < LOOM_METAL_MATRIX_TYPE_COUNT_; ++i) {
    const loom_type_t value_type =
        kTypes[i].lanes == 0
            ? loom_type_scalar(kTypes[i].element)
            : loom_type_shaped_1d(LOOM_TYPE_VECTOR, kTypes[i].element,
                                  kTypes[i].lanes, 0);
    IREE_RETURN_IF_ERROR(loom_low_lower_make_typed_register_type(
        context, METAL_AIR_CORE_REG_CLASS_ID_VALUE, 1, value_type,
        &out_emitter->types[i]));
  }
  return iree_ok_status();
}

static iree_status_t loom_metal_matrix_emit(loom_metal_matrix_emitter_t* e,
                                            uint16_t descriptor_ref,
                                            const loom_value_id_t* operands,
                                            iree_host_size_t operand_count,
                                            const loom_named_attr_t* attr,
                                            loom_metal_matrix_type_t type,
                                            loom_value_id_t* out_value) {
  const loom_low_lower_resolved_descriptor_t descriptor = {
      .descriptor = &e->descriptor_set->descriptors[descriptor_ref],
  };
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
      e->context, &descriptor, operands, operand_count,
      attr ? loom_make_named_attr_slice(attr, 1) : (loom_named_attr_slice_t){0},
      &e->types[type], 1, /*tied_results=*/NULL, /*tied_result_count=*/0,
      e->location, &op));
  *out_value = loom_value_slice_get(loom_low_op_results(op), 0);
  return iree_ok_status();
}

static iree_status_t loom_metal_matrix_const_i32(loom_metal_matrix_emitter_t* e,
                                                 int64_t value,
                                                 loom_value_id_t* out_value) {
  const loom_named_attr_t attr = {
      .name_id = e->bits_name,
      .value = loom_attr_i64(value),
  };
  const loom_low_lower_resolved_descriptor_t descriptor = {
      .descriptor =
          &e->descriptor_set->descriptors[METAL_AIR_CORE_DESCRIPTOR_REF_CONST_],
  };
  loom_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_const(
      e->context, &descriptor, loom_make_named_attr_slice(&attr, 1),
      e->types[LOOM_METAL_MATRIX_TYPE_I32], e->location, &op));
  *out_value = loom_low_const_result(op);
  return iree_ok_status();
}

static iree_status_t loom_metal_matrix_binary_const(
    loom_metal_matrix_emitter_t* e, uint16_t descriptor_ref,
    loom_value_id_t lhs, int64_t rhs, loom_metal_matrix_type_t type,
    loom_value_id_t* out_value) {
  loom_value_id_t operands[2] = {lhs, LOOM_VALUE_ID_INVALID};
  IREE_RETURN_IF_ERROR(loom_metal_matrix_const_i32(e, rhs, &operands[1]));
  return loom_metal_matrix_emit(e, descriptor_ref, operands, 2, NULL, type,
                                out_value);
}

static iree_status_t loom_metal_matrix_lane(loom_metal_matrix_emitter_t* e,
                                            loom_value_id_t* out_value) {
  if (e->lane == LOOM_VALUE_ID_INVALID) {
    IREE_RETURN_IF_ERROR(loom_metal_matrix_emit(
        e, METAL_AIR_CORE_DESCRIPTOR_REF_THREAD_INDEX_IN_SIMDGROUP, NULL, 0,
        NULL, LOOM_METAL_MATRIX_TYPE_I32, &e->lane));
  }
  *out_value = e->lane;
  return iree_ok_status();
}

// (lane >> shift) & mask, scaled by |scale|.
static iree_status_t loom_metal_matrix_lane_bits(loom_metal_matrix_emitter_t* e,
                                                 int shift, int64_t mask,
                                                 int64_t scale,
                                                 loom_value_id_t* out_value) {
  loom_value_id_t value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_matrix_lane(e, &value));
  if (shift != 0) {
    IREE_RETURN_IF_ERROR(loom_metal_matrix_binary_const(
        e, METAL_AIR_CORE_DESCRIPTOR_REF_LSHR, value, shift,
        LOOM_METAL_MATRIX_TYPE_I32, &value));
  }
  if (mask >= 0) {
    IREE_RETURN_IF_ERROR(loom_metal_matrix_binary_const(
        e, METAL_AIR_CORE_DESCRIPTOR_REF_AND_, value, mask,
        LOOM_METAL_MATRIX_TYPE_I32, &value));
  }
  if (scale != 1) {
    IREE_RETURN_IF_ERROR(loom_metal_matrix_binary_const(
        e, METAL_AIR_CORE_DESCRIPTOR_REF_MUL, value, scale,
        LOOM_METAL_MATRIX_TYPE_I32, &value));
  }
  *out_value = value;
  return iree_ok_status();
}

// ((lane >> shift) & mask) == expected.
static iree_status_t loom_metal_matrix_lane_test(loom_metal_matrix_emitter_t* e,
                                                 int shift, int64_t mask,
                                                 int64_t expected,
                                                 loom_value_id_t* out_value) {
  loom_value_id_t bits = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_matrix_lane_bits(e, shift, mask, 1, &bits));
  return loom_metal_matrix_binary_const(
      e, METAL_AIR_CORE_DESCRIPTOR_REF_ICMP_EQ, bits, expected,
      LOOM_METAL_MATRIX_TYPE_I1, out_value);
}

static iree_status_t loom_metal_matrix_add(loom_metal_matrix_emitter_t* e,
                                           loom_value_id_t lhs,
                                           loom_value_id_t rhs,
                                           loom_value_id_t* out_value) {
  const loom_value_id_t operands[2] = {lhs, rhs};
  return loom_metal_matrix_emit(e, METAL_AIR_CORE_DESCRIPTOR_REF_ADD, operands,
                                2, NULL, LOOM_METAL_MATRIX_TYPE_I32, out_value);
}

static iree_status_t loom_metal_matrix_add_const(loom_metal_matrix_emitter_t* e,
                                                 loom_value_id_t lhs,
                                                 int64_t rhs,
                                                 loom_value_id_t* out_value) {
  if (rhs == 0) {
    *out_value = lhs;
    return iree_ok_status();
  }
  return loom_metal_matrix_binary_const(e, METAL_AIR_CORE_DESCRIPTOR_REF_ADD,
                                        lhs, rhs, LOOM_METAL_MATRIX_TYPE_I32,
                                        out_value);
}

static iree_status_t loom_metal_matrix_extract(loom_metal_matrix_emitter_t* e,
                                               loom_value_id_t vector,
                                               int64_t lane,
                                               loom_metal_matrix_type_t type,
                                               loom_value_id_t* out_value) {
  const loom_named_attr_t attr = {
      .name_id = e->lane_name,
      .value = loom_attr_i64(lane),
  };
  return loom_metal_matrix_emit(e, METAL_AIR_CORE_DESCRIPTOR_REF_EXTRACTELEMENT,
                                &vector, 1, &attr, type, out_value);
}

// Builds a vector from |count| elements: a splat of the first element with the
// differing lanes inserted.
static iree_status_t loom_metal_matrix_pack(loom_metal_matrix_emitter_t* e,
                                            const loom_value_id_t* elements,
                                            iree_host_size_t count,
                                            loom_metal_matrix_type_t type,
                                            loom_value_id_t* out_value) {
  loom_value_id_t value = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_metal_matrix_emit(e, METAL_AIR_CORE_DESCRIPTOR_REF_SPLAT,
                             &elements[0], 1, NULL, type, &value));
  for (iree_host_size_t i = 1; i < count; ++i) {
    if (elements[i] == elements[0]) {
      continue;
    }
    const loom_named_attr_t attr = {
        .name_id = e->lane_name,
        .value = loom_attr_i64((int64_t)i),
    };
    const loom_value_id_t operands[2] = {value, elements[i]};
    IREE_RETURN_IF_ERROR(
        loom_metal_matrix_emit(e, METAL_AIR_CORE_DESCRIPTOR_REF_INSERTELEMENT,
                               operands, 2, &attr, type, &value));
  }
  *out_value = value;
  return iree_ok_status();
}

// Packs elements [first, first + count) of |vector|.
static iree_status_t loom_metal_matrix_slice(
    loom_metal_matrix_emitter_t* e, loom_value_id_t vector, int64_t first,
    iree_host_size_t count, loom_metal_matrix_type_t element_type,
    loom_metal_matrix_type_t type, loom_value_id_t* out_value) {
  loom_value_id_t elements[8];
  for (iree_host_size_t i = 0; i < count; ++i) {
    IREE_RETURN_IF_ERROR(loom_metal_matrix_extract(
        e, vector, first + (int64_t)i, element_type, &elements[i]));
  }
  return loom_metal_matrix_pack(e, elements, count, type, out_value);
}

static iree_status_t loom_metal_matrix_select(loom_metal_matrix_emitter_t* e,
                                              loom_value_id_t condition,
                                              loom_value_id_t true_value,
                                              loom_value_id_t false_value,
                                              loom_metal_matrix_type_t type,
                                              loom_value_id_t* out_value) {
  const loom_value_id_t operands[3] = {condition, true_value, false_value};
  return loom_metal_matrix_emit(e, METAL_AIR_CORE_DESCRIPTOR_REF_SELECT,
                                operands, 3, NULL, type, out_value);
}

static iree_status_t loom_metal_matrix_shuffle(loom_metal_matrix_emitter_t* e,
                                               loom_value_id_t value,
                                               loom_value_id_t source_lane,
                                               loom_metal_matrix_type_t type,
                                               loom_value_id_t* out_value) {
  const loom_value_id_t operands[2] = {value, source_lane};
  return loom_metal_matrix_emit(e, METAL_AIR_CORE_DESCRIPTOR_REF_SIMD_SHUFFLE,
                                operands, 2, NULL, type, out_value);
}

//===----------------------------------------------------------------------===//
// Layout table
//===----------------------------------------------------------------------===//
//
// Wave32 is the vector.mma source contract: half-wave p = L/16 of lane L owns
// accumulator rows 2e + p (element e) of column L%16 and computes them from
// its own operands, lhs lane L holding row L%16 of A_p over K and rhs lane L
// column L%16 of B_p over K. The halves need not hold equal operands.
//
// Native values are Apple 8x8 simdgroup fragments: lane l holds row r(l) and
// columns 2q(l), 2q(l) + 1. The 16x16 product is held as parity tiles so each
// 8x8x8 step reads one half's operands:
//   accumulator tile (p, j): rows 2i + p, columns 8j..8j+7, elements 4p + 2j;
//   lhs tile (p, kb): rows 2i + p of A_p, K = 8kb..8kb+7, elements 4p + 2kb;
//   rhs tile (p, kb, j): K = 8kb..8kb+7 of B_p, columns 8j..8j+7, elements
//   8p + 4kb + 2j.
// Each tile's column pair occupies two consecutive elements.
//
// A lane's four pairs are also its share of one 16x16 tensor-operation block:
// block row 8p + r and column 4q + 2j + c. Renumbering rows and columns leaves
// a product unchanged, so accumulator and rhs tiles are such blocks as they
// stand. K has to be numbered alike in both operands, so with tensor operations
// the lhs holds K = 4q + s at element 4p + s.

typedef struct loom_metal_matrix_layout_t {
  // Lane bit holding bit i of the native fragment row r(l).
  uint8_t row_bits[3];
  // Lane bit holding bit i of the native column pair q(l).
  uint8_t pair_bits[2];
  // Lane bit selecting the wave32 half-wave.
  uint8_t half_bit;
} loom_metal_matrix_layout_t;

static const loom_metal_matrix_layout_t kMetalMatrixLayout = {
    .row_bits = {1, 2, 4},
    .pair_bits = {0, 3},
    .half_bit = 4,
};

static int64_t loom_metal_matrix_accumulator_element(int64_t p, int64_t j) {
  return 4 * p + 2 * j;
}

static int64_t loom_metal_matrix_lhs_element(int64_t p, int64_t kb) {
  return 4 * p + 2 * kb;
}

static int64_t loom_metal_matrix_rhs_element(int64_t p, int64_t kb,
                                             int64_t j) {
  return 8 * p + 4 * kb + 2 * j;
}

// sum over i of ((lane >> bits[i]) & 1) << (i + shift).
static iree_status_t loom_metal_matrix_lane_field(
    loom_metal_matrix_emitter_t* e, const uint8_t* bits, int count, int shift,
    loom_value_id_t* out_value) {
  loom_value_id_t sum = LOOM_VALUE_ID_INVALID;
  for (int i = 0; i < count; ++i) {
    loom_value_id_t bit = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(
        loom_metal_matrix_lane_bits(e, bits[i], 1, 1ll << (i + shift), &bit));
    if (sum == LOOM_VALUE_ID_INVALID) {
      sum = bit;
    } else {
      IREE_RETURN_IF_ERROR(loom_metal_matrix_add(e, sum, bit, &sum));
    }
  }
  *out_value = sum;
  return iree_ok_status();
}

// i1: lane bit |bit| is set.
static iree_status_t loom_metal_matrix_lane_bit_set(
    loom_metal_matrix_emitter_t* e, uint8_t bit, loom_value_id_t* out_value) {
  return loom_metal_matrix_lane_test(e, bit, 1, 1, out_value);
}

static iree_status_t loom_metal_matrix_xor_const(
    loom_metal_matrix_emitter_t* e, loom_value_id_t value, int64_t constant,
    loom_value_id_t* out_value) {
  return loom_metal_matrix_binary_const(e, METAL_AIR_CORE_DESCRIPTOR_REF_XOR_,
                                        value, constant,
                                        LOOM_METAL_MATRIX_TYPE_I32, out_value);
}

// values[2 * bit1 + bit0].
static iree_status_t loom_metal_matrix_select4(
    loom_metal_matrix_emitter_t* e, loom_value_id_t bit0, loom_value_id_t bit1,
    const loom_value_id_t values[4], loom_metal_matrix_type_t type,
    loom_value_id_t* out_value) {
  loom_value_id_t low = LOOM_VALUE_ID_INVALID;
  loom_value_id_t high = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_metal_matrix_select(e, bit0, values[1], values[0], type, &low));
  IREE_RETURN_IF_ERROR(
      loom_metal_matrix_select(e, bit0, values[3], values[2], type, &high));
  return loom_metal_matrix_select(e, bit1, high, low, type, out_value);
}

// Element |index| of every lane's |holder|, where index = 2 * bit1 + bit0.
static iree_status_t loom_metal_matrix_extract_dynamic4(
    loom_metal_matrix_emitter_t* e, loom_value_id_t holder, int64_t first,
    loom_value_id_t bit0, loom_value_id_t bit1, loom_metal_matrix_type_t type,
    loom_value_id_t* out_value) {
  loom_value_id_t values[4];
  for (int64_t i = 0; i < 4; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_metal_matrix_extract(e, holder, first + i, type, &values[i]));
  }
  return loom_metal_matrix_select4(e, bit0, bit1, values, type, out_value);
}

// Lane-dependent holder choice shared by the column gathers: holder
// |holders[parity ^ flip]| where parity is the lane's half-wave.
static iree_status_t loom_metal_matrix_half_holders(
    loom_metal_matrix_emitter_t* e, const loom_value_id_t holders[2],
    loom_metal_matrix_type_t type, loom_value_id_t out_holders[2]) {
  loom_value_id_t high = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_metal_matrix_lane_bit_set(e, kMetalMatrixLayout.half_bit, &high));
  IREE_RETURN_IF_ERROR(loom_metal_matrix_select(e, high, holders[1], holders[0],
                                                type, &out_holders[0]));
  return loom_metal_matrix_select(e, high, holders[0], holders[1], type,
                                  &out_holders[1]);
}

// Column gather from wave32 columns into native tiles. Native lane l needs,
// for each of the eight (p, j, c), column 8j + 2q(l) + c of half p, rows
// r(l) (+ 8kb for rhs). Round t = 4*t2 + 2*j + c reads half p = t2 ^ h with
// h = r(l)/4, so a source half offers holder h = p ^ t2: |holders[h]| holds
// that half's rows 4h..4h+3 in elements 0..3 (and rows 8 + 4h.. in 4..7 for
// rhs). Eight shuffles of |shuffle_type|.
static iree_status_t loom_metal_matrix_gather_columns(
    loom_metal_matrix_emitter_t* e, const loom_value_id_t holders[2],
    loom_metal_matrix_type_t shuffle_type, loom_metal_matrix_type_t holder_type,
    loom_metal_matrix_type_t scalar_type, int holder_groups,
    loom_value_id_t out_values[2][8]) {
  loom_value_id_t offered[2];
  IREE_RETURN_IF_ERROR(
      loom_metal_matrix_half_holders(e, holders, shuffle_type, offered));
  loom_value_id_t columns = LOOM_VALUE_ID_INVALID;
  loom_value_id_t half16 = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_matrix_lane_field(
      e, kMetalMatrixLayout.pair_bits, 2, 1, &columns));
  IREE_RETURN_IF_ERROR(loom_metal_matrix_lane_field(
      e, &kMetalMatrixLayout.row_bits[2], 1, 4, &half16));
  loom_value_id_t bases[2];
  IREE_RETURN_IF_ERROR(loom_metal_matrix_add(e, columns, half16, &bases[0]));
  IREE_RETURN_IF_ERROR(loom_metal_matrix_xor_const(e, bases[0], 16, &bases[1]));
  loom_value_id_t row_bit0 = LOOM_VALUE_ID_INVALID;
  loom_value_id_t row_bit1 = LOOM_VALUE_ID_INVALID;
  loom_value_id_t high_rows = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_matrix_lane_bit_set(
      e, kMetalMatrixLayout.row_bits[0], &row_bit0));
  IREE_RETURN_IF_ERROR(loom_metal_matrix_lane_bit_set(
      e, kMetalMatrixLayout.row_bits[1], &row_bit1));
  IREE_RETURN_IF_ERROR(loom_metal_matrix_lane_bit_set(
      e, kMetalMatrixLayout.row_bits[2], &high_rows));
  loom_value_id_t rounds[2][8];
  for (int64_t t = 0; t < 8; ++t) {
    loom_value_id_t source = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_metal_matrix_add_const(
        e, bases[t >> 2], 8 * ((t >> 1) & 1) + (t & 1), &source));
    loom_value_id_t got = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_metal_matrix_shuffle(e, offered[t >> 2], source,
                                                   shuffle_type, &got));
    if (holder_type != shuffle_type) {
      IREE_RETURN_IF_ERROR(loom_metal_matrix_emit(
          e, METAL_AIR_CORE_DESCRIPTOR_REF_BITCAST, &got, 1, NULL, holder_type,
          &got));
    }
    for (int g = 0; g < holder_groups; ++g) {
      IREE_RETURN_IF_ERROR(loom_metal_matrix_extract_dynamic4(
          e, got, 4 * g, row_bit0, row_bit1, scalar_type, &rounds[g][t]));
    }
  }
  // Round t carries (p = t2 ^ h, j, c); index the result by p.
  for (int g = 0; g < holder_groups; ++g) {
    for (int64_t t = 0; t < 8; ++t) {
      IREE_RETURN_IF_ERROR(loom_metal_matrix_select(
          e, high_rows, rounds[g][t ^ 4], rounds[g][t], scalar_type,
          &out_values[g][t]));
    }
  }
  return iree_ok_status();
}

// Element types of an lhs or rhs source: f16 or bf16. Conversions move
// 16-bit elements in pairs, so both share one layout and one conversion.
typedef struct loom_metal_matrix_source_types_t {
  loom_metal_matrix_type_t scalar;
  loom_metal_matrix_type_t pair;
  loom_metal_matrix_type_t quad;
  loom_metal_matrix_type_t octet;
  loom_metal_matrix_type_t sixteen;
} loom_metal_matrix_source_types_t;

static const loom_metal_matrix_source_types_t kMetalMatrixSourceF16Types = {
    .scalar = LOOM_METAL_MATRIX_TYPE_F16,
    .pair = LOOM_METAL_MATRIX_TYPE_F16X2,
    .quad = LOOM_METAL_MATRIX_TYPE_F16X4,
    .octet = LOOM_METAL_MATRIX_TYPE_F16X8,
    .sixteen = LOOM_METAL_MATRIX_TYPE_F16X16,
};
static const loom_metal_matrix_source_types_t kMetalMatrixSourceBF16Types = {
    .scalar = LOOM_METAL_MATRIX_TYPE_BF16,
    .pair = LOOM_METAL_MATRIX_TYPE_BF16X2,
    .quad = LOOM_METAL_MATRIX_TYPE_BF16X4,
    .octet = LOOM_METAL_MATRIX_TYPE_BF16X8,
    .sixteen = LOOM_METAL_MATRIX_TYPE_BF16X16,
};

// Returns the source element types of lhs or rhs element type |element|.
static loom_metal_matrix_source_types_t loom_metal_matrix_source_types(
    loom_scalar_type_t element) {
  return element == LOOM_SCALAR_TYPE_BF16 ? kMetalMatrixSourceBF16Types
                                          : kMetalMatrixSourceF16Types;
}

// Holder u of a wave32 lhs offers K = 8kb + 2u + c at element 2kb + c, or with
// tensor operations K = 4u + s at element s.
static iree_status_t loom_metal_matrix_lhs_holders(
    loom_metal_matrix_emitter_t* e, loom_metal_matrix_source_types_t types,
    loom_value_id_t wave32, loom_value_id_t holders[4]) {
  loom_value_id_t elements[16];
  for (int64_t k = 0; k < 16; ++k) {
    IREE_RETURN_IF_ERROR(
        loom_metal_matrix_extract(e, wave32, k, types.scalar, &elements[k]));
  }
  for (int64_t u = 0; u < 4; ++u) {
    loom_value_id_t values[4];
    for (int64_t kb = 0; kb < 2; ++kb) {
      for (int64_t c = 0; c < 2; ++c) {
        values[2 * kb + c] = elements[e->has_tensor_ops ? 4 * u + 2 * kb + c
                                                        : 8 * kb + 2 * u + c];
      }
    }
    IREE_RETURN_IF_ERROR(
        loom_metal_matrix_pack(e, values, 4, types.quad, &holders[u]));
  }
  return iree_ok_status();
}

// lhs held alike by every lane: every row of A_0 and A_1 is the lane's own
// vector, so native lane l selects holder q(l) for both halves. No shuffles.
static iree_status_t loom_metal_matrix_convert_uniform_lhs(
    loom_metal_matrix_emitter_t* e, loom_metal_matrix_source_types_t types,
    loom_value_id_t wave32, loom_value_id_t* out_native) {
  loom_value_id_t holders[4];
  IREE_RETURN_IF_ERROR(
      loom_metal_matrix_lhs_holders(e, types, wave32, holders));
  loom_value_id_t pair_bit0 = LOOM_VALUE_ID_INVALID;
  loom_value_id_t pair_bit1 = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_matrix_lane_bit_set(
      e, kMetalMatrixLayout.pair_bits[0], &pair_bit0));
  IREE_RETURN_IF_ERROR(loom_metal_matrix_lane_bit_set(
      e, kMetalMatrixLayout.pair_bits[1], &pair_bit1));
  loom_value_id_t tile_pair = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_matrix_select4(e, pair_bit0, pair_bit1,
                                                 holders, types.quad,
                                                 &tile_pair));
  loom_value_id_t native[8];
  for (int64_t p = 0; p < 2; ++p) {
    for (int64_t kb = 0; kb < 2; ++kb) {
      for (int64_t c = 0; c < 2; ++c) {
        IREE_RETURN_IF_ERROR(loom_metal_matrix_extract(
            e, tile_pair, 2 * kb + c, types.scalar,
            &native[loom_metal_matrix_lhs_element(p, kb) + c]));
      }
    }
  }
  return loom_metal_matrix_pack(e, native, 8, types.octet, out_native);
}

// lhs: native lane l needs K = 8kb + 2q + c of row 2r + p of A_p, held by
// wave32 lane 16p + 2r + p. Round t reads half 0 when q == t and half 1 when
// q == t ^ 2, so a source of half p offers holder t ^ 2p. Four shuffles.
static iree_status_t loom_metal_matrix_convert_lhs(
    loom_metal_matrix_emitter_t* e, loom_metal_matrix_source_types_t types,
    loom_value_id_t wave32, loom_value_id_t* out_native) {
  loom_value_id_t holders[4];
  IREE_RETURN_IF_ERROR(
      loom_metal_matrix_lhs_holders(e, types, wave32, holders));
  loom_value_id_t high_half = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_metal_matrix_lane_bit_set(e, kMetalMatrixLayout.half_bit, &high_half));
  loom_value_id_t rows = LOOM_VALUE_ID_INVALID;
  loom_value_id_t pair_high = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_metal_matrix_lane_field(e, kMetalMatrixLayout.row_bits, 3, 1, &rows));
  IREE_RETURN_IF_ERROR(loom_metal_matrix_lane_bits(
      e, kMetalMatrixLayout.pair_bits[1], 1, 17, &pair_high));
  // Source 2r + 17 * (q1 ^ t1): half 0 row 2r, or half 1 row 2r + 1.
  loom_value_id_t sources[2];
  IREE_RETURN_IF_ERROR(loom_metal_matrix_add(e, rows, pair_high, &sources[0]));
  IREE_RETURN_IF_ERROR(loom_metal_matrix_xor_const(e, pair_high, 17, &sources[1]));
  IREE_RETURN_IF_ERROR(loom_metal_matrix_add(e, rows, sources[1], &sources[1]));
  loom_value_id_t rounds[4];
  for (int64_t t = 0; t < 4; ++t) {
    loom_value_id_t offered = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_metal_matrix_select(
        e, high_half, holders[t ^ 2], holders[t], types.quad, &offered));
    IREE_RETURN_IF_ERROR(loom_metal_matrix_shuffle(
        e, offered, sources[t >> 1], types.quad, &rounds[t]));
  }
  loom_value_id_t pair_bit0 = LOOM_VALUE_ID_INVALID;
  loom_value_id_t pair_bit1 = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_matrix_lane_bit_set(
      e, kMetalMatrixLayout.pair_bits[0], &pair_bit0));
  IREE_RETURN_IF_ERROR(loom_metal_matrix_lane_bit_set(
      e, kMetalMatrixLayout.pair_bits[1], &pair_bit1));
  loom_value_id_t native[8];
  for (int64_t p = 0; p < 2; ++p) {
    const loom_value_id_t ordered[4] = {
        rounds[0 ^ (2 * p)], rounds[1 ^ (2 * p)],
        rounds[2 ^ (2 * p)], rounds[3 ^ (2 * p)],
    };
    loom_value_id_t tile_pair = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_metal_matrix_select4(
        e, pair_bit0, pair_bit1, ordered, types.quad, &tile_pair));
    for (int64_t kb = 0; kb < 2; ++kb) {
      for (int64_t c = 0; c < 2; ++c) {
        IREE_RETURN_IF_ERROR(loom_metal_matrix_extract(
            e, tile_pair, 2 * kb + c, types.scalar,
            &native[loom_metal_matrix_lhs_element(p, kb) + c]));
      }
    }
  }
  return loom_metal_matrix_pack(e, native, 8, types.octet, out_native);
}

// rhs: native lane l needs K = 8kb + r of column 8j + 2q + c of B_p. Holder
// h of a source offers K = 8kb + 4h + s at element 4kb + s, shuffled as four
// 32-bit words. Eight shuffles.
static iree_status_t loom_metal_matrix_convert_rhs(
    loom_metal_matrix_emitter_t* e, loom_metal_matrix_source_types_t types,
    loom_value_id_t wave32, loom_value_id_t* out_native) {
  loom_value_id_t elements[16];
  for (int64_t k = 0; k < 16; ++k) {
    IREE_RETURN_IF_ERROR(
        loom_metal_matrix_extract(e, wave32, k, types.scalar, &elements[k]));
  }
  loom_value_id_t holders[2];
  for (int64_t h = 0; h < 2; ++h) {
    loom_value_id_t values[8];
    for (int64_t kb = 0; kb < 2; ++kb) {
      for (int64_t s = 0; s < 4; ++s) {
        values[4 * kb + s] = elements[8 * kb + 4 * h + s];
      }
    }
    IREE_RETURN_IF_ERROR(
        loom_metal_matrix_pack(e, values, 8, types.octet, &holders[h]));
    IREE_RETURN_IF_ERROR(loom_metal_matrix_emit(
        e, METAL_AIR_CORE_DESCRIPTOR_REF_BITCAST, &holders[h], 1, NULL,
        LOOM_METAL_MATRIX_TYPE_I32X4, &holders[h]));
  }
  loom_value_id_t values[2][8];
  IREE_RETURN_IF_ERROR(loom_metal_matrix_gather_columns(
      e, holders, LOOM_METAL_MATRIX_TYPE_I32X4, types.octet, types.scalar, 2,
      values));
  loom_value_id_t native[16];
  for (int64_t kb = 0; kb < 2; ++kb) {
    for (int64_t p = 0; p < 2; ++p) {
      for (int64_t j = 0; j < 2; ++j) {
        for (int64_t c = 0; c < 2; ++c) {
          native[loom_metal_matrix_rhs_element(p, kb, j) + c] =
              values[kb][4 * p + 2 * j + c];
        }
      }
    }
  }
  return loom_metal_matrix_pack(e, native, 16, types.sixteen, out_native);
}

// Element types of an accumulator-layout value: the f32 products and their
// f16 truncations share one layout and one conversion.
typedef struct loom_metal_matrix_accumulator_types_t {
  loom_metal_matrix_type_t scalar;
  loom_metal_matrix_type_t quad;
  loom_metal_matrix_type_t vector;
} loom_metal_matrix_accumulator_types_t;

static const loom_metal_matrix_accumulator_types_t
    kMetalMatrixAccumulatorF32Types = {
        .scalar = LOOM_METAL_MATRIX_TYPE_F32,
        .quad = LOOM_METAL_MATRIX_TYPE_F32X4,
        .vector = LOOM_METAL_MATRIX_TYPE_F32X8,
};
static const loom_metal_matrix_accumulator_types_t
    kMetalMatrixAccumulatorF16Types = {
        .scalar = LOOM_METAL_MATRIX_TYPE_F16,
        .quad = LOOM_METAL_MATRIX_TYPE_F16X4,
        .vector = LOOM_METAL_MATRIX_TYPE_F16X8,
};

// Returns the element type of source value |value_id|.
static loom_scalar_type_t loom_metal_matrix_value_element(
    loom_low_lower_context_t* context, loom_value_id_t value_id) {
  return loom_type_element_type(
      loom_module_value_type(loom_low_lower_context_module(context), value_id));
}

// Accumulator to native: tile (p, j) needs row 2r + p of column 8j + 2q + c,
// wave32 element r of lane 16p + 8j + 2q + c. Holder h offers elements
// 4h..4h+3. Eight shuffles.
static iree_status_t loom_metal_matrix_convert_accumulator_to_native(
    loom_metal_matrix_emitter_t* e, loom_metal_matrix_accumulator_types_t types,
    loom_value_id_t wave32, loom_value_id_t* out_native) {
  loom_value_id_t holders[2];
  for (int64_t h = 0; h < 2; ++h) {
    IREE_RETURN_IF_ERROR(loom_metal_matrix_slice(
        e, wave32, 4 * h, 4, types.scalar, types.quad, &holders[h]));
  }
  loom_value_id_t values[2][8];
  IREE_RETURN_IF_ERROR(loom_metal_matrix_gather_columns(
      e, holders, types.quad, types.quad, types.scalar, 1, values));
  loom_value_id_t native[8];
  for (int64_t p = 0; p < 2; ++p) {
    for (int64_t j = 0; j < 2; ++j) {
      for (int64_t c = 0; c < 2; ++c) {
        native[loom_metal_matrix_accumulator_element(p, j) + c] =
            values[0][4 * p + 2 * j + c];
      }
    }
  }
  return loom_metal_matrix_pack(e, native, 8, types.vector, out_native);
}

// Accumulator to wave32: lane L = 16p + 8j + 2q + c needs element r of tile
// (p, j) column 2q + c for every r, held by the native lane with row r and
// pair q. Round t reads row r = t ^ 4p, so a source with row half h offers
// tile half h ^ t2. Eight shuffles.
static iree_status_t loom_metal_matrix_convert_accumulator_to_wave32(
    loom_metal_matrix_emitter_t* e, loom_metal_matrix_accumulator_types_t types,
    loom_value_id_t native, loom_value_id_t* out_wave32) {
  loom_value_id_t holders[2];
  for (int64_t p = 0; p < 2; ++p) {
    IREE_RETURN_IF_ERROR(loom_metal_matrix_slice(
        e, native, loom_metal_matrix_accumulator_element(p, 0), 4,
        types.scalar, types.quad, &holders[p]));
  }
  loom_value_id_t high_rows = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_matrix_lane_bit_set(
      e, kMetalMatrixLayout.row_bits[2], &high_rows));
  loom_value_id_t offered[2];
  IREE_RETURN_IF_ERROR(loom_metal_matrix_select(
      e, high_rows, holders[1], holders[0], types.quad, &offered[0]));
  IREE_RETURN_IF_ERROR(loom_metal_matrix_select(
      e, high_rows, holders[0], holders[1], types.quad, &offered[1]));
  // Wave32 lane bits: c = bit 0, q = bits 1..2, j = bit 3, p = bit 4.
  static const uint8_t kWave32PairBits[2] = {1, 2};
  loom_value_id_t pair = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_matrix_lane_bits(e, kWave32PairBits[0], 1,
                                                   1ll << kMetalMatrixLayout
                                                              .pair_bits[0],
                                                   &pair));
  loom_value_id_t pair_high = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_matrix_lane_bits(
      e, kWave32PairBits[1], 1, 1ll << kMetalMatrixLayout.pair_bits[1],
      &pair_high));
  IREE_RETURN_IF_ERROR(loom_metal_matrix_add(e, pair, pair_high, &pair));
  loom_value_id_t half_row = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_matrix_lane_bits(
      e, kMetalMatrixLayout.half_bit, 1, 1ll << kMetalMatrixLayout.row_bits[2],
      &half_row));
  loom_value_id_t bases[2];
  IREE_RETURN_IF_ERROR(loom_metal_matrix_add(e, pair, half_row, &bases[0]));
  IREE_RETURN_IF_ERROR(loom_metal_matrix_xor_const(
      e, bases[0], 1ll << kMetalMatrixLayout.row_bits[2], &bases[1]));
  loom_value_id_t column_bit = LOOM_VALUE_ID_INVALID;
  loom_value_id_t tile_bit = LOOM_VALUE_ID_INVALID;
  loom_value_id_t high_half = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_matrix_lane_bit_set(e, 0, &column_bit));
  IREE_RETURN_IF_ERROR(loom_metal_matrix_lane_bit_set(e, 3, &tile_bit));
  IREE_RETURN_IF_ERROR(
      loom_metal_matrix_lane_bit_set(e, kMetalMatrixLayout.half_bit, &high_half));
  loom_value_id_t rounds[8];
  for (int64_t t = 0; t < 8; ++t) {
    loom_value_id_t source = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_metal_matrix_add_const(
        e, bases[t >> 2],
        ((t & 1) << kMetalMatrixLayout.row_bits[0]) +
            (((t >> 1) & 1) << kMetalMatrixLayout.row_bits[1]),
        &source));
    loom_value_id_t got = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_metal_matrix_shuffle(e, offered[t >> 2], source,
                                                   types.quad, &got));
    IREE_RETURN_IF_ERROR(loom_metal_matrix_extract_dynamic4(
        e, got, 0, column_bit, tile_bit, types.scalar, &rounds[t]));
  }
  // Round t carries row t ^ 4p.
  loom_value_id_t wave32[8];
  for (int64_t r = 0; r < 8; ++r) {
    IREE_RETURN_IF_ERROR(loom_metal_matrix_select(
        e, high_half, rounds[r ^ 4], rounds[r], types.scalar, &wave32[r]));
  }
  return loom_metal_matrix_pack(e, wave32, 8, types.vector, out_wave32);
}

//===----------------------------------------------------------------------===//
// Plans
//===----------------------------------------------------------------------===//

enum {
  LOOM_METAL_MATRIX_PLAN_WAVE32_MMA = 0x4d4d,
  LOOM_METAL_MATRIX_PLAN_NATIVE_EXTRACT = 0x4d45,
  LOOM_METAL_MATRIX_PLAN_NATIVE_PAYLOAD = 0x4d50,
  LOOM_METAL_MATRIX_PLAN_NATIVE_SPLAT = 0x4d53,
};

//===----------------------------------------------------------------------===//
// lhs rows from memory
//===----------------------------------------------------------------------===//

static const loom_op_t* loom_metal_matrix_def_op(const loom_module_t* module,
                                                 loom_value_id_t value_id) {
  const loom_value_t* value = loom_module_value(module, value_id);
  return loom_value_is_block_arg(value) ? NULL : loom_value_def_op(value);
}

static bool loom_metal_matrix_is_index_constant(const loom_module_t* module,
                                                loom_value_id_t value_id,
                                                int64_t expected) {
  const loom_op_t* def = loom_metal_matrix_def_op(module, value_id);
  if (!def || !loom_index_constant_isa(def)) {
    return false;
  }
  const loom_attribute_t attr = loom_index_constant_value(def);
  return attr.kind == LOOM_ATTR_I64 && attr.i64 == expected;
}

// Returns whether |value_id| is the SIMD-group lane id, possibly assumed.
static bool loom_metal_matrix_is_lane_id(const loom_module_t* module,
                                         loom_value_id_t value_id) {
  const loom_op_t* def = loom_metal_matrix_def_op(module, value_id);
  if (def && loom_index_assume_isa(def)) {
    const loom_value_slice_t values = loom_index_assume_values(def);
    const loom_value_slice_t results = loom_index_assume_results(def);
    for (iree_host_size_t i = 0; i < results.count; ++i) {
      if (loom_value_slice_get(results, i) == value_id) {
        def = loom_metal_matrix_def_op(module, loom_value_slice_get(values, i));
        break;
      }
    }
  }
  return def && loom_kernel_subgroup_lane_id_isa(def);
}

// Returns whether |value_id| is lane % 16 (or lane & 15).
static bool loom_metal_matrix_is_lane_column(const loom_module_t* module,
                                             loom_value_id_t value_id) {
  const loom_op_t* def = loom_metal_matrix_def_op(module, value_id);
  if (!def) {
    return false;
  }
  if (loom_index_rem_isa(def)) {
    return loom_metal_matrix_is_lane_id(module, loom_index_rem_lhs(def)) &&
           loom_metal_matrix_is_index_constant(module, loom_index_rem_rhs(def),
                                               16);
  }
  if (loom_index_andi_isa(def)) {
    return loom_metal_matrix_is_lane_id(module, loom_index_andi_lhs(def)) &&
           loom_metal_matrix_is_index_constant(module, loom_index_andi_rhs(def),
                                               15);
  }
  return false;
}

static bool loom_metal_matrix_is_subgroup_uniform(
    loom_low_lower_context_t* context, loom_value_id_t value_id) {
  const loom_value_fact_table_t* fact_table =
      loom_low_lower_context_fact_table(context);
  return fact_table != NULL &&
         loom_value_facts_is_subgroup_uniform(
             loom_value_fact_table_lookup(fact_table, value_id));
}

// Returns whether |row| is lane % 16 itself (origin 0) or u + lane % 16 with u
// equal in every lane (index.add, or index.madd of two uniform factors).
static bool loom_metal_matrix_is_lane_row(loom_low_lower_context_t* context,
                                          loom_value_id_t row) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  if (loom_metal_matrix_is_lane_column(module, row)) {
    return true;
  }
  const loom_op_t* add = loom_metal_matrix_def_op(module, row);
  if (add && loom_index_madd_isa(add)) {
    return loom_metal_matrix_is_lane_column(module, loom_index_madd_c(add)) &&
           loom_metal_matrix_is_subgroup_uniform(context,
                                                 loom_index_madd_a(add)) &&
           loom_metal_matrix_is_subgroup_uniform(context,
                                                 loom_index_madd_b(add));
  }
  if (!add || !loom_index_add_isa(add)) {
    return false;
  }
  const loom_value_id_t lhs = loom_index_add_lhs(add);
  const loom_value_id_t rhs = loom_index_add_rhs(add);
  const bool lhs_is_column = loom_metal_matrix_is_lane_column(module, lhs);
  return (lhs_is_column || loom_metal_matrix_is_lane_column(module, rhs)) &&
         loom_metal_matrix_is_subgroup_uniform(context,
                                               lhs_is_column ? rhs : lhs);
}

// Returns whether |lhs| * |rhs| is a lane row (loom_metal_matrix_is_lane_row)
// times a constant R > 0. Writes R to |out_row_elements|.
static bool loom_metal_matrix_is_lane_row_product(
    loom_low_lower_context_t* context, loom_value_id_t lhs, loom_value_id_t rhs,
    int64_t* out_row_elements) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  for (int i = 0; i < 2; ++i) {
    const loom_value_id_t row = i == 0 ? lhs : rhs;
    const loom_op_t* constant =
        loom_metal_matrix_def_op(module, i == 0 ? rhs : lhs);
    if (!constant || !loom_index_constant_isa(constant)) {
      continue;
    }
    const loom_attribute_t attr = loom_index_constant_value(constant);
    if (attr.kind == LOOM_ATTR_I64 && attr.i64 > 0 &&
        loom_metal_matrix_is_lane_row(context, row)) {
      *out_row_elements = attr.i64;
      return true;
    }
  }
  return false;
}

// Returns whether linear |index| is row * R or row * R + c for a lane row
// (loom_metal_matrix_is_lane_row), a constant R > 0 and c equal in every lane,
// spelled with index.mul, index.shli, index.madd or index.add. Writes R to
// |out_row_elements|.
static bool loom_metal_matrix_is_lane_row_offset(
    loom_low_lower_context_t* context, loom_value_id_t index,
    int64_t* out_row_elements) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  const loom_op_t* def = loom_metal_matrix_def_op(module, index);
  if (!def) {
    return false;
  }
  if (loom_index_add_isa(def)) {
    const loom_value_id_t lhs = loom_index_add_lhs(def);
    const loom_value_id_t rhs = loom_index_add_rhs(def);
    if (loom_metal_matrix_is_subgroup_uniform(context, rhs) &&
        loom_metal_matrix_is_lane_row_offset(context, lhs, out_row_elements)) {
      return true;
    }
    return loom_metal_matrix_is_subgroup_uniform(context, lhs) &&
           loom_metal_matrix_is_lane_row_offset(context, rhs,
                                                out_row_elements);
  }
  if (loom_index_madd_isa(def)) {
    return loom_metal_matrix_is_subgroup_uniform(context,
                                                 loom_index_madd_c(def)) &&
           loom_metal_matrix_is_lane_row_product(
               context, loom_index_madd_a(def), loom_index_madd_b(def),
               out_row_elements);
  }
  if (loom_index_mul_isa(def)) {
    return loom_metal_matrix_is_lane_row_product(
        context, loom_index_mul_lhs(def), loom_index_mul_rhs(def),
        out_row_elements);
  }
  if (loom_index_shli_isa(def)) {
    const loom_op_t* constant =
        loom_metal_matrix_def_op(module, loom_index_shli_rhs(def));
    if (!constant || !loom_index_constant_isa(constant)) {
      return false;
    }
    const loom_attribute_t attr = loom_index_constant_value(constant);
    if (attr.kind != LOOM_ATTR_I64 || attr.i64 < 0 || attr.i64 > 30 ||
        !loom_metal_matrix_is_lane_row(context, loom_index_shli_lhs(def))) {
      return false;
    }
    *out_row_elements = INT64_C(1) << attr.i64;
    return true;
  }
  return false;
}

// Where a view's origin lies across the SIMD-group lanes.
typedef enum loom_metal_matrix_view_origin_e {
  // Equal in every lane.
  LOOM_METAL_MATRIX_VIEW_ORIGIN_UNIFORM = 0,
  // A uniform base plus (u + lane % 16) * B bytes.
  LOOM_METAL_MATRIX_VIEW_ORIGIN_LANE_ROWS = 1,
  LOOM_METAL_MATRIX_VIEW_ORIGIN_OTHER = 2,
} loom_metal_matrix_view_origin_t;

// Classifies the origin of |view|. For LANE_ROWS writes B / |element_bytes|
// to |out_row_elements|.
static loom_metal_matrix_view_origin_t loom_metal_matrix_view_origin(
    loom_low_lower_context_t* context, loom_value_id_t view,
    int64_t element_bytes, int64_t* out_row_elements) {
  if (loom_metal_matrix_is_subgroup_uniform(context, view)) {
    return LOOM_METAL_MATRIX_VIEW_ORIGIN_UNIFORM;
  }
  const loom_module_t* module = loom_low_lower_context_module(context);
  const loom_op_t* def = loom_metal_matrix_def_op(module, view);
  if (!def || !loom_buffer_view_isa(def) ||
      !loom_metal_matrix_is_subgroup_uniform(context,
                                             loom_buffer_view_buffer(def))) {
    return LOOM_METAL_MATRIX_VIEW_ORIGIN_OTHER;
  }
  const loom_value_id_t offset = loom_buffer_view_byte_offset(def);
  if (loom_metal_matrix_is_subgroup_uniform(context, offset)) {
    return LOOM_METAL_MATRIX_VIEW_ORIGIN_UNIFORM;
  }
  const loom_op_t* scale = loom_metal_matrix_def_op(module, offset);
  if (!scale || !loom_index_scale_isa(scale) ||
      !loom_metal_matrix_is_lane_row(context, loom_index_scale_index(scale))) {
    return LOOM_METAL_MATRIX_VIEW_ORIGIN_OTHER;
  }
  const loom_op_t* stride =
      loom_metal_matrix_def_op(module, loom_index_scale_stride(scale));
  if (!stride || !loom_index_constant_isa(stride)) {
    return LOOM_METAL_MATRIX_VIEW_ORIGIN_OTHER;
  }
  const loom_attribute_t bytes = loom_index_constant_value(stride);
  if (bytes.kind != LOOM_ATTR_I64 || bytes.i64 <= 0 ||
      bytes.i64 % element_bytes != 0) {
    return LOOM_METAL_MATRIX_VIEW_ORIGIN_OTHER;
  }
  *out_row_elements = bytes.i64 / element_bytes;
  return LOOM_METAL_MATRIX_VIEW_ORIGIN_LANE_ROWS;
}

// Returns whether wave32 |value_id| is vector.fragment<|role|> of a load of
// sixteen 16-bit elements from row u + lane % 16, column c of a row-major
// view with a static row length R, u and c equal in every lane. The lane row
// is either in the load indices of a view with a uniform origin
// (vector.load %view[%row, %c] of a rank-2 view, or vector.load
// %view[%row * R + %c] of a linearized one) or in the view origin
// (buffer.view %b[%row * 2R bytes]) with uniform indices. Each lane then holds
// row u + lane % 16 of one 16x16 tile at a lane address, and every native
// tile lies at a lane-only displacement from it. Writes R to
// |out_row_elements|.
static bool loom_metal_matrix_operand_rows(loom_low_lower_context_t* context,
                                           loom_value_id_t value_id,
                                           loom_vector_role_t role,
                                           int64_t* out_row_elements) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  const loom_op_t* fragment = loom_metal_matrix_def_op(module, value_id);
  if (!fragment || !loom_vector_fragment_isa(fragment) ||
      loom_vector_fragment_role(fragment) != role ||
      loom_vector_fragment_params(fragment).count != 0) {
    return false;
  }
  const loom_op_t* load =
      loom_metal_matrix_def_op(module, loom_vector_fragment_data(fragment));
  if (!load || !loom_vector_load_isa(load) ||
      loom_vector_load_memory_flags(load) != 0) {
    return false;
  }
  const loom_type_t result_type =
      loom_module_value_type(module, loom_vector_load_result(load));
  const loom_value_id_t view = loom_vector_load_view(load);
  const loom_type_t view_type = loom_module_value_type(module, view);
  uint64_t count = 0;
  if (!loom_type_static_element_count(result_type, &count) || count != 16 ||
      loom_type_has_encoding(view_type) ||
      loom_type_element_type(view_type) !=
          loom_type_element_type(result_type)) {
    return false;
  }
  const int64_t element_bytes = 2;
  int64_t origin_row_elements = 0;
  const loom_metal_matrix_view_origin_t origin = loom_metal_matrix_view_origin(
      context, view, element_bytes, &origin_row_elements);
  if (origin == LOOM_METAL_MATRIX_VIEW_ORIGIN_OTHER) {
    return false;
  }
  // Index of each dimension: static, or the next dynamic index.
  const int64_t rank = loom_type_rank(view_type);
  const loom_value_slice_t indices = loom_vector_load_indices(load);
  const loom_i64_array_t static_indices =
      loom_attr_as_i64_array(loom_vector_load_static_indices(load));
  if (rank < 1 || rank > 2 ||
      (static_indices.count != 0 && static_indices.count != (uint64_t)rank)) {
    return false;
  }
  loom_value_id_t dims[2] = {LOOM_VALUE_ID_INVALID, LOOM_VALUE_ID_INVALID};
  iree_host_size_t next = 0;
  for (int64_t d = 0; d < rank; ++d) {
    if (static_indices.count != 0 && static_indices.values[d] != INT64_MIN) {
      continue;
    }
    if (next >= indices.count) {
      return false;
    }
    dims[d] = loom_value_slice_get(indices, next++);
  }
  if (next != indices.count) {
    return false;
  }
  bool uniform[2] = {true, true};
  for (int64_t d = 0; d < rank; ++d) {
    uniform[d] = dims[d] == LOOM_VALUE_ID_INVALID ||
                 loom_metal_matrix_is_subgroup_uniform(context, dims[d]);
  }
  if (origin == LOOM_METAL_MATRIX_VIEW_ORIGIN_LANE_ROWS) {
    if (!uniform[0] || !uniform[1]) {
      return false;
    }
    *out_row_elements = origin_row_elements;
    return true;
  }
  if (rank == 1) {
    return dims[0] != LOOM_VALUE_ID_INVALID &&
           loom_metal_matrix_is_lane_row_offset(context, dims[0],
                                                out_row_elements);
  }
  if (loom_type_dim_is_dynamic_at(view_type, 1) || !uniform[1] ||
      dims[0] == LOOM_VALUE_ID_INVALID ||
      !loom_metal_matrix_is_lane_row(context, dims[0])) {
    return false;
  }
  *out_row_elements = loom_type_dim_static_size_at(view_type, 1);
  return true;
}

// Returns whether lanes L and L + 16 load the same elements: |view| is equal in
// every lane and each of |indices| is too, or is a lane row.
static bool loom_metal_matrix_access_is_replicated(
    loom_low_lower_context_t* context, loom_value_id_t view,
    loom_value_slice_t indices) {
  if (!loom_metal_matrix_is_subgroup_uniform(context, view)) {
    return false;
  }
  for (iree_host_size_t i = 0; i < indices.count; ++i) {
    const loom_value_id_t index = loom_value_slice_get(indices, i);
    if (!loom_metal_matrix_is_subgroup_uniform(context, index) &&
        !loom_metal_matrix_is_lane_row(context, index)) {
      return false;
    }
  }
  return true;
}

// Returns whether both half-waves hold the same wave32 rhs |value_id|: a
// vector.fragment of elements that lanes L and L + 16 load alike.
static bool loom_metal_matrix_rhs_is_replicated(
    loom_low_lower_context_t* context, loom_value_id_t value_id) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  const loom_op_t* fragment = loom_metal_matrix_def_op(module, value_id);
  if (!fragment || !loom_vector_fragment_isa(fragment)) {
    return false;
  }
  const loom_op_t* data =
      loom_metal_matrix_def_op(module, loom_vector_fragment_data(fragment));
  if (!data) {
    return false;
  }
  if (loom_vector_load_isa(data)) {
    return loom_vector_load_memory_flags(data) == 0 &&
           loom_metal_matrix_access_is_replicated(
               context, loom_vector_load_view(data),
               loom_vector_load_indices(data));
  }
  if (!loom_vector_from_elements_isa(data)) {
    return false;
  }
  const loom_value_slice_t elements = loom_vector_from_elements_elements(data);
  for (iree_host_size_t i = 0; i < elements.count; ++i) {
    const loom_op_t* load =
        loom_metal_matrix_def_op(module, loom_value_slice_get(elements, i));
    if (!load || !loom_view_load_isa(load) ||
        loom_view_load_memory_flags(load) != 0 ||
        !loom_metal_matrix_access_is_replicated(
            context, loom_view_load_view(load), loom_view_load_indices(load))) {
      return false;
    }
  }
  return true;
}

// Reloads the tiles of an lhs held as rows of a row-major view. Lane L loaded
// row u + L % 16 from |row_address|; native lane l needs K = 8kb + 2q + c of
// row 2r + p, which lies (2r + p - l % 16) rows and 8kb + 2q elements away.
// With tensor operations it needs K = 4q..4q+3 instead, one load. Returns false
// in |out_reloaded| when the rows are not a plain load.
static iree_status_t loom_metal_matrix_reload_lhs_rows(
    loom_metal_matrix_emitter_t* e, loom_metal_matrix_source_types_t types,
    loom_value_id_t wave32, int64_t row_elements, loom_value_id_t* out_native,
    bool* out_reloaded) {
  *out_reloaded = false;
  const loom_module_t* low_module =
      loom_low_lower_context_builder(e->context)->module;
  const loom_op_t* load = loom_metal_matrix_def_op(low_module, wave32);
  if (!load || !loom_low_op_isa(load)) {
    return iree_ok_status();
  }
  uint16_t offset_ref = 0;
  switch (loom_low_op_descriptor(load)) {
    case METAL_AIR_CORE_DESCRIPTOR_REF_LOAD_DEVICE:
      offset_ref = METAL_AIR_CORE_DESCRIPTOR_REF_PTR_OFFSET_DEVICE;
      break;
    case METAL_AIR_CORE_DESCRIPTOR_REF_LOAD_THREADGROUP:
      offset_ref = METAL_AIR_CORE_DESCRIPTOR_REF_PTR_OFFSET_THREADGROUP;
      break;
    default:
      return iree_ok_status();
  }
  const loom_named_attr_slice_t attrs = loom_low_op_attrs(load);
  const loom_attribute_t alignment =
      loom_low_optional_immediate_attr(attrs, 0);
  if (loom_low_op_memory_flags(load) != 0 ||
      loom_low_op_operands(load).count != 1 || attrs.count != 1 ||
      alignment.kind != LOOM_ATTR_I64) {
    return iree_ok_status();
  }
  const loom_value_id_t row_address =
      loom_value_slice_get(loom_low_op_operands(load), 0);
  const int64_t element_bytes = 2;
  const int64_t row_bytes = row_elements * element_bytes;
  // A pair starts an even count of elements past a row start: pair-aligned when
  // rows are.
  int64_t pair_alignment = element_bytes;
  if (row_elements % 2 == 0 && alignment.i64 >= 2 * element_bytes) {
    pair_alignment = 2 * element_bytes;
  }
  // ((2r - l % 16) * row + 2q) * bytes, in i32; 4q with tensor operations.
  const int64_t load_elements = e->has_tensor_ops ? 4 : 2;
  loom_value_id_t rows = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_metal_matrix_lane_field(e, kMetalMatrixLayout.row_bits, 3, 1, &rows));
  loom_value_id_t lane_column = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_matrix_lane_bits(e, 0, 15, 1, &lane_column));
  loom_value_id_t row_delta = LOOM_VALUE_ID_INVALID;
  {
    const loom_value_id_t operands[2] = {rows, lane_column};
    IREE_RETURN_IF_ERROR(loom_metal_matrix_emit(
        e, METAL_AIR_CORE_DESCRIPTOR_REF_SUB, operands, 2, NULL,
        LOOM_METAL_MATRIX_TYPE_I32, &row_delta));
  }
  IREE_RETURN_IF_ERROR(loom_metal_matrix_binary_const(
      e, METAL_AIR_CORE_DESCRIPTOR_REF_MUL, row_delta, row_bytes,
      LOOM_METAL_MATRIX_TYPE_I32, &row_delta));
  loom_value_id_t pair = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_matrix_lane_field(
      e, kMetalMatrixLayout.pair_bits, 2, 0, &pair));
  IREE_RETURN_IF_ERROR(loom_metal_matrix_binary_const(
      e, METAL_AIR_CORE_DESCRIPTOR_REF_MUL, pair, load_elements * element_bytes,
      LOOM_METAL_MATRIX_TYPE_I32, &pair));
  loom_value_id_t lane_delta = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_matrix_add(e, row_delta, pair, &lane_delta));

  loom_type_t offset_type = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_low_lower_make_typed_register_type(
      e->context, METAL_AIR_CORE_REG_CLASS_ID_VALUE, 1,
      loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET), &offset_type));
  const loom_type_t address_type =
      loom_module_value_type(low_module, row_address);
  const loom_named_attr_t load_attr = {
      .name_id = attrs.entries[0].name_id,
      .value = loom_attr_i64(pair_alignment),
  };
  loom_value_id_t native[8];
  for (int64_t p = 0; p < 2; ++p) {
    for (int64_t kb = 0; kb < 4 / load_elements; ++kb) {
      loom_value_id_t delta = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(loom_metal_matrix_add_const(
          e, lane_delta, p * row_bytes + 8 * kb * element_bytes, &delta));
      const loom_low_lower_resolved_descriptor_t sext = {
          .descriptor =
              &e->descriptor_set->descriptors[METAL_AIR_CORE_DESCRIPTOR_REF_SEXT],
      };
      loom_op_t* op = NULL;
      IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
          e->context, &sext, &delta, 1, (loom_named_attr_slice_t){0},
          &offset_type, 1, NULL, 0, e->location, &op));
      const loom_value_id_t offset_operands[2] = {
          row_address, loom_value_slice_get(loom_low_op_results(op), 0)};
      const loom_low_lower_resolved_descriptor_t ptr_offset = {
          .descriptor = &e->descriptor_set->descriptors[offset_ref],
      };
      IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
          e->context, &ptr_offset, offset_operands, 2,
          (loom_named_attr_slice_t){0}, &address_type, 1, NULL, 0,
          e->location, &op));
      const loom_value_id_t address =
          loom_value_slice_get(loom_low_op_results(op), 0);
      loom_value_id_t tile_pair = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(loom_metal_matrix_emit(
          e, loom_low_op_descriptor(load), &address, 1, &load_attr,
          e->has_tensor_ops ? types.quad : types.pair, &tile_pair));
      for (int64_t c = 0; c < load_elements; ++c) {
        IREE_RETURN_IF_ERROR(loom_metal_matrix_extract(
            e, tile_pair, c, types.scalar,
            &native[loom_metal_matrix_lhs_element(p, kb) + c]));
      }
    }
  }
  *out_reloaded = true;
  return loom_metal_matrix_pack(e, native, 8, types.octet, out_native);
}

// Reloads the tiles of an rhs held as rows of a row-major view. Lane L loaded
// row u + L % 16 from |row_address|, so both halves hold B = rows^T and share
// every native tile. Tile (kb, j) is the transpose of the 8x8 block at row
// u + 8j, element 8kb of the load: one simdgroup_matrix load from the address
// (8j - L % 16) rows and 8kb elements away, which is equal in every lane.
// Returns false in |out_reloaded| when the rows are not a plain f16 load.
static iree_status_t loom_metal_matrix_reload_rhs_rows(
    loom_metal_matrix_emitter_t* e, loom_metal_matrix_source_types_t types,
    loom_value_id_t wave32, int64_t row_elements, loom_value_id_t* out_native,
    bool* out_reloaded) {
  *out_reloaded = false;
  if (types.scalar != LOOM_METAL_MATRIX_TYPE_F16) {
    return iree_ok_status();
  }
  const loom_module_t* low_module =
      loom_low_lower_context_builder(e->context)->module;
  const loom_op_t* load = loom_metal_matrix_def_op(low_module, wave32);
  if (!load || !loom_low_op_isa(load)) {
    return iree_ok_status();
  }
  uint16_t offset_ref = 0;
  uint16_t matrix_load_ref = 0;
  switch (loom_low_op_descriptor(load)) {
    case METAL_AIR_CORE_DESCRIPTOR_REF_LOAD_DEVICE:
      offset_ref = METAL_AIR_CORE_DESCRIPTOR_REF_PTR_OFFSET_DEVICE;
      matrix_load_ref =
          METAL_AIR_CORE_DESCRIPTOR_REF_SIMDGROUP_MATRIX_LOAD_DEVICE;
      break;
    case METAL_AIR_CORE_DESCRIPTOR_REF_LOAD_THREADGROUP:
      offset_ref = METAL_AIR_CORE_DESCRIPTOR_REF_PTR_OFFSET_THREADGROUP;
      matrix_load_ref =
          METAL_AIR_CORE_DESCRIPTOR_REF_SIMDGROUP_MATRIX_LOAD_THREADGROUP;
      break;
    default:
      return iree_ok_status();
  }
  if (loom_low_op_memory_flags(load) != 0 ||
      loom_low_op_operands(load).count != 1) {
    return iree_ok_status();
  }
  const loom_value_id_t row_address =
      loom_value_slice_get(loom_low_op_operands(load), 0);
  const int64_t element_bytes = 2;
  const int64_t row_bytes = row_elements * element_bytes;
  // -(L % 16) * row bytes: the displacement from the lane's row to row u.
  loom_value_id_t lane_rows = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_metal_matrix_lane_bits(e, 0, 15, row_bytes, &lane_rows));
  loom_value_id_t zero = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_matrix_const_i32(e, 0, &zero));
  loom_value_id_t origin_delta = LOOM_VALUE_ID_INVALID;
  {
    const loom_value_id_t operands[2] = {zero, lane_rows};
    IREE_RETURN_IF_ERROR(loom_metal_matrix_emit(
        e, METAL_AIR_CORE_DESCRIPTOR_REF_SUB, operands, 2, NULL,
        LOOM_METAL_MATRIX_TYPE_I32, &origin_delta));
  }
  loom_value_id_t stride = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_matrix_const_i32(e, row_elements, &stride));
  loom_type_t offset_type = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_low_lower_make_typed_register_type(
      e->context, METAL_AIR_CORE_REG_CLASS_ID_VALUE, 1,
      loom_type_scalar(LOOM_SCALAR_TYPE_OFFSET), &offset_type));
  const loom_type_t address_type =
      loom_module_value_type(low_module, row_address);
  loom_string_id_t transpose_name = 0;
  IREE_RETURN_IF_ERROR(
      loom_builder_intern_string(loom_low_lower_context_builder(e->context),
                                 IREE_SV("transpose"), &transpose_name));
  const loom_named_attr_t transpose_attr = {
      .name_id = transpose_name,
      .value = loom_attr_i64(1),
  };
  loom_value_id_t native[16];
  for (int64_t kb = 0; kb < 2; ++kb) {
    for (int64_t j = 0; j < 2; ++j) {
      loom_value_id_t delta = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(loom_metal_matrix_add_const(
          e, origin_delta, 8 * j * row_bytes + 8 * kb * element_bytes,
          &delta));
      const loom_low_lower_resolved_descriptor_t sext = {
          .descriptor =
              &e->descriptor_set->descriptors[METAL_AIR_CORE_DESCRIPTOR_REF_SEXT],
      };
      loom_op_t* op = NULL;
      IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
          e->context, &sext, &delta, 1, (loom_named_attr_slice_t){0},
          &offset_type, 1, NULL, 0, e->location, &op));
      const loom_value_id_t offset_operands[2] = {
          row_address, loom_value_slice_get(loom_low_op_results(op), 0)};
      const loom_low_lower_resolved_descriptor_t ptr_offset = {
          .descriptor = &e->descriptor_set->descriptors[offset_ref],
      };
      IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
          e->context, &ptr_offset, offset_operands, 2,
          (loom_named_attr_slice_t){0}, &address_type, 1, NULL, 0,
          e->location, &op));
      const loom_value_id_t operands[2] = {
          loom_value_slice_get(loom_low_op_results(op), 0), stride};
      loom_value_id_t tile = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(loom_metal_matrix_emit(e, matrix_load_ref, operands,
                                                  2, &transpose_attr,
                                                  types.pair, &tile));
      for (int64_t c = 0; c < 2; ++c) {
        loom_value_id_t element = LOOM_VALUE_ID_INVALID;
        IREE_RETURN_IF_ERROR(
            loom_metal_matrix_extract(e, tile, c, types.scalar, &element));
        for (int64_t p = 0; p < 2; ++p) {
          native[loom_metal_matrix_rhs_element(p, kb, j) + c] = element;
        }
      }
    }
  }
  *out_reloaded = true;
  return loom_metal_matrix_pack(e, native, 16, types.sixteen, out_native);
}

typedef enum loom_metal_matrix_conversion_e {
  LOOM_METAL_MATRIX_CONVERSION_LHS = 0,
  LOOM_METAL_MATRIX_CONVERSION_RHS = 1,
  LOOM_METAL_MATRIX_CONVERSION_ACCUMULATOR_TO_NATIVE = 2,
  LOOM_METAL_MATRIX_CONVERSION_ACCUMULATOR_TO_WAVE32 = 3,
  // An lhs every lane holds alike, rearranged within each lane.
  LOOM_METAL_MATRIX_CONVERSION_UNIFORM_LHS = 4,
  // An lhs loaded as rows of a row-major view, reloaded as native tiles.
  LOOM_METAL_MATRIX_CONVERSION_LHS_ROWS = 5,
  // An rhs loaded as rows of a row-major view, reloaded as native tiles.
  LOOM_METAL_MATRIX_CONVERSION_RHS_ROWS = 6,
  LOOM_METAL_MATRIX_CONVERSION_COUNT_ = 7,
} loom_metal_matrix_conversion_t;

// How one operand reaches the native layout or the observed layout.
typedef enum loom_metal_matrix_operand_kind_e {
  // The operand already has the needed layout.
  LOOM_METAL_MATRIX_OPERAND_DIRECT = 0,
  // Equal in every lane coordinate: element 0 fills every native tile.
  LOOM_METAL_MATRIX_OPERAND_INVARIANT = 1,
  // Converted by |conversion|.
  LOOM_METAL_MATRIX_OPERAND_CONVERT = 2,
} loom_metal_matrix_operand_kind_t;

typedef struct loom_metal_matrix_operand_t {
  loom_value_id_t value;
  loom_metal_matrix_operand_kind_t kind;
  loom_metal_matrix_conversion_t conversion;
  // Row length in elements of the view a *_ROWS operand was loaded from.
  int64_t row_elements;
  // Shared conversion, or NULL to convert at the consumer.
  const loom_low_lower_realization_t* realization;
} loom_metal_matrix_operand_t;

typedef struct loom_metal_matrix_plan_t {
  // lhs, rhs, init for vector.mma; the observed accumulator for an extract.
  loom_metal_matrix_operand_t operands[3];
  uint8_t operand_count;
  // Both half-waves hold the same vector.mma rhs.
  bool rhs_is_replicated;
  // vector.mma result realization.
  loom_metal_matrix_representation_t result_representation;
} loom_metal_matrix_plan_t;

static iree_status_t loom_metal_matrix_convert(
    loom_metal_matrix_emitter_t* e, const loom_metal_matrix_operand_t* operand,
    loom_value_id_t value, loom_value_id_t* out_value) {
  const loom_metal_matrix_conversion_t conversion = operand->conversion;
  const loom_scalar_type_t element =
      loom_metal_matrix_value_element(e->context, operand->value);
  const loom_metal_matrix_source_types_t source_types =
      loom_metal_matrix_source_types(element);
  const loom_metal_matrix_accumulator_types_t types =
      element == LOOM_SCALAR_TYPE_F16 ? kMetalMatrixAccumulatorF16Types
                                      : kMetalMatrixAccumulatorF32Types;
  switch (conversion) {
    case LOOM_METAL_MATRIX_CONVERSION_LHS_ROWS: {
      bool reloaded = false;
      IREE_RETURN_IF_ERROR(loom_metal_matrix_reload_lhs_rows(
          e, source_types, value, operand->row_elements, out_value,
          &reloaded));
      if (reloaded) {
        return iree_ok_status();
      }
      return loom_metal_matrix_convert_lhs(e, source_types, value, out_value);
    }
    case LOOM_METAL_MATRIX_CONVERSION_RHS_ROWS: {
      bool reloaded = false;
      IREE_RETURN_IF_ERROR(loom_metal_matrix_reload_rhs_rows(
          e, source_types, value, operand->row_elements, out_value,
          &reloaded));
      if (reloaded) {
        return iree_ok_status();
      }
      return loom_metal_matrix_convert_rhs(e, source_types, value, out_value);
    }
    case LOOM_METAL_MATRIX_CONVERSION_LHS:
      return loom_metal_matrix_convert_lhs(e, source_types, value, out_value);
    case LOOM_METAL_MATRIX_CONVERSION_UNIFORM_LHS:
      return loom_metal_matrix_convert_uniform_lhs(e, source_types, value,
                                                   out_value);
    case LOOM_METAL_MATRIX_CONVERSION_RHS:
      return loom_metal_matrix_convert_rhs(e, source_types, value, out_value);
    case LOOM_METAL_MATRIX_CONVERSION_ACCUMULATOR_TO_NATIVE:
      return loom_metal_matrix_convert_accumulator_to_native(e, types, value,
                                                             out_value);
    case LOOM_METAL_MATRIX_CONVERSION_ACCUMULATOR_TO_WAVE32:
    default:
      return loom_metal_matrix_convert_accumulator_to_wave32(e, types, value,
                                                             out_value);
  }
}

static const uint8_t
    kMetalMatrixConversionIds[LOOM_METAL_MATRIX_CONVERSION_COUNT_] = {0};

static iree_status_t loom_metal_matrix_initialize_conversion(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const void* data, loom_value_id_t carried_value,
    loom_value_id_t* out_value) {
  (void)carried_value;
  const loom_metal_matrix_operand_t* operand = data;
  loom_metal_matrix_emitter_t e;
  IREE_RETURN_IF_ERROR(
      loom_metal_matrix_emitter_initialize(context, source_op->location, &e));
  return loom_metal_matrix_convert(
      &e, operand, loom_low_lower_lookup_value(context, operand->value),
      out_value);
}

static iree_status_t loom_metal_matrix_request_conversion(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_metal_matrix_operand_t* operand) {
  if (operand->kind != LOOM_METAL_MATRIX_OPERAND_CONVERT) {
    return iree_ok_status();
  }
  const loom_scalar_type_t element =
      loom_metal_matrix_value_element(context, operand->value);
  // Native rhs holds eight tiles: each half-wave multiplies its own B.
  const uint64_t count =
      operand->conversion == LOOM_METAL_MATRIX_CONVERSION_RHS ||
              operand->conversion == LOOM_METAL_MATRIX_CONVERSION_RHS_ROWS
          ? 16
          : 8;
  loom_type_t type = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_low_lower_make_typed_register_type(
      context, METAL_AIR_CORE_REG_CLASS_ID_VALUE, 1,
      loom_type_shaped_1d(LOOM_TYPE_VECTOR, element, count, 0), &type));
  const loom_low_lower_realization_input_t input = {
      .kind = LOOM_LOW_LOWER_REALIZATION_INPUT_SOURCE,
      .value.identity = operand->value,
  };
  const loom_low_lower_realization_recipe_t recipe = {
      .type = type,
      .id = (loom_low_lower_plan_id_t)(uintptr_t)&kMetalMatrixConversionIds
          [operand->conversion],
      .inputs = &input,
      .input_count = 1,
      .convergent =
          operand->conversion != LOOM_METAL_MATRIX_CONVERSION_UNIFORM_LHS,
      .confine_to_use_loop = true,
      .initialize = loom_metal_matrix_initialize_conversion,
      .data = operand,
  };
  IREE_RETURN_IF_ERROR(loom_low_lower_realization_request(
      context, source_op, NULL, &recipe, &operand->realization));
  // A product converts its operands beside itself, where every lane already
  // executes the product's own SIMD-group steps. A lane extract converts at
  // the consumer only where every lane executes it; the representation plan
  // claims an extract only when the shared conversion can be placed.
  if (operand->realization == NULL && !loom_vector_mma_isa(source_op) &&
      loom_low_lower_context_cfg(context) != NULL &&
      !loom_low_lower_matrix_fragment_executes_uniformly(context, source_op)) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "wave32 matrix conversion has no subgroup-uniform placement");
  }
  return iree_ok_status();
}

// Returns |operand| in its needed layout.
static iree_status_t loom_metal_matrix_operand_value(
    loom_metal_matrix_emitter_t* e, const loom_metal_matrix_operand_t* operand,
    loom_value_id_t* out_value) {
  if (operand->realization != NULL) {
    *out_value = loom_low_lower_realization_value(operand->realization);
    return iree_ok_status();
  }
  const loom_value_id_t value =
      loom_low_lower_lookup_value(e->context, operand->value);
  if (operand->kind == LOOM_METAL_MATRIX_OPERAND_CONVERT) {
    return loom_metal_matrix_convert(e, operand, value, out_value);
  }
  *out_value = value;
  return iree_ok_status();
}

static loom_metal_matrix_representation_t loom_metal_matrix_representation(
    loom_low_lower_context_t* context, loom_value_id_t value_id) {
  loom_low_representation_id_t representation = LOOM_LOW_REPRESENTATION_ID_NONE;
  loom_low_lower_representation_lookup(context, value_id, &representation);
  return representation == LOOM_METAL_MATRIX_REPRESENTATION_NATIVE_8X8
             ? LOOM_METAL_MATRIX_REPRESENTATION_NATIVE_8X8
             : LOOM_METAL_MATRIX_REPRESENTATION_WAVE32;
}

// A vector.fragment wrapper keeps the coordinate invariance of its data.
static bool loom_metal_matrix_operand_is_invariant(
    loom_low_lower_context_t* context, loom_value_id_t value_id) {
  if (loom_low_lower_matrix_fragment_is_coordinate_invariant(context,
                                                             value_id)) {
    return true;
  }
  const loom_value_t* value =
      loom_module_value(loom_low_lower_context_module(context), value_id);
  if (loom_value_is_block_arg(value)) {
    return false;
  }
  const loom_op_t* definition = loom_value_def_op(value);
  return definition && loom_vector_fragment_isa(definition) &&
         loom_vector_fragment_params(definition).count == 0 &&
         loom_low_lower_matrix_fragment_is_coordinate_invariant(
             context, loom_vector_fragment_data(definition));
}

static loom_metal_matrix_operand_t loom_metal_matrix_native_operand(
    loom_low_lower_context_t* context, loom_value_id_t value,
    loom_metal_matrix_conversion_t conversion, bool is_native) {
  loom_metal_matrix_operand_t operand = {
      .value = value,
      .kind = LOOM_METAL_MATRIX_OPERAND_CONVERT,
      .conversion = conversion,
  };
  if (is_native) {
    operand.kind = LOOM_METAL_MATRIX_OPERAND_DIRECT;
  } else if (loom_metal_matrix_operand_is_invariant(context, value)) {
    operand.kind = LOOM_METAL_MATRIX_OPERAND_INVARIANT;
  } else if (conversion == LOOM_METAL_MATRIX_CONVERSION_LHS &&
             loom_low_lower_matrix_fragment_is_lane_uniform(context, value)) {
    operand.conversion = LOOM_METAL_MATRIX_CONVERSION_UNIFORM_LHS;
  } else if (conversion == LOOM_METAL_MATRIX_CONVERSION_LHS &&
             loom_metal_matrix_operand_rows(context, value,
                                            LOOM_VECTOR_ROLE_LHS,
                                            &operand.row_elements)) {
    operand.conversion = LOOM_METAL_MATRIX_CONVERSION_LHS_ROWS;
  } else if (conversion == LOOM_METAL_MATRIX_CONVERSION_RHS &&
             loom_metal_matrix_operand_rows(context, value,
                                            LOOM_VECTOR_ROLE_RHS,
                                            &operand.row_elements)) {
    operand.conversion = LOOM_METAL_MATRIX_CONVERSION_RHS_ROWS;
  }
  return operand;
}

static iree_status_t loom_metal_matrix_select_mma(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_plan_t* out_plan) {
  loom_metal_matrix_plan_t* plan = NULL;
  IREE_RETURN_IF_ERROR(
      loom_low_lower_allocate_plan_data(context, sizeof(*plan), (void**)&plan));
  const loom_value_id_t init = loom_vector_mma_init(source_op);
  const loom_value_id_t result = loom_vector_mma_result(source_op);
  *plan = (loom_metal_matrix_plan_t){
      .operands =
          {
              loom_metal_matrix_native_operand(
                  context, loom_vector_mma_lhs(source_op),
                  LOOM_METAL_MATRIX_CONVERSION_LHS, false),
              loom_metal_matrix_native_operand(
                  context, loom_vector_mma_rhs(source_op),
                  LOOM_METAL_MATRIX_CONVERSION_RHS, false),
              loom_metal_matrix_native_operand(
                  context, init,
                  LOOM_METAL_MATRIX_CONVERSION_ACCUMULATOR_TO_NATIVE,
                  loom_metal_matrix_representation(context, init) ==
                      LOOM_METAL_MATRIX_REPRESENTATION_NATIVE_8X8),
          },
      .operand_count = 3,
      .result_representation =
          loom_metal_matrix_representation(context, result),
  };
  const loom_metal_matrix_operand_t* rhs = &plan->operands[1];
  plan->rhs_is_replicated =
      rhs->kind == LOOM_METAL_MATRIX_OPERAND_INVARIANT ||
      rhs->conversion == LOOM_METAL_MATRIX_CONVERSION_RHS_ROWS ||
      loom_metal_matrix_rhs_is_replicated(context, rhs->value);
  loom_type_t result_type = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_low_lower_make_typed_register_type(
      context, METAL_AIR_CORE_REG_CLASS_ID_VALUE, 1,
      loom_module_value_type(loom_low_lower_context_module(context), result),
      &result_type));
  IREE_RETURN_IF_ERROR(
      loom_low_lower_plan_value_type(context, result, result_type));
  *out_plan = loom_low_lower_plan_make(LOOM_METAL_MATRIX_PLAN_WAVE32_MMA, plan);
  return iree_ok_status();
}

static iree_status_t loom_metal_matrix_select_extract(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_plan_t* out_plan) {
  const loom_value_id_t source = loom_vector_extract_source(source_op);
  if (loom_metal_matrix_representation(context, source) !=
      LOOM_METAL_MATRIX_REPRESENTATION_NATIVE_8X8) {
    return iree_ok_status();
  }
  loom_metal_matrix_plan_t* plan = NULL;
  IREE_RETURN_IF_ERROR(
      loom_low_lower_allocate_plan_data(context, sizeof(*plan), (void**)&plan));
  *plan = (loom_metal_matrix_plan_t){
      .operands =
          {
              {
                  .value = source,
                  .kind = LOOM_METAL_MATRIX_OPERAND_CONVERT,
                  .conversion =
                      LOOM_METAL_MATRIX_CONVERSION_ACCUMULATOR_TO_WAVE32,
              },
          },
      .operand_count = 1,
  };
  const loom_value_id_t result = loom_vector_extract_result(source_op);
  loom_type_t result_type = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_low_lower_make_typed_register_type(
      context, METAL_AIR_CORE_REG_CLASS_ID_VALUE, 1,
      loom_module_value_type(loom_low_lower_context_module(context), result),
      &result_type));
  IREE_RETURN_IF_ERROR(
      loom_low_lower_plan_value_type(context, result, result_type));
  *out_plan =
      loom_low_lower_plan_make(LOOM_METAL_MATRIX_PLAN_NATIVE_EXTRACT, plan);
  return iree_ok_status();
}

// A payload whose only user is a native vector.fragment is built in the
// native layout, so the fragment alias forwards native data.
static iree_status_t loom_metal_matrix_select_payload(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_plan_t* out_plan) {
  const loom_module_t* module = loom_low_lower_context_module(context);
  const loom_value_id_t result = loom_vector_from_elements_result(source_op);
  const loom_value_t* value = loom_module_value(module, result);
  if (value->use_count != 1) {
    return iree_ok_status();
  }
  const loom_op_t* user = loom_use_user_op(loom_value_uses(value)[0]);
  if (!loom_vector_fragment_isa(user) ||
      loom_vector_fragment_data(user) != result ||
      !loom_metal_matrix_fragment_has_convertible_payload(context, user) ||
      loom_metal_matrix_representation(context,
                                       loom_vector_fragment_result(user)) !=
          LOOM_METAL_MATRIX_REPRESENTATION_NATIVE_8X8) {
    return iree_ok_status();
  }
  loom_type_t result_type = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_low_lower_make_typed_register_type(
      context, METAL_AIR_CORE_REG_CLASS_ID_VALUE, 1,
      loom_module_value_type(module, result), &result_type));
  IREE_RETURN_IF_ERROR(
      loom_low_lower_plan_value_type(context, result, result_type));
  *out_plan =
      loom_low_lower_plan_make(LOOM_METAL_MATRIX_PLAN_NATIVE_PAYLOAD, NULL);
  return iree_ok_status();
}

static iree_status_t loom_metal_matrix_select_splat(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_plan_t* out_plan) {
  const loom_value_id_t result = loom_vector_splat_result(source_op);
  if (loom_metal_matrix_representation(context, result) !=
          LOOM_METAL_MATRIX_REPRESENTATION_NATIVE_8X8 ||
      loom_metal_matrix_convertible_splat(context, result) != source_op) {
    return iree_ok_status();
  }
  loom_type_t result_type = loom_type_none();
  IREE_RETURN_IF_ERROR(loom_low_lower_make_typed_register_type(
      context, METAL_AIR_CORE_REG_CLASS_ID_VALUE, 1,
      loom_module_value_type(loom_low_lower_context_module(context), result),
      &result_type));
  IREE_RETURN_IF_ERROR(
      loom_low_lower_plan_value_type(context, result, result_type));
  *out_plan =
      loom_low_lower_plan_make(LOOM_METAL_MATRIX_PLAN_NATIVE_SPLAT, NULL);
  return iree_ok_status();
}

iree_status_t loom_metal_matrix_fragment_select_op(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_plan_t* out_plan) {
  *out_plan = loom_low_lower_plan_empty();
  if (loom_vector_mma_isa(source_op)) {
    if (!loom_metal_matrix_is_wave32_mma(
            loom_low_lower_context_module(context),
            loom_low_lower_context_fact_table(context), source_op)) {
      return iree_ok_status();
    }
    return loom_metal_matrix_select_mma(context, source_op, out_plan);
  }
  if (loom_vector_extract_isa(source_op)) {
    return loom_metal_matrix_select_extract(context, source_op, out_plan);
  }
  if (loom_vector_from_elements_isa(source_op)) {
    return loom_metal_matrix_select_payload(context, source_op, out_plan);
  }
  if (loom_vector_splat_isa(source_op)) {
    return loom_metal_matrix_select_splat(context, source_op, out_plan);
  }
  return iree_ok_status();
}

bool loom_metal_matrix_fragment_plan_isa(loom_low_lower_plan_t plan) {
  return plan.id == LOOM_METAL_MATRIX_PLAN_WAVE32_MMA ||
         plan.id == LOOM_METAL_MATRIX_PLAN_NATIVE_EXTRACT ||
         plan.id == LOOM_METAL_MATRIX_PLAN_NATIVE_PAYLOAD ||
         plan.id == LOOM_METAL_MATRIX_PLAN_NATIVE_SPLAT;
}

iree_status_t loom_metal_matrix_fragment_finalize_plan(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_plan_t plan) {
  loom_metal_matrix_plan_t* matrix_plan =
      (loom_metal_matrix_plan_t*)plan.target_data;
  if (matrix_plan == NULL) {
    return iree_ok_status();
  }
  for (uint8_t i = 0; i < matrix_plan->operand_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_metal_matrix_request_conversion(
        context, source_op, &matrix_plan->operands[i]));
  }
  return iree_ok_status();
}

// Emits a wave32 product as 16x16x16 tensor operations on native |values|. Each
// half-wave multiplies its own lhs rows, so one product serves both unless
// their rhs may differ; then each half's rows come from the product with its
// own rhs.
static iree_status_t loom_metal_matrix_emit_tensor_ops_mma(
    loom_metal_matrix_emitter_t* e, const loom_op_t* source_op,
    const loom_metal_matrix_plan_t* plan, const loom_value_id_t values[3],
    loom_value_id_t* out_native) {
  const loom_metal_matrix_source_types_t source_types =
      loom_metal_matrix_source_types(loom_metal_matrix_value_element(
          e->context, loom_vector_mma_lhs(source_op)));
  loom_value_id_t blocks[3];
  for (int i = 0; i < 3; ++i) {
    blocks[i] = values[i];
    if (plan->operands[i].kind != LOOM_METAL_MATRIX_OPERAND_INVARIANT) {
      continue;
    }
    const bool is_accumulator = i == 2;
    loom_value_id_t element = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(loom_metal_matrix_extract(
        e, values[i], 0,
        is_accumulator ? LOOM_METAL_MATRIX_TYPE_F32 : source_types.scalar,
        &element));
    IREE_RETURN_IF_ERROR(loom_metal_matrix_emit(
        e, METAL_AIR_CORE_DESCRIPTOR_REF_SPLAT, &element, 1, NULL,
        is_accumulator ? LOOM_METAL_MATRIX_TYPE_F32X8 : source_types.octet,
        &blocks[i]));
  }
  const bool rhs_is_invariant =
      plan->operands[1].kind == LOOM_METAL_MATRIX_OPERAND_INVARIANT;
  loom_value_id_t halves[2];
  for (int64_t p = 0; p < (plan->rhs_is_replicated ? 1 : 2); ++p) {
    loom_value_id_t rhs_block = blocks[1];
    if (!rhs_is_invariant) {
      IREE_RETURN_IF_ERROR(loom_metal_matrix_slice(
          e, blocks[1], loom_metal_matrix_rhs_element(p, 0, 0), 8,
          source_types.scalar, source_types.octet, &rhs_block));
    }
    const loom_value_id_t operands[3] = {blocks[0], rhs_block, blocks[2]};
    IREE_RETURN_IF_ERROR(loom_metal_matrix_emit(
        e, METAL_AIR_CORE_DESCRIPTOR_REF_TENSOR_OPS_MATMUL2D, operands, 3, NULL,
        LOOM_METAL_MATRIX_TYPE_F32X8, &halves[p]));
  }
  if (plan->rhs_is_replicated) {
    *out_native = halves[0];
    return iree_ok_status();
  }
  loom_value_id_t elements[8];
  for (int64_t i = 0; i < 8; ++i) {
    IREE_RETURN_IF_ERROR(loom_metal_matrix_extract(
        e, halves[i / 4], i, LOOM_METAL_MATRIX_TYPE_F32, &elements[i]));
  }
  return loom_metal_matrix_pack(e, elements, 8, LOOM_METAL_MATRIX_TYPE_F32X8,
                                out_native);
}

// Emits a wave32 product as eight 8x8x8 simdgroup_matrix steps on native
// |values|.
static iree_status_t loom_metal_matrix_emit_simdgroup_mma(
    loom_metal_matrix_emitter_t* e, const loom_op_t* source_op,
    const loom_metal_matrix_plan_t* plan, const loom_value_id_t values[3],
    loom_value_id_t* out_native) {
  const loom_metal_matrix_source_types_t source_types =
      loom_metal_matrix_source_types(loom_metal_matrix_value_element(
          e->context, loom_vector_mma_lhs(source_op)));
  const loom_metal_matrix_type_t kElementTypes[3] = {
      source_types.scalar,
      source_types.scalar,
      LOOM_METAL_MATRIX_TYPE_F32,
  };
  const loom_metal_matrix_type_t kPairTypes[3] = {
      source_types.pair,
      source_types.pair,
      LOOM_METAL_MATRIX_TYPE_F32X2,
  };
  loom_value_id_t invariant_pairs[3] = {
      LOOM_VALUE_ID_INVALID,
      LOOM_VALUE_ID_INVALID,
      LOOM_VALUE_ID_INVALID,
  };
  for (int i = 0; i < 3; ++i) {
    if (plan->operands[i].kind != LOOM_METAL_MATRIX_OPERAND_INVARIANT) {
      continue;
    }
    loom_value_id_t element = LOOM_VALUE_ID_INVALID;
    IREE_RETURN_IF_ERROR(
        loom_metal_matrix_extract(e, values[i], 0, kElementTypes[i], &element));
    IREE_RETURN_IF_ERROR(
        loom_metal_matrix_emit(e, METAL_AIR_CORE_DESCRIPTOR_REF_SPLAT, &element,
                               1, NULL, kPairTypes[i], &invariant_pairs[i]));
  }
  // Tile at elements |first|, |first| + 1 of operand |i|.
#define LOOM_METAL_MATRIX_TILE(i, first, out)                                \
  (invariant_pairs[i] != LOOM_VALUE_ID_INVALID                               \
       ? (*(out) = invariant_pairs[i], iree_ok_status())                     \
       : loom_metal_matrix_slice(e, values[i], (first), 2, kElementTypes[i], \
                                 kPairTypes[i], (out)))
  // Accumulator tile (p, j) sums lhs tile (p, kb) times rhs tile (p, kb, j)
  // over kb in order.
  loom_value_id_t result[8];
  for (int p = 0; p < 2; ++p) {
    loom_value_id_t lhs_tiles[2];
    for (int kb = 0; kb < 2; ++kb) {
      IREE_RETURN_IF_ERROR(LOOM_METAL_MATRIX_TILE(
          0, loom_metal_matrix_lhs_element(p, kb), &lhs_tiles[kb]));
    }
    for (int j = 0; j < 2; ++j) {
      const int64_t element = loom_metal_matrix_accumulator_element(p, j);
      loom_value_id_t accumulator = LOOM_VALUE_ID_INVALID;
      IREE_RETURN_IF_ERROR(LOOM_METAL_MATRIX_TILE(2, element, &accumulator));
      for (int kb = 0; kb < 2; ++kb) {
        loom_value_id_t rhs_tile = LOOM_VALUE_ID_INVALID;
        IREE_RETURN_IF_ERROR(LOOM_METAL_MATRIX_TILE(
            1, loom_metal_matrix_rhs_element(p, kb, j), &rhs_tile));
        const loom_value_id_t operands[3] = {lhs_tiles[kb], rhs_tile,
                                             accumulator};
        IREE_RETURN_IF_ERROR(loom_metal_matrix_emit(
            e, METAL_AIR_CORE_DESCRIPTOR_REF_SIMDGROUP_MATRIX_MMA, operands, 3,
            NULL, LOOM_METAL_MATRIX_TYPE_F32X2, &accumulator));
      }
      for (int c = 0; c < 2; ++c) {
        IREE_RETURN_IF_ERROR(loom_metal_matrix_extract(
            e, accumulator, c, LOOM_METAL_MATRIX_TYPE_F32,
            &result[element + c]));
      }
    }
  }
#undef LOOM_METAL_MATRIX_TILE
  return loom_metal_matrix_pack(e, result, 8, LOOM_METAL_MATRIX_TYPE_F32X8,
                                out_native);
}

static iree_status_t loom_metal_matrix_emit_mma(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_metal_matrix_plan_t* plan) {
  loom_metal_matrix_emitter_t e;
  IREE_RETURN_IF_ERROR(
      loom_metal_matrix_emitter_initialize(context, source_op->location, &e));
  // Native operands, or the invariant element filling every tile.
  loom_value_id_t values[3];
  for (int i = 0; i < 3; ++i) {
    IREE_RETURN_IF_ERROR(
        loom_metal_matrix_operand_value(&e, &plan->operands[i], &values[i]));
  }
  loom_value_id_t native = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(e.has_tensor_ops
                           ? loom_metal_matrix_emit_tensor_ops_mma(
                                 &e, source_op, plan, values, &native)
                           : loom_metal_matrix_emit_simdgroup_mma(
                                 &e, source_op, plan, values, &native));
  loom_value_id_t value = native;
  if (plan->result_representation == LOOM_METAL_MATRIX_REPRESENTATION_WAVE32) {
    IREE_RETURN_IF_ERROR(loom_metal_matrix_convert_accumulator_to_wave32(
        &e, kMetalMatrixAccumulatorF32Types, native, &value));
  }
  return loom_low_lower_bind_value(context, loom_vector_mma_result(source_op),
                                   value);
}

static iree_status_t loom_metal_matrix_emit_extract(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_metal_matrix_plan_t* plan) {
  loom_metal_matrix_emitter_t e;
  IREE_RETURN_IF_ERROR(
      loom_metal_matrix_emitter_initialize(context, source_op->location, &e));
  loom_value_id_t wave32 = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(
      loom_metal_matrix_operand_value(&e, &plan->operands[0], &wave32));
  const loom_value_id_t result = loom_vector_extract_result(source_op);
  const loom_type_t result_type =
      loom_low_lower_value_binding_type(context, result);
  const loom_value_slice_t indices = loom_vector_extract_indices(source_op);
  loom_op_t* op = NULL;
  if (indices.count != 0) {
    const loom_value_id_t operands[2] = {
        wave32, loom_low_lower_lookup_value(context, indices.values[0])};
    const loom_low_lower_resolved_descriptor_t descriptor = {
        .descriptor =
            &e.descriptor_set->descriptors
                 [METAL_AIR_CORE_DESCRIPTOR_REF_EXTRACTELEMENT_DYNAMIC],
    };
    IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
        context, &descriptor, operands, 2, (loom_named_attr_slice_t){0},
        &result_type, 1, NULL, 0, source_op->location, &op));
  } else {
    const loom_i64_array_t statics =
        loom_attr_as_i64_array(loom_vector_extract_static_indices(source_op));
    const loom_named_attr_t attr = {
        .name_id = e.lane_name,
        .value = loom_attr_i64(statics.values[0]),
    };
    const loom_low_lower_resolved_descriptor_t descriptor = {
        .descriptor =
            &e.descriptor_set
                 ->descriptors[METAL_AIR_CORE_DESCRIPTOR_REF_EXTRACTELEMENT],
    };
    IREE_RETURN_IF_ERROR(loom_low_lower_emit_resolved_descriptor_op(
        context, &descriptor, &wave32, 1, loom_make_named_attr_slice(&attr, 1),
        &result_type, 1, NULL, 0, source_op->location, &op));
  }
  return loom_low_lower_bind_value(
      context, result, loom_value_slice_get(loom_low_op_results(op), 0));
}

static iree_status_t loom_metal_matrix_emit_payload(
    loom_low_lower_context_t* context, const loom_op_t* source_op) {
  loom_metal_matrix_emitter_t e;
  IREE_RETURN_IF_ERROR(
      loom_metal_matrix_emitter_initialize(context, source_op->location, &e));
  const loom_value_slice_t elements =
      loom_vector_from_elements_elements(source_op);
  loom_value_id_t values[8];
  for (int i = 0; i < 8; ++i) {
    values[i] = loom_low_lower_lookup_value(context, elements.values[i]);
  }
  loom_value_id_t wave32 = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_matrix_pack(
      &e, values, 8, LOOM_METAL_MATRIX_TYPE_F32X8, &wave32));
  loom_value_id_t native = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_matrix_convert_accumulator_to_native(
      &e, kMetalMatrixAccumulatorF32Types, wave32, &native));
  return loom_low_lower_bind_value(
      context, loom_vector_from_elements_result(source_op), native);
}

// Wave32 lane 16p + n holds the scalar of every element of half p, column n.
// Native element 4p + 2j + c covers column 8j + 2q + c of half p for every
// row, so it reads lane 16p + 8j + 2q + c. Eight scalar shuffles.
static iree_status_t loom_metal_matrix_emit_splat(
    loom_low_lower_context_t* context, const loom_op_t* source_op) {
  loom_metal_matrix_emitter_t e;
  IREE_RETURN_IF_ERROR(
      loom_metal_matrix_emitter_initialize(context, source_op->location, &e));
  const loom_value_id_t scalar =
      loom_low_lower_lookup_value(context, loom_vector_splat_scalar(source_op));
  loom_value_id_t columns = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_matrix_lane_field(
      &e, kMetalMatrixLayout.pair_bits, 2, 1, &columns));
  loom_value_id_t native[8];
  for (int64_t p = 0; p < 2; ++p) {
    for (int64_t j = 0; j < 2; ++j) {
      for (int64_t c = 0; c < 2; ++c) {
        loom_value_id_t source = LOOM_VALUE_ID_INVALID;
        IREE_RETURN_IF_ERROR(loom_metal_matrix_add_const(
            &e, columns, 16 * p + 8 * j + c, &source));
        IREE_RETURN_IF_ERROR(loom_metal_matrix_shuffle(
            &e, scalar, source, LOOM_METAL_MATRIX_TYPE_F32,
            &native[loom_metal_matrix_accumulator_element(p, j) + c]));
      }
    }
  }
  loom_value_id_t vector = LOOM_VALUE_ID_INVALID;
  IREE_RETURN_IF_ERROR(loom_metal_matrix_pack(
      &e, native, 8, LOOM_METAL_MATRIX_TYPE_F32X8, &vector));
  return loom_low_lower_bind_value(context, loom_vector_splat_result(source_op),
                                   vector);
}

iree_status_t loom_metal_matrix_fragment_emit_op(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_lower_plan_t plan) {
  const loom_metal_matrix_plan_t* matrix_plan = plan.target_data;
  if (plan.id == LOOM_METAL_MATRIX_PLAN_WAVE32_MMA) {
    return loom_metal_matrix_emit_mma(context, source_op, matrix_plan);
  }
  if (plan.id == LOOM_METAL_MATRIX_PLAN_NATIVE_PAYLOAD) {
    return loom_metal_matrix_emit_payload(context, source_op);
  }
  if (plan.id == LOOM_METAL_MATRIX_PLAN_NATIVE_SPLAT) {
    return loom_metal_matrix_emit_splat(context, source_op);
  }
  return loom_metal_matrix_emit_extract(context, source_op, matrix_plan);
}
