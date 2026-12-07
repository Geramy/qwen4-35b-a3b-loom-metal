// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/metal/lower/matrix.h"

#include "loom/analysis/matrix_fragment_layout.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/vector/fragment.h"
#include "loom/ops/vector/ops.h"
#include "loom/target/arch/metal/descriptors/descriptors.h"
#include "loom/target/arch/metal/records/matrix.h"
#include "loom/target/arch/metal/records/target_records.h"
#include "loom/util/fact_table.h"

// Apple GPUs execute 32-wide SIMD-groups; an 8x8 simdgroup_matrix holds two
// elements of each fragment per lane.
#define LOOM_METAL_SIMDGROUP_SIZE 32u
#define LOOM_METAL_SIMDGROUP_MATRIX_LANE_ELEMENTS 2u

static void loom_metal_matrix_options_initialize(
    loom_contract_vector_mma_options_t* out_options) {
  *out_options = (loom_contract_vector_mma_options_t){
      .k_group_size = 1,
      .fragment =
          (loom_contract_fragment_t){
              .atom_bits = LOOM_CONTRACT_FRAGMENT_SUBGROUP_LANE,
              .subgroup_size = LOOM_METAL_SIMDGROUP_SIZE,
          },
      .capability_class = LOOM_CONTRACT_CAPABILITY_CLASS_MATRIX,
      .policy = LOOM_LOWERING_POLICY_REFERENCE_ALLOWED,
  };
}

iree_status_t loom_metal_descriptor_matrix_options(
    void* user_data,
    const loom_target_contract_query_environment_t* environment,
    const loom_target_contract_descriptor_matrix_rule_t* rule,
    loom_contract_vector_mma_options_t* out_options) {
  (void)user_data;
  (void)environment;
  (void)rule;
  loom_metal_matrix_options_initialize(out_options);
  return iree_ok_status();
}

static bool loom_metal_matrix_operand_is_native(
    const loom_contract_operand_t* operand,
    loom_contract_numeric_type_t numeric_type) {
  return operand->numeric_type == numeric_type &&
         operand->payload_element_count ==
             LOOM_METAL_SIMDGROUP_MATRIX_LANE_ELEMENTS;
}

static bool loom_metal_matrix_types_are_native(
    const loom_contract_request_t* request) {
  const loom_contract_numeric_type_t input = request->lhs.numeric_type;
  const loom_contract_numeric_type_t accumulator =
      request->accumulator.numeric_type;
  if (!loom_metal_simdgroup_matrix_types_are_supported(
          input, request->rhs.numeric_type, accumulator,
          request->result.numeric_type)) {
    return false;
  }
  return loom_metal_matrix_operand_is_native(&request->lhs, input) &&
         loom_metal_matrix_operand_is_native(&request->rhs, input) &&
         loom_metal_matrix_operand_is_native(&request->accumulator,
                                             accumulator) &&
         loom_metal_matrix_operand_is_native(&request->result, accumulator);
}

static bool loom_metal_tensor_ops_payloads_match(
    const loom_contract_request_t* request) {
  const loom_contract_shape_t* shape = &request->shape;
  const int64_t accumulator_elements =
      loom_metal_tensor_ops_lane_element_count(shape->m, shape->n);
  return request->lhs.payload_element_count ==
             loom_metal_tensor_ops_lane_element_count(shape->m, shape->k) &&
         request->rhs.payload_element_count ==
             loom_metal_tensor_ops_lane_element_count(shape->k, shape->n) &&
         request->accumulator.payload_element_count == accumulator_elements &&
         request->result.payload_element_count == accumulator_elements;
}

// Returns the element type of the payload carrying |numeric_type| operands.
// TF32 travels as i32 encodings: a float-typed payload under a TF32 schema is a
// request for the payload's own type.
static loom_scalar_type_t loom_metal_tensor_ops_payload_type(
    loom_contract_numeric_type_t numeric_type) {
  switch (numeric_type) {
    case LOOM_CONTRACT_NUMERIC_F16:
      return LOOM_SCALAR_TYPE_F16;
    case LOOM_CONTRACT_NUMERIC_BF16:
      return LOOM_SCALAR_TYPE_BF16;
    case LOOM_CONTRACT_NUMERIC_F32:
      return LOOM_SCALAR_TYPE_F32;
    case LOOM_CONTRACT_NUMERIC_I8:
      return LOOM_SCALAR_TYPE_I8;
    case LOOM_CONTRACT_NUMERIC_I32:
    case LOOM_CONTRACT_NUMERIC_TF32:
      return LOOM_SCALAR_TYPE_I32;
    default:
      return LOOM_SCALAR_TYPE_NONE;
  }
}

static bool loom_metal_tensor_ops_value_carries_operand(
    const loom_module_t* module, loom_value_id_t value_id,
    const loom_contract_operand_t* operand) {
  const loom_type_t type = loom_module_value_type(module, value_id);
  uint64_t count = 0;
  return loom_type_is_vector(type) &&
         loom_type_element_type(type) ==
             loom_metal_tensor_ops_payload_type(operand->numeric_type) &&
         loom_type_static_element_count(type, &count) &&
         count == operand->payload_element_count;
}

// Operand schemas state a numeric type and payload size of their own, so the
// vectors must be the payloads the emitter reads those from.
static bool loom_metal_tensor_ops_values_carry_operands(
    const loom_module_t* module, const loom_op_t* op,
    const loom_contract_request_t* request) {
  return loom_vector_mma_isa(op) &&
         loom_metal_tensor_ops_value_carries_operand(
             module, loom_vector_mma_lhs(op), &request->lhs) &&
         loom_metal_tensor_ops_value_carries_operand(
             module, loom_vector_mma_rhs(op), &request->rhs) &&
         loom_metal_tensor_ops_value_carries_operand(
             module, loom_vector_mma_init(op), &request->accumulator) &&
         loom_metal_tensor_ops_value_carries_operand(
             module, loom_vector_mma_result(op), &request->result);
}

// Returns whether the target row has simdgroup_matrix on the shader cores. A
// query without target facts keeps the baseline of every Metal family.
static bool loom_metal_simdgroup_matrix_is_available(
    const loom_target_contract_query_environment_t* environment) {
  return environment->target_facts == NULL ||
         iree_all_bits_set(loom_metal_target_matrix_features(
                               environment->target_facts->selector),
                           LOOM_METAL_MATRIX_FEATURE_SIMDGROUP_MATRIX);
}

static bool loom_metal_tensor_ops_matmul_is_legal(
    const loom_target_contract_query_environment_t* environment,
    const loom_op_t* source_op, const loom_contract_request_t* request) {
  return environment->target_facts != NULL &&
         iree_all_bits_set(loom_metal_target_matrix_features(
                               environment->target_facts->selector),
                           LOOM_METAL_MATRIX_FEATURE_TENSOR_OPS) &&
         loom_metal_tensor_ops_matmul_types_are_supported(
             request->lhs.numeric_type, request->rhs.numeric_type,
             request->accumulator.numeric_type,
             request->result.numeric_type) &&
         request->shape.block_count == 1 &&
         loom_metal_tensor_ops_matmul_shape_is_supported(
             request->shape.m, request->shape.n, request->shape.k) &&
         loom_metal_tensor_ops_payloads_match(request) &&
         loom_metal_tensor_ops_values_carry_operands(environment->module,
                                                     source_op, request);
}

#define LOOM_METAL_TERM(source, destination, divisor, modulus, multiplier)    \
  {                                                                           \
      .source_dimension = LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_##source, \
      .destination_dimension =                                                \
          LOOM_MATRIX_FRAGMENT_COORDINATE_DIMENSION_##destination,            \
      .source_divisor = (divisor),                                            \
      .source_modulus = (modulus),                                            \
      .destination_multiplier = (multiplier),                                 \
  }

// Wave32 16x16x16 layout in which lane L holds lhs row L%16 and rhs column
// L%16 over all of K, and the accumulator holds column L%16 at rows
// 2*e + L/16. The distributed reference executes vector.mma in this layout
// with SIMD-group shuffles.
static const loom_matrix_fragment_coordinate_projection_term_t
    kLoomMetalWave32Terms[] = {
        // lhs forward, inverse.
        LOOM_METAL_TERM(PARTICIPANT, ROW, 1, 16, 1),
        LOOM_METAL_TERM(VALUE, REDUCTION, 1, 0, 1),
        LOOM_METAL_TERM(ROW, PARTICIPANT, 1, 0, 1),
        LOOM_METAL_TERM(REDUCTION, VALUE, 1, 0, 1),
        // rhs forward, inverse.
        LOOM_METAL_TERM(PARTICIPANT, COLUMN, 1, 16, 1),
        LOOM_METAL_TERM(VALUE, REDUCTION, 1, 0, 1),
        LOOM_METAL_TERM(COLUMN, PARTICIPANT, 1, 0, 1),
        LOOM_METAL_TERM(REDUCTION, VALUE, 1, 0, 1),
        // result forward, inverse.
        LOOM_METAL_TERM(PARTICIPANT, COLUMN, 1, 16, 1),
        LOOM_METAL_TERM(PARTICIPANT, ROW, 16, 2, 1),
        LOOM_METAL_TERM(VALUE, ROW, 1, 0, 2),
        LOOM_METAL_TERM(COLUMN, PARTICIPANT, 1, 0, 1),
        LOOM_METAL_TERM(ROW, PARTICIPANT, 1, 2, 16),
        LOOM_METAL_TERM(ROW, VALUE, 2, 0, 1),
};

static const loom_matrix_fragment_coordinate_projection_plan_t
    kLoomMetalWave32Plans[] = {
        {.terms = &kLoomMetalWave32Terms[0],
         .forward_term_count = 2,
         .inverse_term_count = 2},
        {.terms = &kLoomMetalWave32Terms[4],
         .forward_term_count = 2,
         .inverse_term_count = 2},
        {.terms = &kLoomMetalWave32Terms[8],
         .forward_term_count = 3,
         .inverse_term_count = 3},
};

static const loom_matrix_fragment_role_layout_t kLoomMetalWave32Roles[] = {
    {.register_count = 8,
     .element_bit_count = 16,
     .payload_element_count = 16,
     .coordinate_element_count = 16,
     .coordinate_element_stride = 1,
     .packed_element_axis = LOOM_MATRIX_FRAGMENT_AXIS_REDUCTION,
     .coordinate_projection_plan = &kLoomMetalWave32Plans[0]},
    {.register_count = 8,
     .element_bit_count = 16,
     .payload_element_count = 16,
     .coordinate_element_count = 16,
     .coordinate_element_stride = 1,
     .packed_element_axis = LOOM_MATRIX_FRAGMENT_AXIS_REDUCTION,
     .coordinate_projection_plan = &kLoomMetalWave32Plans[1]},
    {.register_count = 8,
     .element_bit_count = 32,
     .payload_element_count = 8,
     .coordinate_element_count = 8,
     .coordinate_element_stride = 1,
     .packed_element_axis = LOOM_MATRIX_FRAGMENT_AXIS_COUNT,
     .coordinate_projection_plan = &kLoomMetalWave32Plans[2]},
};

static const loom_matrix_fragment_layout_t kLoomMetalWave32Layout = {
    .kind = 1,
    .wave_size = LOOM_METAL_SIMDGROUP_SIZE,
    .tile_shape = {.block_count = 1,
                   .result_row_count = 16,
                   .result_column_count = 16,
                   .reduction_count = 16},
    .lhs = &kLoomMetalWave32Roles[0],
    .rhs = &kLoomMetalWave32Roles[1],
    .accumulator = &kLoomMetalWave32Roles[2],
    .result = &kLoomMetalWave32Roles[2],
};

static bool loom_metal_matrix_is_wave32_request(
    const loom_contract_request_t* request) {
  const loom_contract_shape_t* shape = &request->shape;
  return shape->block_count == 1 && shape->m == 16 && shape->n == 16 &&
         shape->k == 16 && request->lhs.payload_element_count == 16 &&
         request->rhs.payload_element_count == 16 &&
         request->accumulator.payload_element_count == 8 &&
         request->result.payload_element_count == 8;
}

static bool loom_metal_matrix_is_index_constant(const loom_module_t* module,
                                                loom_value_id_t value_id,
                                                int64_t expected) {
  const loom_value_t* value = loom_module_value(module, value_id);
  if (loom_value_is_block_arg(value)) {
    return false;
  }
  const loom_op_t* def = loom_value_def_op(value);
  if (!def || !loom_index_constant_isa(def)) {
    return false;
  }
  const loom_attribute_t attr = loom_index_constant_value(def);
  return attr.kind == LOOM_ATTR_I64 && attr.i64 == expected;
}

// True when |value_id| is a 16-element f16 or bf16 payload whose fragment
// facts name |role| over a 16x16 matrix.
static bool loom_metal_matrix_is_wave32_source(
    const loom_module_t* module, const loom_value_fact_table_t* fact_table,
    loom_value_id_t value_id, loom_vector_fragment_role_flags_t role) {
  const loom_type_t type = loom_module_value_type(module, value_id);
  uint64_t count = 0;
  const loom_scalar_type_t element = loom_type_element_type(type);
  if (!loom_type_is_vector(type) ||
      (element != LOOM_SCALAR_TYPE_F16 && element != LOOM_SCALAR_TYPE_BF16) ||
      !loom_type_static_element_count(type, &count) || count != 16) {
    return false;
  }
  loom_vector_fragment_fact_t fact;
  return loom_vector_fragment_fact_query_value_facts(
             &fact_table->context,
             loom_value_fact_table_lookup(fact_table, value_id), &fact) &&
         iree_any_bit_set(fact.role_flags, role) && fact.shape_rank == 2 &&
         loom_metal_matrix_is_index_constant(module, fact.shape_value_ids[0],
                                             16) &&
         loom_metal_matrix_is_index_constant(module, fact.shape_value_ids[1],
                                             16);
}

bool loom_metal_matrix_is_wave32_accumulator(const loom_module_t* module,
                                             loom_value_id_t value_id) {
  const loom_type_t type = loom_module_value_type(module, value_id);
  uint64_t count = 0;
  return loom_type_is_vector(type) &&
         loom_type_element_type(type) == LOOM_SCALAR_TYPE_F32 &&
         loom_type_static_element_count(type, &count) && count == 8;
}

// The lhs and rhs fragments select the realization; vector.mma requires its
// init in the accumulator layout of that realization, so the init needs only
// its payload type. Its fragment fact may be unavailable while loop-carried
// producers are being rewritten.
bool loom_metal_matrix_is_wave32_mma(const loom_module_t* module,
                                     const loom_value_fact_table_t* fact_table,
                                     const loom_op_t* op) {
  if (!loom_vector_mma_isa(op) || fact_table == NULL ||
      loom_type_element_type(
          loom_module_value_type(module, loom_vector_mma_lhs(op))) !=
          loom_type_element_type(
              loom_module_value_type(module, loom_vector_mma_rhs(op)))) {
    return false;
  }
  return loom_metal_matrix_is_wave32_accumulator(module,
                                                 loom_vector_mma_init(op)) &&
         loom_metal_matrix_is_wave32_accumulator(module,
                                                 loom_vector_mma_result(op)) &&
         loom_metal_matrix_is_wave32_source(
             module, fact_table, loom_vector_mma_lhs(op),
             LOOM_VECTOR_FRAGMENT_ROLE_FLAG_LHS) &&
         loom_metal_matrix_is_wave32_source(module, fact_table,
                                            loom_vector_mma_rhs(op),
                                            LOOM_VECTOR_FRAGMENT_ROLE_FLAG_RHS);
}

iree_status_t loom_metal_descriptor_matrix_query(
    void* user_data,
    const loom_target_contract_query_environment_t* environment,
    const loom_target_contract_descriptor_matrix_rule_t* rule,
    const loom_op_t* source_op, const loom_contract_request_t* contract_request,
    loom_target_contract_query_result_t* out_result) {
  (void)user_data;
  *out_result = loom_target_contract_query_result_empty();
  if (contract_request->kind != LOOM_CONTRACT_KIND_MATRIX_MULTIPLY ||
      contract_request->capability_class !=
          LOOM_CONTRACT_CAPABILITY_CLASS_MATRIX) {
    return loom_low_lower_descriptor_matrix_reject(
        environment, rule, source_op, IREE_SV("matrix_request"),
        LOOM_CONTRACT_REJECTION_INVALID_REQUEST, 0, 0, out_result);
  }
  // Neither matmul2d nor simdgroup_matrix saturates integer accumulation.
  if (iree_any_bit_set(
          contract_request->result.encoded.required_capability_flags,
          LOOM_CONTRACT_CAPABILITY_CLAMP)) {
    return loom_low_lower_descriptor_matrix_reject(
        environment, rule, source_op, IREE_SV("saturating_accumulation"),
        LOOM_CONTRACT_REJECTION_CAPABILITY, 0, 0, out_result);
  }
  // The neural accelerators take every request they can express; the shader
  // cores' simdgroup_matrix takes the rest.
  if (loom_metal_tensor_ops_matmul_is_legal(environment, source_op,
                                            contract_request)) {
    const loom_low_descriptor_t* descriptor =
        loom_low_descriptor_set_descriptor_at(
            environment->descriptor_set,
            METAL_AIR_CORE_DESCRIPTOR_REF_TENSOR_OPS_MATMUL2D);
    if (descriptor != NULL) {
      out_result->outcome = LOOM_TARGET_CONTRACT_QUERY_LEGAL;
      out_result->selected_descriptor = descriptor;
      return iree_ok_status();
    }
  }
  // Lowering executes a wave32 product (lower/matrix_fragment.c) on the neural
  // accelerators' 16x16x16 instruction, or as eight steps of simdgroup_matrix
  // on a target row without them. Its tiles pair 16-bit operand elements, so
  // only f16 and bf16 operands qualify.
  if (loom_metal_matrix_is_wave32_request(contract_request)) {
    iree_string_view_t reason = iree_string_view_empty();
    loom_contract_rejection_bits_t rejection = LOOM_CONTRACT_REJECTION_NONE;
    if (!loom_metal_simdgroup_matrix_is_available(environment)) {
      reason = IREE_SV("simdgroup_matrix_feature");
      rejection = LOOM_CONTRACT_REJECTION_CAPABILITY;
    } else if (!loom_metal_wave32_mma_types_are_supported(
                   contract_request->lhs.numeric_type,
                   contract_request->rhs.numeric_type,
                   contract_request->accumulator.numeric_type,
                   contract_request->result.numeric_type)) {
      reason = IREE_SV("wave32_numeric_types");
      rejection = LOOM_CONTRACT_REJECTION_NUMERIC;
    } else if (!loom_metal_matrix_is_wave32_mma(environment->module,
                                                environment->fact_table,
                                                source_op)) {
      reason = IREE_SV("wave32_fragments");
      rejection = LOOM_CONTRACT_REJECTION_FRAGMENT;
    }
    if (rejection == LOOM_CONTRACT_REJECTION_NONE) {
      out_result->outcome = LOOM_TARGET_CONTRACT_QUERY_LEGAL;
      out_result->selected_descriptor = loom_low_descriptor_set_descriptor_at(
          environment->descriptor_set,
          METAL_AIR_CORE_DESCRIPTOR_REF_SIMDGROUP_MATRIX_MMA);
    } else {
      IREE_RETURN_IF_ERROR(loom_low_lower_descriptor_matrix_reject(
          environment, rule, source_op, reason, rejection, 0, 0, out_result));
    }
    out_result->selected_matrix_fragment_layout = &kLoomMetalWave32Layout;
    return iree_ok_status();
  }
  const loom_contract_shape_t* shape = &contract_request->shape;
  if (shape->block_count != 1 || shape->m != LOOM_METAL_SIMDGROUP_MATRIX_SIZE ||
      shape->n != LOOM_METAL_SIMDGROUP_MATRIX_SIZE ||
      shape->k != LOOM_METAL_SIMDGROUP_MATRIX_SIZE) {
    return loom_low_lower_descriptor_matrix_reject(
        environment, rule, source_op, IREE_SV("simdgroup_matrix_8x8x8_shape"),
        LOOM_CONTRACT_REJECTION_SHAPE, 0, 0, out_result);
  }
  if (!loom_metal_matrix_types_are_native(contract_request)) {
    return loom_low_lower_descriptor_matrix_reject(
        environment, rule, source_op, IREE_SV("simdgroup_matrix_operand_types"),
        LOOM_CONTRACT_REJECTION_NUMERIC, 0, 0, out_result);
  }
  const loom_low_descriptor_t* descriptor =
      loom_low_descriptor_set_descriptor_at(
          environment->descriptor_set,
          METAL_AIR_CORE_DESCRIPTOR_REF_SIMDGROUP_MATRIX_MMA);
  if (descriptor == NULL) {
    return loom_low_lower_descriptor_matrix_reject(
        environment, rule, source_op, IREE_SV("descriptor_set_packet"),
        LOOM_CONTRACT_REJECTION_CAPABILITY, 0, 0, out_result);
  }
  out_result->outcome = LOOM_TARGET_CONTRACT_QUERY_LEGAL;
  out_result->selected_descriptor = descriptor;
  return iree_ok_status();
}
