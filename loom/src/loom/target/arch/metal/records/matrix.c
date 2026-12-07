// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/metal/records/matrix.h"

#include "loom/target/arch/metal/records/target_records.h"

bool loom_metal_simdgroup_matrix_types_are_supported(
    loom_contract_numeric_type_t lhs, loom_contract_numeric_type_t rhs,
    loom_contract_numeric_type_t accumulator,
    loom_contract_numeric_type_t result) {
  if (lhs != rhs || accumulator != result) {
    return false;
  }
  if (lhs != LOOM_CONTRACT_NUMERIC_F16 && lhs != LOOM_CONTRACT_NUMERIC_BF16 &&
      lhs != LOOM_CONTRACT_NUMERIC_F32) {
    return false;
  }
  return accumulator == LOOM_CONTRACT_NUMERIC_F32 ||
         (lhs == LOOM_CONTRACT_NUMERIC_F16 &&
          accumulator == LOOM_CONTRACT_NUMERIC_F16);
}

bool loom_metal_wave32_mma_types_are_supported(
    loom_contract_numeric_type_t lhs, loom_contract_numeric_type_t rhs,
    loom_contract_numeric_type_t accumulator,
    loom_contract_numeric_type_t result) {
  return lhs != LOOM_CONTRACT_NUMERIC_F32 &&
         accumulator == LOOM_CONTRACT_NUMERIC_F32 &&
         loom_metal_simdgroup_matrix_types_are_supported(lhs, rhs, accumulator,
                                                         result);
}

// Metal 4 tensor-operation matmul2d over register operands of one SIMD-group
// (execution_simdgroup, every operand a cooperative tensor), measured on M5
// (bd-28z.8.7.7). Each operand is a row-major grid of 16x16 blocks holding 8
// elements per lane, so an RxC operand holds R*C/32 elements per lane.
typedef struct loom_metal_tensor_ops_shape_t {
  uint8_t m;
  uint8_t n;
  uint8_t k;
} loom_metal_tensor_ops_shape_t;

// MPPTensorOpsMatMul2dImpl.h also asks for at least one 32 when both inputs are
// cooperative tensors. That limits the header, not the 16x16x16 intrinsic every
// shape is built from.
// Shapes with a 32x32 operand hold 32 elements per lane, which metal.value
// carries only on targets with LOOM_METAL_MATRIX_FEATURE_TENSOR_OPS
// (LOOM_METAL_WIDE_VALUE_MAX_LANES).
static const loom_metal_tensor_ops_shape_t kLoomMetalTensorOpsShapes[] = {
    {16, 16, 16}, {16, 32, 16}, {32, 16, 16}, {16, 16, 32},
    {32, 32, 16}, {16, 32, 32}, {32, 16, 32}, {32, 32, 32},
};

typedef struct loom_metal_tensor_ops_types_t {
  loom_contract_numeric_type_t lhs;
  loom_contract_numeric_type_t rhs;
  loom_contract_numeric_type_t accumulator;
} loom_metal_tensor_ops_types_t;

// Operand types with `run_cooperative_<lhs>_<rhs>_<acc>` helpers in the macOS
// 26.2 ABI; the emitter calls the 16x16x16 intrinsics those helpers reduce to.
// i8 operands and i32 accumulators use the same 16x16-block layout as the
// floating-point types (bd-28z.8.21.19). ui8_ui8_i32 also exists, but
// vector.mma operands carry no signedness.
//
// No row may name an f32 input. The hardware truncates f32 inputs toward zero
// to 11 significand bits (measured on M5 Max, bd-28z.8.23.8), and the helpers
// use it for them only under relaxed_precision. Those rows are TF32, which a
// source selects with an #encoding.operand<element_format=tf32> fragment. Other
// targets round TF32 differently, so results are not bit-equal across targets.
// The accumulator is full f32, and f16 and bf16 inputs fit in 11 bits.
static const loom_metal_tensor_ops_types_t kLoomMetalTensorOpsTypes[] = {
    {LOOM_CONTRACT_NUMERIC_F16, LOOM_CONTRACT_NUMERIC_F16,
     LOOM_CONTRACT_NUMERIC_F32},
    {LOOM_CONTRACT_NUMERIC_BF16, LOOM_CONTRACT_NUMERIC_BF16,
     LOOM_CONTRACT_NUMERIC_F32},
    {LOOM_CONTRACT_NUMERIC_F16, LOOM_CONTRACT_NUMERIC_F16,
     LOOM_CONTRACT_NUMERIC_F16},
    {LOOM_CONTRACT_NUMERIC_BF16, LOOM_CONTRACT_NUMERIC_BF16,
     LOOM_CONTRACT_NUMERIC_BF16},
    {LOOM_CONTRACT_NUMERIC_F16, LOOM_CONTRACT_NUMERIC_BF16,
     LOOM_CONTRACT_NUMERIC_F32},
    {LOOM_CONTRACT_NUMERIC_BF16, LOOM_CONTRACT_NUMERIC_F16,
     LOOM_CONTRACT_NUMERIC_F32},
    {LOOM_CONTRACT_NUMERIC_TF32, LOOM_CONTRACT_NUMERIC_TF32,
     LOOM_CONTRACT_NUMERIC_F32},
    {LOOM_CONTRACT_NUMERIC_BF16, LOOM_CONTRACT_NUMERIC_TF32,
     LOOM_CONTRACT_NUMERIC_F32},
    {LOOM_CONTRACT_NUMERIC_TF32, LOOM_CONTRACT_NUMERIC_BF16,
     LOOM_CONTRACT_NUMERIC_F32},
    {LOOM_CONTRACT_NUMERIC_F16, LOOM_CONTRACT_NUMERIC_TF32,
     LOOM_CONTRACT_NUMERIC_F32},
    {LOOM_CONTRACT_NUMERIC_TF32, LOOM_CONTRACT_NUMERIC_F16,
     LOOM_CONTRACT_NUMERIC_F32},
    {LOOM_CONTRACT_NUMERIC_I8, LOOM_CONTRACT_NUMERIC_I8,
     LOOM_CONTRACT_NUMERIC_I32},
};

bool loom_metal_tensor_ops_matmul_shape_is_supported(int64_t m, int64_t n,
                                                     int64_t k) {
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(kLoomMetalTensorOpsShapes);
       ++i) {
    const loom_metal_tensor_ops_shape_t* shape = &kLoomMetalTensorOpsShapes[i];
    if (m == shape->m && n == shape->n && k == shape->k) {
      return true;
    }
  }
  return false;
}

bool loom_metal_tensor_ops_matmul_types_are_supported(
    loom_contract_numeric_type_t lhs, loom_contract_numeric_type_t rhs,
    loom_contract_numeric_type_t accumulator,
    loom_contract_numeric_type_t result) {
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(kLoomMetalTensorOpsTypes);
       ++i) {
    const loom_metal_tensor_ops_types_t* types = &kLoomMetalTensorOpsTypes[i];
    if (lhs == types->lhs && rhs == types->rhs &&
        accumulator == types->accumulator && result == types->accumulator) {
      return true;
    }
  }
  return false;
}

// Every operand must fit the metal.value carrier of a tensor-operation target.
static bool loom_metal_tensor_ops_matmul_fits_carrier(int64_t m, int64_t n,
                                                      int64_t k) {
  return loom_metal_tensor_ops_lane_element_count(m, k) <=
             LOOM_METAL_WIDE_VALUE_MAX_LANES &&
         loom_metal_tensor_ops_lane_element_count(k, n) <=
             LOOM_METAL_WIDE_VALUE_MAX_LANES &&
         loom_metal_tensor_ops_lane_element_count(m, n) <=
             LOOM_METAL_WIDE_VALUE_MAX_LANES;
}

// Mirrors the order of loom_metal_descriptor_matrix_query: neural-accelerator
// matmul2d first, then the shader cores' simdgroup_matrix. A query names no
// operand layout, and shared kernels that ask for 16x16x16 hold wave32
// operands, so that shape answers for the wave32 types alone.
loom_target_condition_outcome_t loom_metal_target_facts_evaluate_matrix_mma(
    const loom_target_facts_t* facts,
    const loom_target_matrix_mma_query_t* query) {
  if (facts->selector >= loom_metal_target_bundles.count ||
      loom_metal_target_bundles.values[facts->selector] == NULL) {
    return LOOM_TARGET_CONDITION_UNKNOWN;
  }
  loom_contract_numeric_type_t lhs = LOOM_CONTRACT_NUMERIC_UNKNOWN;
  loom_contract_numeric_type_t rhs = LOOM_CONTRACT_NUMERIC_UNKNOWN;
  loom_contract_numeric_type_t accumulator = LOOM_CONTRACT_NUMERIC_UNKNOWN;
  if (!loom_contract_numeric_type_from_target_matrix_element_type(query->lhs,
                                                                  &lhs) ||
      !loom_contract_numeric_type_from_target_matrix_element_type(query->rhs,
                                                                  &rhs) ||
      !loom_contract_numeric_type_from_target_matrix_element_type(
          query->accumulator, &accumulator)) {
    return LOOM_TARGET_CONDITION_REJECT;
  }
  const loom_metal_matrix_feature_bits_t features =
      loom_metal_target_matrix_features(facts->selector);
  const bool is_wave32_shape = query->m == LOOM_METAL_WAVE32_MMA_SIZE &&
                               query->n == LOOM_METAL_WAVE32_MMA_SIZE &&
                               query->k == LOOM_METAL_WAVE32_MMA_SIZE;
  if (iree_all_bits_set(features, LOOM_METAL_MATRIX_FEATURE_TENSOR_OPS) &&
      !is_wave32_shape &&
      loom_metal_tensor_ops_matmul_shape_is_supported(query->m, query->n,
                                                      query->k) &&
      loom_metal_tensor_ops_matmul_fits_carrier(query->m, query->n, query->k) &&
      loom_metal_tensor_ops_matmul_types_are_supported(lhs, rhs, accumulator,
                                                       accumulator)) {
    return LOOM_TARGET_CONDITION_MATCH;
  }
  if (iree_all_bits_set(features, LOOM_METAL_MATRIX_FEATURE_SIMDGROUP_MATRIX) &&
      is_wave32_shape &&
      loom_metal_wave32_mma_types_are_supported(lhs, rhs, accumulator,
                                                accumulator)) {
    return LOOM_TARGET_CONDITION_MATCH;
  }
  if (iree_all_bits_set(features, LOOM_METAL_MATRIX_FEATURE_SIMDGROUP_MATRIX) &&
      query->m == LOOM_METAL_SIMDGROUP_MATRIX_SIZE &&
      query->n == LOOM_METAL_SIMDGROUP_MATRIX_SIZE &&
      query->k == LOOM_METAL_SIMDGROUP_MATRIX_SIZE &&
      loom_metal_simdgroup_matrix_types_are_supported(lhs, rhs, accumulator,
                                                      accumulator)) {
    return LOOM_TARGET_CONDITION_MATCH;
  }
  return LOOM_TARGET_CONDITION_REJECT;
}
