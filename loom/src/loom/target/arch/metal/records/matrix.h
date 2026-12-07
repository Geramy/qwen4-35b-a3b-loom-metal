// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Native matrix multiply-accumulate legality of Metal target rows.
//
// Source lowering (lower/matrix.c) and target-neutral matrix capability
// requirements both answer from these tables.

#ifndef LOOM_TARGET_ARCH_METAL_RECORDS_MATRIX_H_
#define LOOM_TARGET_ARCH_METAL_RECORDS_MATRIX_H_

#include "loom/analysis/contract.h"
#include "loom/target/facts.h"

#ifdef __cplusplus
extern "C" {
#endif

// Edge of the square tile of one simdgroup_matrix multiply-accumulate.
#define LOOM_METAL_SIMDGROUP_MATRIX_SIZE 8

// Returns whether air.simdgroup_matrix_8x8_multiply_accumulate accepts these
// operand types: f16 x f16 + f32, bf16 x bf16 + f32, f32 x f32 + f32 and
// f16 x f16 + f16.
bool loom_metal_simdgroup_matrix_types_are_supported(
    loom_contract_numeric_type_t lhs, loom_contract_numeric_type_t rhs,
    loom_contract_numeric_type_t accumulator,
    loom_contract_numeric_type_t result);

// Edge of the square wave32 tile. Lowering runs it on the neural accelerators'
// 16x16x16 instruction where the target has tensor operations and as eight
// simdgroup_matrix steps elsewhere.
#define LOOM_METAL_WAVE32_MMA_SIZE 16

// Returns whether the wave32 16x16x16 realizations accept these operand types:
// f16 x f16 + f32 and bf16 x bf16 + f32, the 16-bit operand fragments and f32
// accumulator tiles it converts.
bool loom_metal_wave32_mma_types_are_supported(
    loom_contract_numeric_type_t lhs, loom_contract_numeric_type_t rhs,
    loom_contract_numeric_type_t accumulator,
    loom_contract_numeric_type_t result);

// Returns whether tensor-operation matmul2d accepts an M x N x K tile whose
// operands are all cooperative tensors of one SIMD-group.
bool loom_metal_tensor_ops_matmul_shape_is_supported(int64_t m, int64_t n,
                                                     int64_t k);

// Returns whether tensor-operation matmul2d has a cooperative helper for these
// operand types. f32 inputs are never supported, only TF32, which the hardware
// truncates to 11 significand bits: see kLoomMetalTensorOpsTypes.
bool loom_metal_tensor_ops_matmul_types_are_supported(
    loom_contract_numeric_type_t lhs, loom_contract_numeric_type_t rhs,
    loom_contract_numeric_type_t accumulator,
    loom_contract_numeric_type_t result);

// Returns the elements each SIMD-group lane holds of a |rows| x |columns|
// tensor-operation cooperative tensor.
static inline int64_t loom_metal_tensor_ops_lane_element_count(
    int64_t rows, int64_t columns) {
  return rows * columns / 32;
}

// Target-neutral matrix capability of Metal facts
// (loom_target_fact_evaluate_matrix_mma_fn_t).
loom_target_condition_outcome_t loom_metal_target_facts_evaluate_matrix_mma(
    const loom_target_facts_t* facts,
    const loom_target_matrix_mma_query_t* query);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_METAL_RECORDS_MATRIX_H_
