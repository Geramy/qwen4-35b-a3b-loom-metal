// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/metal/math_policy.h"

#include <utility>

#include "iree/testing/gtest.h"
#include "loom/ir/types.h"
#include "loom/target/arch/metal/records/target_records.h"
#include "loom/target/math_policy.h"
#include "loom/target/types.h"

namespace {

loom_target_math_policy_decision_t Query(loom_target_math_op_t operation,
                                         loom_scalar_type_t element, int lanes,
                                         loom_target_math_fastmath_flags_t flags) {
  loom_target_math_policy_registry_t registry = {};
  loom_metal_math_policy_registry_initialize(&registry);
  const auto* policy = loom_target_math_policy_registry_lookup(
      &registry, LOOM_METAL_AIR_CORE_STABLE_ID);
  EXPECT_NE(policy, nullptr);
  static const loom_target_config_t config = {};
  static const loom_target_bundle_t bundle = {.config = &config};
  const loom_target_math_query_t query = {
      .target_bundle = &bundle,
      .math_op = operation,
      .lane_domain = lanes ? LOOM_TARGET_MATH_LANE_DOMAIN_VECTOR
                           : LOOM_TARGET_MATH_LANE_DOMAIN_SCALAR,
      .value_type = lanes ? loom_type_shaped_1d(LOOM_TYPE_VECTOR, element,
                                                loom_dim_pack_static(lanes), 0)
                          : loom_type_scalar(element),
      .element_type = element,
      .fastmath_flags = flags,
  };
  loom_target_math_policy_decision_t decision = {};
  loom_target_math_policy_query(policy, &query, &decision);
  return decision;
}

TEST(MetalMathPolicyTest, TranscendentalsRequireApproximateFunctions) {
  for (auto operation :
       {LOOM_TARGET_MATH_OP_EXPF, LOOM_TARGET_MATH_OP_LOGF, LOOM_TARGET_MATH_OP_LOG2F,
        LOOM_TARGET_MATH_OP_TANF,
        LOOM_TARGET_MATH_OP_ASINF,
        LOOM_TARGET_MATH_OP_ACOSF,
        LOOM_TARGET_MATH_OP_ATANF,
        LOOM_TARGET_MATH_OP_ATAN2F,
        LOOM_TARGET_MATH_OP_SINHF,
        LOOM_TARGET_MATH_OP_COSHF,
        LOOM_TARGET_MATH_OP_TANHF,
        LOOM_TARGET_MATH_OP_POWF}) {
    SCOPED_TRACE(operation);
    for (auto element : {LOOM_SCALAR_TYPE_F16, LOOM_SCALAR_TYPE_F32}) {
      SCOPED_TRACE(element);
      for (int lanes : {0, 1, 4}) {
        SCOPED_TRACE(lanes);
        EXPECT_EQ(Query(operation, element, lanes,
                        LOOM_TARGET_MATH_FASTMATH_FLAG_AFN)
                      .action,
                  LOOM_TARGET_MATH_POLICY_ACTION_KEEP);
        EXPECT_EQ(Query(operation, element, lanes,
                        LOOM_TARGET_MATH_FASTMATH_FLAG_NONE)
                      .action,
                  LOOM_TARGET_MATH_POLICY_ACTION_REJECT);
      }
    }
  }
}

TEST(MetalMathPolicyTest, StrictF32Exp2UsesPreciseLibrary) {
  for (int lanes : {0, 1, 4}) {
    SCOPED_TRACE(lanes);
    EXPECT_EQ(Query(LOOM_TARGET_MATH_OP_EXP2F, LOOM_SCALAR_TYPE_F32, lanes,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_NONE)
                  .action,
              LOOM_TARGET_MATH_POLICY_ACTION_KEEP);
    EXPECT_EQ(Query(LOOM_TARGET_MATH_OP_EXP2F, LOOM_SCALAR_TYPE_F32, lanes,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_AFN)
                  .action,
              LOOM_TARGET_MATH_POLICY_ACTION_KEEP);
    EXPECT_EQ(Query(LOOM_TARGET_MATH_OP_EXP2F, LOOM_SCALAR_TYPE_F16, lanes,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_AFN)
                  .action,
              LOOM_TARGET_MATH_POLICY_ACTION_KEEP);
    // AIR has no precise half exp2; strict f16 still needs afn.
    EXPECT_EQ(Query(LOOM_TARGET_MATH_OP_EXP2F, LOOM_SCALAR_TYPE_F16, lanes,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_NONE)
                  .action,
              LOOM_TARGET_MATH_POLICY_ACTION_REJECT);
  }
}

TEST(MetalMathPolicyTest, ArithmeticIsNativeAndBfloatWidens) {
  for (auto operation : {LOOM_TARGET_MATH_OP_ADDF, LOOM_TARGET_MATH_OP_MULF,
                         LOOM_TARGET_MATH_OP_DIVF}) {
    SCOPED_TRACE(operation);
    for (auto element : {LOOM_SCALAR_TYPE_F16, LOOM_SCALAR_TYPE_F32}) {
      EXPECT_EQ(Query(operation, element, 0, LOOM_TARGET_MATH_FASTMATH_FLAG_NONE)
                    .action,
                LOOM_TARGET_MATH_POLICY_ACTION_KEEP);
    }
    const auto decision = Query(operation, LOOM_SCALAR_TYPE_BF16, 4,
                                LOOM_TARGET_MATH_FASTMATH_FLAG_NONE);
    EXPECT_EQ(decision.action, LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
    EXPECT_EQ(decision.recipe, LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND);
  }
}

TEST(MetalMathPolicyTest, RemainderIsNativeInF32AndWidensNarrow) {
  for (int lanes : {0, 4}) {
    SCOPED_TRACE(lanes);
    EXPECT_EQ(Query(LOOM_TARGET_MATH_OP_REMF, LOOM_SCALAR_TYPE_F32, lanes,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_NONE)
                  .action,
              LOOM_TARGET_MATH_POLICY_ACTION_KEEP);
    for (auto element : {LOOM_SCALAR_TYPE_F16, LOOM_SCALAR_TYPE_BF16,
                         LOOM_SCALAR_TYPE_F8E4M3, LOOM_SCALAR_TYPE_F8E5M2}) {
      SCOPED_TRACE(element);
      const auto decision = Query(LOOM_TARGET_MATH_OP_REMF, element, lanes,
                                  LOOM_TARGET_MATH_FASTMATH_FLAG_NONE);
      EXPECT_EQ(decision.action, LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
      EXPECT_EQ(decision.recipe, LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND);
    }
  }
}

TEST(MetalMathPolicyTest, Float8ArithmeticAndRoundingWiden) {
  for (auto element : {LOOM_SCALAR_TYPE_F8E4M3, LOOM_SCALAR_TYPE_F8E5M2}) {
    SCOPED_TRACE(element);
    for (auto operation : {LOOM_TARGET_MATH_OP_ADDF, LOOM_TARGET_MATH_OP_SUBF,
                           LOOM_TARGET_MATH_OP_MULF, LOOM_TARGET_MATH_OP_DIVF,
                           LOOM_TARGET_MATH_OP_CEILF, LOOM_TARGET_MATH_OP_FLOORF,
                           LOOM_TARGET_MATH_OP_ROUNDF,
                           LOOM_TARGET_MATH_OP_ROUNDEVENF,
                           LOOM_TARGET_MATH_OP_TRUNCF}) {
      SCOPED_TRACE(operation);
      for (int lanes : {0, 4}) {
        const auto decision =
            Query(operation, element, lanes, LOOM_TARGET_MATH_FASTMATH_FLAG_NONE);
        EXPECT_EQ(decision.action, LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
        EXPECT_EQ(decision.recipe, LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND);
      }
    }
  }
}

TEST(MetalMathPolicyTest, ErfFamilyUsesRationalRecipe) {
  const auto erf = Query(LOOM_TARGET_MATH_OP_ERFF, LOOM_SCALAR_TYPE_F32, 4,
                         LOOM_TARGET_MATH_FASTMATH_FLAG_NONE);
  EXPECT_EQ(erf.action, LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
  EXPECT_EQ(erf.recipe, LOOM_TARGET_MATH_RECIPE_ERF_RATIONAL_F32);
  const auto gelu = Query(LOOM_TARGET_MATH_OP_GELUF_ERF, LOOM_SCALAR_TYPE_F32,
                          0, LOOM_TARGET_MATH_FASTMATH_FLAG_NONE);
  EXPECT_EQ(gelu.action, LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
  EXPECT_EQ(gelu.recipe, LOOM_TARGET_MATH_RECIPE_GELU_ERF_F32);
}

TEST(MetalMathPolicyTest, Expm1UsesSharedExponentialAndWidensNarrow) {
  for (int lanes : {0, 4}) {
    SCOPED_TRACE(lanes);
    const auto f32 = Query(LOOM_TARGET_MATH_OP_EXPM1F, LOOM_SCALAR_TYPE_F32,
                           lanes, LOOM_TARGET_MATH_FASTMATH_FLAG_AFN);
    EXPECT_EQ(f32.action, LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
    EXPECT_EQ(f32.recipe, LOOM_TARGET_MATH_RECIPE_APPROXIMATE_EXPONENTIAL);
    EXPECT_EQ(Query(LOOM_TARGET_MATH_OP_EXPM1F, LOOM_SCALAR_TYPE_F32, lanes,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_NONE)
                  .action,
              LOOM_TARGET_MATH_POLICY_ACTION_REJECT);
    for (auto element : {LOOM_SCALAR_TYPE_F16, LOOM_SCALAR_TYPE_BF16,
                         LOOM_SCALAR_TYPE_F8E4M3, LOOM_SCALAR_TYPE_F8E5M2}) {
      SCOPED_TRACE(element);
      const auto narrow = Query(LOOM_TARGET_MATH_OP_EXPM1F, element, lanes,
                                LOOM_TARGET_MATH_FASTMATH_FLAG_AFN);
      EXPECT_EQ(narrow.action, LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
      EXPECT_EQ(narrow.recipe, LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND);
      EXPECT_EQ(Query(LOOM_TARGET_MATH_OP_EXPM1F, element, lanes,
                      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE)
                    .action,
                LOOM_TARGET_MATH_POLICY_ACTION_REJECT);
    }
    // bf16 and fp8 exp/exp2 widen; f16 keeps the native AIR function.
    for (auto operation : {LOOM_TARGET_MATH_OP_EXPF, LOOM_TARGET_MATH_OP_EXP2F}) {
      SCOPED_TRACE(operation);
      EXPECT_EQ(Query(operation, LOOM_SCALAR_TYPE_F16, lanes,
                      LOOM_TARGET_MATH_FASTMATH_FLAG_AFN)
                    .action,
                LOOM_TARGET_MATH_POLICY_ACTION_KEEP);
      for (auto element : {LOOM_SCALAR_TYPE_BF16, LOOM_SCALAR_TYPE_F8E4M3}) {
        const auto narrow =
            Query(operation, element, lanes, LOOM_TARGET_MATH_FASTMATH_FLAG_AFN);
        EXPECT_EQ(narrow.action, LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
        EXPECT_EQ(narrow.recipe, LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND);
      }
    }
    // Apple GPUs have no f64; the policy keeps rejecting it.
    EXPECT_EQ(Query(LOOM_TARGET_MATH_OP_EXPM1F, LOOM_SCALAR_TYPE_F64, lanes,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_AFN)
                  .action,
              LOOM_TARGET_MATH_POLICY_ACTION_REJECT);
  }
}

TEST(MetalMathPolicyTest, InverseHyperbolicsUseSharedRecipe) {
  for (auto operation : {LOOM_TARGET_MATH_OP_ASINHF, LOOM_TARGET_MATH_OP_ACOSHF,
                         LOOM_TARGET_MATH_OP_ATANHF}) {
    SCOPED_TRACE(operation);
    const auto f32 = Query(operation, LOOM_SCALAR_TYPE_F32, 4,
                           LOOM_TARGET_MATH_FASTMATH_FLAG_AFN);
    EXPECT_EQ(f32.action, LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
    EXPECT_EQ(f32.recipe, LOOM_TARGET_MATH_RECIPE_INVERSE_HYPERBOLIC_F32);
    EXPECT_EQ(f32.evaluation.kind, LOOM_TARGET_MATH_EVALUATION_SOURCE);
    EXPECT_EQ(f32.evaluation.accumulator_element_type, LOOM_SCALAR_TYPE_F32);
    EXPECT_EQ(Query(operation, LOOM_SCALAR_TYPE_F32, 0,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_NONE)
                  .action,
              LOOM_TARGET_MATH_POLICY_ACTION_REJECT);
    for (auto element : {LOOM_SCALAR_TYPE_F16, LOOM_SCALAR_TYPE_BF16,
                         LOOM_SCALAR_TYPE_F8E4M3, LOOM_SCALAR_TYPE_F8E5M2}) {
      SCOPED_TRACE(element);
      const auto narrow =
          Query(operation, element, 0, LOOM_TARGET_MATH_FASTMATH_FLAG_AFN);
      EXPECT_EQ(narrow.action, LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
      EXPECT_EQ(narrow.recipe, LOOM_TARGET_MATH_RECIPE_INVERSE_HYPERBOLIC_F32);
      EXPECT_EQ(narrow.evaluation.kind, LOOM_TARGET_MATH_EVALUATION_WIDENED);
      EXPECT_EQ(narrow.evaluation.accumulator_element_type,
                LOOM_SCALAR_TYPE_F32);
    }
  }
}

TEST(MetalMathPolicyTest, StrictRootsUseExactForms) {
  // air.sqrt.f32 is correctly rounded on every non-subnormal input.
  for (int lanes : {0, 1, 4}) {
    SCOPED_TRACE(lanes);
    EXPECT_EQ(Query(LOOM_TARGET_MATH_OP_SQRTF, LOOM_SCALAR_TYPE_F32, lanes,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_NONE)
                  .action,
              LOOM_TARGET_MATH_POLICY_ACTION_KEEP);
  }
  EXPECT_EQ(Query(LOOM_TARGET_MATH_OP_SQRTF, LOOM_SCALAR_TYPE_F16, 0,
                  LOOM_TARGET_MATH_FASTMATH_FLAG_NONE)
                .action,
            LOOM_TARGET_MATH_POLICY_ACTION_REJECT);
  const auto rsqrt_decision = Query(LOOM_TARGET_MATH_OP_RSQRTF,
                                    LOOM_SCALAR_TYPE_F32, 4,
                                    LOOM_TARGET_MATH_FASTMATH_FLAG_NONE);
  EXPECT_EQ(rsqrt_decision.action, LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
  EXPECT_EQ(rsqrt_decision.recipe, LOOM_TARGET_MATH_RECIPE_RSQRT_SQRT_DIV);
  EXPECT_EQ(Query(LOOM_TARGET_MATH_OP_SQRTF, LOOM_SCALAR_TYPE_F32, 0,
                  LOOM_TARGET_MATH_FASTMATH_FLAG_AFN)
                .action,
            LOOM_TARGET_MATH_POLICY_ACTION_KEEP);
}

TEST(MetalMathPolicyTest, TurnsTrigExpandsOnlyWithApproximateFunctions) {
  const std::pair<loom_target_math_op_t, loom_target_math_recipe_t> cases[] = {
      {LOOM_TARGET_MATH_OP_SINTURNSF,
       LOOM_TARGET_MATH_RECIPE_APPROXIMATE_SIN_TURNS_F32},
      {LOOM_TARGET_MATH_OP_COSTURNSF,
       LOOM_TARGET_MATH_RECIPE_APPROXIMATE_COS_TURNS_F32},
  };
  for (const auto& [operation, recipe] : cases) {
    SCOPED_TRACE(operation);
    for (int lanes : {0, 1, 4}) {
      SCOPED_TRACE(lanes);
      const auto decision = Query(operation, LOOM_SCALAR_TYPE_F32, lanes,
                                  LOOM_TARGET_MATH_FASTMATH_FLAG_AFN);
      EXPECT_EQ(decision.action, LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
      EXPECT_EQ(decision.recipe, recipe);
      EXPECT_EQ(Query(operation, LOOM_SCALAR_TYPE_F32, lanes,
                      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE)
                    .action,
                LOOM_TARGET_MATH_POLICY_ACTION_REJECT);
    }
  }
}

TEST(MetalMathPolicyTest, TranscendentalsWidenNarrow) {
  const struct {
    loom_target_math_op_t operation;
    bool native_f16;
  } cases[] = {
      {LOOM_TARGET_MATH_OP_LOGF, true},
      {LOOM_TARGET_MATH_OP_LOG2F, true},
      {LOOM_TARGET_MATH_OP_LOG10F, true},
      {LOOM_TARGET_MATH_OP_LOG1PF, false},
      {LOOM_TARGET_MATH_OP_SINF, true},
      {LOOM_TARGET_MATH_OP_COSF, true},
      {LOOM_TARGET_MATH_OP_SINTURNSF, false},
      {LOOM_TARGET_MATH_OP_COSTURNSF, false},
      {LOOM_TARGET_MATH_OP_TANF, true},
      {LOOM_TARGET_MATH_OP_ASINF, true},
      {LOOM_TARGET_MATH_OP_ACOSF, true},
      {LOOM_TARGET_MATH_OP_ATANF, true},
      {LOOM_TARGET_MATH_OP_ATAN2F, true},
      {LOOM_TARGET_MATH_OP_SINHF, true},
      {LOOM_TARGET_MATH_OP_COSHF, true},
      {LOOM_TARGET_MATH_OP_TANHF, true},
      {LOOM_TARGET_MATH_OP_POWF, true},
  };
  for (const auto& test_case : cases) {
    SCOPED_TRACE(test_case.operation);
    for (int lanes : {0, 4}) {
      SCOPED_TRACE(lanes);
      const auto f16 = Query(test_case.operation, LOOM_SCALAR_TYPE_F16, lanes,
                             LOOM_TARGET_MATH_FASTMATH_FLAG_AFN);
      if (test_case.native_f16) {
        EXPECT_EQ(f16.action, LOOM_TARGET_MATH_POLICY_ACTION_KEEP);
      } else {
        EXPECT_EQ(f16.recipe, LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND);
      }
      for (auto element : {LOOM_SCALAR_TYPE_BF16, LOOM_SCALAR_TYPE_F8E4M3,
                           LOOM_SCALAR_TYPE_F8E5M2}) {
        SCOPED_TRACE(element);
        const auto narrow = Query(test_case.operation, element, lanes,
                                  LOOM_TARGET_MATH_FASTMATH_FLAG_AFN);
        EXPECT_EQ(narrow.action, LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
        EXPECT_EQ(narrow.recipe, LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND);
        EXPECT_EQ(Query(test_case.operation, element, lanes,
                        LOOM_TARGET_MATH_FASTMATH_FLAG_NONE)
                      .action,
                  LOOM_TARGET_MATH_POLICY_ACTION_REJECT);
      }
    }
  }
  const auto log1p = Query(LOOM_TARGET_MATH_OP_LOG1PF, LOOM_SCALAR_TYPE_F32, 4,
                           LOOM_TARGET_MATH_FASTMATH_FLAG_AFN);
  EXPECT_EQ(log1p.action, LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
  EXPECT_EQ(log1p.recipe, LOOM_TARGET_MATH_RECIPE_APPROXIMATE_LOGARITHM);
}

TEST(MetalMathPolicyTest, F32TrigonometryIsNativeOnlyForFiniteInputs) {
  const loom_target_math_fastmath_flags_t afn =
      LOOM_TARGET_MATH_FASTMATH_FLAG_AFN;
  const loom_target_math_fastmath_flags_t finite =
      afn | LOOM_TARGET_MATH_FASTMATH_FLAG_NNAN |
      LOOM_TARGET_MATH_FASTMATH_FLAG_NINF;
  for (auto operation : {LOOM_TARGET_MATH_OP_SINF, LOOM_TARGET_MATH_OP_COSF}) {
    SCOPED_TRACE(operation);
    for (int lanes : {0, 1, 4}) {
      SCOPED_TRACE(lanes);
      EXPECT_EQ(Query(operation, LOOM_SCALAR_TYPE_F32, lanes, finite).action,
                LOOM_TARGET_MATH_POLICY_ACTION_KEEP);
      for (int flag : {LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
                       LOOM_TARGET_MATH_FASTMATH_FLAG_NNAN,
                       LOOM_TARGET_MATH_FASTMATH_FLAG_NINF}) {
        SCOPED_TRACE(flag);
        const auto decision =
            Query(operation, LOOM_SCALAR_TYPE_F32, lanes, afn | flag);
        EXPECT_EQ(decision.action, LOOM_TARGET_MATH_POLICY_ACTION_REWRITE);
        EXPECT_EQ(decision.recipe,
                  LOOM_TARGET_MATH_RECIPE_TRIGONOMETRIC_NONFINITE);
      }
      EXPECT_EQ(Query(operation, LOOM_SCALAR_TYPE_F16, lanes, afn).action,
                LOOM_TARGET_MATH_POLICY_ACTION_KEEP);
      for (auto element : {LOOM_SCALAR_TYPE_F16, LOOM_SCALAR_TYPE_F32}) {
        SCOPED_TRACE(element);
        EXPECT_EQ(Query(operation, element, lanes,
                        LOOM_TARGET_MATH_FASTMATH_FLAG_NONE)
                      .action,
                  LOOM_TARGET_MATH_POLICY_ACTION_REJECT);
      }
    }
  }
}

TEST(MetalMathPolicyTest, ContractionFusesNativeFloatsUpToCarrierWidth) {
  loom_target_math_policy_registry_t registry = {};
  loom_metal_math_policy_registry_initialize(&registry);
  const auto* policy = loom_target_math_policy_registry_lookup(
      &registry, LOOM_METAL_AIR_CORE_STABLE_ID);
  ASSERT_NE(policy, nullptr);
  static const loom_target_config_t config = {};
  static const loom_target_bundle_t bundle = {.config = &config};
  for (auto element :
       {LOOM_SCALAR_TYPE_F16, LOOM_SCALAR_TYPE_BF16, LOOM_SCALAR_TYPE_F32}) {
    SCOPED_TRACE(element);
    const bool native = element != LOOM_SCALAR_TYPE_BF16;
    EXPECT_EQ(loom_target_math_policy_prefers_fma(policy, &bundle,
                                                  loom_type_scalar(element), 0),
              native);
    for (int lanes = 1; lanes <= 17; ++lanes) {
      SCOPED_TRACE(lanes);
      const loom_type_t type = loom_type_shaped_1d(
          LOOM_TYPE_VECTOR, element, loom_dim_pack_static(lanes), 0);
      EXPECT_EQ(loom_target_math_policy_prefers_fma(policy, &bundle, type, 0),
                native && lanes >= 2 && lanes <= 16);
    }
    const loom_type_t rank_two =
        loom_type_shaped_2d(LOOM_TYPE_VECTOR, element, loom_dim_pack_static(2),
                            loom_dim_pack_static(2), 0);
    EXPECT_FALSE(
        loom_target_math_policy_prefers_fma(policy, &bundle, rank_two, 0));
  }
}

}  // namespace
