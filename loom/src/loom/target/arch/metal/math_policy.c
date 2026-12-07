// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/metal/math_policy.h"

#include <stddef.h>

#include "loom/target/arch/metal/records/target_records.h"

// Apple GPUs evaluate f16 and f32 arithmetic natively. The AIR math library
// provides relaxed-precision (fast) forms of the transcendental functions;
// those are legal only when the source op grants approximate functions.

#define LOOM_METAL_MATH_CONSTRAINTS(_)                                       \
  _(TRANSCENDENTAL_AFN, transcendental_afn, "math.transcendental.afn")       \
  _(ELEMENT_NATIVE_FLOAT, element_native_float, "math.element.native_float") \
  _(OP_NATIVE_FLOAT, op_native_float, "math.op.native_float")                \
  _(OP_SUPPORTED, op_supported, "math.op.supported")                         \
  _(RECIPE_RSQRT_SQRT_DIV, recipe_rsqrt_sqrt_div,                            \
    "math.recipe.rsqrt_sqrt_div")                                            \
  _(RECIPE_WIDEN_F32_ROUND, recipe_widen_f32_round,                          \
    "math.recipe.widen_f32_round")                                           \
  _(RECIPE_LOGISTIC_EXP2_F32, recipe_logistic_exp2_f32,                      \
    "math.recipe.logistic_exp2_f32")                                         \
  _(RECIPE_SILU_LOGISTIC_F32, recipe_silu_logistic_f32,                      \
    "math.recipe.silu_logistic_f32")                                         \
  _(RECIPE_SOFTPLUS_EXP2_F32, recipe_softplus_exp2_f32,                      \
    "math.recipe.softplus_exp2_f32")                                         \
  _(RECIPE_GELU_TANH_F32, recipe_gelu_tanh_f32, "math.recipe.gelu_tanh_f32") \
  _(RECIPE_GELU_LOGISTIC_F32, recipe_gelu_logistic_f32,                      \
    "math.recipe.gelu_logistic_f32")                                         \
  _(RECIPE_APPROXIMATE_SIN_TURNS_F32, recipe_approximate_sin_turns_f32,      \
    "math.recipe.approximate_sin_turns_f32")                                 \
  _(RECIPE_APPROXIMATE_COS_TURNS_F32, recipe_approximate_cos_turns_f32,      \
    "math.recipe.approximate_cos_turns_f32")                                 \
  _(RECIPE_TRIGONOMETRIC_NONFINITE, recipe_trigonometric_nonfinite,          \
    "math.recipe.trigonometric_nonfinite")                                   \
  _(TURNS_TRIG_EXACT_F32, turns_trig_exact_f32, "math.turns_trig.exact_f32") \
  _(RECIPE_ERF_RATIONAL_F32, recipe_erf_rational_f32,                        \
    "math.recipe.erf_rational_f32")                                          \
  _(RECIPE_GELU_ERF_F32, recipe_gelu_erf_f32, "math.recipe.gelu_erf_f32")    \
  _(RECIPE_APPROXIMATE_EXPONENTIAL, recipe_approximate_exponential,          \
    "math.recipe.approximate_exponential")                                   \
  _(RECIPE_APPROXIMATE_LOGARITHM, recipe_approximate_logarithm,              \
    "math.recipe.approximate_logarithm")                                     \
  _(RECIPE_INVERSE_HYPERBOLIC_F32, recipe_inverse_hyperbolic_f32,            \
    "math.recipe.inverse_hyperbolic_f32")

enum loom_metal_math_constraint_e {
  LOOM_METAL_MATH_CONSTRAINT_NONE = 0,
#define LOOM_METAL_MATH_CONSTRAINT_ENUM(name, field, value) \
  LOOM_METAL_MATH_CONSTRAINT_##name,
  LOOM_METAL_MATH_CONSTRAINTS(LOOM_METAL_MATH_CONSTRAINT_ENUM)
#undef LOOM_METAL_MATH_CONSTRAINT_ENUM
      LOOM_METAL_MATH_CONSTRAINT_COUNT_,
};

typedef struct loom_metal_math_constraint_strings_t {
#define LOOM_METAL_MATH_CONSTRAINT_FIELD(name, field, value) \
  char field[sizeof(value)];
  LOOM_METAL_MATH_CONSTRAINTS(LOOM_METAL_MATH_CONSTRAINT_FIELD)
#undef LOOM_METAL_MATH_CONSTRAINT_FIELD
} loom_metal_math_constraint_strings_t;

static const loom_metal_math_constraint_strings_t kMetalMathConstraintStrings =
    {
#define LOOM_METAL_MATH_CONSTRAINT_VALUE(name, field, value) .field = value,
        LOOM_METAL_MATH_CONSTRAINTS(LOOM_METAL_MATH_CONSTRAINT_VALUE)
#undef LOOM_METAL_MATH_CONSTRAINT_VALUE
};

static const loom_string_ref_t
    kMetalMathConstraints[LOOM_METAL_MATH_CONSTRAINT_COUNT_ - 1] = {
#define LOOM_METAL_MATH_CONSTRAINT_REF(name, field, value)                      \
  [LOOM_METAL_MATH_CONSTRAINT_##name - 1] = LOOM_STRING_REF(                    \
      0, offsetof(loom_metal_math_constraint_strings_t, field),                 \
      sizeof(value) - 1),
        LOOM_METAL_MATH_CONSTRAINTS(LOOM_METAL_MATH_CONSTRAINT_REF)
#undef LOOM_METAL_MATH_CONSTRAINT_REF
};

#undef LOOM_METAL_MATH_CONSTRAINTS

#define LOOM_METAL_NATIVE_FLOAT_TYPES \
  (LOOM_SCALAR_TYPE_SET_F16 | LOOM_SCALAR_TYPE_SET_F32)

enum loom_metal_math_evaluation_e {
  LOOM_METAL_MATH_EVALUATION_NONE = 0,
  LOOM_METAL_MATH_EVALUATION_WIDENED_F32 = 1,
  LOOM_METAL_MATH_EVALUATION_SOURCE_F32 = 2,
};

static const loom_target_math_evaluation_t kMetalMathEvaluations[] = {
    [LOOM_METAL_MATH_EVALUATION_SOURCE_F32 - 1] =
        {
            .kind = LOOM_TARGET_MATH_EVALUATION_SOURCE,
            .accumulator_element_type = LOOM_SCALAR_TYPE_F32,
        },
    [LOOM_METAL_MATH_EVALUATION_WIDENED_F32 - 1] =
        {
            .kind = LOOM_TARGET_MATH_EVALUATION_WIDENED,
            .accumulator_element_type = LOOM_SCALAR_TYPE_F32,
        },
};

// Native operation, no fastmath requirement.
#define LOOM_METAL_MATH_NATIVE_RULE(recipe_, constraint_)                  \
  LOOM_TARGET_MATH_POLICY_DIRECT_RULE(                                     \
      LOOM_METAL_NATIVE_FLOAT_TYPES, LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL, \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE, recipe_,                        \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,                                 \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,                                 \
      LOOM_METAL_MATH_EVALUATION_NONE, constraint_,                        \
      LOOM_METAL_MATH_CONSTRAINT_NONE)

// Native relaxed-precision AIR library function; requires afn.
#define LOOM_METAL_MATH_FAST_RULE(op_)                                     \
  [LOOM_TARGET_MATH_OP_##op_] = LOOM_TARGET_MATH_POLICY_DIRECT_RULE(       \
      LOOM_METAL_NATIVE_FLOAT_TYPES, LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL, \
      LOOM_TARGET_MATH_FASTMATH_FLAG_AFN, LOOM_TARGET_MATH_RECIPE_UNKNOWN, \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,                                 \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,                                 \
      LOOM_METAL_MATH_EVALUATION_NONE,                                     \
      LOOM_METAL_MATH_CONSTRAINT_OP_NATIVE_FLOAT,                          \
      LOOM_METAL_MATH_CONSTRAINT_TRANSCENDENTAL_AFN)

// Native relaxed-precision function in f16 only.
#define LOOM_METAL_MATH_FAST_F16_RULE(op_)                                 \
  [LOOM_TARGET_MATH_OP_##op_] = LOOM_TARGET_MATH_POLICY_DIRECT_RULE(       \
      LOOM_SCALAR_TYPE_SET_F16, LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,      \
      LOOM_TARGET_MATH_FASTMATH_FLAG_AFN, LOOM_TARGET_MATH_RECIPE_UNKNOWN, \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,                                 \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,                                 \
      LOOM_METAL_MATH_EVALUATION_NONE,                                     \
      LOOM_METAL_MATH_CONSTRAINT_OP_NATIVE_FLOAT,                          \
      LOOM_METAL_MATH_CONSTRAINT_TRANSCENDENTAL_AFN)

// Native relaxed-precision function; without afn the query falls through to
// the strict rules in the operation span instead of rejecting.
#define LOOM_METAL_MATH_FAST_OR_STRICT_RULE(op_)                                \
  [LOOM_TARGET_MATH_OP_##op_] = LOOM_TARGET_MATH_POLICY_DIRECT_RULE(       \
      LOOM_METAL_NATIVE_FLOAT_TYPES, LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL, \
      LOOM_TARGET_MATH_FASTMATH_FLAG_AFN, LOOM_TARGET_MATH_RECIPE_UNKNOWN, \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,                                 \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,                                 \
      LOOM_METAL_MATH_EVALUATION_NONE,                                     \
      LOOM_METAL_MATH_CONSTRAINT_OP_NATIVE_FLOAT,                          \
      LOOM_METAL_MATH_CONSTRAINT_NONE)

// Activations expand through the shared exp2-based recipes. The recipe ops
// carry afn and arcp, so their exp2 lowers to the relaxed AIR library form.
#define LOOM_METAL_MATH_ACTIVATION_RULE(op_, recipe_)                       \
  [LOOM_TARGET_MATH_OP_##op_] = LOOM_TARGET_MATH_POLICY_DIRECT_RULE(        \
      LOOM_SCALAR_TYPE_SET_F32, LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,       \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE, LOOM_TARGET_MATH_RECIPE_##recipe_, \
      LOOM_TARGET_MATH_FASTMATH_FLAG_AFN | LOOM_TARGET_MATH_FASTMATH_FLAG_ARCP, \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE, LOOM_METAL_MATH_EVALUATION_NONE, \
      LOOM_METAL_MATH_CONSTRAINT_RECIPE_##recipe_,                          \
      LOOM_METAL_MATH_CONSTRAINT_NONE)

// AIR has no trigonometric function over turns. With afn, sine and cosine of
// 2*pi*x expand through the shared full-domain f32 approximation, and narrow
// types evaluate it in f32. Strict forms are rejected.
#define LOOM_METAL_MATH_TURNS_RULE(op_, recipe_)                             \
  [LOOM_TARGET_MATH_OP_##op_] = LOOM_TARGET_MATH_POLICY_DIRECT_RULE(          \
      LOOM_SCALAR_TYPE_SET_F32, LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,         \
      LOOM_TARGET_MATH_FASTMATH_FLAG_AFN, LOOM_TARGET_MATH_RECIPE_##recipe_,  \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,                                    \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE, LOOM_METAL_MATH_EVALUATION_NONE,   \
      LOOM_METAL_MATH_CONSTRAINT_RECIPE_##recipe_,                            \
      LOOM_METAL_MATH_CONSTRAINT_TURNS_TRIG_EXACT_F32)

// f32 function without an AIR library form, expanded through a shared recipe
// when the source grants afn; strict f32 rejects without a fallback.
#define LOOM_METAL_MATH_AFN_RECIPE_RULE(op_, recipe_, evaluation_)          \
  [LOOM_TARGET_MATH_OP_##op_] = LOOM_TARGET_MATH_POLICY_DIRECT_RULE(        \
      LOOM_SCALAR_TYPE_SET_F32, LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,       \
      LOOM_TARGET_MATH_FASTMATH_FLAG_AFN, LOOM_TARGET_MATH_RECIPE_##recipe_, \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,                                  \
      LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,                                  \
      LOOM_METAL_MATH_EVALUATION_##evaluation_,                             \
      LOOM_METAL_MATH_CONSTRAINT_RECIPE_##recipe_,                          \
      LOOM_METAL_MATH_CONSTRAINT_TRANSCENDENTAL_AFN)

static const loom_target_math_policy_direct_rule_t
    kMetalMathDirectRules[LOOM_TARGET_MATH_OP_COUNT] = {
        LOOM_METAL_MATH_TURNS_RULE(SINTURNSF, APPROXIMATE_SIN_TURNS_F32),
        LOOM_METAL_MATH_TURNS_RULE(COSTURNSF, APPROXIMATE_COS_TURNS_F32),
        LOOM_METAL_MATH_ACTIVATION_RULE(LOGISTICF, LOGISTIC_EXP2_F32),
        LOOM_METAL_MATH_ACTIVATION_RULE(SILUF, SILU_LOGISTIC_F32),
        LOOM_METAL_MATH_ACTIVATION_RULE(SOFTPLUSF, SOFTPLUS_EXP2_F32),
        LOOM_METAL_MATH_ACTIVATION_RULE(GELUF_TANH, GELU_TANH_F32),
        LOOM_METAL_MATH_ACTIVATION_RULE(GELUF_LOGISTIC, GELU_LOGISTIC_F32),
        // The rational erf form is a clamp, two polynomials and one divide.
        LOOM_METAL_MATH_ACTIVATION_RULE(ERFF, ERF_RATIONAL_F32),
        LOOM_METAL_MATH_ACTIVATION_RULE(GELUF_ERF, GELU_ERF_F32),
        LOOM_METAL_MATH_AFN_RECIPE_RULE(EXPM1F, APPROXIMATE_EXPONENTIAL, NONE),
        LOOM_METAL_MATH_AFN_RECIPE_RULE(LOG1PF, APPROXIMATE_LOGARITHM, NONE),
        LOOM_METAL_MATH_AFN_RECIPE_RULE(ASINHF, INVERSE_HYPERBOLIC_F32,
                                        SOURCE_F32),
        LOOM_METAL_MATH_AFN_RECIPE_RULE(ACOSHF, INVERSE_HYPERBOLIC_F32,
                                        SOURCE_F32),
        LOOM_METAL_MATH_AFN_RECIPE_RULE(ATANHF, INVERSE_HYPERBOLIC_F32,
                                        SOURCE_F32),
        [LOOM_TARGET_MATH_OP_ADDF] = LOOM_METAL_MATH_NATIVE_RULE(
            LOOM_TARGET_MATH_RECIPE_UNKNOWN,
            LOOM_METAL_MATH_CONSTRAINT_OP_NATIVE_FLOAT),
        [LOOM_TARGET_MATH_OP_SUBF] = LOOM_METAL_MATH_NATIVE_RULE(
            LOOM_TARGET_MATH_RECIPE_UNKNOWN,
            LOOM_METAL_MATH_CONSTRAINT_OP_NATIVE_FLOAT),
        [LOOM_TARGET_MATH_OP_MULF] = LOOM_METAL_MATH_NATIVE_RULE(
            LOOM_TARGET_MATH_RECIPE_UNKNOWN,
            LOOM_METAL_MATH_CONSTRAINT_OP_NATIVE_FLOAT),
        [LOOM_TARGET_MATH_OP_DIVF] = LOOM_METAL_MATH_NATIVE_RULE(
            LOOM_TARGET_MATH_RECIPE_UNKNOWN,
            LOOM_METAL_MATH_CONSTRAINT_OP_NATIVE_FLOAT),
        // air.fmod is exact in f32. In f16 it loses the sign of a zero.
        [LOOM_TARGET_MATH_OP_REMF] = LOOM_TARGET_MATH_POLICY_DIRECT_RULE(
            LOOM_SCALAR_TYPE_SET_F32, LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL,
            LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
            LOOM_TARGET_MATH_RECIPE_UNKNOWN,
            LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
            LOOM_TARGET_MATH_FASTMATH_FLAG_NONE,
            LOOM_METAL_MATH_EVALUATION_NONE,
            LOOM_METAL_MATH_CONSTRAINT_OP_NATIVE_FLOAT,
            LOOM_METAL_MATH_CONSTRAINT_NONE),
        [LOOM_TARGET_MATH_OP_CEILF] = LOOM_METAL_MATH_NATIVE_RULE(
            LOOM_TARGET_MATH_RECIPE_UNKNOWN,
            LOOM_METAL_MATH_CONSTRAINT_OP_NATIVE_FLOAT),
        [LOOM_TARGET_MATH_OP_FLOORF] = LOOM_METAL_MATH_NATIVE_RULE(
            LOOM_TARGET_MATH_RECIPE_UNKNOWN,
            LOOM_METAL_MATH_CONSTRAINT_OP_NATIVE_FLOAT),
        [LOOM_TARGET_MATH_OP_ROUNDEVENF] = LOOM_METAL_MATH_NATIVE_RULE(
            LOOM_TARGET_MATH_RECIPE_UNKNOWN,
            LOOM_METAL_MATH_CONSTRAINT_OP_NATIVE_FLOAT),
        [LOOM_TARGET_MATH_OP_TRUNCF] = LOOM_METAL_MATH_NATIVE_RULE(
            LOOM_TARGET_MATH_RECIPE_UNKNOWN,
            LOOM_METAL_MATH_CONSTRAINT_OP_NATIVE_FLOAT),
        // air.round rounds halfway cases away from zero, matching roundf.
        [LOOM_TARGET_MATH_OP_ROUNDF] = LOOM_METAL_MATH_NATIVE_RULE(
            LOOM_TARGET_MATH_RECIPE_UNKNOWN,
            LOOM_METAL_MATH_CONSTRAINT_OP_NATIVE_FLOAT),
        LOOM_METAL_MATH_FAST_RULE(EXPF),
        LOOM_METAL_MATH_FAST_OR_STRICT_RULE(EXP2F),
        LOOM_METAL_MATH_FAST_RULE(LOGF),
        LOOM_METAL_MATH_FAST_RULE(LOG2F),
        LOOM_METAL_MATH_FAST_RULE(LOG10F),
        LOOM_METAL_MATH_FAST_F16_RULE(SINF),
        LOOM_METAL_MATH_FAST_F16_RULE(COSF),
        LOOM_METAL_MATH_FAST_RULE(TANF),
        LOOM_METAL_MATH_FAST_RULE(ASINF),
        LOOM_METAL_MATH_FAST_RULE(ACOSF),
        LOOM_METAL_MATH_FAST_RULE(ATANF),
        LOOM_METAL_MATH_FAST_RULE(ATAN2F),
        LOOM_METAL_MATH_FAST_RULE(SINHF),
        LOOM_METAL_MATH_FAST_RULE(COSHF),
        LOOM_METAL_MATH_FAST_RULE(TANHF),
        LOOM_METAL_MATH_FAST_RULE(POWF),
        LOOM_METAL_MATH_FAST_OR_STRICT_RULE(SQRTF),
        LOOM_METAL_MATH_FAST_OR_STRICT_RULE(RSQRTF),
};

#undef LOOM_METAL_MATH_ACTIVATION_RULE
#undef LOOM_METAL_MATH_TURNS_RULE
#undef LOOM_METAL_MATH_AFN_RECIPE_RULE
#undef LOOM_METAL_MATH_FAST_RULE
#undef LOOM_METAL_MATH_FAST_F16_RULE
#undef LOOM_METAL_MATH_FAST_OR_STRICT_RULE
#undef LOOM_METAL_MATH_NATIVE_RULE

#define LOOM_METAL_MATH_MATCH(element_types_, flags_)       \
  {                                                         \
      .element_types = (element_types_),                    \
      .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_ALL, \
      .shape = LOOM_TARGET_MATH_POLICY_SHAPE_ANY,           \
      .required_fastmath_flags = (flags_),                  \
  }

enum loom_metal_math_rule_e {
  // fp8 arithmetic and rounding widen to f32 and round back; fp8 is a byte
  // payload.
  LOOM_METAL_MATH_RULE_WIDEN_FP8 = 0,
  // bf16 arithmetic and rounding widen to f32 and round back.
  LOOM_METAL_MATH_RULE_WIDEN_BF16,
  // Narrow remainders widen to f32. The remainder of two narrow values is a
  // value of their type, so rounding it back is exact.
  LOOM_METAL_MATH_RULE_REMAINDER_WIDEN_NARROW,
  // Strict f32 square root as the precise AIR library function: correctly
  // rounded for normal inputs, subnormal inputs flushed to signed zero.
  LOOM_METAL_MATH_RULE_SQRT_PRECISE_F32,
  // Strict f32 reciprocal square root as correctly rounded sqrt then divide.
  LOOM_METAL_MATH_RULE_RSQRT_EXACT_F32,
  // Strict f32 exp2 as the precise AIR library function: within 1.18 ulp for
  // normal results, subnormal results flushed to zero.
  LOOM_METAL_MATH_RULE_EXP2_PRECISE_F32,
  // Narrow functions without a native form widen to f32 under afn.
  LOOM_METAL_MATH_RULE_TRANSCENDENTAL_WIDEN_NARROW,
  // The f32 sine and cosine of the AIR library return a number for NaN and
  // infinite inputs, so only a source that excludes both keeps them.
  LOOM_METAL_MATH_RULE_TRIGONOMETRIC_FINITE_F32,
  LOOM_METAL_MATH_RULE_TRIGONOMETRIC_NONFINITE_F32,
  // Narrow inverse hyperbolics evaluate the f32 recipe in widened lanes.
  LOOM_METAL_MATH_RULE_INVERSE_HYPERBOLIC_WIDENED_F32,
  LOOM_METAL_MATH_RULE_COUNT_,
};

static const loom_target_math_policy_rule_t
    kMetalMathRules[LOOM_METAL_MATH_RULE_COUNT_] = {
        [LOOM_METAL_MATH_RULE_WIDEN_FP8] =
            {
                .match = LOOM_METAL_MATH_MATCH(
                    LOOM_SCALAR_TYPE_SET_F8E4M3 | LOOM_SCALAR_TYPE_SET_F8E5M2,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_NONE),
                .recipe = LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND,
                .decision_constraint =
                    LOOM_METAL_MATH_CONSTRAINT_RECIPE_WIDEN_F32_ROUND,
            },
        [LOOM_METAL_MATH_RULE_WIDEN_BF16] =
            {
                .match = LOOM_METAL_MATH_MATCH(
                    LOOM_SCALAR_TYPE_SET_BF16,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_NONE),
                .recipe = LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND,
                .decision_constraint =
                    LOOM_METAL_MATH_CONSTRAINT_RECIPE_WIDEN_F32_ROUND,
            },
        [LOOM_METAL_MATH_RULE_REMAINDER_WIDEN_NARROW] =
            {
                .match = LOOM_METAL_MATH_MATCH(
                    LOOM_SCALAR_TYPE_SET_FLOAT_LE16,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_NONE),
                .recipe = LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND,
                .decision_constraint =
                    LOOM_METAL_MATH_CONSTRAINT_RECIPE_WIDEN_F32_ROUND,
            },
        [LOOM_METAL_MATH_RULE_SQRT_PRECISE_F32] =
            {
                .match = LOOM_METAL_MATH_MATCH(
                    LOOM_SCALAR_TYPE_SET_F32,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_NONE),
                .recipe = LOOM_TARGET_MATH_RECIPE_UNKNOWN,
                .decision_constraint =
                    LOOM_METAL_MATH_CONSTRAINT_OP_NATIVE_FLOAT,
            },
        [LOOM_METAL_MATH_RULE_RSQRT_EXACT_F32] =
            {
                .match = LOOM_METAL_MATH_MATCH(
                    LOOM_SCALAR_TYPE_SET_F32,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_NONE),
                .recipe = LOOM_TARGET_MATH_RECIPE_RSQRT_SQRT_DIV,
                .decision_constraint =
                    LOOM_METAL_MATH_CONSTRAINT_RECIPE_RSQRT_SQRT_DIV,
            },
        [LOOM_METAL_MATH_RULE_EXP2_PRECISE_F32] =
            {
                .match = LOOM_METAL_MATH_MATCH(
                    LOOM_SCALAR_TYPE_SET_F32,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_NONE),
                .recipe = LOOM_TARGET_MATH_RECIPE_UNKNOWN,
                .decision_constraint =
                    LOOM_METAL_MATH_CONSTRAINT_OP_NATIVE_FLOAT,
            },
        [LOOM_METAL_MATH_RULE_TRANSCENDENTAL_WIDEN_NARROW] =
            {
                .match = LOOM_METAL_MATH_MATCH(
                    LOOM_SCALAR_TYPE_SET_FLOAT_LE16,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_AFN),
                .recipe = LOOM_TARGET_MATH_RECIPE_WIDEN_F32_ROUND,
                .decision_constraint =
                    LOOM_METAL_MATH_CONSTRAINT_RECIPE_WIDEN_F32_ROUND,
                .permission_constraint =
                    LOOM_METAL_MATH_CONSTRAINT_TRANSCENDENTAL_AFN,
            },
        [LOOM_METAL_MATH_RULE_TRIGONOMETRIC_FINITE_F32] =
            {
                .match = LOOM_METAL_MATH_MATCH(
                    LOOM_SCALAR_TYPE_SET_F32,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_AFN |
                        LOOM_TARGET_MATH_FASTMATH_FLAG_NNAN |
                        LOOM_TARGET_MATH_FASTMATH_FLAG_NINF),
                .recipe = LOOM_TARGET_MATH_RECIPE_UNKNOWN,
                .decision_constraint =
                    LOOM_METAL_MATH_CONSTRAINT_OP_NATIVE_FLOAT,
            },
        [LOOM_METAL_MATH_RULE_TRIGONOMETRIC_NONFINITE_F32] =
            {
                .match = LOOM_METAL_MATH_MATCH(
                    LOOM_SCALAR_TYPE_SET_F32,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_AFN),
                .recipe = LOOM_TARGET_MATH_RECIPE_TRIGONOMETRIC_NONFINITE,
                .native_required_fastmath_flags =
                    LOOM_TARGET_MATH_FASTMATH_FLAG_NNAN |
                    LOOM_TARGET_MATH_FASTMATH_FLAG_NINF,
                .decision_constraint =
                    LOOM_METAL_MATH_CONSTRAINT_RECIPE_TRIGONOMETRIC_NONFINITE,
                .permission_constraint =
                    LOOM_METAL_MATH_CONSTRAINT_TRANSCENDENTAL_AFN,
            },
        [LOOM_METAL_MATH_RULE_INVERSE_HYPERBOLIC_WIDENED_F32] =
            {
                .match = LOOM_METAL_MATH_MATCH(
                    LOOM_SCALAR_TYPE_SET_FLOAT_LE16,
                    LOOM_TARGET_MATH_FASTMATH_FLAG_AFN),
                .recipe = LOOM_TARGET_MATH_RECIPE_INVERSE_HYPERBOLIC_F32,
                .evaluation = LOOM_METAL_MATH_EVALUATION_WIDENED_F32,
                .decision_constraint =
                    LOOM_METAL_MATH_CONSTRAINT_RECIPE_INVERSE_HYPERBOLIC_F32,
                .permission_constraint =
                    LOOM_METAL_MATH_CONSTRAINT_TRANSCENDENTAL_AFN,
            },
};

#undef LOOM_METAL_MATH_MATCH

#define LOOM_METAL_MATH_SPAN(start_, count_, fallback_) \
  {                                                     \
      .rule_start = (start_),                           \
      .rule_count = (count_),                           \
      .fallback_constraint = (fallback_),               \
  }

#define LOOM_METAL_MATH_ARITHMETIC_SPAN                    \
  LOOM_METAL_MATH_SPAN(LOOM_METAL_MATH_RULE_WIDEN_FP8, 2, \
                       LOOM_METAL_MATH_CONSTRAINT_ELEMENT_NATIVE_FLOAT)

#define LOOM_METAL_MATH_TRANSCENDENTAL_SPAN                                  \
  LOOM_METAL_MATH_SPAN(LOOM_METAL_MATH_RULE_TRANSCENDENTAL_WIDEN_NARROW, 1, \
                       LOOM_METAL_MATH_CONSTRAINT_TRANSCENDENTAL_AFN)

#define LOOM_METAL_MATH_TRIGONOMETRIC_SPAN                                   \
  LOOM_METAL_MATH_SPAN(LOOM_METAL_MATH_RULE_TRANSCENDENTAL_WIDEN_NARROW, 3, \
                       LOOM_METAL_MATH_CONSTRAINT_TRANSCENDENTAL_AFN)

#define LOOM_METAL_MATH_INVERSE_HYPERBOLIC_SPAN                              \
  LOOM_METAL_MATH_SPAN(LOOM_METAL_MATH_RULE_INVERSE_HYPERBOLIC_WIDENED_F32, \
                       1, LOOM_METAL_MATH_CONSTRAINT_TRANSCENDENTAL_AFN)

static const loom_target_math_policy_rule_span_t
    kMetalMathOperationSpans[LOOM_TARGET_MATH_OP_COUNT] = {
        [LOOM_TARGET_MATH_OP_ADDF] = LOOM_METAL_MATH_ARITHMETIC_SPAN,
        [LOOM_TARGET_MATH_OP_SUBF] = LOOM_METAL_MATH_ARITHMETIC_SPAN,
        [LOOM_TARGET_MATH_OP_MULF] = LOOM_METAL_MATH_ARITHMETIC_SPAN,
        [LOOM_TARGET_MATH_OP_DIVF] = LOOM_METAL_MATH_ARITHMETIC_SPAN,
        [LOOM_TARGET_MATH_OP_REMF] = LOOM_METAL_MATH_SPAN(
            LOOM_METAL_MATH_RULE_REMAINDER_WIDEN_NARROW, 1,
            LOOM_METAL_MATH_CONSTRAINT_ELEMENT_NATIVE_FLOAT),
        [LOOM_TARGET_MATH_OP_CEILF] = LOOM_METAL_MATH_ARITHMETIC_SPAN,
        [LOOM_TARGET_MATH_OP_FLOORF] = LOOM_METAL_MATH_ARITHMETIC_SPAN,
        [LOOM_TARGET_MATH_OP_ROUNDEVENF] = LOOM_METAL_MATH_ARITHMETIC_SPAN,
        [LOOM_TARGET_MATH_OP_ROUNDF] = LOOM_METAL_MATH_ARITHMETIC_SPAN,
        [LOOM_TARGET_MATH_OP_TRUNCF] = LOOM_METAL_MATH_ARITHMETIC_SPAN,
        [LOOM_TARGET_MATH_OP_EXPF] = LOOM_METAL_MATH_TRANSCENDENTAL_SPAN,
        [LOOM_TARGET_MATH_OP_EXP2F] = LOOM_METAL_MATH_SPAN(
            LOOM_METAL_MATH_RULE_EXP2_PRECISE_F32, 2,
            LOOM_METAL_MATH_CONSTRAINT_TRANSCENDENTAL_AFN),
        [LOOM_TARGET_MATH_OP_EXPM1F] = LOOM_METAL_MATH_TRANSCENDENTAL_SPAN,
        [LOOM_TARGET_MATH_OP_LOGF] = LOOM_METAL_MATH_TRANSCENDENTAL_SPAN,
        [LOOM_TARGET_MATH_OP_LOG2F] = LOOM_METAL_MATH_TRANSCENDENTAL_SPAN,
        [LOOM_TARGET_MATH_OP_SINF] = LOOM_METAL_MATH_TRIGONOMETRIC_SPAN,
        [LOOM_TARGET_MATH_OP_COSF] = LOOM_METAL_MATH_TRIGONOMETRIC_SPAN,
        [LOOM_TARGET_MATH_OP_LOG10F] = LOOM_METAL_MATH_TRANSCENDENTAL_SPAN,
        [LOOM_TARGET_MATH_OP_LOG1PF] = LOOM_METAL_MATH_TRANSCENDENTAL_SPAN,
        [LOOM_TARGET_MATH_OP_SINTURNSF] = LOOM_METAL_MATH_SPAN(
            LOOM_METAL_MATH_RULE_TRANSCENDENTAL_WIDEN_NARROW, 1,
            LOOM_METAL_MATH_CONSTRAINT_TURNS_TRIG_EXACT_F32),
        [LOOM_TARGET_MATH_OP_COSTURNSF] = LOOM_METAL_MATH_SPAN(
            LOOM_METAL_MATH_RULE_TRANSCENDENTAL_WIDEN_NARROW, 1,
            LOOM_METAL_MATH_CONSTRAINT_TURNS_TRIG_EXACT_F32),
        [LOOM_TARGET_MATH_OP_TANF] = LOOM_METAL_MATH_TRANSCENDENTAL_SPAN,
        [LOOM_TARGET_MATH_OP_ASINF] = LOOM_METAL_MATH_TRANSCENDENTAL_SPAN,
        [LOOM_TARGET_MATH_OP_ACOSF] = LOOM_METAL_MATH_TRANSCENDENTAL_SPAN,
        [LOOM_TARGET_MATH_OP_ATANF] = LOOM_METAL_MATH_TRANSCENDENTAL_SPAN,
        [LOOM_TARGET_MATH_OP_ATAN2F] = LOOM_METAL_MATH_TRANSCENDENTAL_SPAN,
        [LOOM_TARGET_MATH_OP_SINHF] = LOOM_METAL_MATH_TRANSCENDENTAL_SPAN,
        [LOOM_TARGET_MATH_OP_COSHF] = LOOM_METAL_MATH_TRANSCENDENTAL_SPAN,
        [LOOM_TARGET_MATH_OP_TANHF] = LOOM_METAL_MATH_TRANSCENDENTAL_SPAN,
        [LOOM_TARGET_MATH_OP_POWF] = LOOM_METAL_MATH_TRANSCENDENTAL_SPAN,
        [LOOM_TARGET_MATH_OP_SQRTF] = LOOM_METAL_MATH_SPAN(
            LOOM_METAL_MATH_RULE_SQRT_PRECISE_F32, 1,
            LOOM_METAL_MATH_CONSTRAINT_TRANSCENDENTAL_AFN),
        [LOOM_TARGET_MATH_OP_RSQRTF] = LOOM_METAL_MATH_SPAN(
            LOOM_METAL_MATH_RULE_RSQRT_EXACT_F32, 1,
            LOOM_METAL_MATH_CONSTRAINT_TRANSCENDENTAL_AFN),
        [LOOM_TARGET_MATH_OP_ASINHF] = LOOM_METAL_MATH_INVERSE_HYPERBOLIC_SPAN,
        [LOOM_TARGET_MATH_OP_ACOSHF] = LOOM_METAL_MATH_INVERSE_HYPERBOLIC_SPAN,
        [LOOM_TARGET_MATH_OP_ATANHF] = LOOM_METAL_MATH_INVERSE_HYPERBOLIC_SPAN,
};

#undef LOOM_METAL_MATH_ARITHMETIC_SPAN
#undef LOOM_METAL_MATH_TRANSCENDENTAL_SPAN
#undef LOOM_METAL_MATH_TRIGONOMETRIC_SPAN
#undef LOOM_METAL_MATH_INVERSE_HYPERBOLIC_SPAN
#undef LOOM_METAL_MATH_SPAN

// Contractable multiply/add pairs fuse into air.fma, which Apple GPUs execute
// with a single rounding. Vector rows stop at the metal.value carrier width
// (_MAXIMUM_VECTOR_LANES in contracts.py), the widest vector metal.fma lowers.
static const loom_target_math_policy_match_t kMetalMathFmaForms[] = {
    {
        .element_types = LOOM_METAL_NATIVE_FLOAT_TYPES,
        .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_SCALAR,
        .shape = LOOM_TARGET_MATH_POLICY_SHAPE_ANY,
    },
    {
        .element_types = LOOM_METAL_NATIVE_FLOAT_TYPES,
        .minimum_lane_count = 2,
        .maximum_lane_count = 16,
        .lane_domains = LOOM_TARGET_MATH_LANE_DOMAIN_SET_VECTOR,
        .shape = LOOM_TARGET_MATH_POLICY_SHAPE_RANK_ONE,
    },
};

#undef LOOM_METAL_NATIVE_FLOAT_TYPES

static const loom_target_math_policy_table_t kMetalMathPolicyTable = {
    .operation_spans = kMetalMathOperationSpans,
    .rules = kMetalMathRules,
    .fma_forms = kMetalMathFmaForms,
    .fma_form_count = IREE_ARRAYSIZE(kMetalMathFmaForms),
    .evaluations = kMetalMathEvaluations,
    .default_constraint = LOOM_METAL_MATH_CONSTRAINT_OP_SUPPORTED,
    .constraints = kMetalMathConstraints,
    .constraint_strings =
        {
            .data = {(const char*)&kMetalMathConstraintStrings},
            .data_length = {sizeof(kMetalMathConstraintStrings)},
        },
};

static const loom_target_math_policy_t kMetalMathPolicy = {
    .name = IREE_SVL("metal-math"),
    .direct_rules = kMetalMathDirectRules,
    .table = &kMetalMathPolicyTable,
};

static const loom_target_math_policy_registry_entry_t
    kMetalMathPolicyEntries[] = {
        {/*.contract_set_stable_id=*/LOOM_METAL_AIR_CORE_STABLE_ID,
         /*.policy=*/&kMetalMathPolicy},
};

void loom_metal_math_policy_registry_initialize(
    loom_target_math_policy_registry_t* out_registry) {
  loom_target_math_policy_registry_initialize_from_entries(
      kMetalMathPolicyEntries, IREE_ARRAYSIZE(kMetalMathPolicyEntries),
      out_registry);
}
