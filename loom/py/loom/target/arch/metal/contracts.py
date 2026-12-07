# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Metal AIR source-to-Low contract fragment.

AIR descriptors are type-polymorphic: the emitter derives each LLVM
instruction type from the Low value types, so most rules forward a source op
to one descriptor and constrain only the legal source types. The snapshot uses
a 32-bit signed index carrier, a 64-bit unsigned offset carrier, and 64-bit
device and threadgroup pointers.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace

from loom.dialect.buffer import ALL_BUFFER_OPS
from loom.dialect.globals import ALL_GLOBAL_OPS
from loom.dialect.globals import defs as globals_defs
from loom.dialect.buffer import defs as buffer
from loom.dialect.index import ALL_INDEX_OPS
from loom.dialect.index import defs as index
from loom.dialect.kernel import ALL_KERNEL_OPS
from loom.dialect.kernel import defs as kernel
from loom.dialect.scalar import ALL_SCALAR_OPS
from loom.dialect.scalar import analysis as scalar_analysis
from loom.dialect.scalar import arithmetic as scalar_arithmetic
from loom.dialect.scalar import bitwise as scalar_bitwise
from loom.dialect.scalar import comparison as scalar_comparison
from loom.dialect.scalar import conversion as scalar_conversion
from loom.dialect.scalar import math as scalar_math
from loom.dialect.scf import ALL_SCF_OPS
from loom.dialect.scf import defs as scf
from loom.dialect.vector import ALL_VECTOR_OPS
from loom.dialect.vector import defs as vector
from loom.dialect.view import ALL_VIEW_OPS
from loom.dialect.view import defs as view
from loom.dsl import Op
from loom.target.arch.metal.descriptors import (
    FLOAT_PREDICATES,
    INTEGER_PREDICATES,
    METAL_AIR_CORE_DESCRIPTOR_SET,
    REG_DEVICE_POINTER,
)
from loom.target.contracts import (
    AttrProject,
    Buffer,
    ContractFragment,
    DescriptorEmitForm,
    DescriptorResultType,
    DescriptorMatrixRule,
    DescriptorRule,
    EmitDescriptorOp,
    Guard,
    GuardKind,
    OrdinalValueAliasRule,
    RecipeRule,
    ReductionDescriptorCase,
    Scalar,
    SourceMemoryAddressBase,
    SourceMemoryAddressLayout,
    SourceMemoryAddressCoordinateType,
    SourceMemoryAddressMaterializer,
    SourceMemoryByteOffsetMaterializer,
    SourceMemoryConstraint,
    SourceMemoryDynamicIndexSource,
    SourceMemoryIntegerConversion,
    SourceMemoryOperation,
    SourceMemoryRootKind,
    SourceOpProject,
    SourceValueKind,
    TypePattern,
    UnsupportedRule,
    ValueAliasRule,
    ValueMaterializer,
    ValueProject,
    ValueRef,
    Vector,
    View,
    descriptor_by_key,
    reduction_descriptor_rules,
)
from loom.target.emit.float_narrowing import (
    F8E4M3_FORMAT,
    F8E5M2_FORMAT,
    F32_FORMAT,
    IntegerNarrowingDescriptors,
    NarrowFloatSubnormalRounding,
    build_integer_bits_to_narrow_float_emits,
)
from loom.target.low_descriptors import Descriptor

# ============================================================================
# Type vocabulary
# ============================================================================

_INTEGER_ELEMENTS = ("i8", "i16", "i32", "i64")
_LOGIC_ELEMENTS = ("i1", *_INTEGER_ELEMENTS)
_FLOAT_ELEMENTS = ("f16", "bf16", "f32")
# Apple GPUs have no FP8 arithmetic. FP8 values are byte payloads: AIR spells
# them as i8 for memory, constants, lane movement and bit casts, and shared
# legalization widens them through integer recipes.
_FLOAT8_ELEMENTS = ("f8E4M3", "f8E5M2")
_PAYLOAD_ELEMENTS = (*_LOGIC_ELEMENTS, *_FLOAT_ELEMENTS, *_FLOAT8_ELEMENTS)
_MEMORY_ELEMENTS = ("i8", "i16", "i32", "i64", "f16", "bf16", "f32", *_FLOAT8_ELEMENTS)

# AIR is LLVM IR: the Apple backend legalizes 8- and 16-lane vectors, so the
# metal.value register carrier (lower/registry.c) holds up to 16 lanes. This
# keeps wide matrix fragment payloads and their facts intact as vectors.
_MAXIMUM_VECTOR_LANES = 16
# On targets with neural accelerators, metal.value also carries vectors up to
# one lane's share of a 32x32 tensor-operation operand
# (LOOM_METAL_WIDE_VALUE_MAX_LANES), of the operand and accumulator element
# types of kLoomMetalTensorOpsTypes (records/matrix.c). Their lane access rows
# are gated on the tensor-operation descriptor so other targets keep their
# vector planning.
_WIDE_VECTOR_LANES = 32
_WIDE_VECTOR_ELEMENTS = (*_FLOAT_ELEMENTS, "i8", "i32")

_I1 = Scalar("i1")
_I32 = Scalar("i32")
_I64 = Scalar("i64")
_INDEX = Scalar("index")
_OFFSET = Scalar("offset")
_ADDRESS = Scalar(("index", "offset"))
_INTEGER = Scalar(_INTEGER_ELEMENTS)
_LOGIC = Scalar(_LOGIC_ELEMENTS)
_FLOAT = Scalar(_FLOAT_ELEMENTS)
_FLOAT8 = Scalar(_FLOAT8_ELEMENTS)


def _vector(elements: Iterable[str]) -> TypePattern:
    return Vector(tuple(elements), minimum_lanes=2, maximum_lanes=_MAXIMUM_VECTOR_LANES)


_INTEGER_VECTOR = _vector(_INTEGER_ELEMENTS)
_LOGIC_VECTOR = _vector(_LOGIC_ELEMENTS)
_FLOAT_VECTOR = _vector(_FLOAT_ELEMENTS)
_I1_VECTOR = _vector(("i1",))
_FLOAT8_VECTOR = _vector(_FLOAT8_ELEMENTS)

_GLOBAL_READ_SPACES = ("unknown", "generic", "global", "descriptor", "constant")
_GLOBAL_WRITE_SPACES = ("unknown", "generic", "global", "descriptor")
_WORKGROUP_SPACES = ("workgroup",)
_PRIVATE_SPACES = ("private",)

# AIR pointer address spaces: kernel bindings are device pointers, workgroup
# allocations threadgroup storage and private allocations thread allocas.
_POINTER_SPACES = ("device", "threadgroup", "thread")
# Allocation-rooted pointer spaces and the source memory spaces they hold.
_ALLOCA_SPACES = {"threadgroup": _WORKGROUP_SPACES, "thread": _PRIVATE_SPACES}


def _space_memory_spaces(space: str, *, write: bool) -> tuple[str, ...]:
    if space == "device":
        return _GLOBAL_WRITE_SPACES if write else _GLOBAL_READ_SPACES
    return _ALLOCA_SPACES[space]

_BYTE_WIDTH = {
    "i8": 1,
    "f8E4M3": 1,
    "f8E5M2": 1,
    "i16": 2,
    "f16": 2,
    "bf16": 2,
    "i32": 4,
    "f32": 4,
    "i64": 8,
}


def _descriptor(key: str) -> Descriptor:
    return descriptor_by_key(METAL_AIR_CORE_DESCRIPTOR_SET, key)


def _emit(
    key: str,
    *,
    operands: Mapping[str, ValueRef] | None = None,
    results: Mapping[str, ValueRef] | None = None,
    result_types: Mapping[str, TypePattern] | None = None,
    immediates: Mapping[str, object] | None = None,
    form: DescriptorEmitForm = DescriptorEmitForm.OP,
    **kwargs: object,
) -> EmitDescriptorOp:
    return EmitDescriptorOp(
        descriptor=_descriptor(key),
        operands=dict(operands or {}),
        results=dict(results or {}),
        result_types=dict(result_types) if result_types else None,
        immediates=dict(immediates or {}),
        form=form,
        **kwargs,
    )


def _typed(fields: Iterable[str], pattern: TypePattern) -> tuple[Guard, ...]:
    return tuple(Guard.value_type(field, pattern) for field in fields)


def _direct(
    source_op: Op,
    key: str,
    patterns: Mapping[str, TypePattern],
    *,
    operands: Mapping[str, str],
    result: str = "result",
    guards: tuple[Guard, ...] = (),
    immediates: Mapping[str, object] | None = None,
    priority: int = 0,
) -> DescriptorRule:
    """Maps one source op onto one descriptor, field by field."""

    return DescriptorRule(
        source_op=source_op,
        descriptor=_descriptor(key),
        guards=(
            *(Guard.value_type(field, pattern) for field, pattern in patterns.items()),
            *guards,
        ),
        emit=(
            _emit(
                key,
                operands={
                    descriptor_field: ValueRef.operand(source_field)
                    for descriptor_field, source_field in operands.items()
                },
                results={"dst": ValueRef.result(result)},
                immediates=immediates,
            ),
        ),
        priority=priority,
    )


def _binary(
    source_op: Op,
    key: str,
    pattern: TypePattern,
    *,
    guards: tuple[Guard, ...] = (),
    immediates: Mapping[str, object] | None = None,
    priority: int = 0,
) -> DescriptorRule:
    return _direct(
        source_op,
        key,
        {"lhs": pattern, "rhs": pattern, "result": pattern},
        operands={"lhs": "lhs", "rhs": "rhs"},
        guards=guards,
        immediates=immediates,
        priority=priority,
    )


def _unary(
    source_op: Op,
    key: str,
    input_pattern: TypePattern,
    result_pattern: TypePattern | None = None,
    *,
    guards: tuple[Guard, ...] = (),
    immediates: Mapping[str, object] | None = None,
) -> DescriptorRule:
    return _direct(
        source_op,
        key,
        {"input": input_pattern, "result": result_pattern or input_pattern},
        operands={"input": "input"},
        guards=guards,
        immediates=immediates,
    )


def _ternary(
    source_op: Op, key: str, pattern: TypePattern, descriptor_fields: tuple[str, str, str]
) -> DescriptorRule:
    return _direct(
        source_op,
        key,
        {"a": pattern, "b": pattern, "c": pattern, "result": pattern},
        operands=dict(zip(descriptor_fields, ("a", "b", "c"), strict=True)),
    )


# ============================================================================
# Constants
# ============================================================================


def _integer_constant_rule(source_op: Op, pattern: TypePattern) -> DescriptorRule:
    return DescriptorRule(
        source_op=source_op,
        descriptor=_descriptor("metal.const"),
        guards=(Guard.value_type("result", pattern), Guard.value_exact_i64("result")),
        emit=(
            _emit(
                "metal.const",
                results={"dst": ValueRef.result("result")},
                immediates={"bits": ValueProject.exact_i64("result")},
                form=DescriptorEmitForm.CONST,
            ),
        ),
    )


def _float_constant_rule(source_op: Op, pattern: TypePattern) -> DescriptorRule:
    return DescriptorRule(
        source_op=source_op,
        descriptor=_descriptor("metal.const"),
        guards=(
            Guard.value_type("result", pattern),
            Guard.value_exact_float("result"),
        ),
        emit=(
            _emit(
                "metal.const",
                results={"dst": ValueRef.result("result")},
                immediates={"bits": ValueProject.float_bits("result")},
                form=DescriptorEmitForm.CONST,
            ),
        ),
    )


def _splat_constant_rules() -> tuple[DescriptorRule, ...]:
    # A uniform vector constant becomes one scalar constant and a splat.
    rules = []
    for source_op, elements, exact_guard, projection in (
        (
            vector.vector_splati,
            _LOGIC_ELEMENTS,
            Guard.value_exact_i64("result"),
            ValueProject.exact_i64("result"),
        ),
        (
            vector.vector_splatf,
            (*_FLOAT_ELEMENTS, *_FLOAT8_ELEMENTS),
            Guard.value_exact_float("result"),
            ValueProject.float_bits("result"),
        ),
    ):
        for element, result_type, guards in (
            *(
                (element, _vector((element,)), ())
                for element in elements
            ),
            *(
                (element, _wide_vector(element), (_tensor_ops_guard(),))
                for element in elements
                if element in _WIDE_VECTOR_ELEMENTS
            ),
        ):
            rules.append(
                DescriptorRule(
                    source_op=source_op,
                    descriptor=_descriptor("metal.splat"),
                    guards=(
                        *guards,
                        Guard.value_type("result", result_type),
                        exact_guard,
                    ),
                    emit=(
                        _emit(
                            "metal.const",
                            results={"dst": ValueRef.temporary("element")},
                            result_types={"dst": Scalar(element)},
                            immediates={"bits": projection},
                            form=DescriptorEmitForm.CONST,
                        ),
                        _emit(
                            "metal.splat",
                            operands={"value": ValueRef.temporary("element")},
                            results={"dst": ValueRef.result("result")},
                        ),
                    ),
                )
            )
        # The AIR carrier of a 1-lane vector is its scalar, so a 1-lane splat
        # is the scalar constant itself.
        rules.append(
            DescriptorRule(
                source_op=source_op,
                descriptor=_descriptor("metal.const"),
                guards=(
                    Guard.value_type("result", Vector(elements, lanes=1)),
                    exact_guard,
                ),
                emit=(
                    _emit(
                        "metal.const",
                        results={"dst": ValueRef.result("result")},
                        immediates={"bits": projection},
                        form=DescriptorEmitForm.CONST,
                    ),
                ),
            )
        )
    return tuple(rules)


def _constant_rules() -> tuple[DescriptorRule, ...]:
    return (
        _integer_constant_rule(scalar_conversion.scalar_constant, _LOGIC),
        _float_constant_rule(scalar_conversion.scalar_constant, _FLOAT),
        _integer_constant_rule(index.index_constant, _ADDRESS),
        _integer_constant_rule(scalar_conversion.scalar_constant, _LOGIC_VECTOR),
        _float_constant_rule(scalar_conversion.scalar_constant, _FLOAT_VECTOR),
        _float_constant_rule(scalar_conversion.scalar_constant, _FLOAT8),
        _float_constant_rule(scalar_conversion.scalar_constant, _FLOAT8_VECTOR),
        *_splat_constant_rules(),
    )


# ============================================================================
# Integer and floating-point arithmetic
# ============================================================================

_SCALAR_INTEGER_BINARY = (
    (scalar_arithmetic.scalar_addi, "add", False),
    (scalar_arithmetic.scalar_subi, "sub", False),
    (scalar_arithmetic.scalar_muli, "mul", False),
    (scalar_arithmetic.scalar_divsi, "sdiv", False),
    (scalar_arithmetic.scalar_divui, "udiv", False),
    (scalar_arithmetic.scalar_remsi, "srem", False),
    (scalar_arithmetic.scalar_remui, "urem", False),
    (scalar_arithmetic.scalar_minsi, "smin", False),
    (scalar_arithmetic.scalar_maxsi, "smax", False),
    (scalar_arithmetic.scalar_minui, "umin", False),
    (scalar_arithmetic.scalar_maxui, "umax", False),
    (scalar_bitwise.scalar_andi, "and", True),
    (scalar_bitwise.scalar_ori, "or", True),
    (scalar_bitwise.scalar_xori, "xor", True),
    (scalar_bitwise.scalar_shli, "shl", False),
    (scalar_bitwise.scalar_shrsi, "ashr", False),
    (scalar_bitwise.scalar_shrui, "lshr", False),
)

_VECTOR_INTEGER_BINARY = (
    ("addi", "add", False),
    ("subi", "sub", False),
    ("muli", "mul", False),
    ("divsi", "sdiv", False),
    ("divui", "udiv", False),
    ("remsi", "srem", False),
    ("remui", "urem", False),
    ("minsi", "smin", False),
    ("maxsi", "smax", False),
    ("minui", "umin", False),
    ("maxui", "umax", False),
    ("andi", "and", True),
    ("ori", "or", True),
    ("xori", "xor", True),
    ("shli", "shl", False),
    ("shrsi", "ashr", False),
    ("shrui", "lshr", False),
)

# Operation, AIR function and the widest vector it takes. Apple's compiler
# service crashes on air.clz and air.ctz of more than four lanes.
_INTEGER_UNARY = (
    ("ctpopi", "popcount", _MAXIMUM_VECTOR_LANES),
    ("ctlzi", "clz", 4),
    ("cttzi", "ctz", 4),
    ("absi", "abs", _MAXIMUM_VECTOR_LANES),
)

_FLOAT_BINARY = (
    ("addf", "fadd"),
    ("subf", "fsub"),
    ("mulf", "fmul"),
    ("divf", "fdiv"),
    ("remf", "frem"),
    ("minnumf", "fmin.ordered"),
    ("maxnumf", "fmax.ordered"),
)

# Number-preferring extrema order -0 below +0 and return a quiet NaN when both
# operands are NaN. With nnan and nsz neither case is observable, so the bare
# AIR intrinsic suffices.
_FLOAT_NUMBER_EXTREMA_NSZ = (
    ("minnumf", "fmin"),
    ("maxnumf", "fmax"),
)

# bf16 and f16 negf and absf have no rule; shared legalization flips or clears
# the sign bit with an integer mask. AIR has no air.fabs.bf16 (MSL has no
# bfloat abs) and Apple's compiler service crashes on the call; air.fabs.f16
# and fneg on half quiet signaling NaN payloads (numeric/float/sign.loom
# @float16_sign_all_bits).
_FLOAT_UNARY = (
    ("negf", "fneg", ("f32",)),
    ("absf", "fabs", ("f32",)),
    ("floorf", "floor", _FLOAT_ELEMENTS),
    ("ceilf", "ceil", _FLOAT_ELEMENTS),
    ("truncf", "ftrunc", _FLOAT_ELEMENTS),
    ("roundevenf", "rint", _FLOAT_ELEMENTS),
    ("roundf", "round", _FLOAT_ELEMENTS),
)


def _vector_op(name: str) -> Op | None:
    return getattr(vector, f"vector_{name}", None)


def _scalar_op(name: str) -> Op:
    for module in (scalar_arithmetic, scalar_math, scalar_bitwise):
        op = getattr(module, f"scalar_{name}", None)
        if op is not None:
            return op
    raise KeyError(name)


def _arithmetic_rules() -> tuple[DescriptorRule, ...]:
    rules: list[DescriptorRule] = []
    for source_op, operation, logic in _SCALAR_INTEGER_BINARY:
        rules.append(
            _binary(source_op, f"metal.{operation}", _LOGIC if logic else _INTEGER)
        )
    for name, operation, logic in _VECTOR_INTEGER_BINARY:
        source_op = _vector_op(name)
        if source_op is not None:
            rules.append(
                _binary(
                    source_op,
                    f"metal.{operation}",
                    _LOGIC_VECTOR if logic else _INTEGER_VECTOR,
                )
            )
    for name, operation, maximum_lanes in _INTEGER_UNARY:
        lanes = Vector(_INTEGER_ELEMENTS, minimum_lanes=2, maximum_lanes=maximum_lanes)
        rules.append(_unary(_scalar_op(name), f"metal.{operation}", _INTEGER))
        rules.append(_unary(_vector_op(name), f"metal.{operation}", lanes))
    for name, operation in _FLOAT_BINARY:
        rules.append(_binary(_scalar_op(name), f"metal.{operation}", _FLOAT))
        source_op = _vector_op(name)
        if source_op is not None:
            rules.append(_binary(source_op, f"metal.{operation}", _FLOAT_VECTOR))
    nsz = (
        Guard.instance_flags_has_all("fastmath", "nnan"),
        Guard.instance_flags_has_all("fastmath", "nsz"),
    )
    for name, operation in _FLOAT_NUMBER_EXTREMA_NSZ:
        rules.append(
            _binary(
                _scalar_op(name), f"metal.{operation}", _FLOAT, guards=nsz, priority=1
            )
        )
        source_op = _vector_op(name)
        if source_op is not None:
            rules.append(
                _binary(
                    source_op,
                    f"metal.{operation}",
                    _FLOAT_VECTOR,
                    guards=nsz,
                    priority=1,
                )
            )
    for name, operation, elements in _FLOAT_UNARY:
        rules.append(_unary(_scalar_op(name), f"metal.{operation}", Scalar(elements)))
        source_op = _vector_op(name)
        if source_op is not None:
            rules.append(_unary(source_op, f"metal.{operation}", _vector(elements)))
    for source_op, pattern in (
        (scalar_math.scalar_fmaf, _FLOAT),
        (vector.vector_fmaf, _FLOAT_VECTOR),
    ):
        rules.append(_ternary(source_op, "metal.fma", pattern, ("lhs", "rhs", "addend")))
    # Integer multiply-add wraps lanewise; LLVM has no fused integer form.
    product = ValueRef.temporary("product")
    rules.append(
        DescriptorRule(
            source_op=vector.vector_fmai,
            descriptor=_descriptor("metal.mul"),
            guards=_typed(("a", "b", "c", "result"), _INTEGER_VECTOR),
            emit=(
                _emit(
                    "metal.mul",
                    operands={"lhs": ValueRef.operand("a"), "rhs": ValueRef.operand("b")},
                    results={"dst": product},
                    result_types={"dst": ValueRef.result("result")},
                ),
                _emit(
                    "metal.add",
                    operands={"lhs": product, "rhs": ValueRef.operand("c")},
                    results={"dst": ValueRef.result("result")},
                ),
            ),
        )
    )
    return tuple(rules)


# ============================================================================
# Address-domain (index and offset) arithmetic
# ============================================================================


# An index lives in a native i32 carrier unless its value needs 64 bits; the
# representation IDs are owned by lower/index.h. Descriptors take their LLVM
# types from the Low values, so carrier variants of one rule share descriptors
# and differ only in operand conversions and the result's final conversion.
_INDEX_WIDE_REPRESENTATION = 2

NATIVE_INDEX_MATERIALIZER = ValueMaterializer(
    name="metal.native_index",
    can_materialize="loom_metal_can_materialize_native_index",
    result_type="loom_metal_materialized_index_type",
    prepare="loom_metal_prepare_native_index",
    materialize="loom_metal_emit_index_operand",
    header="loom/target/arch/metal/lower/index.h",
)
WIDE_INDEX_MATERIALIZER = replace(
    NATIVE_INDEX_MATERIALIZER,
    name="metal.wide_index",
    can_materialize="loom_metal_can_materialize_wide_index",
    prepare="loom_metal_prepare_wide_index",
)


def _index_carrier_variant(
    rule: DescriptorRule,
    *,
    wide: bool,
    result_conversion: str | None,
    guards: tuple[Guard, ...],
    priority: int,
) -> DescriptorRule:
    """One carrier combination of an index rule.

    Index operands convert to the carrier the operation computes in. With a
    |result_conversion|, the step defining the index result writes a temporary
    in the computing carrier that the conversion moves into the result.
    """

    materializer = (WIDE_INDEX_MATERIALIZER if wide else NATIVE_INDEX_MATERIALIZER).name
    computing_type = _I64 if wide else _INDEX
    emits = []
    for step in rule.emit:
        results = dict(step.results)
        result_types = {
            name: computing_type if pattern == _INDEX else pattern
            for name, pattern in (step.result_types or {}).items()
        }
        if result_conversion is not None:
            for name, value in step.results.items():
                if value == ValueRef.result("result"):
                    results[name] = ValueRef.temporary("computed")
                    result_types[name] = computing_type
        emits.append(
            replace(
                step,
                operands={
                    name: replace(value, materializer=materializer)
                    if value.kind == SourceValueKind.OPERAND
                    and Guard.value_type(value.field, _INDEX) in rule.guards
                    else value
                    for name, value in step.operands.items()
                },
                results=results,
                result_types=result_types or None,
            )
        )
    if result_conversion is not None:
        emits.append(
            _emit(
                result_conversion,
                operands={"input": ValueRef.temporary("computed")},
                results={"dst": ValueRef.result("result")},
            )
        )
    return replace(
        rule, guards=(*rule.guards, *guards), emit=tuple(emits), priority=priority
    )


def _index_carrier_rules(
    rule: DescriptorRule, *, native_only: bool = False
) -> tuple[DescriptorRule, ...]:
    """Expands a rule with index operands across the index carriers.

    Variants are tried widest first. The operation computes in the wide carrier
    when lower/index.c finds an index operand or result outside the native
    domain in a wide carrier; otherwise native computation is exact. A result
    whose selected carrier differs from the computing one is then extended or
    truncated. |native_only| operations are defined on the native carrier.
    """

    index_operands = sorted(
        {
            value.field
            for step in rule.emit
            for value in step.operands.values()
            if value.kind == SourceValueKind.OPERAND
            and Guard.value_type(value.field, _INDEX) in rule.guards
        }
    )
    has_index_result = Guard.value_type("result", _INDEX) in rule.guards
    wide_result = (
        Guard.low_value_representation("result", _INDEX_WIDE_REPRESENTATION),
    )
    variants: list[DescriptorRule] = []
    if not native_only:
        computes_wide = (
            Guard.value_materializable(index_operands[0], WIDE_INDEX_MATERIALIZER.name),
        )
        if has_index_result:
            variants.append(
                _index_carrier_variant(
                    rule,
                    wide=True,
                    result_conversion=None,
                    guards=(*computes_wide, *wide_result),
                    priority=3,
                )
            )
        variants.append(
            _index_carrier_variant(
                rule,
                wide=True,
                result_conversion="metal.trunc" if has_index_result else None,
                guards=computes_wide,
                priority=2,
            )
        )
    if has_index_result:
        variants.append(
            _index_carrier_variant(
                rule,
                wide=False,
                result_conversion="metal.sext",
                guards=wide_result,
                priority=1,
            )
        )
    variants.append(
        _index_carrier_variant(
            rule, wide=False, result_conversion=None, guards=(), priority=0
        )
    )
    return tuple(variants)


def _index_rules() -> tuple[DescriptorRule | OrdinalValueAliasRule, ...]:
    rules: list[DescriptorRule | OrdinalValueAliasRule] = [
        OrdinalValueAliasRule(
            source_op=index.index_assume,
            source=ValueRef.operand("values"),
            result=ValueRef.result("results"),
        ),
        OrdinalValueAliasRule(
            source_op=scalar_analysis.scalar_assume,
            source=ValueRef.operand("values"),
            result=ValueRef.result("results"),
        ),
    ]
    # Modular operations accept either address domain.
    for source_op, operation in (
        (index.index_add, "add"),
        (index.index_sub, "sub"),
        (index.index_andi, "and"),
        (index.index_ori, "or"),
        (index.index_xori, "xor"),
        (index.index_shli, "shl"),
        (index.index_shrui, "lshr"),
    ):
        rules.extend(
            _index_carrier_rules(_binary(source_op, f"metal.{operation}", _INDEX))
        )
        rules.append(_binary(source_op, f"metal.{operation}", _OFFSET))
    # Coordinate-only operations. Division and remainder are defined for
    # non-negative coordinates and positive divisors, so the unsigned forms are
    # exact without a sign proof.
    for source_op, operation in (
        (index.index_mul, "mul"),
        (index.index_div, "udiv"),
        (index.index_rem, "urem"),
        (index.index_min, "smin"),
        (index.index_max, "smax"),
        (index.index_shrsi, "ashr"),
    ):
        rules.extend(
            _index_carrier_rules(_binary(source_op, f"metal.{operation}", _INDEX))
        )
    for source_op, operation in ((index.index_min, "umin"), (index.index_max, "umax")):
        rules.append(_binary(source_op, f"metal.{operation}", _OFFSET))
    # Bit counts are defined on the native index carrier.
    for source_op, operation in (
        (index.index_ctpopi, "popcount"),
        (index.index_ctlzi, "clz"),
        (index.index_cttzi, "ctz"),
    ):
        rules.extend(
            _index_carrier_rules(
                _unary(source_op, f"metal.{operation}", _INDEX), native_only=True
            )
        )
        rules.append(_unary(source_op, f"metal.{operation}", _OFFSET))
    madd = _index_carrier_rules(
        DescriptorRule(
            source_op=index.index_madd,
            descriptor=_descriptor("metal.add"),
            guards=_typed(("a", "b", "c", "result"), _INDEX),
            emit=(
                _emit(
                    "metal.mul",
                    operands={"lhs": ValueRef.operand("a"), "rhs": ValueRef.operand("b")},
                    results={"dst": ValueRef.temporary("product")},
                    result_types={"dst": _INDEX},
                ),
                _emit(
                    "metal.add",
                    operands={
                        "lhs": ValueRef.temporary("product"),
                        "rhs": ValueRef.operand("c"),
                    },
                    results={"dst": ValueRef.result("result")},
                ),
            ),
        )
    )
    rules.extend(madd)
    # The scaled coordinate wraps modulo the offset carrier, which is the
    # sign-extended product.
    rules.append(
        DescriptorRule(
            source_op=index.index_scale,
            descriptor=_descriptor("metal.mul"),
            guards=(
                Guard.value_type("index", _INDEX),
                Guard.value_type("stride", _OFFSET),
                Guard.value_type("result", _OFFSET),
            ),
            emit=(
                _emit(
                    "metal.sext",
                    operands={"input": ValueRef.operand("index")},
                    results={"dst": ValueRef.temporary("wide_index")},
                    result_types={"dst": _OFFSET},
                ),
                _emit(
                    "metal.mul",
                    operands={
                        "lhs": ValueRef.temporary("wide_index"),
                        "rhs": ValueRef.operand("stride"),
                    },
                    results={"dst": ValueRef.result("result")},
                ),
            ),
        )
    )
    for predicate in INTEGER_PREDICATES:
        for address_type in (_INDEX, _OFFSET):
            compare = _direct(
                index.index_cmp,
                f"metal.icmp.{predicate}",
                {"lhs": address_type, "rhs": address_type, "result": _I1},
                operands={"lhs": "lhs", "rhs": "rhs"},
                guards=(Guard.enum_attr_equals("predicate", predicate),),
            )
            if address_type == _INDEX:
                rules.extend(_index_carrier_rules(compare))
            else:
                rules.append(compare)
    rules.extend(_index_cast_rules())
    return tuple(rules)


def _cast(source_op: Op, key: str, input_type: str, result_type: str) -> DescriptorRule:
    return _unary(source_op, key, Scalar(input_type), Scalar(result_type))


def _index_cast_rules() -> tuple[DescriptorRule, ...]:
    """index.cast conversions between payloads, index carriers and offsets.

    An index carrier is i32 or i64, so each row names the conversion that is
    exact for both: an extension or truncation between equal LLVM types is the
    identity.
    """

    rows: list[tuple[str, str, str]] = [
        # Entering index: i1 is zero/one, other payloads are signed.
        ("i1", "index", "zext"),
        ("i8", "index", "sext"),
        ("i16", "index", "sext"),
        ("i32", "index", "sext"),
        ("i64", "index", "trunc"),
        # Entering offset: narrower payloads zero-extend their raw bits.
        ("i1", "offset", "zext"),
        ("i8", "offset", "zext"),
        ("i16", "offset", "zext"),
        ("i32", "offset", "zext"),
        ("i64", "offset", "bitcast"),
        # Leaving index follows its signedness.
        ("index", "i1", "trunc"),
        ("index", "i8", "trunc"),
        ("index", "i16", "trunc"),
        ("index", "i32", "trunc"),
        ("index", "i64", "sext"),
        # Leaving offset follows its unsigned carrier.
        ("offset", "i1", "trunc"),
        ("offset", "i8", "trunc"),
        ("offset", "i16", "trunc"),
        ("offset", "i32", "trunc"),
        ("offset", "i64", "bitcast"),
        # Between address domains; index-to-offset requires a non-negative
        # coordinate, where both extensions agree.
        ("index", "offset", "sext"),
        ("offset", "index", "trunc"),
        ("offset", "offset", "bitcast"),
    ]
    # vector.index_cast applies the same conversion to every lane.
    return (
        *(
            _cast(index.index_cast, f"metal.{operation}", source, result)
            for source, result, operation in rows
        ),
        # Between index carriers the result's selected carrier decides.
        replace(
            _cast(index.index_cast, "metal.sext", "index", "index"),
            guards=(
                *_typed(("input", "result"), _INDEX),
                Guard.low_value_representation("result", _INDEX_WIDE_REPRESENTATION),
            ),
            priority=1,
        ),
        _cast(index.index_cast, "metal.trunc", "index", "index"),
        *(
            _unary(
                vector.vector_index_cast,
                f"metal.{operation}",
                _vector((source,)),
                _vector((result,)),
            )
            for source, result, operation in rows
        ),
    )


# ============================================================================
# Comparisons and selection
# ============================================================================


def _compare_rules() -> tuple[DescriptorRule, ...]:
    rules: list[DescriptorRule] = []
    for source_op, operand_type, result_type in (
        (scalar_comparison.scalar_cmpi, _LOGIC, _I1),
        (vector.vector_cmpi, _LOGIC_VECTOR, _I1_VECTOR),
    ):
        for predicate in INTEGER_PREDICATES:
            rules.append(
                _direct(
                    source_op,
                    f"metal.icmp.{predicate}",
                    {"lhs": operand_type, "rhs": operand_type, "result": result_type},
                    operands={"lhs": "lhs", "rhs": "rhs"},
                    guards=(Guard.enum_attr_equals("predicate", predicate),),
                )
            )
    source_float_predicates = tuple(
        predicate for predicate in FLOAT_PREDICATES if predicate not in ("false", "true")
    )
    for source_op, operand_type, result_type in (
        (scalar_comparison.scalar_cmpf, _FLOAT, _I1),
        (vector.vector_cmpf, _FLOAT_VECTOR, _I1_VECTOR),
    ):
        for predicate in source_float_predicates:
            rules.append(
                _direct(
                    source_op,
                    f"metal.fcmp.{predicate}",
                    {"lhs": operand_type, "rhs": operand_type, "result": result_type},
                    operands={"lhs": "lhs", "rhs": "rhs"},
                    guards=(Guard.enum_attr_equals("predicate", predicate),),
                )
            )
    select_fields = {
        "condition": "condition",
        "true_value": "true_value",
        "false_value": "false_value",
    }
    for value_type in (_LOGIC, _FLOAT, _FLOAT8, _INDEX, _OFFSET):
        select = _direct(
            scf.scf_select,
            "metal.select",
            {
                "condition": _I1,
                "true_value": value_type,
                "false_value": value_type,
                "result": value_type,
            },
            operands=select_fields,
        )
        if value_type == _INDEX:
            rules.extend(_index_carrier_rules(select))
        else:
            rules.append(select)
    # Buffers are pointers in the address space of their storage; LLVM
    # selects between pointers directly. Device is the unguarded fallback.
    for space in reversed(_POINTER_SPACES):
        if space != "device":
            rules.extend(_null_select_rules(space, select_fields))
        rules.append(
            _direct(
                scf.scf_select,
                f"metal.select.{space}",
                {
                    "condition": _I1,
                    "true_value": Buffer(),
                    "false_value": Buffer(),
                    "result": Buffer(),
                },
                operands=select_fields,
                guards=()
                if space == "device"
                else (Guard.value_memory_space("result", _ALLOCA_SPACES[space]),),
            )
        )
    for condition_type, value_type in (
        (_I1, _LOGIC_VECTOR),
        (_I1, _FLOAT_VECTOR),
        (_I1, _FLOAT8_VECTOR),
        (_I1_VECTOR, _LOGIC_VECTOR),
        (_I1_VECTOR, _FLOAT_VECTOR),
        (_I1_VECTOR, _FLOAT8_VECTOR),
    ):
        for source_op in (scf.scf_select, vector.vector_select):
            rules.append(
                _direct(
                    source_op,
                    "metal.select",
                    {
                        "condition": condition_type,
                        "true_value": value_type,
                        "false_value": value_type,
                        "result": value_type,
                    },
                    operands=select_fields,
                )
            )
    return tuple(rules)


# ============================================================================
# Conversions
# ============================================================================

_CONVERSIONS = (
    ("extsi", "sext", _LOGIC_ELEMENTS, _INTEGER_ELEMENTS),
    ("extui", "zext", _LOGIC_ELEMENTS, _INTEGER_ELEMENTS),
    ("trunci", "trunc", _INTEGER_ELEMENTS, _LOGIC_ELEMENTS),
    ("sitofp", "sitofp", _LOGIC_ELEMENTS, _FLOAT_ELEMENTS),
    ("uitofp", "uitofp", _LOGIC_ELEMENTS, _FLOAT_ELEMENTS),
    ("fptosi", "fptosi", _FLOAT_ELEMENTS, _INTEGER_ELEMENTS),
    ("fptoui", "fptoui", _FLOAT_ELEMENTS, _INTEGER_ELEMENTS),
    ("extf", "fpext", _FLOAT_ELEMENTS, _FLOAT_ELEMENTS),
    ("fptrunc", "fptrunc", _FLOAT_ELEMENTS, _FLOAT_ELEMENTS),
)


def _conversion_rules() -> tuple[DescriptorRule, ...]:
    rules: list[DescriptorRule] = []
    for name, operation, inputs, outputs in _CONVERSIONS:
        scalar_op = getattr(scalar_conversion, f"scalar_{name}")
        rules.append(
            _unary(scalar_op, f"metal.{operation}", Scalar(inputs), Scalar(outputs))
        )
        vector_op = _vector_op(name)
        if vector_op is not None:
            rules.append(
                _unary(vector_op, f"metal.{operation}", _vector(inputs), _vector(outputs))
            )
    bit_elements = _PAYLOAD_ELEMENTS
    rules.append(
        _unary(
            scalar_conversion.scalar_bitcast,
            "metal.bitcast",
            Scalar(bit_elements),
            Scalar(bit_elements),
        )
    )
    # Vector bitcasts may change lane count (e.g. vector<4xi8> to i32 lanes);
    # LLVM bitcast requires only equal total bit width, which the source verifier
    # already guarantees.
    for input_type, result_type in (
        (_vector(bit_elements), _vector(bit_elements)),
        (_vector(bit_elements), Scalar(bit_elements)),
        (Scalar(bit_elements), _vector(bit_elements)),
    ):
        rules.append(_unary(vector.vector_bitcast, "metal.bitcast", input_type, result_type))
    rules.extend(_float8_narrowing_rules())
    return tuple(rules)


def _typed_i32_recipe_step(step: EmitDescriptorOp) -> EmitDescriptorOp:
    # Metal registers carry their AIR type: comparisons are i1 and every other
    # recipe temporary is an i32 payload. Constants keep the low 32 bits as a
    # signed literal of the 64-bit immediate.
    if step.result_types is None:
        return step
    immediates = step.immediates
    if isinstance(immediates, Mapping):
        immediates = {
            name: ((value & 0xFFFFFFFF) ^ 0x80000000) - 0x80000000
            if isinstance(value, int)
            else value
            for name, value in immediates.items()
        }
    is_compare = step.descriptor.key.startswith("metal.icmp.")
    return replace(
        step,
        result_types={"dst": _I1 if is_compare else _I32},
        immediates=immediates,
    )


def _float8_narrowing_input_bits(
    source: str, input_bits: ValueRef
) -> tuple[EmitDescriptorOp, ...]:
    # The recipe rounds binary32 bits. A bfloat16 payload is the high half of
    # its binary32 value; f16 widens exactly through fpext.
    if source == "bf16":
        return (
            _emit(
                "metal.bitcast",
                operands={"input": ValueRef.operand("input")},
                results={"dst": ValueRef.temporary("bf16_bits")},
                result_types={"dst": Scalar("i16")},
            ),
            _emit(
                "metal.zext",
                operands={"input": ValueRef.temporary("bf16_bits")},
                results={"dst": ValueRef.temporary("bf16_word")},
                result_types={"dst": _I32},
            ),
            _emit(
                "metal.const",
                results={"dst": ValueRef.temporary("bf16_shift")},
                result_types={"dst": _I32},
                immediates={"bits": 16},
                form=DescriptorEmitForm.CONST,
            ),
            _emit(
                "metal.shl",
                operands={
                    "lhs": ValueRef.temporary("bf16_word"),
                    "rhs": ValueRef.temporary("bf16_shift"),
                },
                results={"dst": input_bits},
                result_types={"dst": _I32},
            ),
        )
    wide = ValueRef.operand("input")
    prefix: list[EmitDescriptorOp] = []
    if source != "f32":
        wide = ValueRef.temporary("wide_input")
        prefix.append(
            _emit(
                "metal.fpext",
                operands={"input": ValueRef.operand("input")},
                results={"dst": wide},
                result_types={"dst": Scalar("f32")},
            )
        )
    prefix.append(
        _emit(
            "metal.bitcast",
            operands={"input": wide},
            results={"dst": input_bits},
            result_types={"dst": _I32},
        )
    )
    return tuple(prefix)


def _float8_narrowing_rules() -> tuple[DescriptorRule, ...]:
    """Rounds f16, bf16 and f32 to FP8 with the shared exact i32 recipe."""

    integer = IntegerNarrowingDescriptors(
        integer_bit_width=32,
        integer_constant=_descriptor("metal.const"),
        integer_add=_descriptor("metal.add"),
        integer_subtract=_descriptor("metal.sub"),
        integer_shift_left=_descriptor("metal.shl"),
        integer_shift_right_logical=_descriptor("metal.lshr"),
        integer_bitwise_and=_descriptor("metal.and"),
        integer_bitwise_or=_descriptor("metal.or"),
        integer_less_than_nonnegative=_descriptor("metal.icmp.ult"),
        integer_greater_than_equal_nonnegative=_descriptor("metal.icmp.uge"),
        integer_greater_than_nonnegative=_descriptor("metal.icmp.ugt"),
        integer_select=_descriptor("metal.select"),
    )
    rules: list[DescriptorRule] = []
    for source in ("f16", "bf16", "f32"):
        prefix = _float8_narrowing_input_bits(source, ValueRef.temporary("input_bits"))
        for result, narrow_format in (
            ("f8E4M3", F8E4M3_FORMAT),
            ("f8E5M2", F8E5M2_FORMAT),
        ):
            recipe = build_integer_bits_to_narrow_float_emits(
                integer,
                F32_FORMAT,
                narrow_format,
                ValueRef.temporary("input_bits"),
                ValueRef.temporary("carrier"),
                subnormal_rounding=NarrowFloatSubnormalRounding.INTEGER,
            )
            typed = tuple(_typed_i32_recipe_step(step) for step in recipe)
            rules.append(
                DescriptorRule(
                    source_op=scalar_conversion.scalar_fptrunc,
                    descriptor=_descriptor("metal.trunc"),
                    guards=(
                        Guard.value_type("input", Scalar(source)),
                        Guard.value_type("result", Scalar(result)),
                    ),
                    emit=(
                        *prefix,
                        *typed,
                        _emit(
                            "metal.trunc",
                            operands={"input": ValueRef.temporary("carrier")},
                            results={"dst": ValueRef.result("result")},
                        ),
                    ),
                    report_key=f"exact_{source}_to_{result.lower()}",
                )
            )
    return tuple(rules)


# ============================================================================
# Vector lanes
# ============================================================================


def _vector_lane_rules() -> tuple[DescriptorRule, ...]:
    rules: list[DescriptorRule] = []
    for element in (*_PAYLOAD_ELEMENTS, "offset"):
        rules.extend(_vector_lane_element_rules(element))
    # Index vector lanes hold the native carrier (lower/registry.c maps index
    # vectors to i32 lanes), so a wide scalar entering a lane truncates and a
    # lane leaving into a wide carrier sign-extends.
    for rule in _vector_lane_element_rules("index"):
        rules.extend(_index_carrier_rules(rule, native_only=True))
    rules.extend(_singleton_rules())
    rules.extend(_wide_vector_lane_rules())
    return tuple(rules)


def _tensor_ops_guard() -> Guard:
    return Guard.descriptor_available(_descriptor("metal.tensor_ops_matmul2d"))


def _wide_vector(element: str) -> Vector:
    # Tensor-operation fragments past the general carrier (lower/registry.c).
    return Vector(
        element,
        minimum_lanes=_MAXIMUM_VECTOR_LANES + 1,
        maximum_lanes=_WIDE_VECTOR_LANES,
    )


def _wide_vector_lane_rules() -> tuple[DescriptorRule, ...]:
    tensor_ops = _tensor_ops_guard()
    rules: list[DescriptorRule] = []
    for element in _WIDE_VECTOR_ELEMENTS:
        for rule in _vector_lane_element_rules(
            element, vector_type=_wide_vector(element), from_elements=False
        ):
            rules.append(replace(rule, guards=(tensor_ops, *rule.guards)))
    return tuple(rules)


def _vector_lane_element_rules(
    element: str,
    *,
    vector_type: TypePattern | None = None,
    from_elements: bool = True,
) -> tuple[DescriptorRule, ...]:
    rules: list[DescriptorRule] = []
    element_type = Scalar(element)
    if vector_type is None:
        vector_type = _vector((element,))
    rules.append(
        DescriptorRule(
            source_op=vector.vector_extract,
            descriptor=_descriptor("metal.extractelement"),
            guards=(
                Guard.value_type("source", vector_type),
                Guard.value_type("result", element_type),
                Guard.operand_segment_count("indices", 0),
            ),
            emit=(
                _emit(
                    "metal.extractelement",
                    operands={"vector": ValueRef.operand("source")},
                    results={"dst": ValueRef.result("result")},
                    immediates={
                        "lane": AttrProject.i64_array_element("static_indices", element=0)
                    },
                ),
            ),
        )
    )
    rules.append(
        DescriptorRule(
            source_op=vector.vector_insert,
            descriptor=_descriptor("metal.insertelement"),
            guards=(
                Guard.value_type("value", element_type),
                Guard.value_type("dest", vector_type),
                Guard.value_type("result", vector_type),
                Guard.operand_segment_count("indices", 0),
            ),
            emit=(
                _emit(
                    "metal.insertelement",
                    operands={
                        "vector": ValueRef.operand("dest"),
                        "value": ValueRef.operand("value"),
                    },
                    results={"dst": ValueRef.result("result")},
                    immediates={
                        "lane": AttrProject.i64_array_element("static_indices", element=0)
                    },
                ),
            ),
        )
    )
    # A runtime lane index maps to AIR extractelement/insertelement with
    # an index operand.
    rules.append(
        DescriptorRule(
            source_op=vector.vector_extract,
            descriptor=_descriptor("metal.extractelement.dynamic"),
            guards=(
                Guard.value_type("source", vector_type),
                Guard.value_type("result", element_type),
                Guard.operand_segment_count("indices", 1),
            ),
            emit=(
                _emit(
                    "metal.extractelement.dynamic",
                    operands={
                        "vector": ValueRef.operand("source"),
                        "index": ValueRef.operand("indices", element=0),
                    },
                    results={"dst": ValueRef.result("result")},
                ),
            ),
        )
    )
    rules.append(
        DescriptorRule(
            source_op=vector.vector_insert,
            descriptor=_descriptor("metal.insertelement.dynamic"),
            guards=(
                Guard.value_type("value", element_type),
                Guard.value_type("dest", vector_type),
                Guard.value_type("result", vector_type),
                Guard.operand_segment_count("indices", 1),
            ),
            emit=(
                _emit(
                    "metal.insertelement.dynamic",
                    operands={
                        "vector": ValueRef.operand("dest"),
                        "value": ValueRef.operand("value"),
                        "index": ValueRef.operand("indices", element=0),
                    },
                    results={"dst": ValueRef.result("result")},
                ),
            ),
        )
    )
    rules.append(
        _direct(
            vector.vector_splat,
            "metal.splat",
            {"scalar": element_type, "result": vector_type},
            operands={"value": "scalar"},
        )
    )
    if from_elements:
        rules.extend(
            _from_elements_rule(element, lanes) for lanes in _VECTOR_ACCESS_LANES
        )
    return tuple(rules)


def _singleton_rules() -> tuple[ValueAliasRule, ...]:
    # A 1-lane vector is its scalar in AIR, so singleton construction and lane
    # access forward the value.
    scalar = Scalar(_PAYLOAD_ELEMENTS)
    singleton = Vector(_PAYLOAD_ELEMENTS, lanes=1)
    static_index_guards = (
        Guard.operand_segment_count("indices", 0),
        Guard.i64_array_count("static_indices", 1),
        Guard.i64_array_element_range("static_indices", element=0, minimum=0, maximum=0),
    )
    return (
        ValueAliasRule(
            source_op=vector.vector_splat,
            source=ValueRef.operand("scalar"),
            result=ValueRef.result("result"),
            guards=(
                Guard.value_type("scalar", scalar),
                Guard.value_type("result", singleton),
            ),
        ),
        ValueAliasRule(
            source_op=vector.vector_from_elements,
            source=ValueRef.operand("elements", element=0),
            result=ValueRef.result("result"),
            guards=(
                Guard.operand_segment_count("elements", 1),
                Guard.value_type("elements", scalar),
                Guard.value_type("result", singleton),
            ),
        ),
        ValueAliasRule(
            source_op=vector.vector_extract,
            source=ValueRef.operand("source"),
            result=ValueRef.result("result"),
            guards=(
                Guard.value_type("source", singleton),
                Guard.value_type("result", scalar),
                *static_index_guards,
            ),
        ),
        ValueAliasRule(
            source_op=vector.vector_insert,
            source=ValueRef.operand("value"),
            result=ValueRef.result("result"),
            guards=(
                Guard.value_type("value", scalar),
                Guard.value_type("dest", singleton),
                Guard.value_type("result", singleton),
                *static_index_guards,
            ),
        ),
    )


def _from_elements_rule(element: str, lanes: int) -> DescriptorRule:
    # Lane 0 seeds every lane; the remaining lanes are inserted in order.
    vector_type = Vector(element, lanes=lanes)
    emits = [
        _emit(
            "metal.splat",
            operands={"value": ValueRef.operand("elements", element=0)},
            results={"dst": ValueRef.temporary("lanes0")},
            result_types={"dst": vector_type},
        )
    ]
    for lane in range(1, lanes):
        last = lane == lanes - 1
        emits.append(
            _emit(
                "metal.insertelement",
                operands={
                    "vector": ValueRef.temporary(f"lanes{lane - 1}"),
                    "value": ValueRef.operand("elements", element=lane),
                },
                results={
                    "dst": ValueRef.result("result") if last else ValueRef.temporary(f"lanes{lane}")
                },
                result_types=None if last else {"dst": vector_type},
                immediates={"lane": lane},
            )
        )
    return DescriptorRule(
        source_op=vector.vector_from_elements,
        descriptor=_descriptor("metal.insertelement"),
        guards=(
            Guard.operand_segment_count("elements", lanes),
            Guard.value_type("elements", Scalar(element)),
            Guard.value_type("result", vector_type),
        ),
        emit=tuple(emits),
    )


# ============================================================================
# Memory
# ============================================================================


def _byte_offset_conversions() -> tuple[SourceMemoryIntegerConversion, ...]:
    # Canonical address terms are signed except i1, which is zero/one.
    return (
        SourceMemoryIntegerConversion("i1", _descriptor("metal.zext")),
        SourceMemoryIntegerConversion("i8", _descriptor("metal.sext")),
        SourceMemoryIntegerConversion("i16", _descriptor("metal.sext")),
        SourceMemoryIntegerConversion("i32", _descriptor("metal.sext")),
        SourceMemoryIntegerConversion("i64", _descriptor("metal.bitcast")),
    )


def _address_materializer(space: str) -> SourceMemoryAddressMaterializer:
    # Byte coordinates are complete 64-bit offsets from the root pointer. The
    # address packet is a byte GEP; typed access happens at the load/store.
    return SourceMemoryAddressMaterializer(
        const_coordinate=_descriptor("metal.const"),
        add_coordinate=_descriptor("metal.add"),
        mul_coordinate=_descriptor("metal.mul"),
        shl_coordinate=_descriptor("metal.shl"),
        index_to_coordinate=_descriptor("metal.sext"),
        integer_conversions=_byte_offset_conversions(),
        address=_descriptor(f"metal.ptr.offset.{space}"),
        base=SourceMemoryAddressBase.ROOT,
        coordinate_type=SourceMemoryAddressCoordinateType.OFFSET,
        const_coordinate_immediate="bits",
    )


def _source_memory(
    operation: SourceMemoryOperation,
    space: str,
    element_byte_count: int,
    lane_count: int,
    alignment: int | None = None,
    *,
    cache_policy_build_flags: int | None = 0,
) -> SourceMemoryConstraint:
    spaces = _space_memory_spaces(
        space,
        write=operation
        not in (SourceMemoryOperation.LOAD, SourceMemoryOperation.VIEW_CARRIER),
    )
    # Every root of a space is a pointer of that space's register class, so a
    # selected or loop-carried allocation addresses like the allocation.
    is_carrier = operation is SourceMemoryOperation.VIEW_CARRIER
    return SourceMemoryConstraint(
        operation=operation,
        root_kind=SourceMemoryRootKind.ANY,
        memory_spaces=spaces,
        element_byte_count=element_byte_count,
        vector_lane_count=lane_count,
        vector_lane_byte_stride=element_byte_count,
        static_byte_offset_minimum=-(2**63) if is_carrier else 0,
        static_byte_offset_maximum=(2**63) - 1,
        minimum_alignment=0
        if is_carrier
        else (element_byte_count if alignment is None else alignment),
        dynamic_term_count=None,
        dynamic_index_source=SourceMemoryDynamicIndexSource.NONE,
        cache_policy_build_flags=cache_policy_build_flags,
    )


def _access_rule(
    source_op: Op,
    operation: SourceMemoryOperation,
    space: str,
    element: str,
    lane_count: int,
    alignment: int,
) -> DescriptorRule:
    byte_width = _BYTE_WIDTH[element]
    value_type = Scalar(element) if lane_count == 1 else Vector(element, lanes=lane_count)
    is_load = operation is SourceMemoryOperation.LOAD
    key = f"metal.{'load' if is_load else 'store'}.{space}"
    spaces = _space_memory_spaces(space, write=not is_load)
    return DescriptorRule(
        source_op=source_op,
        descriptor=_descriptor(key),
        guards=(
            Guard.value_type("view", View(element)),
            Guard.value_type("result" if is_load else "value", value_type),
            Guard.value_memory_space("view", spaces),
        ),
        emit=(
            _emit(
                key,
                operands={"address": ValueRef.source_memory_address()}
                if is_load
                else {
                    "address": ValueRef.source_memory_address(),
                    "value": ValueRef.operand("value"),
                },
                results={"dst": ValueRef.result("result")} if is_load else {},
                immediates={"alignment": alignment},
                source_memory=_source_memory(
                    operation, space, byte_width, lane_count, alignment
                ),
                source_memory_address_materializer=_address_materializer(space),
            ),
        ),
    )


def _access_rules(
    source_op: Op,
    operation: SourceMemoryOperation,
    space: str,
    element: str,
    lane_count: int,
) -> tuple[DescriptorRule, ...]:
    # AIR loads and stores carry their proven alignment, strongest first: a
    # vector access proven aligned beyond its element states that alignment (up
    # to the 16-byte packet width), so the Apple compiler issues one wide access
    # instead of splitting it at element boundaries. Every weaker power of two
    # down to one byte has its own tier, so a reduced view alignment such as
    # view<4xi32, align(2)> states exactly what is proven. The Apple compiler
    # executes an access at the address bits its stated alignment leaves, and
    # splits an access stated below its element width as the hardware requires.
    byte_width = _BYTE_WIDTH[element]
    access_bytes = byte_width * lane_count
    vector_alignment = min(_MAXIMUM_ACCESS_ALIGNMENT, access_bytes & -access_bytes)
    alignments = []
    alignment = max(vector_alignment, byte_width)
    while alignment >= 1:
        alignments.append(alignment)
        alignment //= 2
    return tuple(
        _access_rule(source_op, operation, space, element, lane_count, alignment)
        for alignment in alignments
    )


def _raw_byte_rules(space: str) -> tuple[DescriptorRule, ...]:
    # buffer.load.i8.u and buffer.store.i8 move one byte through the i32
    # carrier: zero-extended on load, truncated on store.
    byte = ValueRef.temporary("byte")
    load_spaces = _space_memory_spaces(space, write=False)
    store_spaces = _space_memory_spaces(space, write=True)
    return (
        DescriptorRule(
            source_op=buffer.buffer_load_i8_u,
            descriptor=_descriptor(f"metal.load.{space}"),
            guards=(
                Guard.value_type("result", _I32),
                Guard.value_memory_space("source", load_spaces),
            ),
            emit=(
                _emit(
                    f"metal.load.{space}",
                    operands={"address": ValueRef.source_memory_address()},
                    results={"dst": byte},
                    result_types={"dst": Scalar("i8")},
                    immediates={"alignment": 1},
                    source_memory=_source_memory(
                        SourceMemoryOperation.LOAD, space, 1, 1
                    ),
                    source_memory_address_materializer=_address_materializer(space),
                ),
                _emit(
                    "metal.zext",
                    operands={"input": byte},
                    results={"dst": ValueRef.result("result")},
                ),
            ),
        ),
        DescriptorRule(
            source_op=buffer.buffer_store_i8,
            descriptor=_descriptor(f"metal.store.{space}"),
            guards=(
                Guard.value_type("value", _I32),
                Guard.value_memory_space("target", store_spaces),
            ),
            emit=(
                _emit(
                    "metal.trunc",
                    operands={"input": ValueRef.operand("value")},
                    results={"dst": byte},
                    result_types={"dst": Scalar("i8")},
                ),
                _emit(
                    f"metal.store.{space}",
                    operands={
                        "address": ValueRef.source_memory_address(),
                        "value": byte,
                    },
                    immediates={"alignment": 1},
                    source_memory=_source_memory(
                        SourceMemoryOperation.STORE, space, 1, 1
                    ),
                    source_memory_address_materializer=_address_materializer(space),
                ),
            ),
        ),
    )


_VECTOR_ACCESS_LANES = (2, 3, 4, 8, 16)

# Widest alignment a memory access states: one 16-byte packet.
_MAXIMUM_ACCESS_ALIGNMENT = 16

# simdgroup_matrix element types and the per-lane share of one 8x8 tile.
_SIMDGROUP_MATRIX_ELEMENTS = ("f16", "f32")
_SIMDGROUP_MATRIX_SIZE = 8
_SIMDGROUP_MATRIX_LANE_ELEMENTS = 2


def _simdgroup_matrix_rule(
    operation: SourceMemoryOperation,
    space: str,
    element: str,
    leading_axis: int,
) -> DescriptorRule:
    # Every fragment role holds its tile in the same native distribution, so
    # lhs, rhs and accumulator tiles share one load and one store. A
    # column-major source is the transposed form of the same instruction.
    byte_width = _BYTE_WIDTH[element]
    is_load = operation is SourceMemoryOperation.LOAD
    key = f"metal.simdgroup_matrix_{'load' if is_load else 'store'}.{space}"
    if space == "device":
        spaces = _GLOBAL_READ_SPACES if is_load else _GLOBAL_WRITE_SPACES
        root_kind = SourceMemoryRootKind.ANY
    else:
        spaces = _WORKGROUP_SPACES
        root_kind = SourceMemoryRootKind.ALLOCA
    source_memory = SourceMemoryConstraint(
        operation=operation,
        root_kind=root_kind,
        address_layout=(
            SourceMemoryAddressLayout.ROW_MAJOR
            if leading_axis == 0
            else SourceMemoryAddressLayout.COLUMN_MAJOR
        ),
        memory_spaces=spaces,
        element_byte_count=byte_width,
        vector_lane_count=1,
        vector_lane_byte_stride=byte_width,
        static_byte_offset_minimum=0,
        static_byte_offset_maximum=(2**63) - 1,
        minimum_alignment=byte_width,
        element_stride_unsigned_bit_count=32,
        dynamic_term_count=None,
        dynamic_index_source=SourceMemoryDynamicIndexSource.NONE,
        require_subgroup_uniform=True,
    )
    operands = {
        "address": ValueRef.source_memory_address(),
        "stride": ValueRef.source_memory_element_stride(axis=leading_axis),
    }
    if not is_load:
        operands["value"] = ValueRef.operand("value")
    fragment = Vector(element, lanes=_SIMDGROUP_MATRIX_LANE_ELEMENTS)
    return DescriptorRule(
        source_op=vector.vector_fragment_load
        if is_load
        else vector.vector_fragment_store,
        descriptor=_descriptor(key),
        guards=(
            Guard.value_type("view", View(element)),
            Guard.value_type("result" if is_load else "value", fragment),
            Guard.value_memory_space("view", spaces),
            Guard.value_i64_range(
                "rows", _SIMDGROUP_MATRIX_SIZE, _SIMDGROUP_MATRIX_SIZE
            ),
            Guard.value_i64_range(
                "columns", _SIMDGROUP_MATRIX_SIZE, _SIMDGROUP_MATRIX_SIZE
            ),
        ),
        emit=(
            _emit(
                key,
                operands=operands,
                results={"dst": ValueRef.result("result")} if is_load else {},
                immediates={"transpose": leading_axis},
                source_memory=source_memory,
                source_memory_address_materializer=_address_materializer(space),
            ),
        ),
    )


def _simdgroup_matrix_rules() -> tuple[DescriptorRule, ...]:
    return tuple(
        _simdgroup_matrix_rule(operation, space, element, leading_axis)
        for space in ("device", "threadgroup")
        for element in _SIMDGROUP_MATRIX_ELEMENTS
        for operation in (SourceMemoryOperation.LOAD, SourceMemoryOperation.STORE)
        for leading_axis in (0, 1)
    )


def _memory_rules() -> tuple[DescriptorRule | ValueAliasRule, ...]:
    rules: list[DescriptorRule | ValueAliasRule] = []
    for space in _POINTER_SPACES:
        for element in _MEMORY_ELEMENTS:
            for operation, source_op in (
                (SourceMemoryOperation.LOAD, view.view_load),
                (SourceMemoryOperation.STORE, view.view_store),
            ):
                rules.extend(_access_rules(source_op, operation, space, element, 1))
            for lanes in _VECTOR_ACCESS_LANES:
                for operation, source_op in (
                    (SourceMemoryOperation.LOAD, vector.vector_load),
                    (SourceMemoryOperation.STORE, vector.vector_store),
                ):
                    rules.extend(
                        _access_rules(source_op, operation, space, element, lanes)
                    )
        rules.extend(_raw_byte_rules(space))
    rules.extend(_view_carrier_rules())
    rules.extend(_null_rules())
    rules.extend(_compare_address_rules())
    rules.append(
        ValueAliasRule(
            source_op=view.view_refine,
            source=ValueRef.operand("source"),
            result=ValueRef.result("result"),
        )
    )
    return tuple(rules)


def _view_carrier_rules() -> tuple[DescriptorRule, ...]:
    # Structural projections disappear through storage-demand analysis; a view
    # crossing a control boundary instead carries its complete address.
    rules: list[DescriptorRule] = []
    for space in _POINTER_SPACES:
        spaces = _space_memory_spaces(space, write=False)
        key = f"metal.ptr.offset.{space}"
        for source_op, result_field in ((buffer.buffer_view, "result"), (view.view_subview, "result")):
            rules.append(
                DescriptorRule(
                    source_op=source_op,
                    descriptor=_descriptor(key),
                    guards=(Guard.value_memory_space(result_field, spaces),),
                    emit=(
                        _emit(
                            key,
                            operands={
                                "base": ValueRef.source_memory_root(),
                                "byte_offset": ValueRef.source_memory_byte_offset(),
                            },
                            results={"dst": ValueRef.result(result_field)},
                            source_memory=_source_memory(
                                SourceMemoryOperation.VIEW_CARRIER, space, 1, 1
                            ),
                            source_memory_byte_offset_materializer=_byte_offset_materializer(),
                        ),
                    ),
                )
            )
    return tuple(rules)


def _null_select_rules(
    space: str, select_fields: Mapping[str, str]
) -> tuple[DescriptorRule, ...]:
    # A null operand carries no address space of its own and lowers as a device
    # null. A selection whose result lies in allocation storage admits no other
    # device operand, so that operand is rematerialized as this space's null.
    rules: list[DescriptorRule] = []
    for null_fields in (("false_value",), ("true_value",), ("true_value", "false_value")):
        null = ValueRef.temporary("null")
        rules.append(
            DescriptorRule(
                source_op=scf.scf_select,
                descriptor=_descriptor(f"metal.select.{space}"),
                guards=(
                    Guard.value_type("condition", _I1),
                    *(
                        Guard.value_type(field, Buffer())
                        for field in ("true_value", "false_value", "result")
                    ),
                    Guard.value_memory_space("result", _ALLOCA_SPACES[space]),
                    *(
                        Guard.low_value_register_class(field, REG_DEVICE_POINTER)
                        for field in null_fields
                    ),
                ),
                emit=(
                    _emit(
                        f"metal.null.{space}",
                        results={"dst": null},
                        result_types={"dst": DescriptorResultType()},
                    ),
                    _emit(
                        f"metal.select.{space}",
                        operands={
                            descriptor_field: null
                            if source_field in null_fields
                            else ValueRef.operand(source_field)
                            for descriptor_field, source_field in select_fields.items()
                        },
                        results={"dst": ValueRef.result("result")},
                    ),
                ),
            )
        )
    return tuple(rules)


def _space_guard(field: str, space: str) -> tuple[Guard, ...]:
    # Device pointers are the unguarded fallback for buffers whose facts name
    # no allocation space, so device rules follow the allocation-space rules.
    if space == "device":
        return ()
    return (Guard.value_memory_space(field, _ALLOCA_SPACES[space]),)


def _null_rules() -> tuple[DescriptorRule, ...]:
    rules: list[DescriptorRule] = []
    for space in reversed(_POINTER_SPACES):
        rules.append(
            DescriptorRule(
                source_op=buffer.buffer_null,
                descriptor=_descriptor(f"metal.null.{space}"),
                guards=_space_guard("result", space),
                emit=(
                    _emit(
                        f"metal.null.{space}",
                        results={"dst": ValueRef.result("result")},
                    ),
                ),
            )
        )
    for space in reversed(_POINTER_SPACES):
        null = ValueRef.temporary("null")
        rules.append(
            DescriptorRule(
                source_op=buffer.buffer_compare_null,
                descriptor=_descriptor(f"metal.icmp.eq.{space}"),
                guards=_space_guard("buffer", space),
                emit=(
                    _emit(
                        f"metal.null.{space}",
                        results={"dst": null},
                        result_types={"dst": DescriptorResultType()},
                    ),
                    _emit(
                        f"metal.icmp.eq.{space}",
                        operands={"lhs": ValueRef.operand("buffer"), "rhs": null},
                        results={"dst": ValueRef.result("result")},
                    ),
                ),
            )
        )
    return tuple(rules)


def _compare_address_rules() -> tuple[DescriptorRule, ...]:
    # Positions in one address space compare as pointers. Distinct address
    # spaces share only null, which permits only position zero, so positions
    # in two spaces are equal exactly when both buffers are null.
    rules: list[DescriptorRule] = []
    for lhs_space in reversed(_POINTER_SPACES):
        for rhs_space in reversed(_POINTER_SPACES):
            for predicate in ("eq", "ne"):
                guards = (
                    Guard.enum_attr_equals("predicate", predicate),
                    *_space_guard("lhs", lhs_space),
                    *_space_guard("rhs", rhs_space),
                )
                if lhs_space == rhs_space:
                    emits = [
                        _emit(
                            f"metal.ptr.offset.{lhs_space}",
                            operands={
                                "base": ValueRef.operand(side),
                                "byte_offset": ValueRef.operand(f"{side}_offset"),
                            },
                            results={"dst": ValueRef.temporary(f"{side}_address")},
                            result_types={"dst": DescriptorResultType()},
                        )
                        for side in ("lhs", "rhs")
                    ]
                    emits.append(
                        _emit(
                            f"metal.icmp.{predicate}.{lhs_space}",
                            operands={
                                "lhs": ValueRef.temporary("lhs_address"),
                                "rhs": ValueRef.temporary("rhs_address"),
                            },
                            results={"dst": ValueRef.result("result")},
                        )
                    )
                else:
                    emits = []
                    for side, space in (("lhs", lhs_space), ("rhs", rhs_space)):
                        emits.extend(
                            (
                                _emit(
                                    f"metal.null.{space}",
                                    results={"dst": ValueRef.temporary(f"{side}_null")},
                                    result_types={"dst": DescriptorResultType()},
                                ),
                                _emit(
                                    f"metal.icmp.{predicate}.{space}",
                                    operands={
                                        "lhs": ValueRef.operand(side),
                                        "rhs": ValueRef.temporary(f"{side}_null"),
                                    },
                                    results={"dst": ValueRef.temporary(f"{side}_test")},
                                    result_types={"dst": _I1},
                                ),
                            )
                        )
                    emits.append(
                        _emit(
                            "metal.and" if predicate == "eq" else "metal.or",
                            operands={
                                "lhs": ValueRef.temporary("lhs_test"),
                                "rhs": ValueRef.temporary("rhs_test"),
                            },
                            results={"dst": ValueRef.result("result")},
                        )
                    )
                rules.append(
                    DescriptorRule(
                        source_op=buffer.buffer_compare_address,
                        descriptor=_descriptor(f"metal.icmp.{predicate}.{lhs_space}"),
                        guards=guards,
                        emit=tuple(emits),
                    )
                )
    return tuple(rules)


def _byte_offset_materializer() -> SourceMemoryByteOffsetMaterializer:
    return SourceMemoryByteOffsetMaterializer(
        constant=_descriptor("metal.const"),
        add=_descriptor("metal.add"),
        multiply=_descriptor("metal.mul"),
        shift_left=_descriptor("metal.shl"),
        constant_immediate="bits",
        integer_conversions=_byte_offset_conversions(),
    )


# ============================================================================
# Kernel coordinates
# ============================================================================

_DIMENSIONED_BUILTINS = (
    (kernel.kernel_workitem_id, "thread_position_in_threadgroup"),
    (kernel.kernel_workgroup_id, "threadgroup_position_in_grid"),
    (kernel.kernel_workitem_dispatch_id, "thread_position_in_grid"),
    (kernel.kernel_workgroup_count, "threadgroups_per_grid"),
    (kernel.kernel_workgroup_size, "threads_per_threadgroup"),
)

_SCALAR_BUILTINS = (
    (kernel.kernel_subgroup_id, "simdgroup_index_in_threadgroup"),
    (kernel.kernel_subgroup_lane_id, "thread_index_in_simdgroup"),
    (kernel.kernel_subgroup_size, "threads_per_simdgroup"),
    (kernel.kernel_subgroup_count, "simdgroups_per_threadgroup"),
)


def _builtin_rule(source_op: Op, key: str, guards: tuple[Guard, ...]) -> DescriptorRule:
    return DescriptorRule(
        source_op=source_op,
        descriptor=_descriptor(key),
        guards=(*guards, Guard.value_type("result", _INDEX)),
        emit=(_emit(key, results={"dst": ValueRef.result("result")}),),
    )


def _builtin_rules() -> tuple[DescriptorRule, ...]:
    rules = [
        _builtin_rule(
            source_op,
            f"metal.{name}.{dimension}",
            (Guard.enum_attr_equals("dimension", dimension),),
        )
        for source_op, name in _DIMENSIONED_BUILTINS
        for dimension in ("x", "y", "z")
    ]
    rules.extend(
        _builtin_rule(source_op, f"metal.{name}", ())
        for source_op, name in _SCALAR_BUILTINS
    )
    return tuple(rules)


# ============================================================================
# Math library
# ============================================================================

_MATH_UNARY = (
    ("expf", "exp", "fastmath"),
    ("exp2f", "exp2", "fastmath"),
    ("logf", "log", "fastmath"),
    ("log2f", "log2", "fastmath"),
    ("log10f", "log10", "fastmath"),
    ("sqrtf", "sqrt", "fastmath"),
    ("rsqrtf", "rsqrt", "fastmath"),
    ("tanf", "tan", "fastmath"),
    ("asinf", "asin", "fastmath"),
    ("acosf", "acos", "fastmath"),
    ("atanf", "atan", "fastmath"),
    ("sinhf", "sinh", "fastmath"),
    ("coshf", "cosh", "fastmath"),
    ("tanhf", "tanh", "fastmath"),
    ("sinf", "sin", "math"),
    ("cosf", "cos", "math"),
)
_MATH_BINARY = (
    ("powf", "pow"),
    ("atan2f", "atan2"),
)


def _math_rules() -> tuple[DescriptorRule, ...]:
    # The rows carry only the approximate-function permission to the emitter,
    # which selects the fast or precise AIR library call.
    rules: list[DescriptorRule] = []
    for name, function, flags_attr in _MATH_UNARY:
        fast = {"fast": SourceOpProject.instance_flag(flags_attr, "afn")}
        rules.append(_unary(_scalar_op(name), f"metal.{function}", _FLOAT, immediates=fast))
        vector_op = _vector_op(name)
        if vector_op is not None:
            rules.append(
                _unary(vector_op, f"metal.{function}", _FLOAT_VECTOR, immediates=fast)
            )
    fast = {"fast": SourceOpProject.instance_flag("fastmath", "afn")}
    for name, function in _MATH_BINARY:
        for source_op, pattern in (
            (_scalar_op(name), _FLOAT),
            (_vector_op(name), _FLOAT_VECTOR),
        ):
            rules.append(
                _binary(source_op, f"metal.{function}", pattern, immediates=fast)
            )
    return tuple(rules)


# ============================================================================
# Vector reductions and dot products
# ============================================================================

_REDUCTION_COMBINES = (
    ("addi", "add", _INTEGER_ELEMENTS),
    ("muli", "mul", _INTEGER_ELEMENTS),
    ("minsi", "smin", _INTEGER_ELEMENTS),
    ("maxsi", "smax", _INTEGER_ELEMENTS),
    ("minui", "umin", _INTEGER_ELEMENTS),
    ("maxui", "umax", _INTEGER_ELEMENTS),
    ("andi", "and", _LOGIC_ELEMENTS),
    ("ori", "or", _LOGIC_ELEMENTS),
    ("xori", "xor", _LOGIC_ELEMENTS),
    ("addf", "fadd", _FLOAT_ELEMENTS),
    ("mulf", "fmul", _FLOAT_ELEMENTS),
    ("minnumf", "fmin", _FLOAT_ELEMENTS),
    ("maxnumf", "fmax", _FLOAT_ELEMENTS),
)

_REDUCTION_LANES = (2, 3, 4)


def _vector_reduction_rules() -> tuple[DescriptorRule, ...]:
    rules: list[DescriptorRule] = []
    for lanes in _REDUCTION_LANES:
        cases = [
            ReductionDescriptorCase(
                kind=kind,
                input_type=Vector(element, lanes=lanes),
                accumulator_type=Scalar(element),
                extract_descriptor=_descriptor("metal.extractelement"),
                combine_descriptor=_descriptor(f"metal.{combine}"),
            )
            for kind, combine, elements in _REDUCTION_COMBINES
            for element in elements
        ]
        rules.extend(
            reduction_descriptor_rules(
                vector.vector_reduce,
                cases,
                lane_count=lanes,
                extract_source="vector",
            )
        )
    return tuple(rules)


def _dot_float_rules() -> tuple[DescriptorRule, ...]:
    # init + sum(lhs[i] * rhs[i]) in lane order, without contraction.
    rules: list[DescriptorRule] = []
    for lanes in _REDUCTION_LANES:
        for element in _FLOAT_ELEMENTS:
            vector_type = Vector(element, lanes=lanes)
            scalar_type = Scalar(element)
            emits: list[EmitDescriptorOp] = [
                _emit(
                    "metal.fmul",
                    operands={"lhs": ValueRef.operand("lhs"), "rhs": ValueRef.operand("rhs")},
                    results={"dst": ValueRef.temporary("products")},
                    result_types={"dst": vector_type},
                )
            ]
            accumulator = ValueRef.operand("init")
            for lane in range(lanes):
                product = ValueRef.temporary(f"product{lane}")
                emits.append(
                    _emit(
                        "metal.extractelement",
                        operands={"vector": ValueRef.temporary("products")},
                        results={"dst": product},
                        result_types={"dst": scalar_type},
                        immediates={"lane": lane},
                    )
                )
                last = lane == lanes - 1
                next_accumulator = (
                    ValueRef.result("result") if last else ValueRef.temporary(f"sum{lane}")
                )
                emits.append(
                    _emit(
                        "metal.fadd",
                        operands={"lhs": accumulator, "rhs": product},
                        results={"dst": next_accumulator},
                        result_types=None if last else {"dst": scalar_type},
                    )
                )
                accumulator = next_accumulator
            rules.append(
                DescriptorRule(
                    source_op=vector.vector_dotf,
                    descriptor=_descriptor("metal.fadd"),
                    guards=(
                        Guard.value_type("lhs", vector_type),
                        Guard.value_type("rhs", vector_type),
                        Guard.value_type("init", scalar_type),
                        Guard.value_type("result", scalar_type),
                    ),
                    emit=tuple(emits),
                )
            )
    return tuple(rules)


def _dot4_rules() -> tuple[DescriptorRule, ...]:
    # Four-lane byte dot products accumulate into i32. Operands arrive as
    # vector<4xi8> lanes or as their packed i32 payload.
    rules: list[DescriptorRule] = []
    for kind, key in (("s8s8", "metal.dot4.s8"), ("u8u8", "metal.dot4.u8")):
        for operand_type in (Vector("i8", lanes=4), _I32):
            rules.append(
                _direct(
                    vector.vector_dot4i,
                    key,
                    {"lhs": operand_type, "rhs": operand_type, "acc": _I32, "result": _I32},
                    operands={"lhs": "lhs", "rhs": "rhs", "accumulator": "acc"},
                    guards=(Guard.enum_attr_equals("kind", kind),),
                )
            )
    return tuple(rules)


# ============================================================================
# SIMD-group collectives and barriers
# ============================================================================

# Lane exchanges move bits: the AIR writer carries i64 lanes as two i32 lanes,
# bf16 lanes as i16 and FP8 lanes as i8, the types SIMD-group functions
# accept, and exchanges vectors wider than four lanes in 4-lane parts.
_COLLECTIVE_ELEMENTS = (
    "i8",
    "i16",
    "i32",
    "i64",
    "f16",
    "bf16",
    "f32",
    *_FLOAT8_ELEMENTS,
)
# Offsets are i64 and index vector lanes i32. A scalar index may have either
# carrier (_index_carrier_rules).
_COLLECTIVE_VALUE_TYPES = (
    Scalar((*_COLLECTIVE_ELEMENTS, "offset")),
    # A 1-lane vector is carried as its scalar and exchanged as one.
    Vector((*_COLLECTIVE_ELEMENTS, "index", "offset"), lanes=1),
    _vector((*_COLLECTIVE_ELEMENTS, "index", "offset")),
)

_SHUFFLE_MODES = (
    ("xor", "metal.simd.shuffle_xor"),
    ("up", "metal.simd.shuffle_up"),
    ("down", "metal.simd.shuffle_down"),
    ("index", "metal.simd.shuffle"),
)

# Lanes of a SIMD-group on every Metal target (records/target_records.c).
_SUBGROUP_SIZE = 32
_XOR_CLUSTER_WIDTHS = (2, 4, 8, 16)

# MSL SIMD-group reductions and scans accept 8- to 32-bit integers, half and
# float; long and bfloat have no simd_* overloads. Wider and bf16 reductions
# stay in shared legalization, which builds them from lane exchanges.
_SIMD_INTEGER_ELEMENTS = ("i8", "i16", "i32")
_SIMD_FLOAT_ELEMENTS = ("f16", "f32")
_SUBGROUP_REDUCTIONS = (
    ("addi", "sum", _SIMD_INTEGER_ELEMENTS),
    ("addf", "sum", _SIMD_FLOAT_ELEMENTS),
    ("muli", "product", _SIMD_INTEGER_ELEMENTS),
    ("mulf", "product", _SIMD_FLOAT_ELEMENTS),
    ("minsi", "min", _SIMD_INTEGER_ELEMENTS),
    ("maxsi", "max", _SIMD_INTEGER_ELEMENTS),
    ("minui", "umin", _SIMD_INTEGER_ELEMENTS),
    ("maxui", "umax", _SIMD_INTEGER_ELEMENTS),
    ("minnumf", "min", _SIMD_FLOAT_ELEMENTS),
    ("maxnumf", "max", _SIMD_FLOAT_ELEMENTS),
    ("andi", "and", _SIMD_INTEGER_ELEMENTS),
    ("ori", "or", _SIMD_INTEGER_ELEMENTS),
    ("xori", "xor", _SIMD_INTEGER_ELEMENTS),
)


def _lane_exchange_rules(value_types: tuple[TypePattern, ...]) -> tuple[DescriptorRule, ...]:
    rules: list[DescriptorRule] = []
    for mode, key in _SHUFFLE_MODES:
        for value_type in value_types:
            rules.append(
                _direct(
                    kernel.kernel_subgroup_shuffle,
                    key,
                    {"value": value_type, "offset": _I32, "result": value_type},
                    operands={"value": "value", "lane": "offset"},
                    guards=(
                        Guard.enum_attr_equals("mode", mode),
                        Guard.value_i64_equals_target_subgroup_size("width"),
                        Guard.value_no_uses("valid"),
                    ),
                    priority=1,
                )
            )
            rules.append(
                DescriptorRule(
                    source_op=kernel.kernel_subgroup_shuffle,
                    descriptor=_descriptor(key),
                    guards=(
                        Guard.value_type("value", value_type),
                        Guard.value_type("offset", _I32),
                        Guard.value_type("width", _I32),
                        Guard.value_type("result", value_type),
                        Guard.enum_attr_equals("mode", mode),
                        Guard.value_i64_equals_target_subgroup_size("width"),
                    ),
                    emit=(
                        _emit(
                            key,
                            operands={
                                "value": ValueRef.operand("value"),
                                "lane": ValueRef.operand("offset"),
                            },
                            results={"dst": ValueRef.result("result")},
                        ),
                        _emit(
                            f"{key}_valid",
                            operands={
                                "lane": ValueRef.operand("offset"),
                                "width": ValueRef.operand("width"),
                            },
                            results={"dst": ValueRef.result("valid")},
                        ),
                    ),
                )
            )
    # XOR with a constant below a power-of-two width stays inside the lane's
    # cluster of that width, so it names the same lane at the full width.
    for width in _XOR_CLUSTER_WIDTHS:
        for value_type in value_types:
            rules.append(
                _direct(
                    kernel.kernel_subgroup_shuffle,
                    "metal.simd.shuffle_xor",
                    {
                        "value": value_type,
                        "offset": _I32,
                        "width": _I32,
                        "result": value_type,
                    },
                    operands={"value": "value", "lane": "offset"},
                    guards=(
                        Guard.enum_attr_equals("mode", "xor"),
                        Guard.value_i64_range("width", width, width),
                        Guard.value_exact_i64("offset"),
                        Guard.value_i64_range("offset", 0, width - 1),
                        Guard.value_no_uses("valid"),
                    ),
                    priority=1,
                )
            )
    for value_type in value_types:
        rules.append(
            _direct(
                kernel.kernel_subgroup_broadcast,
                "metal.simd.broadcast.uniform",
                {"value": value_type, "lane": _I32, "result": value_type},
                operands={"value": "value", "lane": "lane"},
                guards=(
                    Guard.value_exact_i64("lane"),
                    Guard.value_i64_range("lane", 0, _SUBGROUP_SIZE - 1),
                ),
                priority=1,
            )
        )
        rules.append(
            _direct(
                kernel.kernel_subgroup_broadcast,
                "metal.simd.broadcast",
                {"value": value_type, "lane": _I32, "result": value_type},
                operands={"value": "value", "lane": "lane"},
            )
        )
        rules.append(
            _direct(
                kernel.kernel_subgroup_broadcast_first,
                "metal.simd.broadcast_first",
                {"value": value_type, "result": value_type},
                operands={"value": "value"},
            )
        )
    return tuple(rules)


def _index_exchange_rules() -> tuple[DescriptorRule, ...]:
    # Carrier variants take four priorities for each one of the rule.
    return tuple(
        replace(variant, priority=4 * rule.priority + variant.priority)
        for rule in _lane_exchange_rules((_INDEX,))
        for variant in _index_carrier_rules(rule)
    )


def _collective_math_guards(kind: str) -> tuple[Guard, ...]:
    # SIMD-group sums and products flush f32 subnormals, so they do not provide
    # the source-format arithmetic that preserve requires. Extrema keep their
    # semantics either way.
    if kind not in ("addf", "mulf"):
        return ()
    return (Guard.instance_flags_has_none("math", "preserve"),)


def _subgroup_rules() -> tuple[DescriptorRule, ...]:
    rules: list[DescriptorRule] = [
        # These precede the index rules, so that a diagnostic lists their types.
        *(
            replace(rule, priority=rule.priority + 8)
            for rule in _lane_exchange_rules(_COLLECTIVE_VALUE_TYPES)
        ),
        *_index_exchange_rules(),
    ]
    for kind, operation, elements in _SUBGROUP_REDUCTIONS:
        # A 1-lane vector is carried as its scalar and reduced as one.
        for value_type in (
            Scalar(elements),
            Vector(elements, minimum_lanes=1, maximum_lanes=4),
        ):
            rules.append(
                _direct(
                    kernel.kernel_subgroup_reduce,
                    f"metal.simd.{operation}",
                    {"value": value_type, "result": value_type},
                    operands={"value": "value"},
                    guards=(
                        Guard.enum_attr_equals("kind", kind),
                        Guard.target_whole_subgroup("cluster_size", "cluster_stride"),
                        *_collective_math_guards(kind),
                    ),
                )
            )
    for kind, operation, elements in (
        ("addi", "sum", _SIMD_INTEGER_ELEMENTS),
        ("addf", "sum", _SIMD_FLOAT_ELEMENTS),
        ("muli", "product", _SIMD_INTEGER_ELEMENTS),
        ("mulf", "product", _SIMD_FLOAT_ELEMENTS),
    ):
        for mode in ("exclusive", "inclusive"):
            for value_type in (
                Scalar(elements),
                Vector(elements, minimum_lanes=1, maximum_lanes=4),
            ):
                rules.append(
                    _direct(
                        kernel.kernel_subgroup_scan,
                        f"metal.simd.prefix_{mode}_{operation}",
                        {"value": value_type, "result": value_type},
                        operands={"value": "value"},
                        guards=(
                            Guard.enum_attr_equals("kind", kind),
                            Guard.enum_attr_equals("mode", mode),
                            Guard.enum_attr_equals("direction", "forward"),
                            Guard.target_whole_subgroup(
                                "cluster_size", "cluster_stride"
                            ),
                            *_collective_math_guards(kind),
                        ),
                    )
                )
    for source_op, key in (
        (kernel.kernel_subgroup_vote_any, "metal.simd.any"),
        (kernel.kernel_subgroup_vote_all, "metal.simd.all"),
    ):
        rules.append(
            _direct(
                source_op,
                key,
                {"predicate": _I1, "result": _I1},
                operands={"value": "predicate"},
            )
        )
    rules.append(
        _direct(
            kernel.kernel_subgroup_vote_ballot,
            "metal.simd.ballot",
            {"predicate": _I1},
            operands={"value": "predicate"},
            result="mask",
        )
    )
    rules.append(
        _direct(
            kernel.kernel_subgroup_active_mask,
            "metal.simd.active_mask",
            {},
            operands={},
            result="mask",
        )
    )
    return tuple(rules)


# AIR barrier memory flags: 1 device, 2 threadgroup.
_BARRIER_MEMORY_FLAGS = {
    "unknown": 3,
    "global": 1,
    "workgroup": 2,
    "private": 0,
    "constant": 0,
    "host": 1,
    "descriptor": 1,
    "generic": 3,
}


def _barrier_rules() -> tuple[DescriptorRule, ...]:
    return tuple(
        DescriptorRule(
            source_op=kernel.kernel_barrier,
            descriptor=_descriptor(key),
            guards=(Guard.enum_attr_equals("scope", scope),),
            emit=(
                _emit(
                    key,
                    immediates={
                        "memory_flags": AttrProject.enum_remap(
                            "memory_space", _BARRIER_MEMORY_FLAGS
                        )
                    },
                ),
            ),
        )
        for scope, key in (
            ("workgroup", "metal.threadgroup_barrier"),
            ("subgroup", "metal.simdgroup_barrier"),
        )
    )


# ============================================================================
# Atomics
# ============================================================================

# AIR atomics are relaxed. Every source ordering forwards to the relaxed
# descriptor with its ordering and scope; the emitter brackets acquire,
# release and sequentially consistent forms with air.atomic.fence.
# Every compare-exchange uses an integer carrier word, and 8- and 16-bit forms
# update their containing word.
_ATOMIC_KINDS = (
    ("addi", "add", ("i32",)),
    ("addf", "add", ("f32",)),
    ("subi", "sub", ("i32",)),
    ("minsi", "min", ("i32",)),
    ("maxsi", "max", ("i32",)),
    ("minui", "umin", ("i32",)),
    ("maxui", "umax", ("i32",)),
    ("andi", "and", ("i32",)),
    ("ori", "or", ("i32",)),
    ("xori", "xor", ("i32",)),
    ("xchgi", "xchg", ("i32",)),
    ("xchgf", "xchg", ("f32",)),
)

# AIR for macOS 26 has no threadgroup floating atomics. Exchange moves the f32
# bits through air.atomic.local.xchg.i32; floating addition is not provided.
_THREADGROUP_UNSUPPORTED_ATOMIC_KINDS = frozenset({"addf"})

# The only 64-bit AIR atomics are device-memory air.atomic.global.{min,max}.u.i64,
# which return void (MSL atomic_ulong offers only atomic_min/max_explicit).
# Apple's compiler service crashes on any other i64 atomic, so every other
# 64-bit atomic form is unsupported.
_ATOMIC_I64_REDUCE_KINDS = (
    ("minui", "umin"),
    ("maxui", "umax"),
)

# Compare-exchange, load and store payloads; none is 64-bit (see above).
_ATOMIC_ACCESS_ELEMENTS = ("i8", *_FLOAT8_ELEMENTS, "i16", "f16", "bf16", "i32", "f32")

# Fence scope in the AIR encoding (1 threadgroup, 2 device). Subgroup and
# thread scopes order through the threadgroup scope.
_ATOMIC_FENCE_SCOPES = {
    "thread": 1,
    "subgroup": 1,
    "workgroup": 1,
    "device": 2,
    "system": 2,
}


# Source ordering ordinals, which the emitter reads back.
_ATOMIC_ORDERINGS = {
    "relaxed": 0,
    "acquire": 1,
    "release": 2,
    "acq_rel": 3,
    "seq_cst": 4,
}


def _atomic_immediates(source_op: Op, ordering_attr: str) -> dict[str, object]:
    (attr,) = (attr for attr in source_op.attrs if attr.name == ordering_attr)
    orderings = {
        case.keyword: _ATOMIC_ORDERINGS[case.keyword] for case in attr.enum_def.cases
    }
    return {
        "ordering": AttrProject.enum_remap(ordering_attr, orderings),
        "scope": AttrProject.enum_remap("scope", _ATOMIC_FENCE_SCOPES),
    }


def _atomic_rmw_rule(
    source_op: Op,
    operation_kind: SourceMemoryOperation,
    space: str,
    spaces: tuple[str, ...],
    kind: str,
    operation: str,
    element: str,
) -> DescriptorRule:
    key = f"metal.atomic.{operation}.{space}"
    returns = source_op is view.view_atomic_rmw
    guards = [
        Guard.enum_attr_equals("kind", kind),
        Guard.value_type("view", View(element)),
        Guard.value_type("value", Scalar(element)),
        Guard.value_memory_space("view", spaces),
    ]
    if returns:
        guards.append(Guard.value_type("result", Scalar(element)))
    return DescriptorRule(
        source_op=source_op,
        descriptor=_descriptor(key),
        guards=tuple(guards),
        emit=(
            _emit(
                key,
                operands={
                    "address": ValueRef.source_memory_address(),
                    "value": ValueRef.operand("value"),
                },
                results={
                    "dst": ValueRef.result("result") if returns else ValueRef.temporary("old")
                },
                result_types=None if returns else {"dst": Scalar(element)},
                immediates=_atomic_immediates(source_op, "ordering"),
                source_memory=_atomic_source_memory(operation_kind, space, element),
                source_memory_address_materializer=_address_materializer(space),
            ),
        ),
    )


def _atomic_source_memory(
    operation: SourceMemoryOperation, space: str, element: str
) -> SourceMemoryConstraint:
    # AIR atomics have no cache controls and are coherent at their scope, so
    # advisory cache hints are dropped rather than rejected.
    return _source_memory(
        operation, space, _BYTE_WIDTH[element], 1, cache_policy_build_flags=None
    )


def _atomic_cmpxchg_rule(
    space: str, spaces: tuple[str, ...], element: str
) -> DescriptorRule:
    key = f"metal.atomic.cmpxchg.{space}"
    return DescriptorRule(
        source_op=view.view_atomic_cmpxchg,
        descriptor=_descriptor(key),
        guards=(
            Guard.value_type("view", View(element)),
            Guard.value_type("expected", Scalar(element)),
            Guard.value_type("replacement", Scalar(element)),
            Guard.value_type("old", Scalar(element)),
            Guard.value_memory_space("view", spaces),
        ),
        emit=(
            _emit(
                key,
                operands={
                    "address": ValueRef.source_memory_address(),
                    "expected": ValueRef.operand("expected"),
                    "desired": ValueRef.operand("replacement"),
                },
                results={"dst": ValueRef.result("old")},
                immediates={
                    **_atomic_immediates(view.view_atomic_cmpxchg, "success_ordering"),
                    "failure_ordering": _atomic_immediates(
                        view.view_atomic_cmpxchg, "failure_ordering"
                    )["ordering"],
                },
                source_memory=_atomic_source_memory(
                    SourceMemoryOperation.ATOMIC_CMPXCHG,
                    space,
                    element,
                ),
                source_memory_address_materializer=_address_materializer(space),
            ),
        ),
    )


def _atomic_access_rule(
    source_op: Op, space: str, spaces: tuple[str, ...], element: str
) -> DescriptorRule:
    is_load = source_op is view.view_atomic_load
    key = f"metal.atomic.{'load' if is_load else 'store'}.{space}"
    return DescriptorRule(
        source_op=source_op,
        descriptor=_descriptor(key),
        guards=(
            Guard.value_type("view", View(element)),
            Guard.value_type("result" if is_load else "value", Scalar(element)),
            Guard.value_memory_space("view", spaces),
        ),
        emit=(
            _emit(
                key,
                operands={"address": ValueRef.source_memory_address()}
                if is_load
                else {
                    "address": ValueRef.source_memory_address(),
                    "value": ValueRef.operand("value"),
                },
                results={"dst": ValueRef.result("result")} if is_load else {},
                immediates=_atomic_immediates(source_op, "ordering"),
                source_memory=_atomic_source_memory(
                    SourceMemoryOperation.ATOMIC_LOAD
                    if is_load
                    else SourceMemoryOperation.ATOMIC_STORE,
                    space,
                    element,
                ),
                source_memory_address_materializer=_address_materializer(space),
            ),
        ),
    )


def _atomic_rules() -> tuple[DescriptorRule, ...]:
    rules: list[DescriptorRule] = []
    for space, spaces in (
        ("device", _GLOBAL_WRITE_SPACES),
        ("threadgroup", _WORKGROUP_SPACES),
    ):
        for kind, operation, elements in _ATOMIC_KINDS:
            if space == "threadgroup" and kind in _THREADGROUP_UNSUPPORTED_ATOMIC_KINDS:
                continue
            for element in elements:
                for source_op, operation_kind in (
                    (view.view_atomic_rmw, SourceMemoryOperation.ATOMIC_RMW),
                    (view.view_atomic_reduce, SourceMemoryOperation.ATOMIC_REDUCE),
                ):
                    rules.append(
                        _atomic_rmw_rule(
                            source_op, operation_kind, space, spaces, kind, operation, element
                        )
                    )
        if space == "device":
            for kind, operation in _ATOMIC_I64_REDUCE_KINDS:
                rules.append(
                    _atomic_rmw_rule(
                        view.view_atomic_reduce,
                        SourceMemoryOperation.ATOMIC_REDUCE,
                        space,
                        spaces,
                        kind,
                        operation,
                        "i64",
                    )
                )
        for element in _ATOMIC_ACCESS_ELEMENTS:
            rules.append(_atomic_cmpxchg_rule(space, spaces, element))
            for source_op in (view.view_atomic_load, view.view_atomic_store):
                rules.append(_atomic_access_rule(source_op, space, spaces, element))
    rules.append(
        DescriptorRule(
            source_op=buffer.buffer_fence,
            descriptor=_descriptor("metal.atomic.fence"),
            emit=(
                _emit(
                    "metal.atomic.fence",
                    immediates={
                        "scope": AttrProject.enum_remap("scope", _ATOMIC_FENCE_SCOPES)
                    },
                ),
            ),
        )
    )
    return tuple(rules)


# ============================================================================
# Reference fallbacks
# ============================================================================

# AIR fmin/fmax have minnum/maxnum semantics. NaN-propagating minimum and
# maximum are rejected so the shared IEEE extrema recipes compose them from
# comparisons, selects and the native minnum/maxnum forms.
_IEEE_EXTREMA_OPS = (
    scalar_arithmetic.scalar_minimumf,
    scalar_arithmetic.scalar_maximumf,
    vector.vector_minimumf,
    vector.vector_maximumf,
)


def _reference_fallback_rules() -> tuple[UnsupportedRule, ...]:
    return tuple(UnsupportedRule(source_op=op) for op in _IEEE_EXTREMA_OPS)


# ============================================================================
# Fragment
# ============================================================================

METAL_AIR_CORE_CONTRACT_DIALECT_OPS = {
    "buffer": ALL_BUFFER_OPS,
    "global": ALL_GLOBAL_OPS,
    "index": ALL_INDEX_OPS,
    "kernel": ALL_KERNEL_OPS,
    "scalar": ALL_SCALAR_OPS,
    "scf": ALL_SCF_OPS,
    "vector": ALL_VECTOR_OPS,
    "view": ALL_VIEW_OPS,
}

METAL_AIR_CORE_CONTRACT_FRAGMENT = ContractFragment(
    name="metal.air.core",
    descriptor_set=METAL_AIR_CORE_DESCRIPTOR_SET,
    public_header="loom/target/arch/metal/contracts/air_core.h",
    materializers=(NATIVE_INDEX_MATERIALIZER, WIDE_INDEX_MATERIALIZER),
    cases=(
        *_constant_rules(),
        *_arithmetic_rules(),
        *_index_rules(),
        *_compare_rules(),
        *_conversion_rules(),
        *_vector_lane_rules(),
        *_memory_rules(),
        *_builtin_rules(),
        *_math_rules(),
        *_vector_reduction_rules(),
        *_dot_float_rules(),
        *_dot4_rules(),
        *_subgroup_rules(),
        *_barrier_rules(),
        *_atomic_rules(),
        *_simdgroup_matrix_rules(),
        # Read-only data symbols lower in lower/global.c to metal.global_address.
        RecipeRule(source_op=globals_defs.global_load),
        DescriptorMatrixRule(source_op=vector.vector_mma, source="vector_mma"),
        *_reference_fallback_rules(),
    ),
)
