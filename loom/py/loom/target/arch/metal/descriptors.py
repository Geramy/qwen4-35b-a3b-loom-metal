# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Descriptor input data for the Metal AIR target.

AIR is SSA LLVM IR, so every Low value lives in a virtual register and the
emitter derives the LLVM type of an instruction from the Low value types. One
descriptor therefore covers every legal element type and vector shape of an
operation; the contract fragment decides which types reach it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from loom.target.low_descriptors import (
    AsmForm,
    AsmImmediate,
    Descriptor,
    DescriptorCategory,
    DescriptorFlag,
    DescriptorOpKind,
    DescriptorSet,
    Effect,
    EffectFlag,
    EffectKind,
    Immediate,
    ImmediateFlag,
    ImmediateKind,
    InstructionClass,
    IssueUse,
    LatencyKind,
    MemorySpace,
    ModelQuality,
    Operand,
    OperandRole,
    RegClass,
    RegClassAlt,
    RegClassFlag,
    Resource,
    ResourceKind,
    ScheduleClass,
    ScheduleClassFlag,
    SpillSlotSpace,
)

REG_VALUE = "metal.value"
REG_DEVICE_POINTER = "metal.ptr.device"
REG_THREADGROUP_POINTER = "metal.ptr.threadgroup"
REG_THREAD_POINTER = "metal.ptr.thread"

# Contract feature bits of a Metal target config (loom_target_config_t
# contract_feature_bits; LOOM_METAL_CONTRACT_FEATURE_* in
# records/target_records.h). Descriptors that need a feature carry it in their
# feature mask, and rules gate on it with Guard.descriptor_available.
METAL_CONTRACT_FEATURE_TENSOR_OPS = 1 << 0

_RESOURCE_ALU = "metal.alu"
_RESOURCE_MEMORY = "metal.memory"
_RESOURCE_SYNC = "metal.sync"

_SCHEDULE_CONST = "metal.const"
_SCHEDULE_ALU = "metal.alu"
_SCHEDULE_TRANSCENDENTAL = "metal.transcendental"
_SCHEDULE_LOAD = "metal.load"
_SCHEDULE_STORE = "metal.store"
_SCHEDULE_ATOMIC = "metal.atomic"
_SCHEDULE_BUILTIN = "metal.builtin"
_SCHEDULE_SIMDGROUP = "metal.simdgroup"
_SCHEDULE_BARRIER = "metal.barrier"

_VALUE_ALT = (RegClassAlt(REG_VALUE),)
_DEVICE_POINTER_ALT = (RegClassAlt(REG_DEVICE_POINTER),)
_THREADGROUP_POINTER_ALT = (RegClassAlt(REG_THREADGROUP_POINTER),)
_THREAD_POINTER_ALT = (RegClassAlt(REG_THREAD_POINTER),)

CATEGORY_CONSTANT = DescriptorCategory("constant", "Literal constants.")
CATEGORY_INTEGER = DescriptorCategory("integer", "Integer arithmetic and bitwise.")
CATEGORY_FLOAT = DescriptorCategory("float", "Floating-point arithmetic.")
CATEGORY_COMPARE = DescriptorCategory("compare", "Comparisons and selection.")
CATEGORY_CONVERSION = DescriptorCategory("conversion", "Casts and conversions.")
CATEGORY_VECTOR = DescriptorCategory("vector", "Vector lane construction.")
CATEGORY_MEMORY = DescriptorCategory("memory", "Address arithmetic and memory.")
CATEGORY_BUILTIN = DescriptorCategory("builtin", "Kernel coordinate inputs.")
CATEGORY_SIMDGROUP = DescriptorCategory("simdgroup", "SIMD-group collectives.")
CATEGORY_SYNC = DescriptorCategory("sync", "Barriers and atomics.")
CATEGORY_MATH = DescriptorCategory("math", "Math library intrinsics.")


def _asm(
    *,
    results: tuple[str, ...] = (),
    operands: tuple[str, ...] = (),
    immediates: tuple[str, ...] = (),
) -> tuple[AsmForm, ...]:
    return (
        AsmForm(
            results=results,
            operands=operands,
            immediates=tuple(AsmImmediate(name) for name in immediates),
        ),
    )


def _result(field_name: str = "dst") -> Operand:
    return Operand(field_name, OperandRole.RESULT, _VALUE_ALT)


def _operand(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _VALUE_ALT)


def _pure(
    key: str,
    operand_names: tuple[str, ...],
    *,
    category: DescriptorCategory,
    schedule_class: str = _SCHEDULE_ALU,
    immediates: tuple[Immediate, ...] = (),
) -> Descriptor:
    return Descriptor(
        key=f"metal.{key}",
        mnemonic=key,
        semantic_tag=f"metal.{key}",
        operands=(_result(), *(_operand(name) for name in operand_names)),
        immediates=immediates,
        asm_forms=_asm(
            results=("dst",),
            operands=operand_names,
            immediates=tuple(immediate.field_name for immediate in immediates),
        ),
        schedule_class=schedule_class,
        flags=(DescriptorFlag.DEAD_REMOVABLE, DescriptorFlag.SAFE_TO_SPECULATE),
        category=category,
    )


# LLVM integer binary operators and the AIR integer min/max intrinsics.
INTEGER_BINARY_OPERATIONS = (
    "add",
    "sub",
    "mul",
    "sdiv",
    "udiv",
    "srem",
    "urem",
    "and",
    "or",
    "xor",
    "shl",
    "lshr",
    "ashr",
    "smin",
    "smax",
    "umin",
    "umax",
    "mulhi.s",
    "mulhi.u",
)

# Integer operations that may trap or produce poison on some operands; these
# stay non-speculatable so control dependence on guards is preserved.
_TRAPPING_INTEGER_OPERATIONS = frozenset(("sdiv", "udiv", "srem", "urem"))

INTEGER_UNARY_OPERATIONS = ("popcount", "clz", "ctz", "bitreverse", "abs")

FLOAT_BINARY_OPERATIONS = ("fadd", "fsub", "fmul", "fdiv", "frem", "fmin", "fmax")
FLOAT_UNARY_OPERATIONS = ("fneg", "fabs", "floor", "ceil", "ftrunc", "rint", "round")

INTEGER_PREDICATES = ("eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge")
FLOAT_PREDICATES = (
    "false",
    "oeq",
    "ogt",
    "oge",
    "olt",
    "ole",
    "one",
    "ord",
    "ueq",
    "ugt",
    "uge",
    "ult",
    "ule",
    "une",
    "uno",
    "true",
)

CONVERSION_OPERATIONS = (
    "sext",
    "zext",
    "trunc",
    "sitofp",
    "uitofp",
    "fptosi",
    "fptoui",
    "fpext",
    "fptrunc",
    "bitcast",
)

# AIR math library functions. Each is emitted as an air.<name> or
# air.fast_<name> call selected by the descriptor's precision immediate.
MATH_UNARY_FUNCTIONS = (
    "exp",
    "exp2",
    "log",
    "log2",
    "log10",
    "sqrt",
    "rsqrt",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "tanh",
)
MATH_BINARY_FUNCTIONS = (
    "pow",
    "atan2",
)


@dataclass(frozen=True, slots=True)
class BuiltinInput:
    """One AIR kernel input attribute (air.<name>) exposed as a Low value."""

    key: str
    air_name: str
    component_count: int


BUILTIN_INPUTS = (
    BuiltinInput("thread_position_in_grid", "thread_position_in_grid", 3),
    BuiltinInput(
        "thread_position_in_threadgroup", "thread_position_in_threadgroup", 3
    ),
    BuiltinInput("threadgroup_position_in_grid", "threadgroup_position_in_grid", 3),
    BuiltinInput("threadgroups_per_grid", "threadgroups_per_grid", 3),
    BuiltinInput("threads_per_threadgroup", "threads_per_threadgroup", 3),
    BuiltinInput(
        "simdgroup_index_in_threadgroup", "simdgroup_index_in_threadgroup", 1
    ),
    BuiltinInput("thread_index_in_simdgroup", "thread_index_in_simdgroup", 1),
    BuiltinInput("simdgroups_per_threadgroup", "simdgroups_per_threadgroup", 1),
    BuiltinInput("threads_per_simdgroup", "threads_per_simdgroup", 1),
)

BUILTIN_DIMENSIONS = ("x", "y", "z")

# SIMD-group collectives over one lane value.
# min/max are signed for integers and IEEE minNum/maxNum for floats; umin/umax
# are the unsigned integer forms.
SIMDGROUP_REDUCTIONS = ("sum", "product", "min", "max", "umin", "umax", "and", "or", "xor")
SIMDGROUP_SCANS = (
    "prefix_exclusive_sum",
    "prefix_inclusive_sum",
    "prefix_exclusive_product",
    "prefix_inclusive_product",
)
SIMDGROUP_SHUFFLES = ("shuffle", "shuffle_xor", "shuffle_up", "shuffle_down")

ATOMIC_OPERATIONS = ("add", "sub", "min", "max", "umin", "umax", "and", "or", "xor", "xchg")

# Constant payload bits. Integers arrive sign-extended from their exact value
# and floats as their element-format encoding; the emitter truncates both to
# the result type's width.
_BITS_IMMEDIATE = Immediate(
    "bits",
    ImmediateKind.SIGNED,
    bit_width=64,
    signed_min=-(1 << 63),
    unsigned_max=(1 << 64) - 1,
)

_ALIGNMENT_IMMEDIATE = Immediate(
    "alignment",
    ImmediateKind.UNSIGNED,
    flags=(ImmediateFlag.DEFAULT_VALUE,),
    bit_width=16,
    unsigned_max=(1 << 15),
    default_value=1,
)

# Read-only data symbol whose bytes back a constant-address-space global.
_DATA_SYMBOL_IMMEDIATE = Immediate(
    "symbol",
    ImmediateKind.ORDINAL,
    flags=(ImmediateFlag.SYMBOLIC, ImmediateFlag.DATA_SYMBOL),
    bit_width=32,
    unsigned_max=(2**32) - 1,
)

_TRANSPOSE_IMMEDIATE = Immediate(
    "transpose",
    ImmediateKind.UNSIGNED,
    bit_width=1,
    unsigned_max=1,
)

_LANE_IMMEDIATE = Immediate(
    "lane",
    ImmediateKind.UNSIGNED,
    bit_width=8,
    unsigned_max=255,
)

# Bit 0 selects the relaxed-precision (fast) library form; other bits reserved.
_PRECISION_IMMEDIATE = Immediate(
    "fast",
    ImmediateKind.UNSIGNED,
    flags=(ImmediateFlag.DEFAULT_VALUE,),
    bit_width=1,
    unsigned_max=1,
    default_value=0,
)

# Barrier memory-flag mask in the AIR encoding: 1 device, 2 threadgroup,
# 4 texture.
_MEMORY_FLAGS_IMMEDIATE = Immediate(
    "memory_flags",
    ImmediateKind.UNSIGNED,
    bit_width=8,
    unsigned_max=255,
)


# Source atomic ordering ordinal (relaxed, acquire, release, acq_rel,
# seq_cst). AIR atomics are relaxed; the emitter brackets a stronger ordering
# with air.atomic.fence.
_ORDERING_IMMEDIATE = Immediate(
    "ordering",
    ImmediateKind.UNSIGNED,
    bit_width=3,
    unsigned_max=4,
)

# AIR memory scope of the ordering fences: 1 threadgroup, 2 device.
_SCOPE_IMMEDIATE = Immediate(
    "scope",
    ImmediateKind.UNSIGNED,
    bit_width=3,
    unsigned_max=4,
)

_ATOMIC_IMMEDIATES = (_ORDERING_IMMEDIATE, _SCOPE_IMMEDIATE)
_ATOMIC_IMMEDIATE_NAMES = ("ordering", "scope")
# Compare-exchange also carries the ordering of a failed comparison.
_CMPXCHG_IMMEDIATES = (
    *_ATOMIC_IMMEDIATES,
    Immediate("failure_ordering", ImmediateKind.UNSIGNED, bit_width=3, unsigned_max=4),
)
_CMPXCHG_IMMEDIATE_NAMES = (*_ATOMIC_IMMEDIATE_NAMES, "failure_ordering")


def _memory_effect(kind: EffectKind, space: MemorySpace) -> Effect:
    return Effect(kind, memory_space=space, flags=(EffectFlag.DEPENDENCY,), width_bits=128)


def _constant_descriptor() -> Descriptor:
    return Descriptor(
        key="metal.const",
        mnemonic="const",
        semantic_tag="metal.const",
        operands=(_result(),),
        op_kind=DescriptorOpKind.CONST,
        immediates=(_BITS_IMMEDIATE,),
        asm_forms=_asm(results=("dst",), immediates=("bits",)),
        schedule_class=_SCHEDULE_CONST,
        flags=(DescriptorFlag.DEAD_REMOVABLE, DescriptorFlag.SAFE_TO_SPECULATE),
        category=CATEGORY_CONSTANT,
    )


def _integer_descriptors() -> tuple[Descriptor, ...]:
    rows = []
    for operation in INTEGER_BINARY_OPERATIONS:
        row = _pure(operation, ("lhs", "rhs"), category=CATEGORY_INTEGER)
        if operation in _TRAPPING_INTEGER_OPERATIONS:
            row = replace(row, flags=(DescriptorFlag.DEAD_REMOVABLE,))
        rows.append(row)
    rows.extend(
        _pure(operation, ("input",), category=CATEGORY_INTEGER)
        for operation in INTEGER_UNARY_OPERATIONS
    )
    rows.append(
        _pure("dot4.s8", ("lhs", "rhs", "accumulator"), category=CATEGORY_INTEGER)
    )
    rows.append(
        _pure("dot4.u8", ("lhs", "rhs", "accumulator"), category=CATEGORY_INTEGER)
    )
    return tuple(rows)


def _float_descriptors() -> tuple[Descriptor, ...]:
    return (
        *(
            _pure(operation, ("lhs", "rhs"), category=CATEGORY_FLOAT)
            for operation in FLOAT_BINARY_OPERATIONS
        ),
        # air.fmin/air.fmax leave the sign of a zero result unspecified; the
        # ordered forms resolve equal operands by combining their sign bits so
        # -0 orders below +0.
        *(
            _pure(f"{operation}.ordered", ("lhs", "rhs"), category=CATEGORY_FLOAT)
            for operation in ("fmin", "fmax")
        ),
        *(
            _pure(operation, ("input",), category=CATEGORY_FLOAT)
            for operation in FLOAT_UNARY_OPERATIONS
        ),
        _pure("fma", ("lhs", "rhs", "addend"), category=CATEGORY_FLOAT),
        _pure("fma.exact", ("lhs", "rhs", "addend"), category=CATEGORY_FLOAT),
    )


def _compare_descriptors() -> tuple[Descriptor, ...]:
    return (
        *(
            _pure(f"icmp.{predicate}", ("lhs", "rhs"), category=CATEGORY_COMPARE)
            for predicate in INTEGER_PREDICATES
        ),
        *(
            _pure(f"fcmp.{predicate}", ("lhs", "rhs"), category=CATEGORY_COMPARE)
            for predicate in FLOAT_PREDICATES
        ),
        _pure(
            "select",
            ("condition", "true_value", "false_value"),
            category=CATEGORY_COMPARE,
        ),
    )


def _conversion_descriptors() -> tuple[Descriptor, ...]:
    return tuple(
        _pure(operation, ("input",), category=CATEGORY_CONVERSION)
        for operation in CONVERSION_OPERATIONS
    )


def _vector_descriptors() -> tuple[Descriptor, ...]:
    return (
        _pure(
            "extractelement",
            ("vector",),
            category=CATEGORY_VECTOR,
            immediates=(_LANE_IMMEDIATE,),
        ),
        _pure(
            "insertelement",
            ("vector", "value"),
            category=CATEGORY_VECTOR,
            immediates=(_LANE_IMMEDIATE,),
        ),
        _pure("extractelement.dynamic", ("vector", "index"), category=CATEGORY_VECTOR),
        _pure(
            "insertelement.dynamic",
            ("vector", "value", "index"),
            category=CATEGORY_VECTOR,
        ),
        _pure("splat", ("value",), category=CATEGORY_VECTOR),
    )


def _pointer_descriptor(
    key: str, alternatives: tuple[RegClassAlt, ...]
) -> Descriptor:
    return Descriptor(
        key=f"metal.{key}",
        mnemonic=key,
        semantic_tag=f"metal.{key}",
        operands=(
            Operand("dst", OperandRole.RESULT, alternatives),
            Operand("base", OperandRole.OPERAND, alternatives),
            _operand("byte_offset"),
        ),
        asm_forms=_asm(results=("dst",), operands=("base", "byte_offset")),
        schedule_class=_SCHEDULE_ALU,
        flags=(DescriptorFlag.DEAD_REMOVABLE, DescriptorFlag.SAFE_TO_SPECULATE),
        category=CATEGORY_MEMORY,
    )


def _global_descriptors() -> tuple[Descriptor, ...]:
    # The address of a read-only data symbol. Loads through it use the
    # ordinary device load descriptors; AIR keeps the constant address space.
    return (
        Descriptor(
            key="metal.global_address",
            mnemonic="global_address",
            semantic_tag="metal.global_address",
            operands=(Operand("dst", OperandRole.RESULT, _DEVICE_POINTER_ALT),),
            immediates=(_DATA_SYMBOL_IMMEDIATE,),
            asm_forms=_asm(results=("dst",), immediates=("symbol",)),
            schedule_class=_SCHEDULE_CONST,
            flags=(DescriptorFlag.DEAD_REMOVABLE, DescriptorFlag.SAFE_TO_SPECULATE),
            category=CATEGORY_MEMORY,
        ),
    )


def _simdgroup_matrix_memory_descriptors(
    space_name: str, space: MemorySpace, alternatives: tuple[RegClassAlt, ...]
) -> tuple[Descriptor, ...]:
    # One 8x8 simdgroup_matrix tile: an element stride between rows (columns
    # when transposed) and the lane's two fragment elements.
    address = Operand("address", OperandRole.RESOURCE, alternatives)
    return (
        Descriptor(
            key=f"metal.simdgroup_matrix_load.{space_name}",
            mnemonic=f"simdgroup_matrix_load.{space_name}",
            semantic_tag=f"metal.simdgroup_matrix_load.{space_name}",
            operands=(_result(), address, _operand("stride")),
            immediates=(_TRANSPOSE_IMMEDIATE,),
            asm_forms=_asm(
                results=("dst",),
                operands=("address", "stride"),
                immediates=("transpose",),
            ),
            effects=(
                _memory_effect(EffectKind.READ, space),
                Effect(EffectKind.CONVERGENT, flags=(EffectFlag.ORDERED,)),
            ),
            schedule_class=_SCHEDULE_LOAD,
            flags=(DescriptorFlag.SIDE_EFFECTING,),
            category=CATEGORY_MEMORY,
        ),
        Descriptor(
            key=f"metal.simdgroup_matrix_store.{space_name}",
            mnemonic=f"simdgroup_matrix_store.{space_name}",
            semantic_tag=f"metal.simdgroup_matrix_store.{space_name}",
            operands=(address, _operand("stride"), _operand("value")),
            immediates=(_TRANSPOSE_IMMEDIATE,),
            asm_forms=_asm(
                operands=("address", "stride", "value"),
                immediates=("transpose",),
            ),
            effects=(
                _memory_effect(EffectKind.WRITE, space),
                Effect(EffectKind.CONVERGENT, flags=(EffectFlag.ORDERED,)),
            ),
            schedule_class=_SCHEDULE_STORE,
            flags=(DescriptorFlag.SIDE_EFFECTING,),
            category=CATEGORY_MEMORY,
        ),
    )


def _memory_descriptors(
    space_name: str,
    space: MemorySpace,
    alternatives: tuple[RegClassAlt, ...],
    *,
    atomics: bool = True,
) -> tuple[Descriptor, ...]:
    address = Operand("address", OperandRole.RESOURCE, alternatives)
    load_class, store_class = {
        MemorySpace.GLOBAL: (InstructionClass.GLOBAL_LOAD, InstructionClass.GLOBAL_STORE),
        MemorySpace.WORKGROUP: (InstructionClass.LOCAL_MEMORY,) * 2,
        MemorySpace.STACK: (InstructionClass.PRIVATE_MEMORY,) * 2,
    }[space]
    rows = [
        _pointer_descriptor(f"ptr.offset.{space_name}", alternatives),
        Descriptor(
            key=f"metal.load.{space_name}",
            mnemonic=f"load.{space_name}",
            semantic_tag=f"metal.load.{space_name}",
            operands=(_result(), address),
            immediates=(_ALIGNMENT_IMMEDIATE,),
            asm_forms=_asm(
                results=("dst",), operands=("address",), immediates=("alignment",)
            ),
            effects=(_memory_effect(EffectKind.READ, space),),
            schedule_class=_SCHEDULE_LOAD,
            flags=(DescriptorFlag.SIDE_EFFECTING,),
            instruction_classes=(load_class,),
            category=CATEGORY_MEMORY,
        ),
        Descriptor(
            key=f"metal.store.{space_name}",
            mnemonic=f"store.{space_name}",
            semantic_tag=f"metal.store.{space_name}",
            operands=(address, _operand("value")),
            immediates=(_ALIGNMENT_IMMEDIATE,),
            asm_forms=_asm(operands=("address", "value"), immediates=("alignment",)),
            effects=(_memory_effect(EffectKind.WRITE, space),),
            schedule_class=_SCHEDULE_STORE,
            flags=(DescriptorFlag.SIDE_EFFECTING,),
            instruction_classes=(store_class,),
            category=CATEGORY_MEMORY,
        ),
        Descriptor(
            key=f"metal.select.{space_name}",
            mnemonic=f"select.{space_name}",
            semantic_tag=f"metal.select.{space_name}",
            operands=(
                Operand("dst", OperandRole.RESULT, alternatives),
                _operand("condition"),
                Operand("true_value", OperandRole.OPERAND, alternatives),
                Operand("false_value", OperandRole.OPERAND, alternatives),
            ),
            asm_forms=_asm(
                results=("dst",), operands=("condition", "true_value", "false_value")
            ),
            schedule_class=_SCHEDULE_ALU,
            flags=(DescriptorFlag.DEAD_REMOVABLE, DescriptorFlag.SAFE_TO_SPECULATE),
            category=CATEGORY_COMPARE,
        ),
        # The null pointer of this address space.
        Descriptor(
            key=f"metal.null.{space_name}",
            mnemonic=f"null.{space_name}",
            semantic_tag=f"metal.null.{space_name}",
            operands=(Operand("dst", OperandRole.RESULT, alternatives),),
            asm_forms=_asm(results=("dst",)),
            schedule_class=_SCHEDULE_CONST,
            flags=(DescriptorFlag.DEAD_REMOVABLE, DescriptorFlag.SAFE_TO_SPECULATE),
            category=CATEGORY_MEMORY,
        ),
        # Pointer equality within this address space.
        *(
            Descriptor(
                key=f"metal.icmp.{predicate}.{space_name}",
                mnemonic=f"icmp.{predicate}.{space_name}",
                semantic_tag=f"metal.icmp.{predicate}.{space_name}",
                operands=(
                    _result(),
                    Operand("lhs", OperandRole.OPERAND, alternatives),
                    Operand("rhs", OperandRole.OPERAND, alternatives),
                ),
                asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
                schedule_class=_SCHEDULE_ALU,
                flags=(
                    DescriptorFlag.DEAD_REMOVABLE,
                    DescriptorFlag.SAFE_TO_SPECULATE,
                ),
                category=CATEGORY_COMPARE,
            )
            for predicate in ("eq", "ne")
        ),
    ]
    if not atomics:
        return tuple(rows)
    for operation in ATOMIC_OPERATIONS:
        rows.append(
            Descriptor(
                key=f"metal.atomic.{operation}.{space_name}",
                mnemonic=f"atomic.{operation}.{space_name}",
                semantic_tag=f"metal.atomic.{operation}.{space_name}",
                operands=(_result(), address, _operand("value")),
                immediates=_ATOMIC_IMMEDIATES,
                asm_forms=_asm(
                    results=("dst",),
                    operands=("address", "value"),
                    immediates=_ATOMIC_IMMEDIATE_NAMES,
                ),
                effects=(
                    _memory_effect(EffectKind.READ, space),
                    _memory_effect(EffectKind.WRITE, space),
                ),
                schedule_class=_SCHEDULE_ATOMIC,
                flags=(DescriptorFlag.SIDE_EFFECTING,),
                instruction_classes=(InstructionClass.ATOMIC,),
                category=CATEGORY_SYNC,
            )
        )
    rows.append(
        Descriptor(
            key=f"metal.atomic.cmpxchg.{space_name}",
            mnemonic=f"atomic.cmpxchg.{space_name}",
            semantic_tag=f"metal.atomic.cmpxchg.{space_name}",
            operands=(_result(), address, _operand("expected"), _operand("desired")),
            immediates=_CMPXCHG_IMMEDIATES,
            asm_forms=_asm(
                results=("dst",),
                operands=("address", "expected", "desired"),
                immediates=_CMPXCHG_IMMEDIATE_NAMES,
            ),
            effects=(
                _memory_effect(EffectKind.READ, space),
                _memory_effect(EffectKind.WRITE, space),
            ),
            schedule_class=_SCHEDULE_ATOMIC,
            flags=(DescriptorFlag.SIDE_EFFECTING,),
            instruction_classes=(InstructionClass.ATOMIC,),
            category=CATEGORY_SYNC,
        )
    )
    rows.append(
        Descriptor(
            key=f"metal.atomic.load.{space_name}",
            mnemonic=f"atomic.load.{space_name}",
            semantic_tag=f"metal.atomic.load.{space_name}",
            operands=(_result(), address),
            immediates=_ATOMIC_IMMEDIATES,
            asm_forms=_asm(
                results=("dst",),
                operands=("address",),
                immediates=_ATOMIC_IMMEDIATE_NAMES,
            ),
            effects=(_memory_effect(EffectKind.READ, space),),
            schedule_class=_SCHEDULE_ATOMIC,
            flags=(DescriptorFlag.SIDE_EFFECTING,),
            instruction_classes=(InstructionClass.ATOMIC,),
            category=CATEGORY_SYNC,
        )
    )
    rows.append(
        Descriptor(
            key=f"metal.atomic.store.{space_name}",
            mnemonic=f"atomic.store.{space_name}",
            semantic_tag=f"metal.atomic.store.{space_name}",
            operands=(address, _operand("value")),
            immediates=_ATOMIC_IMMEDIATES,
            asm_forms=_asm(
                operands=("address", "value"),
                immediates=_ATOMIC_IMMEDIATE_NAMES,
            ),
            effects=(
                _memory_effect(EffectKind.READ, space),
                _memory_effect(EffectKind.WRITE, space),
            ),
            schedule_class=_SCHEDULE_ATOMIC,
            flags=(DescriptorFlag.SIDE_EFFECTING,),
            instruction_classes=(InstructionClass.ATOMIC,),
            category=CATEGORY_SYNC,
        )
    )
    return tuple(rows)


def _builtin_descriptors() -> tuple[Descriptor, ...]:
    rows = []
    for builtin in BUILTIN_INPUTS:
        suffixes = BUILTIN_DIMENSIONS if builtin.component_count == 3 else ("",)
        for suffix in suffixes:
            key = f"{builtin.key}.{suffix}" if suffix else builtin.key
            rows.append(
                Descriptor(
                    key=f"metal.{key}",
                    mnemonic=key,
                    semantic_tag=f"metal.builtin.{key}",
                    operands=(_result(),),
                    asm_forms=_asm(results=("dst",)),
                    schedule_class=_SCHEDULE_BUILTIN,
                    flags=(
                        DescriptorFlag.DEAD_REMOVABLE,
                        DescriptorFlag.SAFE_TO_SPECULATE,
                    ),
                    category=CATEGORY_BUILTIN,
                )
            )
    return tuple(rows)


def _convergent(
    key: str, operand_names: tuple[str, ...], category: DescriptorCategory
) -> Descriptor:
    return Descriptor(
        key=f"metal.{key}",
        mnemonic=key,
        semantic_tag=f"metal.{key}",
        operands=(_result(), *(_operand(name) for name in operand_names)),
        asm_forms=_asm(results=("dst",), operands=operand_names),
        effects=(Effect(EffectKind.CONVERGENT, flags=(EffectFlag.ORDERED,)),),
        schedule_class=_SCHEDULE_SIMDGROUP,
        flags=(DescriptorFlag.SIDE_EFFECTING,),
        category=category,
    )


def _simdgroup_descriptors() -> tuple[Descriptor, ...]:
    return (
        *(
            _convergent(f"simd.{operation}", ("value",), CATEGORY_SIMDGROUP)
            for operation in SIMDGROUP_REDUCTIONS + SIMDGROUP_SCANS
        ),
        *(
            _convergent(f"simd.{operation}", ("value", "lane"), CATEGORY_SIMDGROUP)
            for operation in SIMDGROUP_SHUFFLES
        ),
        # Whether the source lane a shuffle named is in range and active.
        *(
            _convergent(f"simd.{operation}_valid", ("lane", "width"), CATEGORY_SIMDGROUP)
            for operation in SIMDGROUP_SHUFFLES
        ),
        _convergent("simd.broadcast", ("value", "lane"), CATEGORY_SIMDGROUP),
        # A broadcast from the same lane on every lane.
        _convergent("simd.broadcast.uniform", ("value", "lane"), CATEGORY_SIMDGROUP),
        _convergent("simd.broadcast_first", ("value",), CATEGORY_SIMDGROUP),
        _convergent("simd.ballot", ("value",), CATEGORY_SIMDGROUP),
        _convergent("simd.active_mask", (), CATEGORY_SIMDGROUP),
        _convergent("simd.any", ("value",), CATEGORY_SIMDGROUP),
        _convergent("simd.all", ("value",), CATEGORY_SIMDGROUP),
        # One 8x8x8 simdgroup_matrix multiply-accumulate; each lane carries its
        # two elements of every operand and of the result.
        _convergent(
            "simdgroup_matrix_mma", ("lhs", "rhs", "acc"), CATEGORY_SIMDGROUP
        ),
        # One Metal 4 tensor-operation matmul2d (MetalPerformancePrimitives),
        # multiply-accumulate over cooperative tensors of one SIMD-group, run on
        # the GPU neural accelerators. Each lane carries its elements of every
        # operand and of the result; lower/matrix.c owns the legal shapes.
        replace(
            _convergent(
                "tensor_ops_matmul2d", ("lhs", "rhs", "acc"), CATEGORY_SIMDGROUP
            ),
            feature_mask_words=(METAL_CONTRACT_FEATURE_TENSOR_OPS,),
        ),
    )


def _barrier_descriptors() -> tuple[Descriptor, ...]:
    return tuple(
        Descriptor(
            key=f"metal.{key}",
            mnemonic=key,
            semantic_tag=f"metal.{key}",
            operands=(),
            immediates=(_MEMORY_FLAGS_IMMEDIATE,),
            asm_forms=_asm(immediates=("memory_flags",)),
            effects=(Effect(EffectKind.BARRIER, flags=(EffectFlag.ORDERED,)),),
            schedule_class=_SCHEDULE_BARRIER,
            flags=(DescriptorFlag.SIDE_EFFECTING, DescriptorFlag.BARRIER),
            instruction_classes=(InstructionClass.EXECUTION_BARRIER,),
            category=CATEGORY_SYNC,
        )
        for key in ("threadgroup_barrier", "simdgroup_barrier")
    )


def _fence_descriptors() -> tuple[Descriptor, ...]:
    # Sequentially consistent air.atomic.fence over device and threadgroup
    # memory at the given scope; Apple offers no weaker fence ordering.
    return (
        Descriptor(
            key="metal.atomic.fence",
            mnemonic="atomic.fence",
            semantic_tag="metal.atomic.fence",
            operands=(),
            immediates=(_SCOPE_IMMEDIATE,),
            asm_forms=_asm(immediates=("scope",)),
            effects=(
                _memory_effect(EffectKind.READ, MemorySpace.GENERIC),
                _memory_effect(EffectKind.WRITE, MemorySpace.GENERIC),
            ),
            schedule_class=_SCHEDULE_ATOMIC,
            flags=(DescriptorFlag.SIDE_EFFECTING,),
            instruction_classes=(InstructionClass.ATOMIC,),
            category=CATEGORY_SYNC,
        ),
    )


def _math_descriptors() -> tuple[Descriptor, ...]:
    return (
        *(
            _pure(
                function,
                ("input",),
                category=CATEGORY_MATH,
                schedule_class=_SCHEDULE_TRANSCENDENTAL,
                immediates=(_PRECISION_IMMEDIATE,),
            )
            for function in MATH_UNARY_FUNCTIONS
        ),
        *(
            _pure(
                function,
                ("lhs", "rhs"),
                category=CATEGORY_MATH,
                schedule_class=_SCHEDULE_TRANSCENDENTAL,
                immediates=(_PRECISION_IMMEDIATE,),
            )
            for function in MATH_BINARY_FUNCTIONS
        ),
    )


def _schedule(key: str, resource: str | None, *flags: ScheduleClassFlag) -> ScheduleClass:
    if resource is None:
        return ScheduleClass(
            key,
            latency_kind=LatencyKind.EXACT,
            model_quality=ModelQuality.EXACT,
            instruction_classes=(InstructionClass.OTHER,),
        )
    return ScheduleClass(
        key,
        latency_kind=LatencyKind.ESTIMATE,
        latency_cycles=1,
        issue_uses=(IssueUse(resource, cycles=1, units=1),),
        flags=flags,
        model_quality=ModelQuality.FALLBACK,
    )


METAL_AIR_CORE_DESCRIPTOR_SET = DescriptorSet(
    key="metal.air.core",
    inline_schedule_model_key="metal.air.core",
    requires_structured_control_flow=False,
    target_key="metal",
    feature_key="metal.air.v2_8",
    c_header_path=Path("loom/src/loom/target/arch/metal/descriptors.h"),
    c_source_path=Path("loom/src/loom/target/arch/metal/descriptors.c"),
    header_guard="LOOM_TARGET_ARCH_METAL_DESCRIPTORS_H_",
    public_header="loom/target/arch/metal/descriptors/descriptors.h",
    function_name="loom_metal_air_core_descriptor_set",
    c_table_prefix="MetalAirCore",
    c_enum_prefix="METAL_AIR_CORE",
    generator_version=1,
    reg_classes=(
        RegClass(
            REG_VALUE, 32, SpillSlotSpace.PRIVATE, flags=(RegClassFlag.VIRTUAL_ONLY,)
        ),
        RegClass(
            REG_DEVICE_POINTER,
            64,
            SpillSlotSpace.PRIVATE,
            flags=(RegClassFlag.VIRTUAL_ONLY,),
        ),
        RegClass(
            REG_THREADGROUP_POINTER,
            64,
            SpillSlotSpace.PRIVATE,
            flags=(RegClassFlag.VIRTUAL_ONLY,),
        ),
        RegClass(
            REG_THREAD_POINTER,
            64,
            SpillSlotSpace.PRIVATE,
            flags=(RegClassFlag.VIRTUAL_ONLY,),
        ),
    ),
    resources=(
        Resource(_RESOURCE_ALU, capacity_per_cycle=1, kind=ResourceKind.VECTOR_ALU),
        Resource(_RESOURCE_MEMORY, capacity_per_cycle=1, kind=ResourceKind.LOAD),
        Resource(_RESOURCE_SYNC, capacity_per_cycle=1, kind=ResourceKind.CONTROL),
    ),
    schedule_classes=(
        _schedule(_SCHEDULE_CONST, None),
        _schedule(_SCHEDULE_ALU, _RESOURCE_ALU),
        _schedule(_SCHEDULE_TRANSCENDENTAL, _RESOURCE_ALU),
        _schedule(_SCHEDULE_BUILTIN, _RESOURCE_ALU),
        _schedule(_SCHEDULE_SIMDGROUP, _RESOURCE_ALU),
        _schedule(_SCHEDULE_LOAD, _RESOURCE_MEMORY, ScheduleClassFlag.MAY_LOAD),
        _schedule(_SCHEDULE_STORE, _RESOURCE_MEMORY, ScheduleClassFlag.MAY_STORE),
        _schedule(
            _SCHEDULE_ATOMIC,
            _RESOURCE_MEMORY,
            ScheduleClassFlag.MAY_LOAD,
            ScheduleClassFlag.MAY_STORE,
        ),
        _schedule(_SCHEDULE_BARRIER, _RESOURCE_SYNC),
    ),
    descriptors=(
        _constant_descriptor(),
        *_integer_descriptors(),
        *_float_descriptors(),
        *_compare_descriptors(),
        *_conversion_descriptors(),
        *_vector_descriptors(),
        *_memory_descriptors("device", MemorySpace.GLOBAL, _DEVICE_POINTER_ALT),
        *_memory_descriptors(
            "threadgroup", MemorySpace.WORKGROUP, _THREADGROUP_POINTER_ALT
        ),
        # Function-private storage: addrspace(0) allocas visible to one thread.
        *_memory_descriptors(
            "thread", MemorySpace.STACK, _THREAD_POINTER_ALT, atomics=False
        ),
        *_global_descriptors(),
        *_simdgroup_matrix_memory_descriptors(
            "device", MemorySpace.GLOBAL, _DEVICE_POINTER_ALT
        ),
        *_simdgroup_matrix_memory_descriptors(
            "threadgroup", MemorySpace.WORKGROUP, _THREADGROUP_POINTER_ALT
        ),
        *_builtin_descriptors(),
        *_simdgroup_descriptors(),
        *_barrier_descriptors(),
        *_fence_descriptors(),
        *_math_descriptors(),
    ),
)
