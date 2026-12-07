"""Writes metal_variants/kernel/gdn_chunk_tf32.loom: the 16-token chunked
gated-delta prefill recurrence of gen_gdn_chunk.py with its state products on the
neural accelerators (make_pkg_metal.py --metal-gdn-chunked-tf32, apple10 only).

usage: python3 gen_gdn_chunk_tf32.py [--fetch=late|early|stage] [OUT]
  --fetch  when a chunk's device loads are issued: late (default, into registers
           after the previous chunk's state products), early (after the previous
           chunk's stage barrier), stage (no read-ahead). Non-default choices
           rename the kernel (_fe, _fs) and are for the harness only.

Same recurrence, launch contract, grid (32 heads x 2 tiles of 64 value rows x
span workers), span and publish semantics, partial-chunk rule and F32 published
state as gen_gdn_chunk.py (math there). 256 threads: SIMD group sg keeps value
rows 16 (sg % 4) .. + 15 of the tile and keys 64 (sg / 4) .. + 63 of S in
registers for the whole span (128 B per thread; 16 x 128 spilled three times as
much as the shipped kernel).

Where the arithmetic runs
  S K^T, S Q^T    tensor op, S as TF32 x K, Q as raw BF16, F32 accumulation
  S += W^T K      tensor op, W as TF32 x raw BF16 K into F32 S
  K K^T, K Q^T    tensor op, BF16 x BF16 (exact inputs)
  A, P, T, U, O   F32 on the shader cores (8x8 simdgroup_matrix, fma)
The per-token scales kinv, qinv 2^-3.5 and e^g multiply F32 results, so K and Q
stay raw and exact, and S and W are the only rounded operands.

Two-piece split: the hardware truncates a TF32 operand to 11 significand bits, so
S and W enter as two pieces into one F32 accumulator, hi then lo for each block
of 16 tokens or keys, in ascending block order, lower key half + upper key half:
  hi = (bits(x) + 0x1000) & 0xffffe000    x at the nearest 11-bit value
  lo = x - hi                             exact in F32, at most 12 bits
This emulation is approved for this kernel only.

Data reuse policy (one workgroup; per launch 64 workgroups x 256 chunks at 4096)
  S       device read once and written once per span; in registers between.
  K, Q    each BF16 element is read from the device once per workgroup, as the
          shipped kernel does, into threadgroup memory: K natural (S update,
          K K^T) and [K^T | Q^T] (S K^T, S Q^T). Every SIMD group reads both.
  V       read once; natural BF16 stage.
  hi, lo  rebuilt from S where used; never stored. One rhs block of [K^T | Q^T]
          serves both pieces of S and both products.
  Traversal: heads are x, value tiles y; adjacent workgroups read different K/Q
  panels, and a K/Q panel (2 tiles x 2 heads that share it) has 4 readers.
Threadgroup memory 26,176 B: K 4096, [K^T|Q^T] 8192, V 2048, YZ/UO 8192,
K K^T / P^T and T 3072, gates 576. No private arrays.

Per chunk: stage | B1 | gates; K K^T on SIMD group 0 and K Q^T on 1; every group's
half of S K^T and S Q^T, the upper key half to threadgroup memory | B2 | A, P | B3
| T on SIMD group 4; lower halves add the upper, Y = V - scaled X and scaled Z to
threadgroup memory | B4 | U, O, 8 value rows per group | B5 | next chunk's device
loads; S update | B6 | O as BF16.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
FETCH = "late"
args = sys.argv[1:]
if args and args[0].startswith("--fetch="):
    FETCH = args.pop(0).split("=")[1]
assert FETCH in ("late", "early", "stage")
OUT = pathlib.Path(args[0]) if args else HERE / "kernel" / "gdn_chunk_tf32.loom"
NAME = "gdn_recur_window_ck16t" + {"late": "", "early": "_fe", "stage": "_fs"}[FETCH]
TARGET = NAME.replace("gdn_recur_window_ck16t", "gdn_chunk_tf32_metal")
C = 16
F2, F4, F8, F16 = "vector<2xf32>", "vector<4xf32>", "vector<8xf32>", "vector<16xf32>"
B4, B8, B16 = "vector<4xbf16>", "vector<8xbf16>", "vector<16xbf16>"
I8 = "vector<8xi32>"
QKV = "view<[%capacity]x8192xbf16>"
CAP32 = "view<[%capacity]x32xf32>"
KN, KQT, VS = "view<16x128xbf16>", "view<128x32xbf16>", "view<16x64xbf16>"
YZ, MAT, GATE = "view<64x32xf32>", "view<16x32xf32>", "view<9x16xf32>"
T16 = "view<16x16xf32>"
T16T = "view<16x16xf32, #encoding.layout.strided<strides=[1, 16]>>"
LOGD, GT, KINV, QSC, G, XS, ZS, WS, EG = range(9)

L = []
IND = [4]
SEQ = [0]


def e(text):
    L.append(" " * IND[0] + text)


def new(hint):
    SEQ[0] += 1
    return f"%{hint}_{SEQ[0]}"


def op(hint, text):
    name = new(hint)
    e(f"{name} = {text}")
    return name


def add(a, b):
    return op("i", f"index.add {a}, {b} : index") if b != "%c0" else a


def const(v):
    """Index constants 0..128 used by the body are declared in the prologue."""
    CONSTS.add(v)
    return f"%c{v}"


CONSTS = {0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 32, 64, 128}


def vload(view, vt, r, c, ty):
    return op("ld", f"vector.load {view}[{r}, {c}] : {vt} -> {ty}")


def cat(parts, elem, n=4):
    """Concatenates equally sized vectors pairwise."""
    while len(parts) > 1:
        parts = [op("cc", f"vector.concat<0> {a}, {b} : vector<{n}x{elem}>, vector<{n}x{elem}> -> vector<{2 * n}x{elem}>")
                 for a, b in zip(parts[::2], parts[1::2])]
        n *= 2
    return parts[0]


def nax(view, vt, elem, row, col, blocks):
    """This lane's elements of 16-row tile at (row, col), `blocks` 16-column blocks."""
    out = []
    for b in range(blocks):
        c = add(add(col, const(16 * b)), "%c_nax")
        for half in ("%r_nax", "%r_nax8"):
            out.append(vload(view, vt, add(row, half), c, f"vector<4x{elem}>"))
    return cat(out, elem)


def nax_store(value, n, view, vt, row, col, blocks):
    i = 0
    for b in range(blocks):
        c = add(add(col, const(16 * b)), "%c_nax")
        for half in ("%r_nax", "%r_nax8"):
            part = op("st", f"vector.slice {value}[{4 * i}] : vector<{n}xf32> -> {F4}")
            e(f"vector.store {part}, {view}[{add(row, half)}, {c}] : {F4}, {vt}")
            i += 1


def split(x, n):
    """The two TF32 pieces of F32 vector x, as encodings."""
    f, i = f"vector<{n}xf32>", f"vector<{n}xi32>"
    u = op("u", f"vector.bitcast {x} : {f} to {i}")
    up = op("u", f"vector.addi {u}, %round{n} : {i}")
    hi = op("hi", f"vector.andi {up}, %mask{n} : {i}")
    hif = op("hif", f"vector.bitcast {hi} : {i} to {f}")
    lof = op("lof", f"vector.subf {x}, {hif} : {f}")
    return hi, op("lo", f"vector.bitcast {lof} : {f} to {i}")


def mma(lhs, lty, rhs, acc, n, k):
    """16 x n += 16 x k x n tensor operation; lhs tf32 encodings or bf16."""
    schema = " using {schema = %tf32 : encoding<schema>}" if "i32" in lty else ""
    rty, aty = f"vector<{n * k // 32}xbf16>", f"vector<{n // 2}xf32>"
    a = op("fl", f"vector.fragment<lhs> {lhs} shape [%c16, {const(k)}]{schema} : {lty}")
    b = op("fr", f"vector.fragment<rhs> {rhs} shape [{const(k)}, {const(n)}] : {rty}")
    c = op("fi", f"vector.fragment<init> {acc} shape [%c16, {const(n)}] : {aty}")
    return op("mm", f"vector.mma {a}, {b}, {c} : {lty}, {rty}, {aty}")


def fetch(base):
    """Device loads of the chunk at base; tokens past the span end read as zero."""
    out = []

    def live(tok):
        ok = op("lv", f"index.cmp ult, {tok}, %end : index")
        return ok, op("tk", f"scf.select {ok}, {tok}, %c0 : index")

    def masked(ok, tok, col):
        x = vload("%qkv_view", QKV, tok, col, B4)
        out.append(op("sel", f"scf.select {ok}, {x}, %zero4 : {B4}"))

    for i in range(4):
        ok, tok = live(add(add(base, "%tile_tok"), const(i)))
        masked(ok, tok, "%kq_col")
    ok, tok = live(add(base, "%v_tok"))
    masked(ok, tok, "%v_col")
    ok, tok = live(add(base, "%g_tok"))
    for view, col in (("%norm_view", "%key_head"), ("%norm_view", "%key_norm_index"), ("%alpha_view", "%head"), ("%beta_view", "%head")):
        out.append(op("sc", f"view.load {view}[{tok}, {col}] : {CAP32} -> f32"))
    return out


FETCH_TYPES = [B4] * 5 + ["f32"] * 4
PROLOGUE = f"""// Chunked (16-token block) gated-delta recurrence for prefill, Metal, with the
// state products on the neural accelerators as two TF32 pieces. Written by
// metal_variants/gen_gdn_chunk_tf32.py (arithmetic, split, reuse policy and
// threadgroup layout documented there); do not edit by hand. Opt-in through
// make_pkg_metal.py --metal-gdn-chunked-tf32; the shipped @gdn_recur_window and
// the decode kernels stay in the package unchanged.

config.decl @flash_next.token_count : %value: index where [range(%value, 1, 32768)]

config.decl @flash_next.verification_width : %value: index where [range(%value, 0, 16)]

metal.target<apple9> @{TARGET} {{subgroup_size = 32}}

func.decl @flash_next_span_count(%epoch: buffer) -> (index)

func.decl pure @flash_next_span_workers(%capacity: index) -> (index)

func.decl @flash_next_span_state(%epoch: buffer, %rows: buffer, %span: index, %layer_origin: offset, %capacity: index) -> (index, index, i1, offset, offset)

func.decl @flash_next_span_publishes(%verification: index, %epoch: buffer, %span: index) -> (i1)

func.decl @flash_next_gdn_decay(%log_decay: f32) -> (f32)

kernel.def target(@{TARGET}) @{NAME}(%active_spans: index) {{
  %heads = index.constant 32 : index
  %tiles = index.constant 2 : index
  %threads = index.constant 256 : index
  %c1 = index.constant 1 : index
  %spans = func.call pure @flash_next_span_workers(%active_spans) : (index) -> (index)
  kernel.launch.config workgroups(%heads, %tiles, %spans) workgroup_size(%threads, %c1, %c1) : index
}} launch(%span_arg: buffer, %origins_arg: buffer, %layer_origin: offset, %qkv_arg: buffer, %norm_arg: buffer, %alpha_arg: buffer, %beta_arg: buffer, %a_arg: buffer, %bias_arg: buffer, %state_arg: buffer, %output_arg: buffer) {{
  %capacity = config.get @flash_next.token_count : index
  %verification = config.get @flash_next.verification_width : index
  %span, %origins, %qkv, %norm, %alpha, %beta, %a, %bias, %state, %output = buffer.assume.noalias %span_arg, %origins_arg, %qkv_arg, %norm_arg, %alpha_arg, %beta_arg, %a_arg, %bias_arg, %state_arg, %output_arg : buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer
  %origin = index.constant 0 : offset
  %kn_bytes = index.constant 4096 : offset
  %kqt_bytes = index.constant 8192 : offset
  %v_bytes = index.constant 2048 : offset
  %yz_bytes = index.constant 8192 : offset
  %mat_bytes = index.constant 3072 : offset
  %gate_bytes = index.constant 576 : offset
  %kn_stage = buffer.alloca<workgroup> align(16) %kn_bytes : buffer
  %kqt_stage = buffer.alloca<workgroup> align(16) %kqt_bytes : buffer
  %v_stage = buffer.alloca<workgroup> align(16) %v_bytes : buffer
  %yz_stage = buffer.alloca<workgroup> align(16) %yz_bytes : buffer
  %mat_stage = buffer.alloca<workgroup> align(16) %mat_bytes : buffer
  %gate_stage = buffer.alloca<workgroup> align(16) %gate_bytes : buffer
  %t_origin = index.constant 2048 : offset
  %kn_view = buffer.view %kn_stage[%origin] : buffer -> {KN}
  %kqt_view = buffer.view %kqt_stage[%origin] : buffer -> {KQT}
  %v_view = buffer.view %v_stage[%origin] : buffer -> {VS}
  %yz_view = buffer.view %yz_stage[%origin] : buffer -> {YZ}
  %mat_view = buffer.view %mat_stage[%origin] : buffer -> {MAT}
  %t_view = buffer.view %mat_stage[%t_origin] : buffer -> {T16}
  %tt_view = buffer.view %mat_stage[%t_origin] : buffer -> {T16T}
  %gate_view = buffer.view %gate_stage[%origin] : buffer -> {GATE}

@CONSTS@
  %key_origin = index.constant 2048 : index
  %value_origin = index.constant 4096 : index
  %f0 = scalar.constant 0.0 : f32
  %f1 = scalar.constant 1.0 : f32
  %query_factor = scalar.constant 0.088388347648318447 : f32
  %zero4 = vector.splatf 0.0 : {B4}
  %zero8 = vector.splatf 0.0 : {F8}
  %zero16 = vector.splatf 0.0 : {F16}
  %round8 = vector.splati 4096 : {I8}
  %mask8 = vector.splati -8192 : {I8}
  %tf32 = encoding.define #encoding.operand<element_format=tf32, payload_elements=8, payload_registers=8> : encoding<schema>
  %head = kernel.workgroup.id<x> : index
  %tile = kernel.workgroup.id<y> : index
  %thread = kernel.workitem.id<x> : index
  %lane0 = kernel.subgroup.lane.id : index
  %lane = index.assume %lane0 [range(%lane0, 0, 31)] : index
  %sg0 = kernel.subgroup.id : index
  %sg = index.assume %sg0 [range(%sg0, 0, 7)] : index
  %key_head = index.rem %head, %c16 : index
  %key_norm_index = index.add %key_head, %c16 : index

  // Device load tiles: 4 tokens x 4 keys of K (threads 0-127) or Q (128-255); one
  // token x 4 value rows of V and of the output; the gates of one token.
  %is_q = index.div %thread, %c128 : index
  %is_k = index.cmp ult, %thread, %c128 : index
  %tile_id = index.rem %thread, %c128 : index
  %tile_group = index.div %tile_id, %c32 : index
  %tile_tok = index.mul %tile_group, %c4 : index
  %key_group = index.rem %thread, %c32 : index
  %key4 = index.mul %key_group, %c4 : index
  %q_col = index.madd %key_head, %c128, %key4 : index
  %k_col = index.add %q_col, %key_origin : index
  %kq_col = scf.select %is_k, %k_col, %q_col : index
  %kqt_tok = index.madd %is_q, %c16, %tile_tok : index
  %v_tok = index.div %thread, %c16 : index
  %g_tok = index.rem %thread, %c16 : index
  %row4 = index.mul %g_tok, %c4 : index
  %tile_row = index.mul %tile, %c64 : index
  %head_row = index.mul %head, %c128 : index
  %value_base = index.add %head_row, %tile_row : index
  %v_local = index.add %value_base, %row4 : index
  %v_col = index.add %value_origin, %v_local : index
  %gate_thread = index.cmp ult, %thread, %c16 : index

  // This lane's rows (r_nax, r_nax8) and four columns from c_nax in a 16x16
  // tensor-op block.
  %pair = index.div %lane, %c2 : index
  %row_low = index.rem %pair, %c4 : index
  %quad = index.div %lane, %c16 : index
  %r_nax = index.madd %quad, %c4, %row_low : index
  %r_nax8 = index.add %r_nax, %c8 : index
  %bit0 = index.rem %lane, %c2 : index
  %octet = index.div %lane, %c8 : index
  %col_half = index.rem %octet, %c2 : index
  %col_high = index.mul %col_half, %c8 : index
  %c_nax = index.madd %bit0, %c4, %col_high : index
  %row_group = index.rem %sg, %c4 : index
  %key_half = index.div %sg, %c4 : index
  %sg_row = index.mul %row_group, %c16 : index
  %sg_key = index.mul %key_half, %c64 : index
  %solve_row = index.madd %key_half, %c8, %sg_row : index
  %state_row = index.add %tile_row, %sg_row : index
  %lower = index.cmp ult, %sg, %c4 : index
  %sg_is0 = index.cmp eq, %sg, %c0 : index
  %sg_is1 = index.cmp eq, %sg, %c1 : index
  %sg_is4 = index.cmp eq, %sg, %c4 : index

  %qkv_view = buffer.view %qkv[%origin] : buffer -> view<[%capacity]x8192xbf16>
  %norm_view = buffer.view %norm[%origin] : buffer -> view<[%capacity]x32xf32>
  %alpha_view = buffer.view %alpha[%origin] : buffer -> view<[%capacity]x32xf32>
  %beta_view = buffer.view %beta[%origin] : buffer -> view<[%capacity]x32xf32>
  %output_view = buffer.view %output[%origin] : buffer -> view<[%capacity]x4096xbf16>
  %a_view = buffer.view %a[%origin] : buffer -> view<32xf32>
  %bias_view = buffer.view %bias[%origin] : buffer -> view<32xf32>
  %head_bytes = index.constant 65536 : offset
  %head_origin = index.scale %head, %head_bytes : index, offset -> offset

  %first_span = kernel.workgroup.id<z> : index
  %span_stride = kernel.workgroup.count<z> : index
  %span_count = func.call @flash_next_span_count(%span) : (buffer) -> (index)
  scf.for %span_index = [%first_span to %span_count step %span_stride] {{
    %begin, %end, %fresh, %reader, %writer = func.call @flash_next_span_state(%span, %origins, %span_index, %layer_origin, %capacity) : (buffer, buffer, index, offset, index) -> (index, index, i1, offset, offset)
    %stored_a = view.load %a_view[%head] : view<32xf32> -> f32
    %stored_bias = view.load %bias_view[%head] : view<32xf32> -> f32
    %read_origin = index.add %reader, %head_origin : offset
    %write_origin = index.add %writer, %head_origin : offset
    %read_state = buffer.view %state[%read_origin] : buffer -> view<128x128xf32>
    %write_state = buffer.view %state[%write_origin] : buffer -> view<128x128xf32>"""
BARRIER = "kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)"
SG_BARRIER = "kernel.barrier<workgroup> scope(subgroup) ordering(acq_rel)"
S128 = "view<128x128xf32>"

# State at span begin: two 16x32 tiles per SIMD group.
NT = 2
stypes = ", ".join([F16] * NT)
e(f"{', '.join(f'%init{m}' for m in range(NT))} = scf.if %fresh -> ({stypes}) {{")
IND[0] = 6
e(f"scf.yield {', '.join(['%zero16'] * NT)} : {stypes}")
IND[0] = 4
e("} else {")
IND[0] = 6
st = [nax("%read_state", S128, "f32", "%state_row", add("%sg_key", const(32 * m)), 2) for m in range(NT)]
e(f"scf.yield {', '.join(st)} : {stypes}")
IND[0] = 4
e("}")
iters = [(f"%s{m}", f"%init{m}", F16) for m in range(NT)]
if FETCH != "stage":
    iters += [(f"%held{i}", v, t) for i, (v, t) in enumerate(zip(fetch("%begin"), FETCH_TYPES))]
rets = ", ".join(t for _, _, t in iters)
finals = ", ".join([f"%fin{m}" for m in range(NT)] + [f"%_f{i}" for i in range(len(iters) - NT)])
e(f"{finals} = scf.for %chunk = [%begin to %end step %c16]({', '.join(f'{n} = {v} : {t}' for n, v, t in iters)}) -> ({rets}) {{")
IND[0] = 6
F = [n for n, _, _ in iters[NT:]] if FETCH != "stage" else fetch("%chunk")

# Stage this chunk.
e("// Stage the chunk: K natural, [K^T | Q^T], V, per-token gates and scales.")
e("scf.if %is_k {")
IND[0] = 8
for i in range(4):
    e(f"vector.store {F[i]}, %kn_view[{add('%tile_tok', const(i))}, %key4] : {B4}, {KN}")
IND[0] = 6
e("}")
for j in range(4):
    elems = [op("x", f"vector.extract {r}[{j}] : {B4} -> bf16") for r in F[:4]]
    t = op("tr", f"vector.from_elements {', '.join(elems)} : {B4}")
    e(f"vector.store {t}, %kqt_view[{add('%key4', const(j))}, %kqt_tok] : {B4}, {KQT}")
e(f"vector.store {F[4]}, %v_view[%v_tok, %row4] : {B4}, {VS}")
e("scf.if %gate_thread {")
IND[0] = 8
for line in f"""%tG = index.add %chunk, %g_tok : index
%liveG = index.cmp ult, %tG, %end : index
%biased = scalar.addf {F[7]}, %stored_bias : f32
%positive = scalar.softplusf<afn> %biased : f32
%log_decay0 = scalar.mulf %positive, %stored_a : f32
%log_decay = scf.select %liveG, %log_decay0, %f0 : f32
%neg_beta = scalar.negf {F[8]} : f32
%beta_exp = scalar.expf<afn> %neg_beta : f32
%denom = scalar.addf %f1, %beta_exp : f32
%gate0 = scalar.divf %f1, %denom : f32
%gate = scf.select %liveG, %gate0, %f0 : f32
%qscale = scalar.mulf {F[5]}, %query_factor : f32
view.store %log_decay, %gate_view[%c{LOGD}, %g_tok] : f32, {GATE}
view.store %gate, %gate_view[%c{GT}, %g_tok] : f32, {GATE}
view.store {F[6]}, %gate_view[%c{KINV}, %g_tok] : f32, {GATE}
view.store %qscale, %gate_view[%c{QSC}, %g_tok] : f32, {GATE}""".splitlines():
    e(line)
IND[0] = 6
e("}")
e(BARRIER)
e("%next = index.add %chunk, %c16 : index")
NEXT = fetch("%next") if FETCH == "early" else []

e("scf.if %gate_thread {")
IND[0] = 8
for line in f"""%g_all, %g_sum = scf.for %m = [%c0 to %c16 step %c1](%run = %f0 : f32, %at = %f0 : f32) -> (f32, f32) unroll {{
  %x = view.load %gate_view[%c{LOGD}, %m] : {GATE} -> f32
  %run2 = scalar.addf %run, %x : f32
  %hit = index.cmp eq, %m, %g_tok : index
  %at2 = scf.select %hit, %run2, %at : f32
  scf.yield %run2, %at2 : f32, f32
}}
%eg = func.call @flash_next_gdn_decay(%g_sum) : (f32) -> (f32)
%rest = scalar.subf %g_all, %g_sum : f32
%egl = func.call @flash_next_gdn_decay(%rest) : (f32) -> (f32)
%ki = view.load %gate_view[%c{KINV}, %g_tok] : {GATE} -> f32
%qi = view.load %gate_view[%c{QSC}, %g_tok] : {GATE} -> f32
%xs = scalar.mulf %ki, %eg : f32
%zs = scalar.mulf %qi, %eg : f32
%ws = scalar.mulf %egl, %ki : f32
view.store %g_sum, %gate_view[%c{G}, %g_tok] : f32, {GATE}
view.store %xs, %gate_view[%c{XS}, %g_tok] : f32, {GATE}
view.store %zs, %gate_view[%c{ZS}, %g_tok] : f32, {GATE}
view.store %ws, %gate_view[%c{WS}, %g_tok] : f32, {GATE}
view.store %eg, %gate_view[%c{EG}, %g_tok] : f32, {GATE}""".splitlines():
    e(line)
IND[0] = 6
e("}")

# K K^T on SIMD group 0, K Q^T on SIMD group 1.
e("// K K^T and K Q^T, raw BF16.")
for cond, col in (("%sg_is0", 0), ("%sg_is1", 16)):
    e(f"scf.if {cond} {{")
    IND[0] = 8
    acc = "%zero8"
    for j in range(4):
        lhs = nax("%kn_view", KN, "bf16", "%c0", const(32 * j), 2)
        rhs = cat([nax("%kqt_view", KQT, "bf16", const(32 * j + 16 * b), const(col), 1) for b in range(2)], "bf16", 8)
        acc = mma(lhs, B16, rhs, acc, 16, 32)
    nax_store(acc, 8, "%mat_view", MAT, "%c0", const(col), 1)
    IND[0] = 6
    e("}")
e("// This SIMD group's key half of [S K^T | S Q^T].")
acc = "%zero16"
for j in range(4):
    rhs = nax("%kqt_view", KQT, "bf16", add("%sg_key", const(16 * j)), "%c0", 2)
    block = op("sb", f"vector.slice %s{j // 2}[{8 * (j % 2)}] : {F16} -> {F8}")
    for piece in split(block, 8):
        acc = mma(piece, I8, rhs, acc, 32, 16)
e("scf.if %lower {")
e("} else {")
IND[0] = 8
nax_store(acc, 16, "%yz_view", YZ, "%sg_row", "%c0", 2)
IND[0] = 6
e("}")
e(BARRIER)

# A strictly lower over K K^T; P^T over K Q^T: entry (row, col) is k_row . q_col.
e("// A (strictly lower, over K K^T) and P^T (row <= column, over K Q^T).")
for row in ("%v_tok",):
    qcol = add("%g_tok", "%c16")
    gr = op("gr", f"view.load %gate_view[%c{G}, {row}] : {GATE} -> f32")
    gc = op("gc", f"view.load %gate_view[%c{G}, %g_tok] : {GATE} -> f32")
    low = op("low", f"index.cmp ult, %g_tok, {row} : index")
    d0 = op("d", f"scalar.subf {gr}, {gc} : f32")
    d1 = op("d", f"scalar.subf {gc}, {gr} : f32")
    d = op("d", f"scf.select {low}, {d0}, {d1} : f32")
    gam = op("gam", f"func.call @flash_next_gdn_decay({d}) : (f32) -> (f32)")
    kr = op("kr", f"view.load %gate_view[%c{KINV}, {row}] : {GATE} -> f32")
    kc = op("kc", f"view.load %gate_view[%c{KINV}, %g_tok] : {GATE} -> f32")
    qc = op("qc", f"view.load %gate_view[%c{QSC}, %g_tok] : {GATE} -> f32")
    br = op("br", f"view.load %gate_view[%c{GT}, {row}] : {GATE} -> f32")
    kk = op("kk", f"view.load %mat_view[{row}, %g_tok] : {MAT} -> f32")
    kq = op("kq", f"view.load %mat_view[{row}, {qcol}] : {MAT} -> f32")
    common = op("cm", f"scalar.mulf {kr}, {gam} : f32")
    a1 = op("a1", f"scalar.mulf {kk}, {kc} : f32")
    a2 = op("a2", f"scalar.mulf {a1}, {br} : f32")
    a3 = op("a3", f"scalar.mulf {a2}, {common} : f32")
    p1 = op("p1", f"scalar.mulf {kq}, {qc} : f32")
    p2 = op("p2", f"scalar.mulf {p1}, {common} : f32")
    aij = op("aij", f"scf.select {low}, {a3}, %f0 : f32")
    pij = op("pij", f"scf.select {low}, %f0, {p2} : f32")
    e(f"view.store {aij}, %mat_view[{row}, %g_tok] : f32, {MAT}")
    e(f"view.store {pij}, %mat_view[{row}, {qcol}] : f32, {MAT}")
e(BARRIER)

# T = (I + A)^-1 diag(gate) by forward substitution, one column per lane.
e("// T = (I + A)^-1 diag(gate): lane j < 16 of SIMD group 4 holds column j.")
e("scf.if %sg_is4 {")
IND[0] = 8
e("%tj = index.rem %lane, %c16 : index")
tv = []
for i in range(C):
    ri = const(i)
    hit = op("is", f"index.cmp eq, %tj, {ri} : index")
    if i == 0:
        tv.append(op("t", f"scf.select {hit}, %f1, %f0 : f32"))
        continue
    run = None
    for m in range(i):
        a_im = op("a", f"view.load %mat_view[{ri}, {const(m)}] : {MAT} -> f32")
        run = op("d", f"scalar.mulf {a_im}, {tv[m]} : f32") if run is None else op("d", f"scalar.fmaf {a_im}, {tv[m]}, {run} : f32")
    nd = op("nd", f"scalar.negf {run} : f32")
    tv.append(op("t", f"scf.select {hit}, %f1, {nd} : f32"))
e("%low_lane = index.cmp ult, %lane, %c16 : index")
e("scf.if %low_lane {")
IND[0] = 10
e(f"%bj = view.load %gate_view[%c{GT}, %tj] : {GATE} -> f32")
for i in range(C):
    t = op("tb", f"scalar.mulf {tv[i]}, %bj : f32")
    e(f"view.store {t}, %t_view[{const(i)}, %tj] : f32, {T16}")
IND[0] = 8
e("}")
IND[0] = 6
e("}")
# Y^T = V^T - X^T diag(kinv e^g), Z^T diag(q scale e^g).
e("// Y = V - scaled X and scaled Z, value rows x tokens, to threadgroup memory.")
e("scf.if %lower {")
IND[0] = 8
other = nax("%yz_view", YZ, "f32", "%sg_row", "%c0", 2)
acc = op("xz", f"vector.addf {acc}, {other} : {F16}")
for mat, scale in ((0, XS), (1, ZS)):
    sc = vload("%gate_view", GATE, f"%c{scale}", "%c_nax", F4)
    col = add(add("%c0", const(16 * mat)), "%c_nax") if mat else "%c_nax"
    for half, rn in enumerate(("%r_nax", "%r_nax8")):
        part = op("xz", f"vector.slice {acc}[{8 * mat + 4 * half}] : {F16} -> {F4}")
        val = op("xz", f"vector.mulf {part}, {sc} : {F4}")
        row = add("%sg_row", rn)
        if mat == 0:
            vs = []
            for j in range(4):
                vb = op("v", f"view.load %v_view[{add('%c_nax', const(j))}, {row}] : {VS} -> bf16")
                vs.append(op("v", f"scalar.extf {vb} : bf16 to f32"))
            v4 = op("v4", f"vector.from_elements {', '.join(vs)} : {F4}")
            val = op("y", f"vector.subf {v4}, {val} : {F4}")
        e(f"vector.store {val}, %yz_view[{row}, {col}] : {F4}, {YZ}")
IND[0] = 6
e("}")
e(BARRIER)
def frag(role, view, vt, r, c):
    return op("fg", f"vector.fragment.load<{role}> {view}[{r}, {c}] shape [%c8, %c8] : {vt} -> {F2}")


# U^T = Y^T T^T; O^T = Z^T + U^T P^T (T^T and P^T upper triangular).
e("// U = T Y and O = Z + P U, 8x8 F32.")
ROWS = ["%solve_row"]
y = {(r, cb): frag("lhs", "%yz_view", YZ, ROWS[r], const(8 * cb)) for r in range(1) for cb in range(2)}
z = {(r, cb): frag("init", "%yz_view", YZ, ROWS[r], const(16 + 8 * cb)) for r in range(1) for cb in range(2)}
tt = {(s, cb): frag("rhs", "%tt_view", T16T, const(8 * s), const(8 * cb)) for cb in range(2) for s in range(cb + 1)}
pt = {(s, cb): frag("rhs", "%mat_view", MAT, const(8 * s), const(16 + 8 * cb)) for cb in range(2) for s in range(cb + 1)}
e(SG_BARRIER)
e(f"%uz = vector.splatf 0.0 : {F2}")
e(f"%u0 = vector.fragment<init> %uz shape [%c8, %c8] : {F2}")
for r in range(1):
    u = {}
    for cb in range(2):
        run = "%u0"
        for s in range(cb + 1):
            run = op("um", f"vector.mma {y[r, s]}, {tt[s, cb]}, {run} : {F2}, {F2}, {F2}")
        u[cb] = run
    for cb in range(2):
        e(f"vector.fragment.store<result> {u[cb]}, %yz_view[{ROWS[r]}, {const(8 * cb)}] shape [%c8, %c8] : {F2}, {YZ}")
    ul = [op("ul", f"vector.fragment<lhs> {u[cb]} shape [%c8, %c8] : {F2}") for cb in range(2)]
    for cb in range(2):
        run = z[r, cb]
        for s in range(cb + 1):
            run = op("om", f"vector.mma {ul[s]}, {pt[s, cb]}, {run} : {F2}, {F2}, {F2}")
        e(f"vector.fragment.store<result> {run}, %yz_view[{ROWS[r]}, {const(16 + 8 * cb)}] shape [%c8, %c8] : {F2}, {YZ}")
e(BARRIER)
if FETCH == "late":
    e("// Read ahead: issue the next chunk's device loads before the state update.")
    NEXT = fetch("%next")

# S1 = e^g_15 S0 + (diag(kinv e^(g_15 - g)) U)^T K.
e("// S update.")
e(f"%eg_last = view.load %gate_view[%c{EG}, %c15] : {GATE} -> f32")
e(f"%eg_lasts = vector.splat %eg_last : {F16}")
ws = vload("%gate_view", GATE, f"%c{WS}", "%c_nax", F4)
parts = [op("w", f"vector.mulf {vload('%yz_view', YZ, add('%sg_row', rn), '%c_nax', F4)}, {ws} : {F4}") for rn in ("%r_nax", "%r_nax8")]
pieces = split(cat(parts, "f32"), 8)
NEWS = []
for m in range(NT):
    run = op("sd", f"vector.mulf %s{m}, %eg_lasts : {F16}")
    rhs = nax("%kn_view", KN, "bf16", "%c0", add("%sg_key", const(32 * m)), 2)
    for piece in pieces:
        run = mma(piece, I8, rhs, run, 32, 16)
    NEWS.append(run)
e("// Every stage read of this chunk is done; the next chunk may overwrite.")
e(BARRIER)
otok_col = add("%v_tok", "%c16")
els = [op("o", f"view.load %yz_view[{add('%row4', const(i))}, {otok_col}] : {YZ} -> f32") for i in range(4)]
tok = add("%chunk", "%v_tok")
e(f"%olive = index.cmp ult, {tok}, %end : index")
e("scf.if %olive {")
IND[0] = 8
e(f"%otok = index.assume {tok} [lt({tok}, %end)] : index")
o4 = op("o4", f"vector.from_elements {', '.join(els)} : {F4}")
ob = op("ob", f"vector.fptrunc {o4} : {F4} to {B4}")
e(f"vector.store {ob}, %output_view[%otok, %v_local] : {B4}, view<[%capacity]x4096xbf16>")
IND[0] = 6
e("}")
e(f"scf.yield {', '.join(NEWS + NEXT)} : {rets}")
IND[0] = 4
e("}")
e("%publish = func.call @flash_next_span_publishes(%verification, %span, %span_index) : (index, buffer, index) -> (i1)")
e("scf.if %publish {")
IND[0] = 6
for m in range(NT):
    nax_store(f"%fin{m}", 16, "%write_state", S128, "%state_row", add("%sg_key", const(32 * m)), 2)
IND[0] = 4
e("}")
EPILOGUE = """    %next_span = index.add %span_index, %span_stride : index
    %has_next = index.cmp ult, %next_span, %span_count : index
    scf.if %has_next {
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    }
  }
  kernel.return
}"""
consts = "\n".join(f"  %c{v} = index.constant {v} : index" for v in sorted(CONSTS))
text = PROLOGUE.replace("@CONSTS@", consts) + "\n" + "\n".join(L) + "\n" + EPILOGUE + "\n"
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(text)
print(f"wrote {OUT} ({len(text.splitlines())} lines)")
