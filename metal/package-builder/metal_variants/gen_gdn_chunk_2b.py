"""Writes metal_variants/kernel/gdn_chunk_2b.loom: the 16-token chunked gated-delta
prefill recurrence of gen_gdn_chunk_tf32.py (@gdn_recur_window_ck16t) with two
workgroup barriers per chunk in place of six and every matrix product on the
neural accelerators (make_pkg_metal.py --metal-gdn-chunked-2b, apple10 only).

usage: python3 gen_gdn_chunk_2b.py [--fetch=b2|p1|p3] [--split=z|n] [--s=2|1] [--w=2|1] [OUT]
  --fetch  when a chunk's device loads are issued: p1 (default, before the state
           products of the chunk before it), b2 (after them), p3 (before the state
           update of the chunk before that). Non-default choices rename the kernel.
  --s --w  TF32 pieces of S in S K^T, S Q^T and of W in the state update. 1 is the
           high piece alone; it fails the accuracy gate and is for the
           harness's timing only.

Helpers, the launch contract, the math and the two-piece split are those of
gen_gdn_chunk_tf32.py. What is different:

  Barriers. The triangular factors T and P depend on keys, queries and gates only,
  not on the state, and the stage of chunk n+1 is written while the U, O products
  of chunk n run, so that one barrier serves both:
    P1  S K^T, S Q^T, every SIMD group its key half; upper half to threadgroup
        memory. Before its share SIMD group 4 makes K K^T, A and T, and SIMD group
        5 makes K Q^T and P
    B   P2  groups 0-3: Y, Z, U, O, O to the device, W to threadgroup memory.
            Groups 4-7: the stage of chunk n+1; group 4 its gates
    B   P3  state update, running into P1 of chunk n+1
  Readers and writers per buffer; p is chunk n's copy of what has two:
    K, V, gates   copy p: written in P2(n-1), read in P1(n), P2(n) and P3(n), written
                  again in P2(n+1). P2(n) writes the other copy.
    [K^T|Q^T]     read in P1(n), written in P2(n), read in P1(n+1)
    T^T, P^T      written in P1(n), read in P2(n)
    YZ            16 rows per pair of groups g, g+4. Group g+4 writes them in P1(n);
                  g reads and then writes them in P2(n) (g keeps W in registers); g+4
                  reads W in P3(n) and writes them again in P1(n+1), with no workgroup
                  barrier but a SIMD-group one after its reads, since no other group
                  touches them in between.
  U = T Y and O = Z + P U are TF32 x TF32, all four products of the pieces (two
  16x16x32 operations each; Metal has no 16x16x16 one for register operands).
  A^T is kept in place of A (K K^T is symmetric), so the solve takes four rows a turn.
  x is its own high TF32 piece (--split=z, the default): the hardware drops the low 13
  bits anyway. --split=n rounds it to nearest, as @gdn_recur_window_ck16t does.
  Alpha, beta and the norms are loaded by the 16 threads that use them, not by 256.

Data reuse policy (agent-driven-kernel-development.md:108-140), one workgroup; per
launch 64 workgroups x 256 chunks at 4096 tokens:
  S       device read once and written once per span; in registers between.
  K, Q    each BF16 element is read from the device once per workgroup, as before.
  V       read once. Output written once.
  W, hi, lo, T, P: never leave the workgroup.
  Traversal as before: heads x, value tiles y; a K/Q panel has 4 reading workgroups.
  Read-ahead (tune-loop-schedules.md:107): a chunk's device loads are issued one
  phase of 16 tensor operations and a barrier before they are stored.
Threadgroup memory 31,872 B: K 2 x 4096, [K^T|Q^T] 8192, V 2 x 2048, YZ 8192,
T^T and P^T 2048, gates 2 x 576. No private arrays.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
OPT = {"fetch": "p1", "split": "z", "s": "2", "w": "2"}
_args = sys.argv[1:]
while _args and _args[0].startswith("--"):
    key, val = _args.pop(0)[2:].split("=")
    assert key in OPT
    OPT[key] = val
assert OPT["fetch"] in ("b2", "p1", "p3") and OPT["split"] in "nz" and OPT["s"] in "12" and OPT["w"] in "12"
_out = pathlib.Path(_args[0]) if _args else HERE / "kernel" / "gdn_chunk_2b.loom"
DEFAULT = OPT == {"fetch": "p1", "split": "z", "s": "2", "w": "2"}
assert DEFAULT or _args, "a non-default kernel needs OUT"

# The helpers and the prologue of @gdn_recur_window_ck16t.
_src = (HERE / "gen_gdn_chunk_tf32.py").read_text()
assert _src.count("\n# State at span begin") == 1
sys.argv = sys.argv[:1]
exec(compile(_src.split("\n# State at span begin")[0], "gen_gdn_chunk_tf32.py", "exec"))
OUT = _out
OLD = NAME
NAME = "gdn_recur_window_ck16b" + ("_n" if OPT["split"] == "n" else "") + ("" if OPT["fetch"] == "p1" else "_" + OPT["fetch"]) + \
    ("_s1" if OPT["s"] == "1" else "") + ("_w1" if OPT["w"] == "1" else "")
NEWTARGET = NAME.replace("gdn_recur_window_ck16b", "gdn_chunk_2b_metal")
CONSTS.update(range(16))
KN, VS, GATE = "view<32x128xbf16>", "view<32x64xbf16>", "view<18x16xf32>"
OUTV = "view<[%capacity]x4096xbf16>"

if OPT["split"] == "z":
    def split(x, n):
        """The two TF32 pieces of F32 vector x, as encodings. x is its own high piece:
        the tensor operation drops the low 13 bits. lo = x - (x with them cleared)."""
        f, i = f"vector<{n}xf32>", f"vector<{n}xi32>"
        u = op("u", f"vector.bitcast {x} : {f} to {i}")
        hi = op("hi", f"vector.andi {u}, %mask{n} : {i}")
        hif = op("hif", f"vector.bitcast {hi} : {i} to {f}")
        lof = op("lof", f"vector.subf {x}, {hif} : {f}")
        return u, op("lo", f"vector.bitcast {lof} : {f} to {i}")


def sub(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old, new)


P = PROLOGUE.replace(f"@{OLD}", f"@{NAME}").replace(f"@{TARGET}", f"@{NEWTARGET}")
P = P[P.index("config.decl @flash_next.token_count"):]
P = sub(P, "%kn_bytes = index.constant 4096", "%kn_bytes = index.constant 8192")
P = sub(P, "%v_bytes = index.constant 2048", "%v_bytes = index.constant 4096")
P = sub(P, "%mat_bytes = index.constant 3072", "%mat_bytes = index.constant 2048")
P = sub(P, "%gate_bytes = index.constant 576", "%gate_bytes = index.constant 1152")
P = sub(P, "  %head = kernel.workgroup.id<x>", "  %tf32w = encoding.define #encoding.operand<element_format=tf32, payload_elements=16, payload_registers=16> : encoding<schema>\n  %head = kernel.workgroup.id<x>")
P = sub(P, "view<16x128xbf16>", KN)
P = sub(P, "view<16x64xbf16>", VS)
P = sub(P, "view<9x16xf32>", GATE)
for line in ("  %t_origin = index.constant 2048 : offset\n", f"  %t_view = buffer.view %mat_stage[%t_origin] : buffer -> {T16}\n",
             f"  %tt_view = buffer.view %mat_stage[%t_origin] : buffer -> {T16T}\n", "  %solve_row = index.madd %key_half, %c8, %sg_row : index\n"):
    P = sub(P, line, "")
a, b = P.index("  // Device load tiles"), P.index("  // This lane's rows (r_nax")
P = P[:a] + """  // Device loads, SIMD groups 4-7: K and Q of 4 tokens x 4 keys, V of 2 tokens x 4
  // value rows; the 16 gate threads alpha, beta and the norms of one token.
  %tile_id = index.rem %thread, %c128 : index
  %tile_group = index.div %tile_id, %c32 : index
  %tile_tok = index.mul %tile_group, %c4 : index
  %key_group = index.rem %thread, %c32 : index
  %key4 = index.mul %key_group, %c4 : index
  %q_col = index.madd %key_head, %c128, %key4 : index
  %k_col = index.add %q_col, %key_origin : index
  %v_tok = index.div %tile_id, %c16 : index
  %g_tok = index.rem %thread, %c16 : index
  %row4 = index.mul %g_tok, %c4 : index
  %tile_row = index.mul %tile, %c64 : index
  %head_row = index.mul %head, %c128 : index
  %value_base = index.add %head_row, %tile_row : index
  %v_local = index.add %value_base, %row4 : index
  %v_col = index.add %value_origin, %v_local : index

""" + P[b:]
P = sub(P, "  %sg_is0 = index.cmp eq, %sg, %c0 : index\n  %sg_is1 = index.cmp eq, %sg, %c1 : index\n",
        "  %sg_is5 = index.cmp eq, %sg, %c5 : index\n  %upper = index.cmp uge, %sg, %c4 : index\n"
        "  %low_lane = index.cmp ult, %lane, %c16 : index\n")
P = sub(P, "  %sg_is4 = index.cmp eq, %sg, %c4 : index\n",
        "  %sg_is4 = index.cmp eq, %sg, %c4 : index\n  %gate_thread = scalar.andi %sg_is4, %low_lane : i1\n"
        "  %out_half = index.div %lane, %c16 : index\n  %out_row0 = index.mul %out_half, %c4 : index\n  %out_row1 = index.add %out_row0, %c8 : index\n")
P = """// Chunked (16-token block) gated-delta recurrence for prefill, Metal: every matrix
// product on the neural accelerators, two workgroup barriers per chunk. Written by
// metal_variants/gen_gdn_chunk_2b.py (phases, hazards, reuse policy and threadgroup
// layout documented there); do not edit by hand. Opt-in through make_pkg_metal.py
// --metal-gdn-chunked-2b; the shipped kernels stay in the package unchanged.

""" + P


def begin_if(cond, results="", types=""):
    e(f"{results} = scf.if {cond} -> ({types}) {{" if results else f"scf.if {cond} {{")
    IND[0] += 2


def other():
    IND[0] -= 2
    e("} else {")
    IND[0] += 2


def end():
    IND[0] -= 2
    e("}")


I16 = "vector<16xi32>"


def tcat(x, y):
    return op("cc", f"vector.concat<0> {x}, {y} : {I8}, {I8} -> {I16}")


def product(x, y, acc):
    """16x16 F32 += x y for F32 x, y as two pieces each: [xh xl] [yh yh]^T, then
    [xh xl] [yl yl]^T, 16x16x32 tensor operations."""
    using = " using {schema = %tf32w : encoding<schema>}"
    (xh, xl), ys = split(x, 8), split(y, 8)
    a = op("fl", f"vector.fragment<lhs> {tcat(xh, xl)} shape [%c16, %c32]{using} : {I16}")
    for p in ys:
        b = op("fr", f"vector.fragment<rhs> {tcat(p, p)} shape [%c32, %c16]{using} : {I16}")
        c = op("fi", f"vector.fragment<init> {acc} shape [%c16, %c16] : {F8}")
        acc = op("mm", f"vector.mma {a}, {b}, {c} : {I16}, {I16}, {F8}")
    return acc


HELD = [B4] * 10 + ["f32"] * 4


def fetch(base):
    """Device loads of the chunk at base (groups 4-7); tokens past the span end read
    as zero."""
    def live(tok):
        ok = op("lv", f"index.cmp ult, {tok}, %end : index")
        return ok, op("tk", f"scf.select {ok}, {tok}, %c0 : index")

    res = [new("h") for _ in HELD]
    begin_if("%upper", ", ".join(res[:10]), ", ".join(HELD[:10]))
    out = []
    toks = [live(add(add(base, "%tile_tok"), const(i))) for i in range(4)]
    vtoks = [live(add(add(base, "%v_tok"), const(8 * i))) for i in range(2)]
    for col, rows in (("%k_col", toks), ("%q_col", toks), ("%v_col", vtoks)):
        for ok, tok in rows:
            x = vload("%qkv_view", QKV, tok, col, B4)
            out.append(op("sel", f"scf.select {ok}, {x}, %zero4 : {B4}"))
    e(f"scf.yield {', '.join(out)} : {', '.join(HELD[:10])}")
    other()
    e(f"scf.yield {', '.join(['%zero4'] * 10)} : {', '.join(HELD[:10])}")
    end()
    begin_if("%gate_thread", ", ".join(res[10:]), ", ".join(HELD[10:]))
    ok, tok = live(add(base, "%g_tok"))
    out = [op("sc", f"view.load {view}[{tok}, {col}] : {CAP32} -> f32") for view, col in
           (("%norm_view", "%key_head"), ("%norm_view", "%key_norm_index"), ("%alpha_view", "%head"), ("%beta_view", "%head"))]
    e(f"scf.yield {', '.join(out)} : {', '.join(HELD[10:])}")
    other()
    e(f"scf.yield %f0, %f0, %f0, %f0 : {', '.join(HELD[10:])}")
    end()
    return res


def gate_at(base, which):
    return op("gi", f"index.add {base}, %c{which} : index")


def stage(F, base, kofs, gofs):
    """Held device loads of the chunk at base to threadgroup memory copy (kofs, gofs)."""
    begin_if("%upper")
    for i in range(4):
        e(f"vector.store {F[i]}, %kn_view[{add(add(kofs, '%tile_tok'), const(i))}, %key4] : {B4}, {KN}")
    for q in range(2):
        for j in range(4):
            elems = [op("x", f"vector.extract {r}[{j}] : {B4} -> bf16") for r in F[4 * q:4 * q + 4]]
            t = op("tr", f"vector.from_elements {', '.join(elems)} : {B4}")
            e(f"vector.store {t}, %kqt_view[{add('%key4', const(j))}, {add('%tile_tok', const(16 * q))}] : {B4}, {KQT}")
    for i in range(2):
        e(f"vector.store {F[8 + i]}, %v_view[{add(add(kofs, '%v_tok'), const(8 * i))}, %row4] : {B4}, {VS}")
    end()
    s = SEQ[0] = SEQ[0] + 1
    ix = {k: None for k in (LOGD, GT, KINV, QSC, G, XS, ZS, WS, EG)}
    begin_if("%sg_is4")
    for k in ix:
        ix[k] = gate_at(gofs, k)
    begin_if("%low_lane")
    for line in f"""%tG{s} = index.add {base}, %g_tok : index
%liveG{s} = index.cmp ult, %tG{s}, %end : index
%biased{s} = scalar.addf {F[12]}, %stored_bias : f32
%positive{s} = scalar.softplusf<afn> %biased{s} : f32
%log_decay0{s} = scalar.mulf %positive{s}, %stored_a : f32
%log_decay{s} = scf.select %liveG{s}, %log_decay0{s}, %f0 : f32
%neg_beta{s} = scalar.negf {F[13]} : f32
%beta_exp{s} = scalar.expf<afn> %neg_beta{s} : f32
%denom{s} = scalar.addf %f1, %beta_exp{s} : f32
%gate0{s} = scalar.divf %f1, %denom{s} : f32
%gate{s} = scf.select %liveG{s}, %gate0{s}, %f0 : f32
%qscale{s} = scalar.mulf {F[10]}, %query_factor : f32
view.store %log_decay{s}, %gate_view[{ix[LOGD]}, %g_tok] : f32, {GATE}
view.store %gate{s}, %gate_view[{ix[GT]}, %g_tok] : f32, {GATE}
view.store {F[11]}, %gate_view[{ix[KINV]}, %g_tok] : f32, {GATE}
view.store %qscale{s}, %gate_view[{ix[QSC]}, %g_tok] : f32, {GATE}""".splitlines():
        e(line)
    end()
    e(SG_BARRIER)
    begin_if("%low_lane")
    for line in f"""%g_all{s}, %g_sum{s} = scf.for %m{s} = [%c0 to %c16 step %c1](%run{s} = %f0 : f32, %at{s} = %f0 : f32) -> (f32, f32) unroll {{
  %x{s} = view.load %gate_view[{ix[LOGD]}, %m{s}] : {GATE} -> f32
  %run2{s} = scalar.addf %run{s}, %x{s} : f32
  %hit{s} = index.cmp eq, %m{s}, %g_tok : index
  %at2{s} = scf.select %hit{s}, %run2{s}, %at{s} : f32
  scf.yield %run2{s}, %at2{s} : f32, f32
}}
%eg{s} = func.call @flash_next_gdn_decay(%g_sum{s}) : (f32) -> (f32)
%rest{s} = scalar.subf %g_all{s}, %g_sum{s} : f32
%egl{s} = func.call @flash_next_gdn_decay(%rest{s}) : (f32) -> (f32)
%xs{s} = scalar.mulf {F[11]}, %eg{s} : f32
%zs{s} = scalar.mulf %qsc2{s}, %eg{s} : f32
%ws{s} = scalar.mulf %egl{s}, {F[11]} : f32
view.store %g_sum{s}, %gate_view[{ix[G]}, %g_tok] : f32, {GATE}
view.store %xs{s}, %gate_view[{ix[XS]}, %g_tok] : f32, {GATE}
view.store %zs{s}, %gate_view[{ix[ZS]}, %g_tok] : f32, {GATE}
view.store %ws{s}, %gate_view[{ix[WS]}, %g_tok] : f32, {GATE}
view.store %eg{s}, %gate_view[{ix[EG]}, %g_tok] : f32, {GATE}""".replace(
            f"%xs{s} = ", f"%qsc2{s} = scalar.mulf {F[10]}, %query_factor : f32\n%xs{s} = ").splitlines():
        e(line)
    end()
    end()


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
e("// The first chunk's stage, copy 0.")
F0 = fetch("%begin")
first_held = fetch(op("b1", "index.add %begin, %c16 : index")) if OPT["fetch"] == "p3" else []
stage(F0, "%begin", "%c0", "%c0")
e(BARRIER)
iters = [(f"%s{m}", f"%init{m}", F16) for m in range(NT)] + [(f"%held{i}", v, t) for i, (v, t) in enumerate(zip(first_held, HELD))]
rets = ", ".join(t for _, _, t in iters)
finals = ", ".join([f"%fin{m}" for m in range(NT)] + [f"%_f{i}" for i in range(len(iters) - NT)])
e(f"{finals} = scf.for %chunk = [%begin to %end step %c16]({', '.join(f'{n} = {v} : {t}' for n, v, t in iters)}) -> ({rets}) {{")
IND[0] = 6
for line in """%done = index.sub %chunk, %begin : index
%number = index.div %done, %c16 : index
%parity = index.rem %number, %c2 : index
%parity2 = index.sub %c1, %parity : index
%kofs = index.mul %parity, %c16 : index
%kofs2 = index.mul %parity2, %c16 : index
%gofs = index.mul %parity, %c9 : index
%gofs2 = index.mul %parity2, %c9 : index
%next = index.add %chunk, %c16 : index""".splitlines():
    e(line)

# ---- P1 ----
if OPT["fetch"] == "p1":
    e("// Read ahead: issue the next chunk's device loads before the state products.")
    HOLD = fetch("%next")


def small_product(col):
    acc = "%zero8"
    for j in range(4):
        lhs = nax("%kn_view", KN, "bf16", "%kofs", const(32 * j), 2)
        rhs = cat([nax("%kqt_view", KQT, "bf16", const(32 * j + 16 * b), const(col), 1) for b in range(2)], "bf16", 8)
        acc = mma(lhs, B16, rhs, acc, 16, 32)
    return acc


def gates(which, at, ty):
    ix = gate_at("%gofs", which)
    return op("g", f"view.load %gate_view[{ix}, {at}] : {GATE} -> f32") if ty == "f32" else vload("%gate_view", GATE, ix, at, F4)


def decays(gi, gm, keep, half):
    """Four decays e^(g_i - g_m) over i; keep[e] false gives 0 in their place."""
    out = []
    for k in range(4):
        x = op("x", f"vector.extract {gi}[{k}] : {F4} -> f32")
        d = op("d", f"scalar.subf {x}, {gm} : f32")
        d = op("d", f"scf.select {keep[k]}, {d}, %f0 : f32")
        y = op("gam", f"func.call @flash_next_gdn_decay({d}) : (f32) -> (f32)")
        out.append(op("gam", f"scf.select {keep[k]}, {y}, %f0 : f32"))
    return op("gv", f"vector.from_elements {', '.join(out)} : {F4}")


cols = [add("%c_nax", const(k)) for k in range(4)]
e("// K K^T, A^T (negated; row m, column i > m), then T^T = ((I + A)^-1 diag(gate))^T.")
begin_if("%sg_is4")
acc4 = small_product(0)
gi, ki, bi = (gates(w, "%c_nax", F4) for w in (G, KINV, GT))
for half, rn in enumerate(("%r_nax", "%r_nax8")):
    gm, km = gates(G, rn, "f32"), gates(KINV, rn, "f32")
    keep = [op("k", f"index.cmp ult, {rn}, {c} : index") for c in cols]
    gam = decays(gi, gm, keep, half)
    kms = op("km", f"vector.splat {km} : {F4}")
    v = op("kk", f"vector.slice {acc4}[{4 * half}] : {F8} -> {F4}")
    v = op("a", f"vector.mulf {v}, {kms} : {F4}")
    v = op("a", f"vector.mulf {v}, {bi} : {F4}")
    c = op("a", f"vector.mulf {ki}, {gam} : {F4}")
    v = op("a", f"vector.mulf {v}, {c} : {F4}")
    v = op("a", f"vector.negf {v} : {F4}")
    e(f"vector.store {v}, %mat_view[{rn}, %c_nax] : {F4}, {MAT}")
e(SG_BARRIER)
bj = gates(GT, "%g_tok", "f32")
col = []
for b in range(4):
    el = []
    for k in range(4):
        hit = op("is", f"index.cmp eq, %g_tok, {const(4 * b + k)} : index")
        el.append(op("t", f"scf.select {hit}, {bj}, %f0 : f32"))
    col.append(op("t", f"vector.from_elements {', '.join(el)} : {F4}"))
# Four rows per turn; the blocks rotate, so the turns are alike. A^T is zero below
# and on the diagonal, so the finished blocks that a turn passes through are kept.
turn = [new("ct") for _ in range(4)]
args4 = ", ".join(f"{t} = {c} : {F4}" for t, c in zip(turn, col))
col = [new("tc") for _ in range(4)]
e(f"{', '.join(col)} = scf.for %quarter = [%c0 to %c4 step %c1]({args4}) -> ({', '.join([F4] * 4)}) {{")
IND[0] += 2
first = op("m0", "index.mul %quarter, %c4 : index")
at4 = [first] + [op("m4", f"index.rem {add(first, const(4 * b))}, %c16 : index") for b in range(1, 4)]
for k in range(4):
    x = op("tm", f"vector.extract {turn[0]}[{k}] : {F4} -> f32")
    x = op("tm", f"vector.splat {x} : {F4}")
    row = add(first, const(k))
    for b in range(4):
        at = vload("%mat_view", MAT, row, at4[b], F4)
        turn[b] = op("t", f"vector.fmaf {at}, {x}, {turn[b]} : {F4}")
e(f"scf.yield {', '.join(turn[1:] + turn[:1])} : {', '.join([F4] * 4)}")
end()
e(SG_BARRIER)
begin_if("%low_lane")
for b in range(4):
    e(f"vector.store {col[b]}, %mat_view[%g_tok, {const(4 * b)}] : {F4}, {MAT}")
end()
end()
e("// K Q^T, P^T (row i of K, column j >= i of Q).")
begin_if("%sg_is5")
acc5 = small_product(16)
gj, qj = gates(G, "%c_nax", F4), gates(QSC, "%c_nax", F4)
pcol = add("%c_nax", "%c16")
for half, rn in enumerate(("%r_nax", "%r_nax8")):
    gm, km = gates(G, rn, "f32"), gates(KINV, rn, "f32")
    keep = [op("k", f"index.cmp ule, {rn}, {c} : index") for c in cols]
    gam = decays(gj, gm, keep, half)
    kms = op("km", f"vector.splat {km} : {F4}")
    v = op("kq", f"vector.slice {acc5}[{4 * half}] : {F8} -> {F4}")
    v = op("p", f"vector.mulf {v}, {qj} : {F4}")
    c = op("p", f"vector.mulf {kms}, {gam} : {F4}")
    v = op("p", f"vector.mulf {v}, {c} : {F4}")
    e(f"vector.store {v}, %mat_view[{rn}, {pcol}] : {F4}, {MAT}")
end()
e("// This SIMD group's key half of [S K^T | S Q^T].")
acc = "%zero16"
for j in range(4):
    rhs = nax("%kqt_view", KQT, "bf16", add("%sg_key", const(16 * j)), "%c0", 2)
    block = op("sb", f"vector.slice %s{j // 2}[{8 * (j % 2)}] : {F16} -> {F8}")
    for piece in split(block, 8)[:int(OPT["s"])]:
        acc = mma(piece, I8, rhs, acc, 32, 16)
begin_if("%upper")
nax_store(acc, 16, "%yz_view", YZ, "%sg_row", "%c0", 2)
end()
if OPT["fetch"] == "b2":
    e("// Read ahead: issue the next chunk's device loads.")
    HOLD = fetch("%next")
elif OPT["fetch"] == "p3":
    HOLD = [n for n, _, _ in iters[NT:]]
e(BARRIER)

# ---- P2 ----
e("// Groups 0-3: Y = V - scaled X, scaled Z, U = T Y, O = Z + P U, all value rows x")
e("// tokens; W = scaled U to threadgroup memory and the outputs to the device.")
eg_last = gates(EG, "%c15", "f32")
w_low = new("wl")
begin_if("%lower", w_low, F8)
hi = nax("%yz_view", YZ, "f32", "%sg_row", "%c0", 2)
xz = op("xz", f"vector.addf {acc}, {hi} : {F16}")
val = []
for mat, scale in ((0, XS), (1, ZS)):
    sc = gates(scale, "%c_nax", F4)
    for half, rn in enumerate(("%r_nax", "%r_nax8")):
        part = op("xz", f"vector.slice {xz}[{8 * mat + 4 * half}] : {F16} -> {F4}")
        x = op("xz", f"vector.mulf {part}, {sc} : {F4}")
        if mat == 0:
            vs = []
            for j in range(4):
                vb = op("v", f"view.load %v_view[{add('%kofs', cols[j])}, {add('%sg_row', rn)}] : {VS} -> bf16")
                vs.append(op("v", f"scalar.extf {vb} : bf16 to f32"))
            v4 = op("v4", f"vector.from_elements {', '.join(vs)} : {F4}")
            x = op("y", f"vector.subf {v4}, {x} : {F4}")
        val.append(x)
y, z = cat(val[:2], "f32"), cat(val[2:], "f32")
u = product(y, nax("%mat_view", MAT, "f32", "%c0", "%c0", 1), "%zero8")
o = product(u, nax("%mat_view", MAT, "f32", "%c0", "%c16", 1), z)
ws = gates(WS, "%c_nax", F4)
w = cat([op("w", f"vector.mulf {op('u', f'vector.slice {u}[{4 * h}] : {F8} -> {F4}')}, {ws} : {F4}") for h in range(2)], "f32")
e("// This group's reads of its YZ rows are done.")
e(SG_BARRIER)
nax_store(w, 8, "%yz_view", YZ, "%sg_row", "%c0", 1)
nax_store(o, 8, "%yz_view", YZ, "%sg_row", "%c16", 1)
e(SG_BARRIER)
otok = add("%chunk", "%g_tok")
ocol = add("%g_tok", "%c16")
olive = op("ol", f"index.cmp ult, {otok}, %end : index")
begin_if(olive)
e(f"%otok = index.assume {otok} [lt({otok}, %end)] : index")
for r in ("%out_row0", "%out_row1"):
    at = add("%sg_row", r)
    els = [op("o", f"view.load %yz_view[{add(at, const(i))}, {ocol}] : {YZ} -> f32") for i in range(4)]
    ob = op("ob", f"vector.fptrunc {op('o4', f'vector.from_elements {chr(44).join(els)} : {F4}')} : {F4} to {B4}")
    e(f"vector.store {ob}, %output_view[%otok, {add('%value_base', at)}] : {B4}, {OUTV}")
end()
e(f"scf.yield {w} : {F8}")
other()
e(f"scf.yield %zero8 : {F8}")
end()
e("// Groups 4-7: the next chunk's stage, the other copy.")
stage(HOLD, "%next", "%kofs2", "%gofs2")
e(BARRIER)

# ---- P3 ----
NEXT = []
if OPT["fetch"] == "p3":
    e("// Read ahead: issue the device loads of the chunk after the next.")
    NEXT = fetch(op("b2", "index.add %next, %c16 : index"))
e("// S = e^g_15 S + W^T K.")
w3 = new("w3")
begin_if("%upper", w3, F8)
wu = nax("%yz_view", YZ, "f32", "%sg_row", "%c0", 1)
e("// The next chunk's P1 writes these rows.")
e(SG_BARRIER)
e(f"scf.yield {wu} : {F8}")
other()
e(f"scf.yield {w_low} : {F8}")
end()
egs = op("egs", f"vector.splat {eg_last} : {F16}")
pieces = split(w3, 8)[:int(OPT["w"])]
NEWS = []
for m in range(NT):
    run = op("sd", f"vector.mulf %s{m}, {egs} : {F16}")
    rhs = nax("%kn_view", KN, "bf16", "%kofs", add("%sg_key", const(32 * m)), 2)
    for piece in pieces:
        run = mma(piece, I8, rhs, run, 32, 16)
    NEWS.append(run)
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
text = P.replace("@CONSTS@", consts) + "\n" + "\n".join(L) + "\n" + EPILOGUE + "\n"
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(text)
print(f"wrote {OUT} ({len(text.splitlines())} lines)")
