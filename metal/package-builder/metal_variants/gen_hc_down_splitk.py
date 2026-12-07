"""Writes metal_variants/kernel/hc_down_splitk.loom: split-K row-dot providers
of the decode hyper-connection down projection (@hc_down_m1_rowdot), wired
by metal_hc_down_splitk.py (make_pkg_metal.py --metal-hc-down-splitk*).

usage: gen_hc_down_splitk.py [OUT_FILE]

One kernel serves the one-row decode (dot_packet 2) and the four-row MTP
verify (dot_packet 3), so a row's result does not depend on how many rows are
live. Providers keep the launch contract of @hc_down_m1_rowdot (arguments,
outputs, epilogue); only the kernel symbol changes at its two launch sites.

  @hcdsk_r<R>s<S>   R output rows per workgroup, S SIMD groups per row

Contraction. Output row n (n < rank: low-rank row n of the down weight;
rank <= n < rank + 4: injection row n - rank) is owned by S SIMD groups of
one workgroup. SIMD group s, lane l takes the Q8_0 blocks
(j * S + s) * 32 + l for j < U = K / 32 / (32 * S) (one block at K = 8192,
S = 8), then any blocks past U * 32 * S in steps of 32 * S (none at
K = 8192). Its code and scale loads are issued once, before the token loop,
and reused for every live token. Per token the lane term of a block is
@flash_next_q8_raw_term (codes exact in BF16, BF16 activations, pairwise dot,
F32 block scale), its terms are added in ascending j from the first one, the
SIMD group sums its lanes (subgroup reduce), and the S group sums are added
in workgroup memory in the fixed order 0, 1, ..., S-1. Then the epilogue of
@hc_down_m1_rowdot: low-rank BF16(s/4 * sigmoid(s/4)), injection F32
2 * sigmoid(s/4).

Live tokens are processed in rounds of four: each round stores the group sums
of up to four tokens, one barrier, R * 4 threads finish (row, token) cells,
one barrier. The live count only sets the number of rounds and of tokens per
round; the operation chain of one (row, token) output never depends on it,
nor on the token capacity, nor on the other rows. Results differ from
@hc_down_m1_rowdot in summation order only (a lane there adds 8 blocks
l, l+32, ... before one subgroup reduce).

Why: @hc_down_m1_rowdot runs each token as 8 dependent 1088-byte loads per
SIMD group (33 workgroups x 8 groups), serially per token. Here one round
trip per SIMD group carries the whole 2.26 MB matrix (8 x the SIMD groups,
1 block each), and extra tokens add activation loads, not weight round trips.
"""
import pathlib
import sys

OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else \
    pathlib.Path(__file__).resolve().parent / "kernel" / "hc_down_splitk.loom"

# (R rows per workgroup, S SIMD groups per row). Every S8 configuration has
# the same per-output operation chain, so they are bitwise equal to each other.
CFGS = [(4, 8), (2, 8), (1, 8), (8, 4)]
C = 4          # tokens per reduction round
K_DESIGN = 8192  # U is fixed for this K; other K stay correct (guard + tail loop)


def tag(r, s):
    return f"r{r}s{s}"


def kernel(r, s):
    u = max(1, K_DESIGN // 32 // (32 * s))
    t = tag(r, s)
    inj_wgs = (4 + r - 1) // r
    L = []
    a = L.append
    a(f"// Launch contract of @hc_down_m1_rowdot: rank/{r} workgroups of {r} rows x {s} SIMD groups for the")
    a(f"// low-rank rows, {inj_wgs} more for the four injection rows.")
    a(f"kernel.def target(@hcdsk_metal) @hcdsk_{t}(%active_rows: index) {{")
    a("  %c0 = index.constant 0 : index")
    a("  %c1 = index.constant 1 : index")
    a(f"  %cr = index.constant {r} : index")
    a("  %rank = config.get @flash_next.hc_rank : index")
    a("  %proj = index.div %rank, %cr : index")
    a(f"  %inj = index.constant {inj_wgs} : index")
    a("  %tot = index.add %proj, %inj : index")
    a("  %live = index.cmp ugt, %active_rows, %c0 : index")
    a("  %groups = scf.select %live, %tot, %c0 : index")
    a(f"  %thr = index.constant {32 * r * s} : index")
    a("  kernel.launch.config workgroups(%groups, %c1, %c1) workgroup_size(%thr, %c1, %c1) : index")
    a("} launch(%span_arg: buffer, %normalized_arg: buffer, %down_weight_arg: buffer, %injection_weight_arg: buffer, "
      "%lowrank_arg: buffer, %injection_arg: buffer) {")
    B = []
    b = B.append
    b("%span, %normalized, %down_weight, %injection_weight, %lowrank, %injection = buffer.assume.noalias %span_arg, "
      "%normalized_arg, %down_weight_arg, %injection_weight_arg, %lowrank_arg, %injection_arg : buffer, buffer, buffer, "
      "buffer, buffer, buffer")
    b("%cap = config.get @flash_next.token_count : index")
    b("%hidden = config.get @flash_next.hidden : index")
    b("%rank = config.get @flash_next.hc_rank : index")
    b("%c0 = index.constant 0 : index")
    b("%c1 = index.constant 1 : index")
    b("%c3 = index.constant 3 : index")
    b("%c4 = index.constant 4 : index")
    b("%c32 = index.constant 32 : index")
    b(f"%cs = index.constant {s} : index")
    b(f"%cr = index.constant {r} : index")
    b(f"%cc = index.constant {C} : index")
    b(f"%cstride = index.constant {32 * s} : index")
    b("%o0 = index.constant 0 : offset")
    b("%elem_bytes = index.constant 2 : offset")
    b("%block_bytes = index.constant 34 : offset")
    b("%zero = scalar.constant 0.0 : f32")
    b("%width = index.mul %hidden, %c4 : index")
    b("%blocks = index.div %width, %c32 : index")
    b("%last_block = index.sub %blocks, %c1 : index")
    b("%wg = kernel.workgroup.id<x> : index")
    b("%wave0 = kernel.subgroup.id : index")
    b(f"%wave = index.assume %wave0 [range(%wave0, 0, {r * s - 1})] : index")
    b("%lane0 = kernel.subgroup.lane.id : index")
    b("%lane = index.assume %lane0 [range(%lane0, 0, 31)] : index")
    b("%wi = kernel.workitem.id<x> : index")
    b("%wrow_l = index.div %wave, %cs : index")
    b("%slice = index.rem %wave, %cs : index")
    b("%row = index.madd %wg, %cr, %wrow_l : index")
    b("%is_proj = index.cmp ult, %row, %rank : index")
    b("%inj_raw = index.sub %row, %rank : index")
    b("%inj_c = index.min %inj_raw, %c3 : index")
    b("%wrow = scf.select %is_proj, %row, %inj_c : index")
    b("%wbuf = scf.select %is_proj, %down_weight, %injection_weight : buffer")
    b("%row_bytes = index.scale %blocks, %block_bytes : index, offset -> offset")
    b("%worigin = index.scale %wrow, %row_bytes : index, offset -> offset")
    # This SIMD group's blocks: loads issued before the live count is read.
    for j in range(u):
        b(f"%bj{j}_s = index.constant {j * s} : index")
        b(f"%bj{j}_g = index.add %bj{j}_s, %slice : index")
        b(f"%bj{j}_u = index.madd %bj{j}_g, %c32, %lane : index")
        b(f"%ok{j} = index.cmp ult, %bj{j}_u, %blocks : index")
        b(f"%bj{j} = index.min %bj{j}_u, %last_block : index")
        b(f"%raw{j}, %sc{j} = func.call @flash_next_q8_raw_block(%bj{j}, %worigin, %wbuf) : "
          "(index, offset, buffer) -> (vector<32xi8>, f32)")
    b(f"%tail_s = index.constant {u * s} : index")
    b("%tail_g = index.add %tail_s, %slice : index")
    b("%tail_first = index.madd %tail_g, %c32, %lane : index")
    b("%end = func.call @flash_next_token_count(%span, %cap) : (buffer, index) -> (index)")
    b(f"%red_b = index.constant {s * r * C * 4} : offset")
    b("%red = buffer.alloca<workgroup> align(16) %red_b : buffer")
    b("%has_work = index.cmp ugt, %end, %c0 : index")
    b("scf.if %has_work {")
    I = []
    i = I.append
    i(f"%rv = buffer.view %red[%o0] : buffer -> view<{s}x{r}x{C}xf32>")
    i("%input_row_bytes = index.scale %width, %elem_bytes : index, offset -> offset")
    i(f"%sl = index.assume %slice [range(%slice, 0, {s - 1})] : index")
    i(f"%rl = index.assume %wrow_l [range(%wrow_l, 0, {r - 1})] : index")
    i("%leader = index.cmp eq, %lane, %c0 : index")
    i(f"%cells = index.constant {r * C} : index")
    i("%is_cell = index.cmp ult, %wi, %cells : index")
    i("%cell_r0 = index.div %wi, %cc : index")
    i(f"%cell_r = index.assume %cell_r0 [range(%cell_r0, 0, {r - 1})] : index")
    i("%cell_t0 = index.rem %wi, %cc : index")
    i(f"%cell_t = index.assume %cell_t0 [range(%cell_t0, 0, {C - 1})] : index")
    i("%cell_row = index.madd %wg, %cr, %cell_r : index")
    i("%cell_proj = index.cmp ult, %cell_row, %rank : index")
    i("%cell_inj = index.sub %cell_row, %rank : index")
    i("%cell_inj_ok = index.cmp ult, %cell_inj, %c4 : index")
    i("%cell_ok = scalar.ori %cell_proj, %cell_inj_ok : i1")
    i("%cell_go = scalar.andi %is_cell, %cell_ok : i1")
    i("%lrv = buffer.view %lowrank[%o0] : buffer -> view<[%cap]x[%rank]xbf16>")
    i("%iov = buffer.view %injection[%o0] : buffer -> view<[%cap]x4xf32>")
    i("%quarter = scalar.constant 0.25 : f32")
    i("%one = scalar.constant 1.0 : f32")
    i("%two = scalar.constant 2.0 : f32")
    i(f"%end_p = index.add %end, %c3 : index")
    i("%rounds = index.div %end_p, %cc : index")
    i("scf.for %rnd = [%c0 to %rounds step %c1] {")
    R = []
    q = R.append
    q("%t0 = index.mul %rnd, %cc : index")
    q("%left = index.sub %end, %t0 : index")
    q("%in_round = index.min %left, %cc : index")
    q("scf.for %ti = [%c0 to %in_round step %c1] {")
    T = []
    p = T.append
    p("%tok = index.add %t0, %ti : index")
    p("%io = index.scale %tok, %input_row_bytes : index, offset -> offset")
    for j in range(u):
        p(f"%x{j} = func.call @flash_next_q8_input_block(%bj{j}, %io, %normalized) : (index, offset, buffer) -> (vector<32xbf16>)")
        p(f"%tm{j} = func.call pure @flash_next_q8_raw_term(%raw{j}, %sc{j}, %x{j}) : (vector<32xi8>, f32, vector<32xbf16>) -> (f32)")
        p(f"%v{j} = scf.select %ok{j}, %tm{j}, %zero : f32")
    prev = "%v0"
    for j in range(1, u):
        p(f"%h{j} = scalar.addf {prev}, %v{j} : f32")
        prev = f"%h{j}"
    p(f"%acc = scf.for %tb = [%tail_first to %blocks step %cstride](%ta = {prev} : f32) -> (f32) {{")
    p("  %traw, %tsc = func.call @flash_next_q8_raw_block(%tb, %worigin, %wbuf) : (index, offset, buffer) -> (vector<32xi8>, f32)")
    p("  %tx = func.call @flash_next_q8_input_block(%tb, %io, %normalized) : (index, offset, buffer) -> (vector<32xbf16>)")
    p("  %tt = func.call pure @flash_next_q8_raw_term(%traw, %tsc, %tx) : (vector<32xi8>, f32, vector<32xbf16>) -> (f32)")
    p("  %tn = scalar.addf %ta, %tt : f32")
    p("  scf.yield %tn : f32")
    p("}")
    p("%gsum = kernel.subgroup.reduce<addf> %acc : f32")
    p("scf.if %leader {")
    p(f"  %tq = index.assume %ti [range(%ti, 0, {C - 1})] : index")
    p(f"  view.store %gsum, %rv[%sl, %rl, %tq] : f32, view<{s}x{r}x{C}xf32>")
    p("}")
    R.extend("  " + l for l in T)
    q("}")
    q("kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    q("%ct = index.add %t0, %cell_t : index")
    q("%ct_live = index.cmp ult, %ct, %end : index")
    q("%do_cell = scalar.andi %cell_go, %ct_live : i1")
    q("scf.if %do_cell {")
    E = []
    e = E.append
    e(f"%p0 = view.load %rv[%c0, %cell_r, %cell_t] : view<{s}x{r}x{C}xf32> -> f32")
    prev = "%p0"
    for w in range(1, s):
        e(f"%cw{w} = index.constant {w} : index")
        e(f"%p{w} = view.load %rv[%cw{w}, %cell_r, %cell_t] : view<{s}x{r}x{C}xf32> -> f32")
        e(f"%q{w} = scalar.addf {prev}, %p{w} : f32")
        prev = f"%q{w}"
    e(f"%sc = scalar.mulf {prev}, %quarter : f32")
    e("%ng = scalar.negf %sc : f32")
    e("%ex = scalar.expf<afn> %ng : f32")
    e("%dn = scalar.addf %one, %ex : f32")
    e("%tg = index.assume %ct [ge(%ct, 0), lt(%ct, %cap)] : index")
    e("scf.if %cell_proj {")
    e("  %ac = scalar.divf %sc, %dn : f32")
    e("  %pk = scalar.fptrunc %ac : f32 to bf16")
    e("  %rr = index.assume %cell_row [ge(%cell_row, 0), lt(%cell_row, %rank)] : index")
    e("  view.store %pk, %lrv[%tg, %rr] : bf16, view<[%cap]x[%rank]xbf16>")
    e("} else {")
    e("  %gt = scalar.divf %two, %dn : f32")
    e("  %ss = index.assume %cell_inj [ge(%cell_inj, 0), lt(%cell_inj, %c4)] : index")
    e("  view.store %gt, %iov[%tg, %ss] : f32, view<[%cap]x4xf32>")
    e("}")
    R.extend("  " + l for l in E)
    q("}")
    q("kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    I.extend("  " + l for l in R)
    i("}")
    B.extend("  " + l for l in I)
    b("}")
    b("kernel.return")
    L.extend("  " + l for l in B)
    a("}")
    return L


def main():
    doc = __doc__.split("\n\n")
    out = ["// Generated by metal_variants/gen_hc_down_splitk.py; do not edit by hand.", "//"]
    for para in doc[2:]:
        out += ["// " + l if l else "//" for l in para.split("\n")]
        out.append("//")
    out.append("")
    out.append("config.decl @flash_next.token_count : %value: index where [range(%value, 1, 32768)]")
    out.append("config.decl @flash_next.hidden : %value: index where [range(%value, 256, 16384), multiple_of(%value, 256)]")
    out.append("config.decl @flash_next.hc_rank : %value: index where [range(%value, 32, 2048), multiple_of(%value, 32)]")
    out.append("")
    out.append("func.decl @flash_next_token_count(%epoch: buffer, %capacity: index) -> (index)")
    out.append("func.decl @flash_next_q8_raw_block(%block: index, %weight_origin: offset, %weight: buffer) -> (vector<32xi8>, f32)")
    out.append("func.decl @flash_next_q8_input_block(%block: index, %input_origin: offset, %input: buffer) -> (vector<32xbf16>)")
    out.append("func.decl pure @flash_next_q8_raw_term(%packed_codes: vector<32xi8>, %scale: f32, %values: vector<32xbf16>) -> (f32)")
    out.append("")
    out.append("metal.target<apple9> @hcdsk_metal {subgroup_size = 32}")
    out.append("")
    for r, s in CFGS:
        out += kernel(r, s)
        out.append("")
    OUT.write_text("\n".join(out))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
