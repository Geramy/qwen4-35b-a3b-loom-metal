"""Writes metal_variants/kernel/shared_splitk.loom: providers of the decode
shared-expert gate+up projection (@q4v_shared_gate_up_q8 of
kernel/qwen4_moe_decode_rowdot.loom), wired by metal_shared_splitk.py
(make_pkg_metal.py --metal-shared-splitk*).

usage: gen_shared_splitk.py [OUT_FILE]

One kernel serves the one-row decode (dot_packet 2) and the four-row MTP
verify (dot_packet 3), as the provider it replaces already does at its one
launch site. Providers keep its launch contract; only the kernel symbol
changes.

  @shsk_r<R>   R output rows per workgroup, 4 SIMD groups per row

Contraction (that of @q4v_shared_gate_up_q8, Q8_0, K = 2048, N = 512).
SIMD group 4 * r + m of workgroup w serves output row R * w + r: m = 0, 1
the gate matrix, m = 2, 3 the up matrix, blocks 32 * (m % 2) + lane, one
34 B block per lane. Its code and scale loads are issued once, before the
span read, and reused for every live token; the shipped provider puts one
workgroup per (token, row) on the grid, so at four rows it runs 4 x the
workgroups and loads each weight row once per token.

Arithmetic is the shipped one, so results are bitwise equal to
@q4v_shared_gate_up_q8: per token a lane forms codes x activations in F32,
reduces the 32 products (vector reduce), scales by the block scale, the SIMD
group sums its lanes (subgroup reduce); then gate = m0 + m1, up = m2 + m3
and SwiGLU (the ops of @q4v_swiglu_bf16, copied because that function is
library-private).

Live tokens are processed in rounds of four: the SIMD group sums of up to
four tokens go to workgroup memory, one barrier, R * 4 threads finish the
(row, token) cells, one barrier. The live count only sets the rounds and the
tokens in the last one; the operation chain of one (row, token) output never
depends on it, nor on the token capacity, nor on the other rows.
"""
import pathlib
import sys

OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else \
    pathlib.Path(__file__).resolve().parent / "kernel" / "shared_splitk.loom"

CFGS = [2, 1, 4]   # R output rows per workgroup (128 x R threads)
C = 4              # tokens per reduction round
N = 512            # shared expert width (rows of each matrix)


def kernel(r):
    L = []
    a = L.append
    a(f"// Launch contract of @q4v_shared_gate_up_q8: {N // r} workgroups of {r} rows x 4 SIMD groups.")
    a(f"kernel.def target(@shsk_metal) @shsk_r{r}(%workload_count: index) {{")
    a("  %c0 = index.constant 0 : index")
    a("  %c1 = index.constant 1 : index")
    a(f"  %wgs = index.constant {N // r} : index")
    a("  %live = index.cmp ugt, %workload_count, %c0 : index")
    a("  %groups = scf.select %live, %wgs, %c0 : index")
    a(f"  %threads = index.constant {128 * r} : index")
    a("  kernel.launch.config workgroups(%groups, %c1, %c1) workgroup_size(%threads, %c1, %c1) : index")
    a("} launch(%span_arg: buffer, %input_arg: buffer, %gate_arg: buffer, %up_arg: buffer, %output_arg: buffer) {")
    B = []
    b = B.append
    b("%span, %input, %gate_w, %up_w, %output = buffer.assume.noalias %span_arg, %input_arg, %gate_arg, %up_arg, "
      "%output_arg : buffer, buffer, buffer, buffer, buffer")
    b("%tokens = config.get @flash_next.token_count : index")
    b("%c0 = index.constant 0 : index")
    b("%c1 = index.constant 1 : index")
    b("%c2 = index.constant 2 : index")
    b("%c3 = index.constant 3 : index")
    b("%c4 = index.constant 4 : index")
    b("%c32 = index.constant 32 : index")
    b(f"%cr = index.constant {r} : index")
    b(f"%cc = index.constant {C} : index")
    b("%o0 = index.constant 0 : offset")
    b("%wg = kernel.workgroup.id<x> : index")
    b("%wave0 = kernel.subgroup.id : index")
    b(f"%wave = index.assume %wave0 [range(%wave0, 0, {4 * r - 1})] : index")
    b("%lane0 = kernel.subgroup.lane.id : index")
    b("%lane = index.assume %lane0 [range(%lane0, 0, 31)] : index")
    b("%wi = kernel.workitem.id<x> : index")
    b("%rl0 = index.div %wave, %c4 : index")
    b(f"%rl = index.assume %rl0 [range(%rl0, 0, {r - 1})] : index")
    b("%wm0 = index.rem %wave, %c4 : index")
    b("%wm = index.assume %wm0 [range(%wm0, 0, 3)] : index")
    b("%row = index.madd %wg, %cr, %rl : index")
    b("%is_up = index.cmp uge, %wm, %c2 : index")
    b("%khalf = index.andi %wm, %c1 : index")
    b("%blk_r = index.madd %khalf, %c32, %lane : index")
    b("%blk = index.assume %blk_r [range(%blk_r, 0, 63)] : index")
    b("%row_bytes = index.constant 2176 : offset")
    b("%blk_bytes = index.constant 34 : offset")
    b("%scale_bytes = index.constant 2 : offset")
    b("%row_org = index.scale %row, %row_bytes : index, offset -> offset")
    b("%b_del = index.scale %blk, %blk_bytes : index, offset -> offset")
    b("%s_org = index.add %row_org, %b_del : offset")
    b("%c_org = index.add %s_org, %scale_bytes : offset")
    b("%wbuf = scf.select %is_up, %up_w, %gate_w : buffer")
    b("%k_r = index.mul %blk, %c32 : index")
    b("%k = index.assume %k_r [range(%k_r, 0, 2016), multiple_of(%k_r, 32)] : index")
    b("%kw = index.shrui %k, %c1 : index")
    # This lane's block: loads issued before the live count is read.
    b("%vs = buffer.view %wbuf[%s_org] : buffer -> view<1xf16>")
    b("%vc = buffer.view %wbuf[%c_org] : buffer -> view<16xi16>")
    b("%sh = view.load %vs[0] : view<1xf16> -> f16")
    b("%c16 = vector.load %vc[0] : view<16xi16> -> vector<16xi16>")
    b("%s = scalar.extf %sh : f16 to f32")
    b("%cb = vector.bitcast %c16 : vector<16xi16> to vector<32xi8>")
    b("%cf = vector.sitofp %cb : vector<32xi8> to vector<32xf32>")
    b("%end = func.call @flash_next_token_count(%span, %tokens) : (buffer, index) -> (index)")
    b(f"%red_b = index.constant {r * 4 * C * 4} : offset")
    b("%red = buffer.alloca<workgroup> align(16) %red_b : buffer")
    b("%has_work = index.cmp ugt, %end, %c0 : index")
    b("scf.if %has_work {")
    I = []
    i = I.append
    rv = f"view<{r}x4x{C}xf32>"
    i(f"%rv = buffer.view %red[%o0] : buffer -> {rv}")
    i("%in_view = buffer.view %input[%o0] : buffer -> view<[%tokens]x1024xi32>")
    i(f"%out_view = buffer.view %output[%o0] : buffer -> view<[%tokens]x{N}xbf16>")
    i("%z = scalar.constant 0.0 : f32")
    i("%leader = index.cmp eq, %lane, %c0 : index")
    i(f"%cells = index.constant {r * C} : index")
    i("%is_cell = index.cmp ult, %wi, %cells : index")
    i("%cell_r0 = index.div %wi, %cc : index")
    i(f"%cell_r = index.assume %cell_r0 [range(%cell_r0, 0, {r - 1})] : index")
    i("%cell_t0 = index.rem %wi, %cc : index")
    i(f"%cell_t = index.assume %cell_t0 [range(%cell_t0, 0, {C - 1})] : index")
    i("%cell_row0 = index.madd %wg, %cr, %cell_r : index")
    i(f"%cell_row = index.assume %cell_row0 [range(%cell_row0, 0, {N - 1})] : index")
    i("%one = scalar.constant 1.0 : f32")
    i("%end_p = index.add %end, %c3 : index")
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
    p("%x_i = vector.load %in_view[%tok, %kw] : view<[%tokens]x1024xi32> -> vector<16xi32>")
    p("%x_bf = vector.bitcast %x_i : vector<16xi32> to vector<32xbf16>")
    p("%x = vector.extf %x_bf : vector<32xbf16> to vector<32xf32>")
    p("%pr = vector.mulf %cf, %x : vector<32xf32>")
    p("%d0 = vector.reduce<addf> %pr, %z : vector<32xf32>, f32")
    p("%part = scalar.mulf %d0, %s : f32")
    p("%sum = kernel.subgroup.reduce<addf> %part : f32")
    p("scf.if %leader {")
    p(f"  %tq = index.assume %ti [range(%ti, 0, {C - 1})] : index")
    p(f"  view.store %sum, %rv[%rl, %wm, %tq] : f32, {rv}")
    p("}")
    R.extend("  " + l for l in T)
    q("}")
    q("kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    q("%ct = index.add %t0, %cell_t : index")
    q("%ct_live = index.cmp ult, %ct, %end : index")
    q("%do_cell = scalar.andi %is_cell, %ct_live : i1")
    q("scf.if %do_cell {")
    q(f"  %g0 = view.load %rv[%cell_r, %c0, %cell_t] : {rv} -> f32")
    q(f"  %g1 = view.load %rv[%cell_r, %c1, %cell_t] : {rv} -> f32")
    q(f"  %u0 = view.load %rv[%cell_r, %c2, %cell_t] : {rv} -> f32")
    q(f"  %u1 = view.load %rv[%cell_r, %c3, %cell_t] : {rv} -> f32")
    q("  %g = scalar.addf %g0, %g1 : f32")
    q("  %u = scalar.addf %u0, %u1 : f32")
    # @q4v_swiglu_bf16 (kernel/qwen4_moe_decode_rowdot.loom), library-private.
    q("  %neg = scalar.negf %g : f32")
    q("  %ex = scalar.expf<afn> %neg : f32")
    q("  %den = scalar.addf %one, %ex : f32")
    q("  %silu = scalar.divf %g, %den : f32")
    q("  %prod = scalar.mulf %silu, %u : f32")
    q("  %pk = scalar.fptrunc %prod : f32 to bf16")
    q("  %tg = index.assume %ct [ge(%ct, 0), lt(%ct, %tokens)] : index")
    q(f"  view.store %pk, %out_view[%tg, %cell_row] : bf16, view<[%tokens]x{N}xbf16>")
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
    out = ["// Generated by metal_variants/gen_shared_splitk.py; do not edit by hand.", "//"]
    for para in doc[2:]:
        out += ["// " + l if l else "//" for l in para.split("\n")]
        out.append("//")
    out.append("")
    out.append("config.decl @flash_next.token_count : %value: index where [range(%value, 1, 32768)]")
    out.append("")
    out.append("func.decl @flash_next_token_count(%epoch: buffer, %capacity: index) -> (index)")
    out.append("")
    out.append("metal.target<apple9> @shsk_metal {subgroup_size = 32}")
    out.append("")
    for r in CFGS:
        out += kernel(r)
        out.append("")
    OUT.write_text("\n".join(out))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
