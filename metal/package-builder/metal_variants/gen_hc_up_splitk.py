"""Writes metal_variants/kernel/hc_up_splitk.loom: wide-grid providers of the
decode hyper-connection up projection + stream mix (@hc_up_bfly4f_m1_exact at
dot_packet 2, @hc_up_bfly4f_le15 at dot_packet 3), wired by
metal_hc_up_splitk.py (make_pkg_metal.py --metal-hc-up-splitk*).

usage: gen_hc_up_splitk.py [OUT_FILE]

One kernel serves the one-row decode and the four-row MTP verify. Providers
keep the launch contract of @hc_up_bfly4f_le15 (arguments, outputs,
epilogue); only the kernel symbol changes at the two launch sites.

  @hcusk_g<G>   4 x G SIMD groups per workgroup: G feature groups x 4 streams

Contraction. K = hc_rank = 256 is 8 Q8_0 blocks, so a row is already split
over the 8 lanes of one block group; there is no K left to split over SIMD
groups (the split-K of @hcdsk_*). What changes is the grid: SIMD group
(g, stream) of workgroup w owns the 4 rows stream * hidden + f, f = 4 * G * w
+ 4 * g + 0..3 (lane = 8 * row + block), and loads its one block per lane
once, before the span read, for every token. The shipped kernels give each
SIMD group four such row sets in a serial loop (128 workgroups x 4 groups at
hidden 2048); here the same matrix is spread over 4 x the SIMD groups.

Arithmetic is the shipped one, so results are bitwise equal to both shipped
kernels: a round with one live token runs the @hc_up_bfly4f_m1_exact chain
(@hc_dot32_raw, xor 4/2/1 gathers, ascending fmaf over blocks 0..7 at block
lane 0); a round with 2-4 live tokens runs @hc_bfly4f_dot4_exact as
@hc_up_bfly4f_le15 does (dead token columns clamped to the round's first
token). Both chains give the same value per (row, token), as the shipped pair
relies on (kernel/hyperconnection.loom Dev Push #8 header). Epilogue:
sigmoid(tot) (divf arcp) x normalized[t, stream, f] in workgroup memory, then
v0 + v1 + v2 + v3 in stream order, x 0.25, BF16.

Live tokens are processed in rounds of four (one barrier after the products,
one after the stores). The live count only sets the rounds and the tokens in
the last one; the operation chain of one (row, token) output never depends on
it, nor on the token capacity.
"""
import pathlib
import sys

OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else \
    pathlib.Path(__file__).resolve().parent / "kernel" / "hc_up_splitk.loom"

# G feature groups per workgroup (4 x G SIMD groups, 128 x G threads).
CFGS = [2, 1, 4]


def kernel(g):
    L = []
    a = L.append
    a(f"// Launch contract of @hc_up_bfly4f_le15: hidden/{4 * g} workgroups of {g} feature groups x 4 streams.")
    a(f"kernel.def target(@hcusk_metal) @hcusk_g{g}(%active_rows: index) {{")
    a("  %c0 = index.constant 0 : index")
    a("  %c1 = index.constant 1 : index")
    a(f"  %cf = index.constant {4 * g} : index")
    a("  %hidden = config.get @flash_next.hidden : index")
    a("  %wgs = index.div %hidden, %cf : index")
    a("  %live = index.cmp ugt, %active_rows, %c0 : index")
    a("  %groups = scf.select %live, %wgs, %c0 : index")
    a(f"  %threads = index.constant {128 * g} : index")
    a("  kernel.launch.config workgroups(%groups, %c1, %c1) workgroup_size(%threads, %c1, %c1) : index")
    a("} launch(%span_arg: buffer, %normalized_arg: buffer, %lowrank_arg: buffer, %weight_arg: buffer, %mixed_arg: buffer) {")
    B = []
    b = B.append
    b("%span, %normalized, %lowrank, %weight, %mixed = buffer.assume.noalias %span_arg, %normalized_arg, %lowrank_arg, "
      "%weight_arg, %mixed_arg : buffer, buffer, buffer, buffer, buffer")
    b("%tokens = config.get @flash_next.token_count : index")
    b("%hidden = config.get @flash_next.hidden : index")
    b("%rank = config.get @flash_next.hc_rank : index")
    b("%c0 = index.constant 0 : index")
    b("%c1 = index.constant 1 : index")
    b("%c2 = index.constant 2 : index")
    b("%c3 = index.constant 3 : index")
    b("%c4 = index.constant 4 : index")
    b("%c8 = index.constant 8 : index")
    b("%c16 = index.constant 16 : index")
    b("%c32 = index.constant 32 : index")
    b(f"%cf = index.constant {4 * g} : index")
    b("%origin = index.constant 0 : offset")
    b("%c2_b = index.constant 2 : offset")
    b("%c34_b = index.constant 34 : offset")
    b("%row_bytes = index.constant 272 : offset")
    b("%wg = kernel.workgroup.id<x> : index")
    b("%wave0 = kernel.subgroup.id : index")
    b(f"%wave = index.assume %wave0 [range(%wave0, 0, {4 * g - 1})] : index")
    b("%lane0 = kernel.subgroup.lane.id : index")
    b("%lane = index.assume %lane0 [range(%lane0, 0, 31)] : index")
    b("%stream0 = index.rem %wave, %c4 : index")
    b("%stream = index.assume %stream0 [range(%stream0, 0, 3)] : index")
    b("%grp0 = index.div %wave, %c4 : index")
    b(f"%grp = index.assume %grp0 [range(%grp0, 0, {g - 1})] : index")
    b("%row_in_w = index.div %lane, %c8 : index")
    b("%blk = index.rem %lane, %c8 : index")
    b("%k_off = index.mul %blk, %c32 : index")
    b("%f_wg = index.mul %wg, %cf : index")
    b("%g_off = index.mul %grp, %c4 : index")
    b("%f_base = index.add %f_wg, %g_off : index")
    b("%feat = index.add %f_base, %row_in_w : index")
    b("%s_off = index.mul %stream, %hidden : index")
    b("%w_row = index.add %s_off, %feat : index")
    b("%w_off = index.scale %w_row, %row_bytes : index, offset -> offset")
    b("%bo = index.scale %blk, %c34_b : index, offset -> offset")
    b("%co = index.add %bo, %c2_b : offset")
    # This lane's block: loads issued before the live count is read.
    b("%s_ad = index.add %w_off, %bo : offset")
    b("%sv = buffer.view %weight[%s_ad] : buffer -> view<1xf16>")
    b("%sh = view.load %sv[%c0] : view<1xf16> -> f16")
    b("%c_ad = index.add %w_off, %co : offset")
    b("%cv = buffer.view %weight[%c_ad] : buffer -> view<32xi8>")
    b("%cd = vector.load %cv[%c0] : view<32xi8> -> vector<32xi8>")
    b("%end = func.call @flash_next_token_count(%span, %tokens) : (buffer, index) -> (index)")
    b(f"%lds_b = index.constant {4 * g * 4 * 4 * 4} : offset")
    b("%lds_buf = buffer.alloca<workgroup> align(16) %lds_b : buffer")
    b("%has_tok = index.cmp ugt, %end, %c0 : index")
    b("scf.if %has_tok {")
    I = []
    i = I.append
    lv = f"view<4x{g}x4x4xf32>"
    i(f"%lds_v = buffer.view %lds_buf[%origin] : buffer -> {lv}")
    i("%lr_v = buffer.view %lowrank[%origin] : buffer -> view<[%tokens]x[%rank]xbf16>")
    i("%norm_v = buffer.view %normalized[%origin] : buffer -> view<[%tokens]x4x[%hidden]xbf16>")
    i("%mix_v = buffer.view %mixed[%origin] : buffer -> view<[%tokens]x[%hidden]xbf16>")
    i("%rw = index.assume %row_in_w [range(%row_in_w, 0, 3)] : index")
    # Lane roles of the 4-token butterfly (@hc_up_bfly4f_le15).
    i("%tok_own0 = index.div %blk, %c2 : index")
    i("%tok_own = index.assume %tok_own0 [range(%tok_own0, 0, 3)] : index")
    i("%sub2 = index.rem %blk, %c2 : index")
    i("%is_lo4 = index.cmp ult, %blk, %c4 : index")
    i("%tok_odd = index.rem %tok_own, %c2 : index")
    i("%is_hi2 = index.cmp eq, %tok_odd, %c1 : index")
    i("%is_own4 = index.cmp eq, %sub2, %c0 : index")
    # Lane role of the one-token chain (@hc_up_bfly4f_m1_exact).
    i("%is_own1 = index.cmp eq, %blk, %c0 : index")
    # Publishing lanes: stream-0 SIMD groups, lane = 4 * row + token.
    i("%is_s0 = index.cmp eq, %stream, %c0 : index")
    i("%is_pl = index.cmp ult, %lane, %c16 : index")
    i("%pub_lane = scalar.andi %is_s0, %is_pl : i1")
    i("%pr0 = index.div %lane, %c4 : index")
    i("%pr = index.assume %pr0 [range(%pr0, 0, 7)] : index")
    i("%pt0 = index.rem %lane, %c4 : index")
    i("%pt = index.assume %pt0 [range(%pt0, 0, 3)] : index")
    i("%pf = index.add %f_base, %pr : index")
    i("%c1_i = scalar.constant 1 : i32")
    i("%c2_i = scalar.constant 2 : i32")
    i("%c4_i = scalar.constant 4 : i32")
    i("%c32_i = scalar.constant 32 : i32")
    i("%z0 = scalar.constant 0.0 : f32")
    i("%c1_f = scalar.constant 1.0 : f32")
    i("%qtr = scalar.constant 0.25 : f32")
    i("%end_p = index.add %end, %c3 : index")
    i("%rounds = index.div %end_p, %c4 : index")
    i("scf.for %rnd = [%c0 to %rounds step %c1] {")
    R = []
    q = R.append
    q("%t_base = index.mul %rnd, %c4 : index")
    q("%left = index.sub %end, %t_base : index")
    q("%single = index.cmp eq, %left, %c1 : index")
    q("scf.if %single {")
    S1 = []
    s1 = S1.append
    # @hc_up_bfly4f_m1_exact body, token %t_base.
    s1("%x0 = vector.load %lr_v[%t_base, %k_off] : view<[%tokens]x[%rank]xbf16> -> vector<32xbf16>")
    s1("%sc0 = scalar.extf %sh : f16 to f32")
    s1("%wbf = vector.sitofp %cd : vector<32xi8> to vector<32xbf16>")
    s1("%d0 = func.call @hc_dot32_raw(%x0, %wbf) : (vector<32xbf16>, vector<32xbf16>) -> (f32)")
    s1("%d4, %_d4 = kernel.subgroup.shuffle<xor> %d0, %c4_i, %c32_i : f32, i32, i32")
    s1("%s4, %_s4 = kernel.subgroup.shuffle<xor> %sc0, %c4_i, %c32_i : f32, i32, i32")
    s1("%d2, %_d2 = kernel.subgroup.shuffle<xor> %d0, %c2_i, %c32_i : f32, i32, i32")
    s1("%s2, %_s2 = kernel.subgroup.shuffle<xor> %sc0, %c2_i, %c32_i : f32, i32, i32")
    s1("%d6, %_d6 = kernel.subgroup.shuffle<xor> %d4, %c2_i, %c32_i : f32, i32, i32")
    s1("%s6, %_s6 = kernel.subgroup.shuffle<xor> %s4, %c2_i, %c32_i : f32, i32, i32")
    s1("%d1, %_d1 = kernel.subgroup.shuffle<xor> %d0, %c1_i, %c32_i : f32, i32, i32")
    s1("%s1, %_s1 = kernel.subgroup.shuffle<xor> %sc0, %c1_i, %c32_i : f32, i32, i32")
    s1("%d3, %_d3 = kernel.subgroup.shuffle<xor> %d2, %c1_i, %c32_i : f32, i32, i32")
    s1("%s3, %_s3 = kernel.subgroup.shuffle<xor> %s2, %c1_i, %c32_i : f32, i32, i32")
    s1("%d5, %_d5 = kernel.subgroup.shuffle<xor> %d4, %c1_i, %c32_i : f32, i32, i32")
    s1("%s5, %_s5 = kernel.subgroup.shuffle<xor> %s4, %c1_i, %c32_i : f32, i32, i32")
    s1("%d7, %_d7 = kernel.subgroup.shuffle<xor> %d6, %c1_i, %c32_i : f32, i32, i32")
    s1("%s7, %_s7 = kernel.subgroup.shuffle<xor> %s6, %c1_i, %c32_i : f32, i32, i32")
    s1("%f0 = scalar.fmaf %d0, %sc0, %z0 : f32")
    s1("%f1 = scalar.fmaf %d1, %s1, %f0 : f32")
    s1("%f2 = scalar.fmaf %d2, %s2, %f1 : f32")
    s1("%f3 = scalar.fmaf %d3, %s3, %f2 : f32")
    s1("%f4 = scalar.fmaf %d4, %s4, %f3 : f32")
    s1("%f5 = scalar.fmaf %d5, %s5, %f4 : f32")
    s1("%f6 = scalar.fmaf %d6, %s6, %f5 : f32")
    s1("%tot = scalar.fmaf %d7, %s7, %f6 : f32")
    s1("scf.if %is_own1 {")
    s1("  %ng = scalar.negf %tot : f32")
    s1("  %ex = scalar.expf<afn> %ng : f32")
    s1("  %dn = scalar.addf %c1_f, %ex : f32")
    s1("  %gt = scalar.divf<arcp> %c1_f, %dn : f32")
    s1("  %xb = view.load %norm_v[%t_base, %stream, %feat] : view<[%tokens]x4x[%hidden]xbf16> -> bf16")
    s1("  %xf = scalar.extf %xb : bf16 to f32")
    s1("  %wt = scalar.mulf %gt, %xf : f32")
    s1(f"  view.store %wt, %lds_v[%stream, %grp, %rw, %c0] : f32, {lv}")
    s1("}")
    R.extend("  " + l for l in S1)
    q("} else {")
    S4 = []
    s4 = S4.append
    # @hc_up_bfly4f_le15 body, tokens %t_base .. %t_base + 3.
    s4("%t1_r = index.add %t_base, %c1 : index")
    s4("%t2_r = index.add %t_base, %c2 : index")
    s4("%t3_r = index.add %t_base, %c3 : index")
    s4("%t1_live = index.cmp ult, %t1_r, %end : index")
    s4("%t2_live = index.cmp ult, %t2_r, %end : index")
    s4("%t3_live = index.cmp ult, %t3_r, %end : index")
    s4("%t1_s = scf.select %t1_live, %t1_r, %t_base : index")
    s4("%t2_s = scf.select %t2_live, %t2_r, %t_base : index")
    s4("%t3_s = scf.select %t3_live, %t3_r, %t_base : index")
    s4("%x0 = vector.load %lr_v[%t_base, %k_off] : view<[%tokens]x[%rank]xbf16> -> vector<32xbf16>")
    s4("%x1 = vector.load %lr_v[%t1_s, %k_off] : view<[%tokens]x[%rank]xbf16> -> vector<32xbf16>")
    s4("%x2 = vector.load %lr_v[%t2_s, %k_off] : view<[%tokens]x[%rank]xbf16> -> vector<32xbf16>")
    s4("%x3 = vector.load %lr_v[%t3_s, %k_off] : view<[%tokens]x[%rank]xbf16> -> vector<32xbf16>")
    s4("%tot = func.call @hc_bfly4f_dot4_exact(%x0, %x1, %x2, %x3, %cd, %sh, %is_lo4, %is_hi2) : (vector<32xbf16>, "
       "vector<32xbf16>, vector<32xbf16>, vector<32xbf16>, vector<32xi8>, f16, i1, i1) -> (f32)")
    s4("%t_out = index.add %t_base, %tok_own : index")
    s4("%own_live = index.cmp ult, %t_out, %end : index")
    s4("%do_own = scalar.andi %is_own4, %own_live : i1")
    s4("scf.if %do_own {")
    s4("  %ng = scalar.negf %tot : f32")
    s4("  %ex = scalar.expf<afn> %ng : f32")
    s4("  %dn = scalar.addf %c1_f, %ex : f32")
    s4("  %gt = scalar.divf<arcp> %c1_f, %dn : f32")
    s4("  %xb = view.load %norm_v[%t_out, %stream, %feat] : view<[%tokens]x4x[%hidden]xbf16> -> bf16")
    s4("  %xf = scalar.extf %xb : bf16 to f32")
    s4("  %wt = scalar.mulf %gt, %xf : f32")
    s4(f"  view.store %wt, %lds_v[%stream, %grp, %rw, %tok_own] : f32, {lv}")
    s4("}")
    R.extend("  " + l for l in S4)
    q("}")
    q("kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    q("%p_tok = index.add %t_base, %pt : index")
    q("%p_live = index.cmp ult, %p_tok, %end : index")
    q("%p_go = scalar.andi %pub_lane, %p_live : i1")
    q("scf.if %p_go {")
    q("  %prr = index.assume %pr [range(%pr, 0, 3)] : index")
    q(f"  %v0 = view.load %lds_v[%c0, %grp, %prr, %pt] : {lv} -> f32")
    q(f"  %v1 = view.load %lds_v[%c1, %grp, %prr, %pt] : {lv} -> f32")
    q(f"  %v2 = view.load %lds_v[%c2, %grp, %prr, %pt] : {lv} -> f32")
    q(f"  %v3 = view.load %lds_v[%c3, %grp, %prr, %pt] : {lv} -> f32")
    q("  %s01 = scalar.addf %v0, %v1 : f32")
    q("  %s012 = scalar.addf %s01, %v2 : f32")
    q("  %s0123 = scalar.addf %s012, %v3 : f32")
    q("  %avg = scalar.mulf %s0123, %qtr : f32")
    q("  %pk = scalar.fptrunc %avg : f32 to bf16")
    q("  view.store %pk, %mix_v[%p_tok, %pf] : bf16, view<[%tokens]x[%hidden]xbf16>")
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
    out = ["// Generated by metal_variants/gen_hc_up_splitk.py; do not edit by hand.", "//"]
    for para in doc[2:]:
        out += ["// " + l if l else "//" for l in para.split("\n")]
        out.append("//")
    out.append("")
    out.append("config.decl @flash_next.token_count : %value: index where [range(%value, 1, 32768)]")
    out.append("config.decl @flash_next.hidden : %value: index where [range(%value, 256, 16384), multiple_of(%value, 256)]")
    out.append("config.decl @flash_next.hc_rank : %value: index where [range(%value, 32, 2048), multiple_of(%value, 32)]")
    out.append("")
    out.append("func.decl @flash_next_token_count(%epoch: buffer, %capacity: index) -> (index)")
    out.append("func.decl @hc_dot32_raw(%x: vector<32xbf16>, %w: vector<32xbf16>) -> (f32)")
    out.append("func.decl @hc_bfly4f_dot4_exact(%x0: vector<32xbf16>, %x1: vector<32xbf16>, %x2: vector<32xbf16>, "
               "%x3: vector<32xbf16>, %cd: vector<32xi8>, %sh: f16, %is_lo4: i1, %is_hi2: i1) -> (f32)")
    out.append("")
    out.append("metal.target<apple9> @hcusk_metal {subgroup_size = 32}")
    out.append("")
    for g in CFGS:
        out += kernel(g)
        out.append("")
    OUT.write_text("\n".join(out))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
