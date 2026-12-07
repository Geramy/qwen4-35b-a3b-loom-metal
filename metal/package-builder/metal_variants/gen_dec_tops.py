"""Writes metal_variants/kernel/dec_tops.loom: tensor-op (neural accelerator)
providers of the decode row-dot projections for packets of one to four rows,
wired by metal_dec_tops.py (make_pkg_metal.py --metal-dec-tops).

usage: gen_dec_tops.py [OUT_FILE]
       gen_dec_tops.py --set2 [OUT_FILE]   (kernel/dec_tops2.loom, see SET2_DOC)

One kernel serves the one-row decode (dot_packet 2) and the four-row MTP
verify (dot_packet 3), so a row's result does not depend on how many rows are
live. Providers (launch contracts of the kernels they replace):

  @dtq8_<cfg>       @q8_m1_rowdot       dense Q8_0, prepared 4-channel planes
  @dtq8_qkvz_<cfg>  @q8_m1_rowdot_qkvz  GDN QKV + Z, prepared planes
  @dthcd_<cfg>      @hc_down_m1_rowdot  hyper-connection down, GGUF rows

<cfg> = m<M>s<S>u<U>: M channels per tile (32 or 16), S SIMD groups per
workgroup splitting K, U K32 blocks loaded per loop iteration.

Contraction. One workgroup owns one tile of M output channels. Its S SIMD
groups split the K32 blocks (group w takes blocks w, w+S, w+2S, ... in
ascending order, U per loop iteration with all U blocks' loads issued before
their products, then single blocks for the remainder). Per block, one tensor
operation D[M x 16] = W[M x 32] * X^T[32 x 16] from a zero accumulator, the
weights as the LEFT operand (rows = channels), the tokens padded to N = 16
(rows at or beyond the live count are zero), BF16 inputs and F32
accumulation: the Q8_0 codes are exact in BF16 and the activations are the
BF16 rows themselves (no activation quantization). The F16 block scale is
applied outside, acc = fmaf(D, scale[channel], acc), in F32. After the K
loop the S partial tiles are summed in workgroup memory in group order
0..S-1, four tokens at a time, and the epilogue of the replaced kernel is
applied (BF16 store; hc_down: s/4 * sigmoid(s/4) as BF16 and the F32
injection gate 2 * sigmoid(s/4)).

Nothing in a row's arithmetic depends on the other rows or on the live count:
the per-block product of one token column reads only that column, the block
order and the group order are fixed, and the live count only gates loads
(zero instead) and stores. Results differ from the replaced row dots in
summation order only.

Operand layout (loom/target/metal/test/tensor_ops_matmul.loom:1-7): every
operand is a row-major grid of 16x16 blocks; lane L holds element 8b+e of
block b at row r0 + 8*(e/4), column lc0 + e%4 within the block, with
r0 = ((L/2)%4) + 4*(L/16), lc0 = 4*(L%2) + 8*((L/8)%2). So for the M x 32
weight operand lane L holds channel rows r0 + 8a (a < M/8) and fragment
columns lc0 + i and 16 + lc0 + i (i < 4); for the 32 x 16 token operand it
holds fragment rows r0, r0+8, r0+16, r0+24 of token columns lc0 + i; for the
M x 16 result it holds channel rows r0 + 8a of token columns lc0 + i, as
elements 4a + i.

K permutation (both operands, within each K32 block): fragment k < 16 ->
physical 2k, fragment k >= 16 -> physical 2(k-16)+1. A lane's 8 fragment
columns of one channel row are then the 8 contiguous code bytes at 2*lc0
(even bytes -> columns lc0+i, odd bytes -> 16+lc0+i), and its 4 fragment rows
of one token are the two BF16 pairs at 2*r0 and 2*r0+16.
"""
import pathlib
import sys

OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else \
    pathlib.Path(__file__).resolve().parent / "kernel" / "dec_tops.loom"

# Variants written; metal_dec_tops.py picks one per replaced kernel.
Q8_CFGS = [(32, 8, 1), (32, 8, 2), (32, 16, 1), (32, 4, 2)]
HCD_CFGS = [(16, 32, 1), (32, 32, 1), (16, 16, 2)]


def tag(m, s, u):
    return f"m{m}s{s}u{u}"


def ind(lines, n):
    pad = " " * n
    return "".join((pad + l + "\n") if l else "\n" for l in lines)


def frag_lhs_order(m):
    """Weight operand element order: (channel row a, code byte j) per element 8b+e."""
    order = []
    for b in range(m // 16 * 2):
        br, bc = b // 2, b % 2
        for e in range(8):
            a = 2 * br + e // 4
            order.append((a, 2 * (e % 4) + bc))
    return order


def frag_rhs_order():
    """Token operand element order: (token i, pair p, element q) per element 8b+e.
    Pair 0 holds physical K 2r0, 2r0+1 (fragment rows r0, r0+16); pair 1 holds
    2r0+16, 2r0+17 (fragment rows r0+8, r0+24)."""
    order = []
    for b in range(2):
        for e in range(8):
            order.append((e % 4, e // 4, b))
    return order


def from_list(dst, elems, ety, lines):
    """Build vector<len x ety> %dst from scalar SSA names, 4 at a time + concats."""
    parts = []
    for g in range(0, len(elems), 4):
        nm = f"{dst}_g{g // 4}"
        lines.append(f"{nm} = vector.from_elements {', '.join(elems[g:g + 4])} : vector<4x{ety}>")
        parts.append((nm, 4))
    k = 0
    while len(parts) > 1:
        nxt = []
        for i in range(0, len(parts), 2):
            (x, n), (y, _) = parts[i], parts[i + 1]
            nm = dst if len(parts) == 2 else f"{dst}_c{k}"
            k += 1
            lines.append(f"{nm} = vector.concat<0> {x}, {y} : vector<{n}x{ety}>, vector<{n}x{ety}> -> vector<{2 * n}x{ety}>")
            nxt.append((nm, 2 * n))
        parts = nxt
    if parts[0][0] != dst:
        lines.append(f"{dst} = vector.slice {parts[0][0]}[0] : vector<4x{ety}> -> vector<4x{ety}>")


def acc_func(m, s, u, prepared):
    """func @dt_acc_<lay>_<cfg>: this SIMD group's partial M x 16 tile, F32,
    element 4a + i = channel row r0 + 8a, token lc0 + i."""
    lay = "p" if prepared else "g"
    name = f"@dt_acc_{lay}_{tag(m, s, u)}"
    A = m // 8
    na = m // 2  # result elements per lane
    L = []
    a_ = L.append
    a_(f"func.def inline {name}(%k: index, %ch0: index, %ch_last: index, %cap: index, %end: index, %wave: index, "
       f"%input: buffer, %weight: buffer) -> (vector<{na}xf32>) {{")
    B = []
    b_ = B.append
    for c in (0, 1, 2, 3, 4, 8, 16, 24, 32):
        b_(f"%c{c} = index.constant {c} : index")
    b_(f"%cm = index.constant {m} : index")
    b_(f"%cs = index.constant {s} : index")
    b_(f"%csu = index.constant {s * u} : index")
    b_("%o0 = index.constant 0 : offset")
    b_("%lane0 = kernel.subgroup.lane.id : index")
    b_("%lane = index.assume %lane0 [range(%lane0, 0, 31)] : index")
    b_("%half_lane = index.div %lane, %c2 : index")
    b_("%row_low = index.rem %half_lane, %c4 : index")
    b_("%row_quad = index.div %lane, %c16 : index")
    b_("%r0 = index.madd %row_quad, %c4, %row_low : index")
    b_("%col_pair = index.rem %lane, %c2 : index")
    b_("%lane_octet = index.div %lane, %c8 : index")
    b_("%col_half = index.rem %lane_octet, %c2 : index")
    b_("%lc0_lo = index.mul %col_pair, %c4 : index")
    b_("%lc0 = index.madd %col_half, %c8, %lc0_lo : index")
    b_("%blocks = index.div %k, %c32 : index")
    b_("%last_tok = index.sub %end, %c1 : index")
    b_("%xv = buffer.view %input[%o0] : buffer -> view<[%cap]x[%k]xbf16>")
    b_("%x2r0 = index.mul %r0, %c2 : index")
    b_("%lc0x2 = index.mul %lc0, %c2 : index")
    b_("%lc0x2o = index.scale %lc0x2, %c1o : index, offset -> offset")
    # Token columns of this lane.
    for i in range(4):
        b_(f"%t{i}_r = index.add %lc0, %c{i} : index")
        b_(f"%live{i} = index.cmp ult, %t{i}_r, %end : index")
        b_(f"%t{i}_m = index.min %t{i}_r, %last_tok : index")
        b_(f"%t{i} = index.assume %t{i}_m [ge(%t{i}_m, 0), lt(%t{i}_m, %cap)] : index")
    # Channel rows of this lane and their scale / code origins.
    if prepared:
        b_("%c136o = index.constant 136 : offset")
        b_("%c8o = index.constant 8 : offset")
        b_("%gbytes = index.scale %blocks, %c136o : index, offset -> offset")
        b_("%splane = index.scale %blocks, %c8o : index, offset -> offset")
        b_("%sstep = index.constant 8 : offset")
        b_("%cstep = index.constant 128 : offset")
    else:
        b_("%c34o = index.constant 34 : offset")
        b_("%row_bytes = index.scale %blocks, %c34o : index, offset -> offset")
        b_("%sstep = index.constant 34 : offset")
        b_("%cstep = index.constant 34 : offset")
    for a in range(A):
        b_(f"%chr{a}_b = index.add %ch0, %r0 : index")
        b_(f"%chr{a}_o = index.add %chr{a}_b, %c{8 * a} : index" if a else f"%chr{a}_o = index.add %chr{a}_b, %c0 : index")
        b_(f"%lch{a} = index.min %chr{a}_o, %ch_last : index")
        if prepared:
            b_(f"%grp{a} = index.div %lch{a}, %c4 : index")
            b_(f"%wc{a} = index.rem %lch{a}, %c4 : index")
            b_(f"%go{a} = index.scale %grp{a}, %gbytes : index, offset -> offset")
            b_(f"%wcs{a} = index.scale %wc{a}, %c2o : index, offset -> offset")
            b_(f"%sb{a} = index.add %go{a}, %wcs{a} : offset")
            b_(f"%wcc{a} = index.scale %wc{a}, %c32o : index, offset -> offset")
            b_(f"%cp{a} = index.add %go{a}, %splane : offset")
            b_(f"%cq{a} = index.add %cp{a}, %wcc{a} : offset")
            b_(f"%cb{a} = index.add %cq{a}, %lc0x2o : offset")
        else:
            b_(f"%sb{a} = index.scale %lch{a}, %row_bytes : index, offset -> offset")
            b_(f"%cq{a} = index.add %sb{a}, %c2o : offset")
            b_(f"%cb{a} = index.add %cq{a}, %lc0x2o : offset")
    B.insert(0, "%c1o = index.constant 1 : offset")
    B.insert(0, "%c2o = index.constant 2 : offset")
    B.insert(0, "%c32o = index.constant 32 : offset")
    b_("%z2 = vector.splatf 0.0 : vector<2xbf16>")
    b_(f"%zacc = vector.splatf 0.0 : vector<{na}xf32>")
    b_(f"%zf = vector.splatf 0.0 : vector<{na}xf32>")
    b_(f"%zfrag = vector.fragment<init> %zf shape [%cm, %c16] : vector<{na}xf32>")

    def load(sfx, blk):
        """Loads of one K32 block (codes, scales, token pairs) under suffix sfx."""
        R = []
        r = R.append
        r(f"%kb{sfx} = index.mul {blk}, %c32 : index")
        r(f"%xa{sfx} = index.add %kb{sfx}, %x2r0 : index")
        r(f"%xb{sfx} = index.add %xa{sfx}, %c16 : index")
        for i in range(4):
            for p, xk in ((0, "xa"), (1, "xb")):
                r(f"%xl{sfx}_{i}{p} = vector.load %xv[%t{i}, %{xk}{sfx}] : view<[%cap]x[%k]xbf16> -> vector<2xbf16>")
                r(f"%x{sfx}_{i}{p} = scf.select %live{i}, %xl{sfx}_{i}{p}, %z2 : vector<2xbf16>")
        r(f"%so{sfx} = index.scale {blk}, %sstep : index, offset -> offset")
        r(f"%co{sfx} = index.scale {blk}, %cstep : index, offset -> offset")
        for a in range(A):
            r(f"%sa{sfx}_{a} = index.add %sb{a}, %so{sfx} : offset")
            r(f"%sv{sfx}_{a} = buffer.view %weight[%sa{sfx}_{a}] : buffer -> view<1xf16>")
            r(f"%sh{sfx}_{a} = view.load %sv{sfx}_{a}[%c0] : view<1xf16> -> f16")
            r(f"%ca{sfx}_{a} = index.add %cb{a}, %co{sfx} : offset")
            if prepared:
                r(f"%cv{sfx}_{a} = buffer.view %weight[%ca{sfx}_{a}] : buffer -> view<2xi32>")
                r(f"%cw{sfx}_{a} = vector.load %cv{sfx}_{a}[%c0] : view<2xi32> -> vector<2xi32>")
                r(f"%cd{sfx}_{a} = vector.bitcast %cw{sfx}_{a} : vector<2xi32> to vector<8xi8>")
            else:
                r(f"%cv{sfx}_{a} = buffer.view %weight[%ca{sfx}_{a}] : buffer -> view<4xi16>")
                r(f"%cw{sfx}_{a} = vector.load %cv{sfx}_{a}[%c0] : view<4xi16> -> vector<4xi16>")
                r(f"%cd{sfx}_{a} = vector.bitcast %cw{sfx}_{a} : vector<4xi16> to vector<8xi8>")
        return R

    def compute(sfx, acc_in, acc_out):
        R = []
        r = R.append
        for a in range(A):
            r(f"%cf{sfx}_{a} = vector.sitofp %cd{sfx}_{a} : vector<8xi8> to vector<8xbf16>")
            for j in range(8):
                r(f"%ce{sfx}_{a}_{j} = vector.extract %cf{sfx}_{a}[%c{j}] : vector<8xbf16> -> bf16"
                  if j in (0, 1, 2, 3, 4, 8) else
                  f"%ce{sfx}_{a}_{j} = vector.extract %cf{sfx}_{a}[%k{j}] : vector<8xbf16> -> bf16")
        from_list(f"%lv{sfx}", [f"%ce{sfx}_{a}_{j}" for a, j in frag_lhs_order(m)], "bf16", R)
        for i in range(4):
            for p in range(2):
                for q in range(2):
                    r(f"%xe{sfx}_{i}{p}{q} = vector.extract %x{sfx}_{i}{p}[%c{q}] : vector<2xbf16> -> bf16")
        from_list(f"%rv{sfx}", [f"%xe{sfx}_{i}{p}{q}" for i, p, q in frag_rhs_order()], "bf16", R)
        r(f"%lf{sfx} = vector.fragment<lhs> %lv{sfx} shape [%cm, %c32] : vector<{m}xbf16>")
        r(f"%rf{sfx} = vector.fragment<rhs> %rv{sfx} shape [%c32, %c16] : vector<16xbf16>")
        r(f"%pd{sfx} = vector.mma %lf{sfx}, %rf{sfx}, %zfrag : vector<{m}xbf16>, vector<16xbf16>, vector<{na}xf32>")
        for a in range(A):
            r(f"%sf{sfx}_{a} = scalar.extf %sh{sfx}_{a} : f16 to f32")
        from_list(f"%sc{sfx}", [f"%sf{sfx}_{a}" for a in range(A) for _ in range(4)], "f32", R)
        r(f"{acc_out} = vector.fmaf %pd{sfx}, %sc{sfx}, {acc_in} : vector<{na}xf32>")
        return R

    for j in (5, 6, 7):
        b_(f"%k{j} = index.constant {j} : index")
    # Main loop: U blocks per iteration, loads first.
    b_("%nfull = index.div %blocks, %csu : index")
    b_("%full_end = index.mul %nfull, %csu : index")
    body = []
    body.append("%jb = index.mul %j, %csu : index")
    body.append("%jw = index.add %jb, %wave : index")
    for uu in range(u):
        if uu == 0:
            body.append("%blk_u0 = index.add %jw, %c0 : index")
        else:
            body.append(f"%du{uu} = index.constant {uu * s} : index")
            body.append(f"%blk_u{uu} = index.add %jw, %du{uu} : index")
    for uu in range(u):
        body += load(f"_u{uu}", f"%blk_u{uu}")
    prev = "%acc"
    for uu in range(u):
        nxt = f"%acc_u{uu}"
        body += compute(f"_u{uu}", prev, nxt)
        prev = nxt
    body.append(f"scf.yield {prev} : vector<{na}xf32>")
    b_(f"%acc_main = scf.for %j = [%c0 to %nfull step %c1](%acc = %zacc : vector<{na}xf32>) -> (vector<{na}xf32>) {{")
    B.extend("  " + l for l in body)
    b_("}")
    if True:  # remainder blocks (none when S*U divides the block count)
        b_("%rem0 = index.add %full_end, %wave : index")
        rbody = load("_r", "%blk") + compute("_r", "%racc", "%racc_n")
        rbody.append(f"scf.yield %racc_n : vector<{na}xf32>")
        b_(f"%acc_all = scf.for %blk = [%rem0 to %blocks step %cs](%racc = %acc_main : vector<{na}xf32>) -> (vector<{na}xf32>) {{")
        B.extend("  " + l for l in rbody)
        b_("}")
        b_(f"func.return %acc_all : vector<{na}xf32>")
    L.extend("  " + l for l in B)
    L.append("}")
    return name, L


def reduce_block(m, s, na, epilogue):
    """Sum the S partial tiles of this workgroup in group order, 4 tokens per
    round, then epilogue(lines, "%t", "%chl", "%sum") for live tokens. Needs
    %red (workgroup buffer of S*M*4 F32), %acc, %wave, %end, %wi and the
    lane values recomputed here."""
    L = []
    a_ = L.append
    a_(f"%rv_red = buffer.view %red[%o0] : buffer -> view<{s}x{m}x4xf32>")
    a_("%rl0 = kernel.subgroup.lane.id : index")
    a_("%rl = index.assume %rl0 [range(%rl0, 0, 31)] : index")
    a_("%rhl = index.div %rl, %c2 : index")
    a_("%rrl = index.rem %rhl, %c4 : index")
    a_("%rrq = index.div %rl, %c16 : index")
    a_("%rr0 = index.madd %rrq, %c4, %rrl : index")
    a_("%rcp = index.rem %rl, %c2 : index")
    a_("%rlo = index.div %rl, %c8 : index")
    a_("%rch = index.rem %rlo, %c2 : index")
    a_("%rchunk = index.madd %rch, %c2, %rcp : index")
    a_("%c3_r = index.constant 3 : index")
    a_("%end_p = index.add %end, %c3_r : index")
    a_("%rounds = index.div %end_p, %c4 : index")
    a_(f"%cells = index.constant {m * 4} : index")
    a_("%is_cell = index.cmp ult, %wi, %cells : index")
    a_("%cell_ch = index.div %wi, %c4 : index")
    a_("%cell_t = index.rem %wi, %c4 : index")
    a_(f"%wv = index.assume %wave [range(%wave, 0, {s - 1})] : index")
    a_("scf.for %rnd = [%c0 to %rounds step %c1] {")
    R = []
    r = R.append
    r("%mine = index.cmp eq, %rchunk, %rnd : index")
    r("scf.if %mine {")
    for a in range(m // 8):
        r(f"  %ra{a}_b = index.add %rr0, %c{8 * a} : index" if a in (0, 1, 2, 4) else
          f"  %ra{a}_b = index.add %rr0, %k{8 * a} : index")
        r(f"  %ra{a} = index.assume %ra{a}_b [range(%ra{a}_b, 0, {m - 1})] : index")
        r(f"  %pv{a} = vector.slice %acc[{4 * a}] : vector<{na}xf32> -> vector<4xf32>")
        r(f"  vector.store %pv{a}, %rv_red[%wv, %ra{a}, %c0] : vector<4xf32>, view<{s}x{m}x4xf32>")
    r("}")
    r("kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    r("%rt_b = index.mul %rnd, %c4 : index")
    r("%rt = index.add %rt_b, %cell_t : index")
    r("%t_live = index.cmp ult, %rt, %end : index")
    r("%do_cell = scalar.andi %is_cell, %t_live : i1")
    r("scf.if %do_cell {")
    r(f"  %cc = index.assume %cell_ch [range(%cell_ch, 0, {m - 1})] : index")
    r("  %ct = index.assume %cell_t [range(%cell_t, 0, 3)] : index")
    r(f"  %s0 = view.load %rv_red[%c0, %cc, %ct] : view<{s}x{m}x4xf32> -> f32")
    r(f"  %csn = index.constant {s} : index")
    r("  %sum = scf.for %w = [%c1 to %csn step %c1](%sacc = %s0 : f32) -> (f32) {")
    r(f"    %wq = index.assume %w [range(%w, 1, {s - 1})] : index")
    r(f"    %sw = view.load %rv_red[%wq, %cc, %ct] : view<{s}x{m}x4xf32> -> f32")
    r("    %sn = scalar.addf %sacc, %sw : f32")
    r("    scf.yield %sn : f32")
    r("  }")
    E = []
    epilogue(E, "%rt", "%cc", "%sum")
    R.extend("  " + l for l in E)
    r("}")
    r("kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    L.extend("  " + l for l in R)
    a_("}")
    return L


COMMON = """%c0 = index.constant 0 : index
%c1 = index.constant 1 : index
%c2 = index.constant 2 : index
%c4 = index.constant 4 : index
%c8 = index.constant 8 : index
%c16 = index.constant 16 : index
%c32 = index.constant 32 : index
%k24 = index.constant 24 : index
%o0 = index.constant 0 : offset""".split("\n")


def q8_kernel(m, s, u):
    t = tag(m, s, u)
    na = m // 2
    acc = f"@dt_acc_p_{t}"
    L = []
    a_ = L.append
    a_(f"// Launch contract of @q8_m1_rowdot: one workgroup of {s} SIMD groups per {m} output channels.")
    a_(f"kernel.def target(@dt_metal) @dtq8_{t}(%active_rows: index, %outputs_arg: index) {{")
    a_("  %c0 = index.constant 0 : index")
    a_("  %c1 = index.constant 1 : index")
    a_(f"  %cm = index.constant {m} : index")
    a_("  %n = index.assume %outputs_arg [range(%outputs_arg, 32, 1048576), multiple_of(%outputs_arg, 32)] : index")
    a_("  %active = index.cmp ugt, %active_rows, %c0 : index")
    a_("  %tiles = index.div %n, %cm : index")
    a_("  %wgs = scf.select %active, %tiles, %c0 : index")
    a_(f"  %thr = index.constant {32 * s} : index")
    a_("  kernel.launch.config workgroups(%wgs, %c1, %c1) workgroup_size(%thr, %c1, %c1) : index")
    a_("} launch(%inputs_arg: index, %outputs_arg: index, %span_arg: buffer, %input_arg: buffer, %weight_arg: buffer, %output_arg: buffer) {")
    B = list(COMMON)
    b_ = B.append
    b_("%span, %input, %weight, %output = buffer.assume.noalias %span_arg, %input_arg, %weight_arg, %output_arg : buffer, buffer, buffer, buffer")
    b_("%cap = config.get @flash_next.token_count : index")
    b_("%k = index.assume %inputs_arg [range(%inputs_arg, 512, 32768), multiple_of(%inputs_arg, 128)] : index")
    b_("%n = index.assume %outputs_arg [range(%outputs_arg, 32, 1048576), multiple_of(%outputs_arg, 32)] : index")
    b_(f"%red_b = index.constant {s * m * 16} : offset")
    b_("%red = buffer.alloca<workgroup> align(16) %red_b : buffer")
    b_("%hv = buffer.view %span[%o0] : buffer -> view<3xi32>")
    b_("%ew = view.load %hv[0] : view<3xi32> -> i32")
    b_("%ev = index.cast %ew : i32 to index")
    b_("%end = index.assume %ev [range(%ev, 0, %cap)] : index")
    b_("%has_work = index.cmp ugt, %end, %c0 : index")
    b_("scf.if %has_work {")
    I = []
    i_ = I.append
    i_("%tile = kernel.workgroup.id<x> : index")
    i_("%wave = kernel.subgroup.id : index")
    i_("%wi = kernel.workitem.id<x> : index")
    i_(f"%cm = index.constant {m} : index")
    i_("%ch0 = index.mul %tile, %cm : index")
    i_("%ch_last = index.sub %n, %c1 : index")
    i_(f"%acc = func.call {acc}(%k, %ch0, %ch_last, %cap, %end, %wave, %input, %weight) : "
       f"(index, index, index, index, index, index, buffer, buffer) -> (vector<{na}xf32>)")
    i_("%ov = buffer.view %output[%o0] : buffer -> view<[%cap]x[%n]xbf16>")

    def epi(E, t_, c_, s_):
        E.append(f"%chg_b = index.add %ch0, {c_} : index")
        E.append("%chg = index.assume %chg_b [ge(%chg_b, 0), lt(%chg_b, %n)] : index")
        E.append(f"%tg = index.assume {t_} [ge({t_}, 0), lt({t_}, %cap)] : index")
        E.append(f"%bv = scalar.fptrunc {s_} : f32 to bf16")
        E.append("view.store %bv, %ov[%tg, %chg] : bf16, view<[%cap]x[%n]xbf16>")
    I += reduce_block(m, s, na, epi)
    B.extend("  " + l for l in I)
    b_("}")
    b_("kernel.return")
    L.extend("  " + l for l in B)
    a_("}")
    return L


def qkvz_kernel(m, s, u):
    t = tag(m, s, u)
    na = m // 2
    acc = f"@dt_acc_p_{t}"
    L = []
    a_ = L.append
    a_("// Launch contract of @q8_m1_rowdot_qkvz: workgroup 0 also clears the GDN decode")
    a_(f"// counters; tiles of {m} channels below qkv_width/{m} project QKV, the rest Z.")
    a_(f"kernel.def target(@dt_metal) @dtq8_qkvz_{t}(%active_rows: index, %qkv_width: index, %z_width: index) {{")
    a_("  %c0 = index.constant 0 : index")
    a_("  %c1 = index.constant 1 : index")
    a_(f"  %cm = index.constant {m} : index")
    a_("  %qw = index.assume %qkv_width [range(%qkv_width, 32, 1048576), multiple_of(%qkv_width, 32)] : index")
    a_("  %zw = index.assume %z_width [range(%z_width, 32, 1048576), multiple_of(%z_width, 32)] : index")
    a_("  %tot = index.add %qw, %zw : index")
    a_("  %active = index.cmp ugt, %active_rows, %c0 : index")
    a_("  %tiles = index.div %tot, %cm : index")
    a_("  %wgs = scf.select %active, %tiles, %c0 : index")
    a_(f"  %thr = index.constant {32 * s} : index")
    a_("  kernel.launch.config workgroups(%wgs, %c1, %c1) workgroup_size(%thr, %c1, %c1) : index")
    a_("} launch(%qkv_cap: index, %inputs_arg: index, %qkv_w_arg: index, %z_w_arg: index, %counter_words: index, "
       "%span_arg: buffer, %input_arg: buffer, %qkv_w_buf: buffer, %z_w_buf: buffer, %qkv_arg: buffer, %z_arg: buffer, "
       "%counter_arg: buffer) {")
    B = list(COMMON)
    b_ = B.append
    b_("%span, %input, %qw_b, %zw_b, %qkv, %z, %counters = buffer.assume.noalias %span_arg, %input_arg, %qkv_w_buf, "
       "%z_w_buf, %qkv_arg, %z_arg, %counter_arg : buffer, buffer, buffer, buffer, buffer, buffer, buffer")
    b_("%cap = config.get @flash_next.token_count : index")
    b_("%qcap = index.assume %qkv_cap [range(%qkv_cap, 1, %cap)] : index")
    b_("%k = index.assume %inputs_arg [range(%inputs_arg, 512, 32768), multiple_of(%inputs_arg, 128)] : index")
    b_("%qw = index.assume %qkv_w_arg [range(%qkv_w_arg, 32, 1048576), multiple_of(%qkv_w_arg, 32)] : index")
    b_("%zw = index.assume %z_w_arg [range(%z_w_arg, 32, 1048576), multiple_of(%z_w_arg, 32)] : index")
    b_(f"%red_b = index.constant {s * m * 16} : offset")
    b_("%red = buffer.alloca<workgroup> align(16) %red_b : buffer")
    b_("%tile = kernel.workgroup.id<x> : index")
    b_("%wi = kernel.workitem.id<x> : index")
    b_("%is_wg0 = index.cmp eq, %tile, %c0 : index")
    b_("scf.if %is_wg0 {")
    b_("  %words = index.assume %counter_words [range(%counter_words, 0, 512)] : index")
    b_("  %cnt_v = buffer.view %counters[%o0] : buffer -> view<[%words]xi32>")
    b_("  %zero_w = scalar.constant 0 : i32")
    b_(f"  %nthr = index.constant {32 * s} : index")
    b_("  scf.for %word = [%wi to %words step %nthr] {")
    b_("    view.store %zero_w, %cnt_v[%word] : i32, view<[%words]xi32>")
    b_("  }")
    b_("}")
    b_("%hv = buffer.view %span[%o0] : buffer -> view<3xi32>")
    b_("%ew = view.load %hv[0] : view<3xi32> -> i32")
    b_("%ev = index.cast %ew : i32 to index")
    b_("%end = index.assume %ev [range(%ev, 0, %qcap)] : index")
    b_("%has_work = index.cmp ugt, %end, %c0 : index")
    b_("scf.if %has_work {")
    I = []
    i_ = I.append
    i_("%wave = kernel.subgroup.id : index")
    i_(f"%cm = index.constant {m} : index")
    i_("%q_tiles = index.div %qw, %cm : index")
    i_("%is_qkv = index.cmp ult, %tile, %q_tiles : index")
    i_("%z_tile = index.sub %tile, %q_tiles : index")
    i_("%ptile = scf.select %is_qkv, %tile, %z_tile : index")
    i_("%pn = scf.select %is_qkv, %qw, %zw : index")
    i_("%pw = scf.select %is_qkv, %qw_b, %zw_b : buffer")
    i_("%ch0 = index.mul %ptile, %cm : index")
    i_("%ch_last = index.sub %pn, %c1 : index")
    i_(f"%acc = func.call {acc}(%k, %ch0, %ch_last, %cap, %end, %wave, %input, %pw) : "
       f"(index, index, index, index, index, index, buffer, buffer) -> (vector<{na}xf32>)")
    i_("%qv = buffer.view %qkv[%o0] : buffer -> view<[%qcap]x[%qw]xbf16>")
    i_("%zv = buffer.view %z[%o0] : buffer -> view<[%cap]x[%zw]xbf16>")

    def epi(E, t_, c_, s_):
        E.append(f"%chg_b = index.add %ch0, {c_} : index")
        E.append(f"%bv = scalar.fptrunc {s_} : f32 to bf16")
        E.append("scf.if %is_qkv {")
        E.append("  %qc = index.assume %chg_b [ge(%chg_b, 0), lt(%chg_b, %qw)] : index")
        E.append(f"  %qt = index.assume {t_} [ge({t_}, 0), lt({t_}, %qcap)] : index")
        E.append("  view.store %bv, %qv[%qt, %qc] : bf16, view<[%qcap]x[%qw]xbf16>")
        E.append("} else {")
        E.append("  %zc = index.assume %chg_b [ge(%chg_b, 0), lt(%chg_b, %zw)] : index")
        E.append(f"  %zt = index.assume {t_} [ge({t_}, 0), lt({t_}, %cap)] : index")
        E.append("  view.store %bv, %zv[%zt, %zc] : bf16, view<[%cap]x[%zw]xbf16>")
        E.append("}")
    I += reduce_block(m, s, na, epi)
    B.extend("  " + l for l in I)
    b_("}")
    b_("kernel.return")
    L.extend("  " + l for l in B)
    a_("}")
    return L


def hcd_kernel(m, s, u):
    t = tag(m, s, u)
    na = m // 2
    acc = f"@dt_acc_g_{t}"
    L = []
    a_ = L.append
    a_(f"// Launch contract of @hc_down_m1_rowdot: rank/{m} workgroups of {s} SIMD groups for the")
    a_("// low-rank rows, one more for the four injection rows (its other rows repeat row 3, never stored).")
    a_(f"kernel.def target(@dt_metal) @dthcd_{t}(%active_rows: index) {{")
    a_("  %c0 = index.constant 0 : index")
    a_("  %c1 = index.constant 1 : index")
    a_(f"  %cm = index.constant {m} : index")
    a_("  %rank = config.get @flash_next.hc_rank : index")
    a_("  %proj = index.div %rank, %cm : index")
    a_("  %tot = index.add %proj, %c1 : index")
    a_("  %live = index.cmp ugt, %active_rows, %c0 : index")
    a_("  %groups = scf.select %live, %tot, %c0 : index")
    a_(f"  %thr = index.constant {32 * s} : index")
    a_("  kernel.launch.config workgroups(%groups, %c1, %c1) workgroup_size(%thr, %c1, %c1) : index")
    a_("} launch(%span_arg: buffer, %normalized_arg: buffer, %down_weight_arg: buffer, %injection_weight_arg: buffer, "
       "%lowrank_arg: buffer, %injection_arg: buffer) {")
    B = list(COMMON)
    b_ = B.append
    b_("%span, %normalized, %down_weight, %injection_weight, %lowrank, %injection = buffer.assume.noalias %span_arg, "
       "%normalized_arg, %down_weight_arg, %injection_weight_arg, %lowrank_arg, %injection_arg : buffer, buffer, buffer, "
       "buffer, buffer, buffer")
    b_("%cap = config.get @flash_next.token_count : index")
    b_("%hidden = config.get @flash_next.hidden : index")
    b_("%rank = config.get @flash_next.hc_rank : index")
    b_("%end = func.call @flash_next_token_count(%span, %cap) : (buffer, index) -> (index)")
    b_("%width = index.mul %hidden, %c4 : index")
    b_(f"%red_b = index.constant {s * m * 16} : offset")
    b_("%red = buffer.alloca<workgroup> align(16) %red_b : buffer")
    b_("%has_work = index.cmp ugt, %end, %c0 : index")
    b_("scf.if %has_work {")
    I = []
    i_ = I.append
    i_("%tile = kernel.workgroup.id<x> : index")
    i_("%wave = kernel.subgroup.id : index")
    i_("%wi = kernel.workitem.id<x> : index")
    i_(f"%cm = index.constant {m} : index")
    i_("%proj = index.div %rank, %cm : index")
    i_("%is_proj = index.cmp ult, %tile, %proj : index")
    i_("%ch0_p = index.mul %tile, %cm : index")
    i_("%ch0 = scf.select %is_proj, %ch0_p, %c0 : index")
    i_("%c3_i = index.constant 3 : index")
    i_("%rank_last = index.sub %rank, %c1 : index")
    i_("%ch_last = scf.select %is_proj, %rank_last, %c3_i : index")
    i_("%pw = scf.select %is_proj, %down_weight, %injection_weight : buffer")
    i_(f"%acc = func.call {acc}(%width, %ch0, %ch_last, %cap, %end, %wave, %normalized, %pw) : "
       f"(index, index, index, index, index, index, buffer, buffer) -> (vector<{na}xf32>)")
    i_("%lrv = buffer.view %lowrank[%o0] : buffer -> view<[%cap]x[%rank]xbf16>")
    i_("%iov = buffer.view %injection[%o0] : buffer -> view<[%cap]x4xf32>")
    i_("%quarter = scalar.constant 0.25 : f32")
    i_("%one = scalar.constant 1.0 : f32")
    i_("%two = scalar.constant 2.0 : f32")

    def epi(E, t_, c_, s_):
        E.append(f"%sc = scalar.mulf {s_}, %quarter : f32")
        E.append("%ng = scalar.negf %sc : f32")
        E.append("%ex = scalar.expf<afn> %ng : f32")
        E.append("%dn = scalar.addf %one, %ex : f32")
        E.append(f"%tg = index.assume {t_} [ge({t_}, 0), lt({t_}, %cap)] : index")
        E.append("scf.if %is_proj {")
        E.append("  %ac = scalar.divf %sc, %dn : f32")
        E.append("  %pk = scalar.fptrunc %ac : f32 to bf16")
        E.append(f"  %rr_b = index.add %ch0, {c_} : index")
        E.append("  %rr = index.assume %rr_b [ge(%rr_b, 0), lt(%rr_b, %rank)] : index")
        E.append("  view.store %pk, %lrv[%tg, %rr] : bf16, view<[%cap]x[%rank]xbf16>")
        E.append("} else {")
        E.append(f"  %inj_live = index.cmp ult, {c_}, %c4 : index")
        E.append("  scf.if %inj_live {")
        E.append("    %gt = scalar.divf %two, %dn : f32")
        E.append(f"    %ss = index.assume {c_} [ge({c_}, 0), lt({c_}, %c4)] : index")
        E.append("    view.store %gt, %iov[%tg, %ss] : f32, view<[%cap]x4xf32>")
        E.append("  }")
        E.append("}")
    I += reduce_block(m, s, na, epi)
    B.extend("  " + l for l in I)
    b_("}")
    b_("kernel.return")
    L.extend("  " + l for l in B)
    a_("}")
    return L


def main():
    doc = __doc__.split("\n\n")
    out = ["// Generated by metal_variants/gen_dec_tops.py; do not edit by hand.", "//"]
    for para in doc[2:]:
        if para.startswith("usage"):
            continue
        out += ["// " + l if l else "//" for l in para.split("\n")]
        out.append("//")
    out.append("")
    out.append("config.decl @flash_next.token_count : %value: index where [range(%value, 1, 32768)]")
    out.append("config.decl @flash_next.hidden : %value: index where [range(%value, 256, 16384), multiple_of(%value, 256)]")
    out.append("config.decl @flash_next.hc_rank : %value: index where [range(%value, 32, 2048), multiple_of(%value, 32)]")
    out.append("")
    out.append("func.decl @flash_next_token_count(%epoch: buffer, %capacity: index) -> (index)")
    out.append("")
    out.append("metal.target<apple9> @dt_metal {subgroup_size = 32}")
    out.append("")
    done = set()
    for cfgs, prepared, kernels in ((Q8_CFGS, True, (q8_kernel, qkvz_kernel)), (HCD_CFGS, False, (hcd_kernel,))):
        for m, s, u in cfgs:
            key = (m, s, u, prepared)
            if key not in done:
                done.add(key)
                _, lines = acc_func(m, s, u, prepared)
                out += lines
                out.append("")
            for kf in kernels:
                out += kf(m, s, u)
                out.append("")
    OUT.write_text("\n".join(out))
    print(f"wrote {OUT}")


SET2_DOC = """Set 2 (gen_dec_tops.py --set2 [OUT_FILE], default kernel/dec_tops2.loom;
wired by metal_dec_tops2.py, make_pkg_metal.py --metal-dec-tops2): more
configurations of the same @dtq8_<cfg> / @dtq8_qkvz_<cfg> providers, written
by the functions above, under their own target symbol so that the file links
beside dec_tops.loom. None of these configurations is in Q8_CFGS.

For a fixed S the arithmetic of one (channel, token) output does not depend
on M or U: the wave visits the same K32 blocks in the same ascending order,
each block product is the chain K0-15 then K16-31 from a zero accumulator,
the F16 scale is applied by the same fmaf, and the S partials are summed in
the same order 0..S-1. So S16 configurations here are meant to be bitwise
equal to @dtq8_m32s16u1 and S8 ones to @dtq8_qkvz_m32s8u2 (the rows4_ab
harness checks it). U shortens each wave's chain of dependent K iterations
(K/32/S blocks in K/32/(S*U) round trips); M16 doubles the workgroups."""

# Set 2 configurations: S16 (class of dtq8_m32s16u1) and S8 (class of
# dtq8_qkvz_m32s8u2).
Q8_CFGS2 = [(32, 16, 2), (32, 16, 4), (16, 16, 1), (16, 16, 2), (16, 16, 4), (16, 16, 8),
            (32, 8, 4), (16, 8, 4), (16, 8, 8)]
assert not set(Q8_CFGS2) & set(Q8_CFGS)


def main_set2(out):
    out_lines = ["// Generated by metal_variants/gen_dec_tops.py --set2; do not edit by hand.", "//"]
    out_lines += ["// " + l if l else "//" for l in SET2_DOC.split("\n")]
    out_lines.append("//")
    out_lines.append("// Contraction, operand layout and K permutation: see dec_tops.loom.")
    out_lines.append("")
    out_lines.append("config.decl @flash_next.token_count : %value: index where [range(%value, 1, 32768)]")
    out_lines.append("")
    out_lines.append("metal.target<apple9> @dt2_metal {subgroup_size = 32}")
    out_lines.append("")
    for m, s, u in Q8_CFGS2:
        _, lines = acc_func(m, s, u, True)
        out_lines += lines
        out_lines.append("")
        for kf in (q8_kernel, qkvz_kernel):
            out_lines += [l.replace("target(@dt_metal)", "target(@dt2_metal)") for l in kf(m, s, u)]
            out_lines.append("")
    out.write_text("\n".join(out_lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--set2":
        main_set2(pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else
                  pathlib.Path(__file__).resolve().parent / "kernel" / "dec_tops2.loom")
    else:
        main()
