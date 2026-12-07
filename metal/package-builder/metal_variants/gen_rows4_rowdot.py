"""Writes the Metal row-dot providers for decode packets of one to four rows
(metal_variants/kernel/rows4_{q8,hc,head}.loom), wired by metal_rows4.py.

usage: gen_rows4_rowdot.py [OUT_KERNEL_DIR]   (default: ./kernel next to this file)

Every provider computes each token row with the same operation chain as the
kernel it replaces (@q8_m1_rowdot, @q8_m1_rowdot_qkvz, @hc_down_m1_rowdot,
@hc_up_bfly4f_le15 / @hc_up_bfly4f_m1_exact, @head_q6_k_dot_m1): the same
lane -> K-block map, the same accumulator start and add order, the same
subgroup reduction and the same epilogue. What changes is how the rows share
work:

  *_a  token grid: grid x (the fastest-dispatched axis) carries the live
       rows, so a packet of four rows runs four times the waves of a one-row
       packet, each wave one row, and the workgroups of all rows that read
       the same weights are dispatched together (fetched from DRAM once,
       re-read from cache).
  *_b  shared weights: one wave loads and converts each weight block once
       and applies it to every live row of a 4-row chunk (a chunk with one
       live row takes the one-row code).

and how a wave issues its loads: the block loop of the shipped helpers is a
rolled scf.for (the Metal emitter puts a thread-scope fence in every loop
header, so each iteration's loads wait for the previous one) taking one
channel per pass; here the blocks of the real shapes (K = 512, 2048, 4096,
8192) are unrolled and one pass takes all four channels of a group. Other
K values call the shipped helper.
"""
import pathlib
import sys

OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent / "kernel"

RAW_TERM = "func.call pure @flash_next_q8_raw_term"
RAW_SIG = ": (vector<32xi8>, f32, vector<32xbf16>) -> (f32)"


def ind(text, n):
    pad = " " * n
    return "".join(pad + l + "\n" if l else "\n" for l in text.rstrip("\n").split("\n"))


# ---------------------------------------------------------------------------
# Dense Q8_0, prepared four-channel layout (kernel/q8.loom:137): per group,
# a scale plane of blocks x 4 f16 (8 B per block), then a code plane of
# blocks x 4 x 32 codes (128 B per block). Channel c of block b: scale at
# group + 8b + 2c, codes at group + 8*blocks + 128b + 32c.
# ---------------------------------------------------------------------------
Q8_SPECIAL_K = (512, 2048, 4096)


def q8_body(k, ntok):
    """Body of @q8r4_g4_k{k}_t{ntok}: output channels 4*grp..4*grp+3 for tokens
    t0..t0+ntok-1 (rows past %end are computed on token t0 and not stored)."""
    blocks = k // 32
    nb = (blocks + 31) // 32
    guard = blocks % 32 != 0
    L = []
    a = L.append
    a("%c0 = index.constant 0 : index")
    a("%c1 = index.constant 1 : index")
    a("%c2 = index.constant 2 : index")
    a("%c3 = index.constant 3 : index")
    a("%c4 = index.constant 4 : index")
    a(f"%blocks = index.constant {blocks} : index")
    a("%zf = scalar.constant 0.0 : f32")
    a("%zero4 = vector.splatf 0.0 : vector<4xf32>")
    a(f"%gbytes = index.constant {blocks * 136} : offset")
    a(f"%cplane_d = index.constant {blocks * 8} : offset")
    a(f"%xrow_b = index.constant {k * 2} : offset")
    a("%s_step = index.constant 8 : offset")
    a("%c_step = index.constant 128 : offset")
    a("%x_step = index.constant 64 : offset")
    a("%c32o = index.constant 32 : offset")
    a("%c64o = index.constant 64 : offset")
    a("%c96o = index.constant 96 : offset")
    a("%gorg = index.scale %grp, %gbytes : index, offset -> offset")
    a("%cplane = index.add %gorg, %cplane_d : offset")
    a("%leader = index.cmp eq, %lane, %c0 : index")
    a("%row0 = index.mul %grp, %c4 : index")
    a("%row1 = index.add %row0, %c1 : index")
    a("%row2 = index.add %row0, %c2 : index")
    a("%row3 = index.add %row0, %c3 : index")
    for j in range(ntok):
        if j == 0:
            a("%tr0 = index.add %t0, %c0 : index")
        else:
            a(f"%tr{j} = index.add %t0, %c{j} : index")
        a(f"%lv{j} = index.cmp ult, %tr{j}, %end : index")
        a(f"%tk{j} = scf.select %lv{j}, %tr{j}, %t0 : index")
        a(f"%xo{j} = index.scale %tk{j}, %xrow_b : index, offset -> offset")
    coff = ["", "%c32o", "%c64o", "%c96o"]
    for i in range(nb):
        if i == 0:
            a("%b0 = index.add %lane, %c0 : index")
        else:
            a(f"%bstep{i} = index.constant {32 * i} : index")
            a(f"%b{i} = index.add %lane, %bstep{i} : index")
        if guard:
            a(f"%ok{i} = index.cmp ult, %b{i}, %blocks : index")
            a(f"%bs{i} = scf.select %ok{i}, %b{i}, %c0 : index")
        else:
            a(f"%bs{i} = index.add %b{i}, %c0 : index")
        a(f"%so{i} = index.scale %bs{i}, %s_step : index, offset -> offset")
        a(f"%sa{i} = index.add %gorg, %so{i} : offset")
        a(f"%sv{i} = buffer.view %weight[%sa{i}] : buffer -> view<4xf16>")
        a(f"%sh{i} = vector.load %sv{i}[%c0] : view<4xf16> -> vector<4xf16>")
        for c in range(4):
            a(f"%sh{i}_{c} = vector.extract %sh{i}[%c{c}] : vector<4xf16> -> f16")
            a(f"%sf{i}_{c} = scalar.extf %sh{i}_{c} : f16 to f32")
        a(f"%co{i} = index.scale %bs{i}, %c_step : index, offset -> offset")
        a(f"%ca{i} = index.add %cplane, %co{i} : offset")
        for c in range(4):
            src = f"%ca{i}" if c == 0 else f"%cc{i}_{c}"
            if c:
                a(f"%cc{i}_{c} = index.add %ca{i}, {coff[c]} : offset")
            a(f"%cv{i}_{c} = buffer.view %weight[{src}] : buffer -> view<16xi16>")
            a(f"%cw{i}_{c} = vector.load %cv{i}_{c}[%c0] : view<16xi16> -> vector<16xi16>")
            a(f"%cd{i}_{c} = vector.bitcast %cw{i}_{c} : vector<16xi16> to vector<32xi8>")
        a(f"%xd{i} = index.scale %bs{i}, %x_step : index, offset -> offset")
        for j in range(ntok):
            a(f"%xa{i}_{j} = index.add %xo{j}, %xd{i} : offset")
            a(f"%xv{i}_{j} = buffer.view %input[%xa{i}_{j}] : buffer -> view<32xi16>")
            a(f"%xw{i}_{j} = vector.load %xv{i}_{j}[%c0] : view<32xi16> -> vector<32xi16>")
            a(f"%x{i}_{j} = vector.bitcast %xw{i}_{j} : vector<32xi16> to vector<32xbf16>")
        for j in range(ntok):
            for c in range(4):
                prev = "%zf" if i == 0 else f"%a{i - 1}_{c}_{j}"
                a(f"%tm{i}_{c}_{j} = {RAW_TERM}(%cd{i}_{c}, %sf{i}_{c}, %x{i}_{j}) {RAW_SIG}")
                if guard:
                    a(f"%ar{i}_{c}_{j} = scalar.addf {prev}, %tm{i}_{c}_{j} : f32")
                    a(f"%a{i}_{c}_{j} = scf.select %ok{i}, %ar{i}_{c}_{j}, {prev} : f32")
                else:
                    a(f"%a{i}_{c}_{j} = scalar.addf {prev}, %tm{i}_{c}_{j} : f32")
    last = nb - 1
    a("%ov = buffer.view %output[%o0] : buffer -> view<[%out_cap]x[%n]xbf16>")
    for j in range(ntok):
        a(f"%v{j}_0 = vector.insert %a{last}_0_{j} into %zero4[%c0] : f32, vector<4xf32>")
        a(f"%v{j}_1 = vector.insert %a{last}_1_{j} into %v{j}_0[%c1] : f32, vector<4xf32>")
        a(f"%v{j}_2 = vector.insert %a{last}_2_{j} into %v{j}_1[%c2] : f32, vector<4xf32>")
        a(f"%v{j}_3 = vector.insert %a{last}_3_{j} into %v{j}_2[%c3] : f32, vector<4xf32>")
        a(f"%sums{j} = kernel.subgroup.reduce<addf> %v{j}_3 : vector<4xf32>")
        a(f"%pub{j} = scalar.andi %leader, %lv{j} : i1")
        a(f"scf.if %pub{j} {{")
        a(f"  %ta{j} = index.assume %tk{j} [ge(%tk{j}, 0), lt(%tk{j}, %out_cap)] : index")
        for c in range(4):
            a(f"  %r{j}_{c} = index.assume %row{c} [ge(%row{c}, 0), lt(%row{c}, %n)] : index")
            a(f"  %e{j}_{c} = vector.extract %sums{j}[%c{c}] : vector<4xf32> -> f32")
            a(f"  %pk{j}_{c} = scalar.fptrunc %e{j}_{c} : f32 to bf16")
            a(f"  view.store %pk{j}_{c}, %ov[%ta{j}, %r{j}_{c}] : bf16, view<[%out_cap]x[%n]xbf16>")
        a("}")
    head = (f"func.def inline @q8r4_g4_k{k}_t{ntok}(%n: index, %out_cap: index, %t0: index, %end: index, "
            "%grp: index, %lane: index, %input: buffer, %weight: buffer, %output: buffer) {\n"
            "  %o0 = index.constant 0 : offset\n")
    return head + ind("\n".join(L), 2) + "  func.return\n}\n\n"


Q8_GENERIC = """// One token through the shipped per-token body of @q8_m1_group4
// (metal_variants/kernel/q8_m1_rowdot.loom), for K without an unrolled body.
func.def inline @q8r4_g4_generic(%k: index, %n: index, %out_cap: index, %tok: index, %grp: index, %lane: index, %input: buffer, %weight: buffer, %output: buffer) {
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c3 = index.constant 3 : index
  %c4 = index.constant 4 : index
  %c32 = index.constant 32 : index
  %prepared = scalar.constant true : i1
  %o0 = index.constant 0 : offset
  %zero4 = vector.splatf 0.0 : vector<4xf32>
  %row0 = index.mul %grp, %c4 : index
  %row1 = index.add %row0, %c1 : index
  %row2 = index.add %row0, %c2 : index
  %row3 = index.add %row0, %c3 : index
  %leader = index.cmp eq, %lane, %c0 : index
  %ov = buffer.view %output[%o0] : buffer -> view<[%out_cap]x[%n]xbf16>
  %next = index.add %tok, %c1 : index
  %p0 = func.call @flash_next_q8_projection_partial(%prepared, %k, %c1, %c1, %tok, %next, %row0, %lane, %c32, %input, %weight) : (i1, index, index, index, index, index, index, index, index, buffer, buffer) -> (vector<[%c1]xf32>)
  %p1 = func.call @flash_next_q8_projection_partial(%prepared, %k, %c1, %c1, %tok, %next, %row1, %lane, %c32, %input, %weight) : (i1, index, index, index, index, index, index, index, index, buffer, buffer) -> (vector<[%c1]xf32>)
  %p2 = func.call @flash_next_q8_projection_partial(%prepared, %k, %c1, %c1, %tok, %next, %row2, %lane, %c32, %input, %weight) : (i1, index, index, index, index, index, index, index, index, buffer, buffer) -> (vector<[%c1]xf32>)
  %p3 = func.call @flash_next_q8_projection_partial(%prepared, %k, %c1, %c1, %tok, %next, %row3, %lane, %c32, %input, %weight) : (i1, index, index, index, index, index, index, index, index, buffer, buffer) -> (vector<[%c1]xf32>)
  %s0 = vector.extract %p0[%c0] : vector<[%c1]xf32> -> f32
  %s1 = vector.extract %p1[%c0] : vector<[%c1]xf32> -> f32
  %s2 = vector.extract %p2[%c0] : vector<[%c1]xf32> -> f32
  %s3 = vector.extract %p3[%c0] : vector<[%c1]xf32> -> f32
  %v0 = vector.insert %s0 into %zero4[%c0] : f32, vector<4xf32>
  %v1 = vector.insert %s1 into %v0[%c1] : f32, vector<4xf32>
  %v2 = vector.insert %s2 into %v1[%c2] : f32, vector<4xf32>
  %v3 = vector.insert %s3 into %v2[%c3] : f32, vector<4xf32>
  %sums = kernel.subgroup.reduce<addf> %v3 : vector<4xf32>
  scf.if %leader {
    %t = index.assume %tok [ge(%tok, 0), lt(%tok, %out_cap)] : index
    %r0 = index.assume %row0 [ge(%row0, 0), lt(%row0, %n)] : index
    %r1 = index.assume %row1 [ge(%row1, 0), lt(%row1, %n)] : index
    %r2 = index.assume %row2 [ge(%row2, 0), lt(%row2, %n)] : index
    %r3 = index.assume %row3 [ge(%row3, 0), lt(%row3, %n)] : index
    %e0 = vector.extract %sums[%c0] : vector<4xf32> -> f32
    %e1 = vector.extract %sums[%c1] : vector<4xf32> -> f32
    %e2 = vector.extract %sums[%c2] : vector<4xf32> -> f32
    %e3 = vector.extract %sums[%c3] : vector<4xf32> -> f32
    %b0 = scalar.fptrunc %e0 : f32 to bf16
    %b1 = scalar.fptrunc %e1 : f32 to bf16
    %b2 = scalar.fptrunc %e2 : f32 to bf16
    %b3 = scalar.fptrunc %e3 : f32 to bf16
    view.store %b0, %ov[%t, %r0] : bf16, view<[%out_cap]x[%n]xbf16>
    view.store %b1, %ov[%t, %r1] : bf16, view<[%out_cap]x[%n]xbf16>
    view.store %b2, %ov[%t, %r2] : bf16, view<[%out_cap]x[%n]xbf16>
    view.store %b3, %ov[%t, %r3] : bf16, view<[%out_cap]x[%n]xbf16>
  }
  func.return
}

"""

Q8_ARGS = "(%k: index, %n: index, %out_cap: index, %t0: index, %end: index, %grp: index, %lane: index, %input: buffer, %weight: buffer, %output: buffer)"
Q8_CALL_TYPES = "(index, index, index, index, index, index, buffer, buffer, buffer)"


def q8_dispatch(ntok):
    """@q8r4_g4_t{ntok}: selects the unrolled body for K, else the generic body
    for each live token of the chunk."""
    def chain(ks):
        if not ks:
            if ntok == 1:
                return ("func.call @q8r4_g4_generic(%k, %n, %out_cap, %t0, %grp, %lane, %input, %weight, %output) : "
                        "(index, index, index, index, index, index, buffer, buffer, buffer)\n")
            return ("%c4g = index.constant 4 : index\n"
                    "%t4g = index.add %t0, %c4g : index\n"
                    "%stopg = index.min %t4g, %end : index\n"
                    "%c1g = index.constant 1 : index\n"
                    "scf.for %tg = [%t0 to %stopg step %c1g] {\n"
                    "  func.call @q8r4_g4_generic(%k, %n, %out_cap, %tg, %grp, %lane, %input, %weight, %output) : "
                    "(index, index, index, index, index, index, buffer, buffer, buffer)\n"
                    "}\n")
        k = ks[0]
        return (f"%ck{k} = index.constant {k} : index\n"
                f"%is{k} = index.cmp eq, %k, %ck{k} : index\n"
                f"scf.if %is{k} {{\n"
                f"  func.call @q8r4_g4_k{k}_t{ntok}(%n, %out_cap, %t0, %end, %grp, %lane, %input, %weight, %output) : "
                f"{Q8_CALL_TYPES}\n"
                "} else {\n" + ind(chain(ks[1:]), 2) + "}\n")
    return (f"func.def inline @q8r4_g4_t{ntok}{Q8_ARGS} {{\n" + ind(chain(list(Q8_SPECIAL_K)), 2)
            + "  func.return\n}\n\n")


Q8_DISPATCH_TYPES = "(index, index, index, index, index, index, index, buffer, buffer, buffer)"


def q8_tokens(mode, k, n, cap, end, grp, weight, output, extra_indent=4):
    """Token loop of a kernel body: a = grid-y stride, b = 4-row chunks."""
    if mode == "a":
        s = (f"%ty0 = kernel.workgroup.id<x> : index\n"
             f"%tys = kernel.workgroup.count<x> : index\n"
             f"scf.for %tok = [%ty0 to {end} step %tys] {{\n"
             f"  func.call @q8r4_g4_t1({k}, {n}, {cap}, %tok, {end}, {grp}, %lane, %input, {weight}, {output}) : "
             f"{Q8_DISPATCH_TYPES}\n"
             "}\n")
    else:
        s = ("%c1t = index.constant 1 : index\n"
             "%c4t = index.constant 4 : index\n"
             "%c0t = index.constant 0 : index\n"
             f"scf.for %t0 = [%c0t to {end} step %c4t] {{\n"
             f"  %rem = index.sub {end}, %t0 : index\n"
             "  %one = index.cmp eq, %rem, %c1t : index\n"
             "  scf.if %one {\n"
             f"    func.call @q8r4_g4_t1({k}, {n}, {cap}, %t0, {end}, {grp}, %lane, %input, {weight}, {output}) : "
             f"{Q8_DISPATCH_TYPES}\n"
             "  } else {\n"
             f"    func.call @q8r4_g4_t4({k}, {n}, {cap}, %t0, {end}, {grp}, %lane, %input, {weight}, {output}) : "
             f"{Q8_DISPATCH_TYPES}\n"
             "  }\n"
             "}\n")
    return ind(s, extra_indent)


def q8_kernels(mode):
    grid = "%ty, %wgs" if mode == "a" else "%wgs, %c1"
    gaxis = "y" if mode == "a" else "x"
    ycalc = "  %c4 = index.constant 4 : index\n  %ty = index.min %active_rows, %c4 : index\n" if mode == "a" else ""
    what = ("grid x (the fast axis) = min(live rows, 4) carries the rows, one row per wave" if mode == "a"
            else "each wave applies every weight block to all live rows of a 4-row chunk")
    dense = f"""// Launch contract of @q8_dec_g4_le4_8w / @q8_m1_rowdot; {what}.
kernel.def target(@q8_rows4_metal) @q8r4_rowdot_{mode}(%active_rows: index, %outputs_arg: index) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
{ycalc}  %n = index.assume %outputs_arg [range(%outputs_arg, 32, 1048576), multiple_of(%outputs_arg, 32)] : index
  %active = index.cmp ugt, %active_rows, %c0 : index
  %w_act = index.div %n, %c32 : index
  %wgs = scf.select %active, %w_act, %c0 : index
  %thr = index.constant 256 : index
  kernel.launch.config workgroups({grid}, %c1) workgroup_size(%thr, %c1, %c1) : index
}} launch(%inputs_arg: index, %outputs_arg: index, %span_arg: buffer, %input_arg: buffer, %weight_arg: buffer, %output_arg: buffer) {{
  %span, %input, %weight, %output = buffer.assume.noalias %span_arg, %input_arg, %weight_arg, %output_arg : buffer, buffer, buffer, buffer
  %cap = config.get @flash_next.token_count : index
  %k = index.assume %inputs_arg [range(%inputs_arg, 512, 32768), multiple_of(%inputs_arg, 128)] : index
  %n = index.assume %outputs_arg [range(%outputs_arg, 32, 1048576), multiple_of(%outputs_arg, 32)] : index
  %o0 = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c8 = index.constant 8 : index
  %hv = buffer.view %span[%o0] : buffer -> view<3xi32>
  %ew = view.load %hv[0] : view<3xi32> -> i32
  %ev = index.cast %ew : i32 to index
  %end = index.assume %ev [range(%ev, 0, %cap)] : index
  %has_work = index.cmp ugt, %end, %c0 : index
  scf.if %has_work {{
    %wg = kernel.workgroup.id<{gaxis}> : index
    %wave = kernel.subgroup.id : index
    %lane = kernel.subgroup.lane.id : index
    %grp = index.madd %wg, %c8, %wave : index
{q8_tokens(mode, "%k", "%n", "%cap", "%end", "%grp", "%weight", "%output")}  }}
  kernel.return
}}

// Launch contract of @q8_dec_qkvz_le4_8w / @q8_m1_rowdot_qkvz: workgroup
// (0, 0) clears the GDN decode counters; workgroups below qkv_width/32
// project QKV, the rest Z; {what}.
kernel.def target(@q8_rows4_metal) @q8r4_rowdot_qkvz_{mode}(%active_rows: index, %qkv_width: index, %z_width: index) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
{ycalc}  %qw = index.assume %qkv_width [range(%qkv_width, 32, 1048576), multiple_of(%qkv_width, 32)] : index
  %zw = index.assume %z_width [range(%z_width, 32, 1048576), multiple_of(%z_width, 32)] : index
  %tot = index.add %qw, %zw : index
  %active = index.cmp ugt, %active_rows, %c0 : index
  %w_act = index.div %tot, %c32 : index
  %wgs = scf.select %active, %w_act, %c0 : index
  %thr = index.constant 256 : index
  kernel.launch.config workgroups({grid}, %c1) workgroup_size(%thr, %c1, %c1) : index
}} launch(%qkv_cap: index, %inputs_arg: index, %qkv_w_arg: index, %z_w_arg: index, %counter_words: index, %span_arg: buffer, %input_arg: buffer, %qkv_w_buf: buffer, %z_w_buf: buffer, %qkv_arg: buffer, %z_arg: buffer, %counter_arg: buffer) {{
  %span, %input, %qw_b, %zw_b, %qkv, %z, %counters = buffer.assume.noalias %span_arg, %input_arg, %qkv_w_buf, %z_w_buf, %qkv_arg, %z_arg, %counter_arg : buffer, buffer, buffer, buffer, buffer, buffer, buffer
  %cap = config.get @flash_next.token_count : index
  %qcap = index.assume %qkv_cap [range(%qkv_cap, 1, %cap)] : index
  %k = index.assume %inputs_arg [range(%inputs_arg, 512, 32768), multiple_of(%inputs_arg, 128)] : index
  %qw = index.assume %qkv_w_arg [range(%qkv_w_arg, 32, 1048576), multiple_of(%qkv_w_arg, 32)] : index
  %zw = index.assume %z_w_arg [range(%z_w_arg, 32, 1048576), multiple_of(%z_w_arg, 32)] : index
  %o0 = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c8 = index.constant 8 : index
  %c32 = index.constant 32 : index
  %wg = kernel.workgroup.id<{gaxis}> : index
  %wgy = kernel.workgroup.id<{"x" if mode == "a" else "y"}> : index
  %wi = kernel.workitem.id<x> : index
  %is_wg0x = index.cmp eq, %wg, %c0 : index
  %is_wg0y = index.cmp eq, %wgy, %c0 : index
  %is_wg0 = scalar.andi %is_wg0x, %is_wg0y : i1
  scf.if %is_wg0 {{
    func.call @flash_next_gdn_decode_clear(%counter_words, %wi, %counters) : (index, index, buffer)
  }}
  %hv = buffer.view %span[%o0] : buffer -> view<3xi32>
  %ew = view.load %hv[0] : view<3xi32> -> i32
  %ev = index.cast %ew : i32 to index
  %end = index.assume %ev [range(%ev, 0, %qcap)] : index
  %has_work = index.cmp ugt, %end, %c0 : index
  scf.if %has_work {{
    %wave = kernel.subgroup.id : index
    %lane = kernel.subgroup.lane.id : index
    %q_wgs = index.div %qw, %c32 : index
    %is_qkv = index.cmp ult, %wg, %q_wgs : index
    scf.if %is_qkv {{
      %grp = index.madd %wg, %c8, %wave : index
{q8_tokens(mode, "%k", "%qw", "%qcap", "%end", "%grp", "%qw_b", "%qkv", 6)}    }} else {{
      %zwg = index.sub %wg, %q_wgs : index
      %zgrp = index.madd %zwg, %c8, %wave : index
{q8_tokens(mode, "%k", "%zw", "%cap", "%end", "%zgrp", "%zw_b", "%z", 6)}    }}
  }}
  kernel.return
}}

"""
    return dense


Q8_HEADER = """// GENERATED by metal_variants/gen_rows4_rowdot.py; edit the generator.
//
// Metal providers of the dense Q8_0 decode projections for packets of one to
// four live rows (dot_packet 2 and 3), with the launch contracts of
// @q8_m1_rowdot and @q8_m1_rowdot_qkvz (metal_variants/kernel/q8_m1_rowdot.loom),
// so the dispatch swaps only the kernel symbol (metal_rows4.py).
//
// Each output channel of each row is the sum chain of @flash_next_q8_row_dot
// (kernel/q8.loom:34): lane l adds the terms of K blocks l, l+32, ... in
// ascending order to an accumulator that starts at 0.0, each term the block
// dot of BF16-exact codes times the F32 block scale (@flash_next_q8_raw_term,
// the same conversion, dot2f and reduction as @flash_next_q8_block_dot); the
// four channels of a group are then reduced together as one vector<4xf32>, as
// in @q8_m1_group4. Only the work sharing differs (see the generator):
// _a takes the live rows on grid x (fast axis), _b applies each weight block to all rows
// of a 4-row chunk in one wave. In both, one lane loads the 136 B of all four
// channels of its block in one pass (the shipped helper takes one channel per
// pass), and K = 512, 2048, 4096 are unrolled. Codes and activations load
// as i16 vectors (2-byte alignment, which the shipped loads also assume).

config.decl @flash_next.token_count : %value: index where [range(%value, 1, 32768)]

func.decl @flash_next_gdn_decode_clear(%counter_words: index, %thread: index, %counters: buffer)

func.decl @flash_next_q8_projection_partial(%prepared: i1, %width: index, %group_size: index, %batch_size: index, %first: index, %end: index, %row: index, %lane: index, %stride: index, %input: buffer, %weight: buffer) -> (vector<[%group_size]xf32>)

func.decl pure @flash_next_q8_raw_term(%packed_codes: vector<32xi8>, %scale: f32, %values: vector<32xbf16>) -> (f32)

metal.target<apple9> @q8_rows4_metal {subgroup_size = 32}

"""


def gen_q8():
    s = Q8_HEADER + Q8_GENERIC
    for k in Q8_SPECIAL_K:
        for t in (1, 4):
            s += q8_body(k, t)
    s += q8_dispatch(1) + q8_dispatch(4)
    s += q8_kernels("a") + q8_kernels("b")
    return s


# ---------------------------------------------------------------------------
# Hyper-connection down (interleaved GGUF Q8_0 rows of 8192 inputs: 256 blocks
# of 34 B, 8704 B per row) and up (token-grid @hc_up_bfly4f_m1_exact).
# ---------------------------------------------------------------------------
HC_HIDDEN = 2048


def hc_down_dot(ntok):
    """@hcr4_down_dot_t{ntok}: subgroup sums of row %row for tokens t0.. (rows
    past %end use token t0), the chain of @flash_next_q8_row_dot at K = 8192."""
    width = HC_HIDDEN * 4
    blocks = width // 32
    nb = blocks // 32
    L = []
    a = L.append
    a("%c0 = index.constant 0 : index")
    a("%zf = scalar.constant 0.0 : f32")
    a(f"%row_b = index.constant {blocks * 34} : offset")
    a("%blk_b = index.constant 34 : offset")
    a("%scale_b = index.constant 2 : offset")
    a(f"%xrow_b = index.constant {width * 2} : offset")
    a("%x_step = index.constant 64 : offset")
    a("%rorg = index.scale %row, %row_b : index, offset -> offset")
    for j in range(ntok):
        a(f"%tr{j} = index.add %t0, %c{j}j : index" if j else "%tr0 = index.add %t0, %c0 : index")
    # constants for token offsets
    pre = []
    for j in range(1, ntok):
        pre.append(f"%c{j}j = index.constant {j} : index")
    L[1:1] = pre
    for j in range(ntok):
        a(f"%lv{j} = index.cmp ult, %tr{j}, %end : index")
        a(f"%tk{j} = scf.select %lv{j}, %tr{j}, %t0 : index")
        a(f"%xo{j} = index.scale %tk{j}, %xrow_b : index, offset -> offset")
    for i in range(nb):
        if i == 0:
            a("%b0 = index.add %lane, %c0 : index")
        else:
            a(f"%bstep{i} = index.constant {32 * i} : index")
            a(f"%b{i} = index.add %lane, %bstep{i} : index")
        a(f"%bo{i} = index.scale %b{i}, %blk_b : index, offset -> offset")
        a(f"%sa{i} = index.add %rorg, %bo{i} : offset")
        a(f"%ca{i} = index.add %sa{i}, %scale_b : offset")
        a(f"%sv{i} = buffer.view %weight[%sa{i}] : buffer -> view<1xf16>")
        a(f"%sh{i} = view.load %sv{i}[0] : view<1xf16> -> f16")
        a(f"%sf{i} = scalar.extf %sh{i} : f16 to f32")
        a(f"%cv{i} = buffer.view %weight[%ca{i}] : buffer -> view<16xi16>")
        a(f"%cw{i} = vector.load %cv{i}[%c0] : view<16xi16> -> vector<16xi16>")
        a(f"%cd{i} = vector.bitcast %cw{i} : vector<16xi16> to vector<32xi8>")
        a(f"%xd{i} = index.scale %b{i}, %x_step : index, offset -> offset")
        for j in range(ntok):
            a(f"%xa{i}_{j} = index.add %xo{j}, %xd{i} : offset")
            a(f"%xv{i}_{j} = buffer.view %input[%xa{i}_{j}] : buffer -> view<32xi16>")
            a(f"%xw{i}_{j} = vector.load %xv{i}_{j}[%c0] : view<32xi16> -> vector<32xi16>")
            a(f"%x{i}_{j} = vector.bitcast %xw{i}_{j} : vector<32xi16> to vector<32xbf16>")
        for j in range(ntok):
            prev = "%zf" if i == 0 else f"%a{i - 1}_{j}"
            a(f"%tm{i}_{j} = {RAW_TERM}(%cd{i}, %sf{i}, %x{i}_{j}) {RAW_SIG}")
            a(f"%a{i}_{j} = scalar.addf {prev}, %tm{i}_{j} : f32")
    for j in range(ntok):
        a(f"%s{j} = kernel.subgroup.reduce<addf> %a{nb - 1}_{j} : f32")
    rets = ", ".join(f"%s{j}" for j in range(ntok))
    types = ", ".join("f32" for _ in range(ntok))
    a(f"func.return {rets} : {types}")
    return (f"func.def inline @hcr4_down_dot_t{ntok}(%row: index, %t0: index, %end: index, %lane: index, "
            f"%input: buffer, %weight: buffer) -> ({types}) {{\n" + ind("\n".join(L), 2) + "}\n\n")


HC_LOWRANK_EPI = """%sc{j} = scalar.mulf %sum{j}, %quarter : f32
%ng{j} = scalar.negf %sc{j} : f32
%ex{j} = scalar.expf<afn> %ng{j} : f32
%dn{j} = scalar.addf %one, %ex{j} : f32
%ac{j} = scalar.divf %sc{j}, %dn{j} : f32
%pk{j} = scalar.fptrunc %ac{j} : f32 to bf16
%ta{j} = index.assume {tok} [ge({tok}, 0), lt({tok}, %tokens)] : index
%r{j} = index.assume %row [ge(%row, 0), lt(%row, %rank)] : index
view.store %pk{j}, %ov[%ta{j}, %r{j}] : bf16, view<[%tokens]x[%rank]xbf16>
"""
HC_INJ_EPI = """%sc{j} = scalar.mulf %sum{j}, %quarter : f32
%ng{j} = scalar.negf %sc{j} : f32
%ex{j} = scalar.expf<afn> %ng{j} : f32
%dn{j} = scalar.addf %one, %ex{j} : f32
%gt{j} = scalar.divf %two, %dn{j} : f32
%ta{j} = index.assume {tok} [ge({tok}, 0), lt({tok}, %tokens)] : index
%s{j} = index.assume %inj_row [ge(%inj_row, 0), lt(%inj_row, %c4)] : index
view.store %gt{j}, %iov[%ta{j}, %s{j}] : f32, view<[%tokens]x4xf32>
"""


def hc_down_part(mode, row, weight, epi, guard_name):
    """Body of one hc_down branch (low-rank or injection) for both modes."""
    width = HC_HIDDEN * 4
    gen_call = (f"%part = func.call @flash_next_q8_batch_partial(%width, %c1, %c1, %gtok, %gnext, {row}, %lane, "
                f"%c32, %normalized, {weight}) : (index, index, index, index, index, index, index, index, buffer, "
                "buffer) -> (vector<[%c1]xf32>)\n"
                "%lane_sum = vector.extract %part[%c0] : vector<[%c1]xf32> -> f32\n"
                "%sum0 = kernel.subgroup.reduce<addf> %lane_sum : f32\n"
                "scf.if %leader {\n" + ind(epi.format(j=0, tok="%gtok"), 2) + "}\n")
    generic_loop = ("scf.for %gtok = [%gfirst to %gstop step %gstep] {\n"
                    "  %gnext = index.add %gtok, %c1 : index\n" + ind(gen_call, 2) + "}\n")

    def fast(ntok, tok0):
        rets = ", ".join(f"%sum{j}" for j in range(ntok))
        types = ", ".join("index, index, index, index, buffer, buffer".split(", "))
        s = (f"{rets} = func.call @hcr4_down_dot_t{ntok}({row}, {tok0}, %end, %lane, %normalized, {weight}) : "
             f"({types}) -> ({', '.join('f32' for _ in range(ntok))})\n")
        for j in range(ntok):
            tok = f"%tj{j}"
            s += f"%cj{j} = index.constant {j} : index\n" if j else ""
            s += f"%tj{j} = index.add {tok0}, %c{'j' + str(j) if j else '0'} : index\n".replace("%cj0", "%c0")
            s += f"%lj{j} = index.cmp ult, %tj{j}, %end : index\n"
            s += f"%pj{j} = scalar.andi %leader, %lj{j} : i1\n"
            s += f"scf.if %pj{j} {{\n" + ind(epi.format(j=j, tok=tok), 2) + "}\n"
        return s

    if mode == "a":
        body = ("%ty0 = kernel.workgroup.id<x> : index\n"
                "%tys = kernel.workgroup.count<x> : index\n"
                f"%w8k = index.constant {width} : index\n"
                "%fast = index.cmp eq, %width, %w8k : index\n"
                "scf.if %fast {\n"
                "  scf.for %tok = [%ty0 to %end step %tys] {\n" + ind(fast(1, "%tok"), 4) + "  }\n"
                "} else {\n"
                "  %gfirst = index.add %ty0, %c0 : index\n"
                "  %gstop = index.add %end, %c0 : index\n"
                "  %gstep = index.add %tys, %c0 : index\n" + ind(generic_loop, 2) + "}\n")
    else:
        body = (f"%w8k = index.constant {width} : index\n"
                "%fast = index.cmp eq, %width, %w8k : index\n"
                "scf.if %fast {\n"
                "  scf.for %t0 = [%c0 to %end step %c4] {\n"
                "    %rem = index.sub %end, %t0 : index\n"
                "    %one_row = index.cmp eq, %rem, %c1 : index\n"
                "    scf.if %one_row {\n" + ind(fast(1, "%t0"), 6) + "    } else {\n" + ind(fast(4, "%t0"), 6)
                + "    }\n  }\n"
                "} else {\n"
                "  %gfirst = index.add %c0, %c0 : index\n"
                "  %gstop = index.add %end, %c0 : index\n"
                "  %gstep = index.add %c1, %c0 : index\n" + ind(generic_loop, 2) + "}\n")
    return body


def hc_down_kernel(mode):
    ycalc = ("  %c4 = index.constant 4 : index\n  %ty_raw = index.min %active_rows, %c4 : index\n"
             "  %ty = scf.select %live, %ty_raw, %c0 : index\n") if mode == "a" else ""
    grid = "%ty, %groups" if mode == "a" else "%groups, %c1"
    gaxis = "y" if mode == "a" else "x"
    what = ("grid x (the fast axis) = min(live rows, 4) carries the rows" if mode == "a"
            else "each wave applies its row's weights to all rows of a 4-row chunk")
    low = hc_down_part(mode, "%row", "%down_weight", HC_LOWRANK_EPI, "proj")
    inj = hc_down_part(mode, "%inj_row", "%injection_weight", HC_INJ_EPI, "inj")
    return f"""// Launch contract of @hc_down_le15_mma_fast / @hc_down_m1_rowdot: rank/8
// workgroups of 8 waves for the low-rank rows, one more whose first four
// waves take the injection rows; {what}.
kernel.def target(@hc_rows4_metal) @hcr4_down_{mode}(%active_rows: index) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %rank = config.get @flash_next.hc_rank : index
  %proj_wgs = index.div %rank, %c8 : index
  %tot_wgs = index.add %proj_wgs, %c1 : index
  %live = index.cmp ugt, %active_rows, %c0 : index
  %groups = scf.select %live, %tot_wgs, %c0 : index
{ycalc}  %threads = index.constant 256 : index
  kernel.launch.config workgroups({grid}, %c1) workgroup_size(%threads, %c1, %c1) : index
}} launch(%span_arg: buffer, %normalized_arg: buffer, %down_weight_arg: buffer, %injection_weight_arg: buffer, %lowrank_arg: buffer, %injection_arg: buffer) {{
  %span, %normalized, %down_weight, %injection_weight, %lowrank, %injection = buffer.assume.noalias %span_arg, %normalized_arg, %down_weight_arg, %injection_weight_arg, %lowrank_arg, %injection_arg : buffer, buffer, buffer, buffer, buffer, buffer
  %tokens = config.get @flash_next.token_count : index
  %hidden = config.get @flash_next.hidden : index
  %rank = config.get @flash_next.hc_rank : index
  %end = func.call @flash_next_token_count(%span, %tokens) : (buffer, index) -> (index)
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %c32 = index.constant 32 : index
  %o0 = index.constant 0 : offset
  %width = index.mul %hidden, %c4 : index
  %wg = kernel.workgroup.id<{gaxis}> : index
  %wave = kernel.subgroup.id : index
  %lane = kernel.subgroup.lane.id : index
  %row = index.madd %wg, %c8, %wave : index
  %is_projection = index.cmp ult, %row, %rank : index
  %inj_row = index.sub %row, %rank : index
  %is_injection_wg = index.cmp uge, %row, %rank : index
  %inj_live = index.cmp ult, %inj_row, %c4 : index
  %is_injection = scalar.andi %is_injection_wg, %inj_live : i1
  %leader = index.cmp eq, %lane, %c0 : index
  %quarter = scalar.constant 0.25 : f32
  %one = scalar.constant 1.0 : f32
  %two = scalar.constant 2.0 : f32
  scf.if %is_projection {{
    %ov = buffer.view %lowrank[%o0] : buffer -> view<[%tokens]x[%rank]xbf16>
{ind(low, 4)}  }}
  scf.if %is_injection {{
    %iov = buffer.view %injection[%o0] : buffer -> view<[%tokens]x4xf32>
{ind(inj, 4)}  }}
  kernel.return
}}

"""


HC_UP_M1X = """// Launch contract of @hc_up_bfly4f_le15 for packets of up to four rows, as
// one @hc_up_bfly4f_m1_exact per row (kernel/hyperconnection.loom:4388): grid
// x = min(live rows, 4) carries the rows and each workgroup runs the m1_exact
// body for its row (that kernel reads row 0 only); the rows are the fast grid
// axis (x), so the workgroups of all rows read a weight tile together. Per row, the same 8-block
// ascending fmaf chain as @hc_up_bfly4f_le15 (:4525), whose butterfly routes
// the same block dots and scales to the same lane.
kernel.def target(@hc_rows4_metal) @hcr4_up_m1x(%active_rows: index) {
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %c16 = index.constant 16 : index
  %hidden = config.get @flash_next.hidden : index
  %wgs = index.div %hidden, %c16 : index
  %live = index.cmp ugt, %active_rows, %c0 : index
  %groups = scf.select %live, %wgs, %c0 : index
  %ty_raw = index.min %active_rows, %c4 : index
  %ty = scf.select %live, %ty_raw, %c0 : index
  %threads = index.constant 128 : index
  kernel.launch.config workgroups(%ty, %groups, %c1) workgroup_size(%threads, %c1, %c1) : index
} launch(%span_arg: buffer, %normalized_arg: buffer, %lowrank_arg: buffer, %weight_arg: buffer, %mixed_arg: buffer) {
  %span, %normalized, %lowrank, %weight, %mixed = buffer.assume.noalias %span_arg, %normalized_arg, %lowrank_arg, %weight_arg, %mixed_arg : buffer, buffer, buffer, buffer, buffer
  %tokens = config.get @flash_next.token_count : index
  %end = func.call @flash_next_token_count(%span, %tokens) : (buffer, index) -> (index)
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c3 = index.constant 3 : index
  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  %c32 = index.constant 32 : index
  %hidden = config.get @flash_next.hidden : index
  %rank = config.get @flash_next.hc_rank : index
  %origin = index.constant 0 : offset
  %c2_b = index.constant 2 : offset
  %c34_b = index.constant 34 : offset
  %row_bytes = index.constant 272 : offset
  %wg = kernel.workgroup.id<y> : index
  %ty0 = kernel.workgroup.id<x> : index
  %tys = kernel.workgroup.count<x> : index
  %stream = kernel.subgroup.id : index
  %lane = kernel.subgroup.lane.id : index
  %row_in_w = index.div %lane, %c8 : index
  %blk = index.rem %lane, %c8 : index
  %k_off = index.mul %blk, %c32 : index
  %lr_v = buffer.view %lowrank[%origin] : buffer -> view<[%tokens]x[%rank]xbf16>
  %is_own = index.cmp eq, %blk, %c0 : index
  %c1_i = scalar.constant 1 : i32
  %c2_i = scalar.constant 2 : i32
  %c4_i = scalar.constant 4 : i32
  %c32_i = scalar.constant 32 : i32
  %z0 = scalar.constant 0.0 : f32
  %c1_f = scalar.constant 1.0 : f32
  %qtr = scalar.constant 0.25 : f32
  %bo = index.scale %blk, %c34_b : index, offset -> offset
  %co = index.add %bo, %c2_b : offset
  %lds_b = index.constant 256 : offset
  %lds_buf = buffer.alloca<workgroup> align(16) %lds_b : buffer
  %lds_v = buffer.view %lds_buf[%origin] : buffer -> view<4x4x4xf32>
  %norm_v = buffer.view %normalized[%origin] : buffer -> view<[%tokens]x4x[%hidden]xbf16>
  %mix_v = buffer.view %mixed[%origin] : buffer -> view<[%tokens]x[%hidden]xbf16>
  %f_base = index.mul %wg, %c16 : index
  %feat0 = index.add %f_base, %row_in_w : index
  %s_off = index.mul %stream, %hidden : index
  %w_row0 = index.add %s_off, %feat0 : index
  scf.for %tok = [%ty0 to %end step %tys] {
    %x0 = vector.load %lr_v[%tok, %k_off] : view<[%tokens]x[%rank]xbf16> -> vector<32xbf16>
    scf.for %gi = [%c0 to %c4 step %c1] pipeline(%c2) {
      %g_off = index.mul %gi, %c4 : index
      %w_row = index.add %w_row0, %g_off : index
      %w_off = index.scale %w_row, %row_bytes : index, offset -> offset
      %s_ad = index.add %w_off, %bo : offset
      %sv = buffer.view %weight[%s_ad] : buffer -> view<1xf16>
      %sh = view.load %sv[%c0] : view<1xf16> -> f16
      %c_ad = index.add %w_off, %co : offset
      %cv = buffer.view %weight[%c_ad] : buffer -> view<32xi8>
      %cd = vector.load %cv[%c0] : view<32xi8> -> vector<32xi8>
      %sc0 = scalar.extf %sh : f16 to f32
      %wbf = vector.sitofp %cd : vector<32xi8> to vector<32xbf16>
      %d0 = func.call @hc_dot32_raw(%x0, %wbf) : (vector<32xbf16>, vector<32xbf16>) -> (f32)
      %d4, %_d4 = kernel.subgroup.shuffle<xor> %d0, %c4_i, %c32_i : f32, i32, i32
      %s4, %_s4 = kernel.subgroup.shuffle<xor> %sc0, %c4_i, %c32_i : f32, i32, i32
      %d2, %_d2 = kernel.subgroup.shuffle<xor> %d0, %c2_i, %c32_i : f32, i32, i32
      %s2, %_s2 = kernel.subgroup.shuffle<xor> %sc0, %c2_i, %c32_i : f32, i32, i32
      %d6, %_d6 = kernel.subgroup.shuffle<xor> %d4, %c2_i, %c32_i : f32, i32, i32
      %s6, %_s6 = kernel.subgroup.shuffle<xor> %s4, %c2_i, %c32_i : f32, i32, i32
      %d1, %_d1 = kernel.subgroup.shuffle<xor> %d0, %c1_i, %c32_i : f32, i32, i32
      %s1, %_s1 = kernel.subgroup.shuffle<xor> %sc0, %c1_i, %c32_i : f32, i32, i32
      %d3, %_d3 = kernel.subgroup.shuffle<xor> %d2, %c1_i, %c32_i : f32, i32, i32
      %s3, %_s3 = kernel.subgroup.shuffle<xor> %s2, %c1_i, %c32_i : f32, i32, i32
      %d5, %_d5 = kernel.subgroup.shuffle<xor> %d4, %c1_i, %c32_i : f32, i32, i32
      %s5, %_s5 = kernel.subgroup.shuffle<xor> %s4, %c1_i, %c32_i : f32, i32, i32
      %d7, %_d7 = kernel.subgroup.shuffle<xor> %d6, %c1_i, %c32_i : f32, i32, i32
      %s7, %_s7 = kernel.subgroup.shuffle<xor> %s6, %c1_i, %c32_i : f32, i32, i32
      %f0 = scalar.fmaf %d0, %sc0, %z0 : f32
      %f1 = scalar.fmaf %d1, %s1, %f0 : f32
      %f2 = scalar.fmaf %d2, %s2, %f1 : f32
      %f3 = scalar.fmaf %d3, %s3, %f2 : f32
      %f4 = scalar.fmaf %d4, %s4, %f3 : f32
      %f5 = scalar.fmaf %d5, %s5, %f4 : f32
      %f6 = scalar.fmaf %d6, %s6, %f5 : f32
      %tot = scalar.fmaf %d7, %s7, %f6 : f32
      scf.if %is_own {
        view.store %tot, %lds_v[%stream, %gi, %row_in_w] : f32, view<4x4x4xf32>
      }
    }
    scf.if %is_own {
      scf.for %gi = [%c0 to %c4 step %c1] unroll {
        %g_off = index.mul %gi, %c4 : index
        %feat = index.add %feat0, %g_off : index
        %tot = view.load %lds_v[%stream, %gi, %row_in_w] : view<4x4x4xf32> -> f32
        %ng = scalar.negf %tot : f32
        %ex = scalar.expf<afn> %ng : f32
        %dn = scalar.addf %c1_f, %ex : f32
        %gt = scalar.divf<arcp> %c1_f, %dn : f32
        %xb = view.load %norm_v[%tok, %stream, %feat] : view<[%tokens]x4x[%hidden]xbf16> -> bf16
        %xf = scalar.extf %xb : bf16 to f32
        %wt = scalar.mulf %gt, %xf : f32
        view.store %wt, %lds_v[%stream, %gi, %row_in_w] : f32, view<4x4x4xf32>
      }
    }
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %is_s0 = index.cmp eq, %stream, %c0 : index
    %pub = scalar.andi %is_s0, %is_own : i1
    scf.if %pub {
      scf.for %gi = [%c0 to %c4 step %c1] unroll {
        %g_off = index.mul %gi, %c4 : index
        %feat = index.add %feat0, %g_off : index
        %v0 = view.load %lds_v[%c0, %gi, %row_in_w] : view<4x4x4xf32> -> f32
        %v1 = view.load %lds_v[%c1, %gi, %row_in_w] : view<4x4x4xf32> -> f32
        %v2 = view.load %lds_v[%c2, %gi, %row_in_w] : view<4x4x4xf32> -> f32
        %v3 = view.load %lds_v[%c3, %gi, %row_in_w] : view<4x4x4xf32> -> f32
        %s01 = scalar.addf %v0, %v1 : f32
        %s012 = scalar.addf %s01, %v2 : f32
        %s0123 = scalar.addf %s012, %v3 : f32
        %avg = scalar.mulf %s0123, %qtr : f32
        %pk = scalar.fptrunc %avg : f32 to bf16
        view.store %pk, %mix_v[%tok, %feat] : bf16, view<[%tokens]x[%hidden]xbf16>
      }
    }
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  }
  kernel.return
}
"""

HC_HEADER = """// GENERATED by metal_variants/gen_rows4_rowdot.py; edit the generator.
//
// Metal providers of the decode hyper-connection projections for packets of
// one to four live rows (dot_packet 2 and 3).
//
// @hcr4_down_{a,b}: launch contract and publications of @hc_down_m1_rowdot
// (metal_variants/kernel/hc_down_m1_rowdot.loom). Each row's sum is the chain
// of @flash_next_q8_row_dot (kernel/q8.loom:34) over the 8192-input
// interleaved Q8_0 row (lane l: blocks l, l+32, ..., l+224 ascending from
// 0.0, term = @flash_next_q8_raw_term), then one f32 subgroup reduction, as
// @hc_down_m1_rowdot computes it; the eight blocks are unrolled (codes and
// activations load as i16 vectors: 2-byte alignment, as the shipped loads). _a takes the live rows on grid x, _b applies
// each loaded row to all rows of a 4-row chunk.
//
// @hcr4_up_m1x: see the kernel.

config.decl @flash_next.token_count : %value: index where [range(%value, 1, 32768)]
config.decl @flash_next.hidden : %value: index where [range(%value, 256, 16384), multiple_of(%value, 256)]
config.decl @flash_next.hc_rank : %value: index where [range(%value, 32, 2048), multiple_of(%value, 32)]

func.decl @flash_next_token_count(%epoch: buffer, %capacity: index) -> (index)
func.decl @flash_next_q8_batch_partial(%width: index, %group_size: index, %batch_size: index, %first: index, %end: index, %row: index, %lane: index, %stride: index, %input: buffer, %weight: buffer) -> (vector<[%group_size]xf32>)
func.decl pure @flash_next_q8_raw_term(%packed_codes: vector<32xi8>, %scale: f32, %values: vector<32xbf16>) -> (f32)
func.decl @hc_dot32_raw(%x: vector<32xbf16>, %w: vector<32xbf16>) -> (f32)

metal.target<apple9> @hc_rows4_metal {subgroup_size = 32}

"""


def gen_hc():
    return (HC_HEADER + hc_down_dot(1) + hc_down_dot(4) + hc_down_kernel("a") + hc_down_kernel("b")
            + HC_UP_M1X)


# ---------------------------------------------------------------------------
# Vocabulary head, Q6_K (kernel/head_q6_k.loom:107 @head_q6k_dot_row_m1).
# ---------------------------------------------------------------------------
HEAD_PRE = """%c0 = index.constant 0 : index
%c1 = index.constant 1 : index
%c2 = index.constant 2 : index
%c3 = index.constant 3 : index
%c4 = index.constant 4 : index
%c6 = index.constant 6 : index
%c8 = index.constant 8 : index
%c32 = index.constant 32 : index
%c64 = index.constant 64 : index
%c96 = index.constant 96 : index
%c128 = index.constant 128 : index
%c192 = index.constant 192 : index
%c256 = index.constant 256 : index
%o0 = index.constant 0 : offset
%row_bytes = index.constant 1680 : offset
%blk_bytes = index.constant 210 : offset
%d_off_c = index.constant 208 : offset
%xv = buffer.view %input[%o0] : buffer -> view<[%x_rows]x2048xbf16>
%zf = scalar.constant 0.0 : f32
%sh0 = scalar.constant 0 : i8
%sh2 = scalar.constant 2 : i8
%sh4 = scalar.constant 4 : i8
%sh6 = scalar.constant 6 : i8
%sg = index.div %lane, %c8 : index
%t = index.rem %lane, %c8 : index
%half = index.div %t, %c4 : index
%quad = index.rem %t, %c4 : index
%quad8 = index.mul %quad, %c8 : index
%half64 = index.mul %half, %c64 : index
%half32 = index.mul %half, %c32 : index
%half128 = index.mul %half, %c128 : index
%ql0_ri = index.add %half64, %quad8 : index
%ql1_ri = index.add %ql0_ri, %c32 : index
%qh_ti = index.add %c128, %half32 : index
%qh_ri = index.add %qh_ti, %quad8 : index
%ql0_r = index.cast %ql0_ri : index to offset
%ql1_r = index.cast %ql1_ri : index to offset
%qh_r = index.cast %qh_ri : index to offset
%half8 = index.mul %half, %c8 : index
%q_hi = index.div %quad, %c2 : index
%sc_b0 = index.add %c192, %half8 : index
%sc_b = index.add %sc_b0, %q_hi : index
%sc0_r = index.cast %sc_b : index to offset
%sc2_i = index.add %sc_b, %c2 : index
%sc2_r = index.cast %sc2_i : index to offset
%sc4_i = index.add %sc_b, %c4 : index
%sc4_r = index.cast %sc4_i : index to offset
%sc6_i = index.add %sc_b, %c6 : index
%sc6_r = index.cast %sc6_i : index to offset
%k_in_sb = index.add %half128, %quad8 : index
%row_org = index.scale %vocab_row, %row_bytes : index, offset -> offset
"""

HEAD_SB = """%sb{i} = index.madd %sbi{i}, %c4, %sg : index
%bd{i} = index.scale %sb{i}, %blk_bytes : index, offset -> offset
%bo{i} = index.add %row_org, %bd{i} : offset
%bo_ql0_{i} = index.add %bo{i}, %ql0_r : offset
%bo_ql1_{i} = index.add %bo{i}, %ql1_r : offset
%bo_qh_{i} = index.add %bo{i}, %qh_r : offset
%bo_s0_{i} = index.add %bo{i}, %sc0_r : offset
%bo_s2_{i} = index.add %bo{i}, %sc2_r : offset
%bo_s4_{i} = index.add %bo{i}, %sc4_r : offset
%bo_s6_{i} = index.add %bo{i}, %sc6_r : offset
%ql0_{i} = func.call @head_q6k_ld8(%weight, %bo_ql0_{i}) : (buffer, offset) -> (vector<8xi8>)
%ql1_{i} = func.call @head_q6k_ld8(%weight, %bo_ql1_{i}) : (buffer, offset) -> (vector<8xi8>)
%qhv_{i} = func.call @head_q6k_ld8(%weight, %bo_qh_{i}) : (buffer, offset) -> (vector<8xi8>)
%d_off{i} = index.add %bo{i}, %d_off_c : offset
%dv{i} = buffer.view %weight[%d_off{i}] : buffer -> view<1xf16>
%dh{i} = view.load %dv{i}[0] : view<1xf16> -> f16
%df{i} = scalar.extf %dh{i} : f16 to f32
%s0v{i} = buffer.view %weight[%bo_s0_{i}] : buffer -> view<1xi8>
%s2v{i} = buffer.view %weight[%bo_s2_{i}] : buffer -> view<1xi8>
%s4v{i} = buffer.view %weight[%bo_s4_{i}] : buffer -> view<1xi8>
%s6v{i} = buffer.view %weight[%bo_s6_{i}] : buffer -> view<1xi8>
%s0i{i} = view.load %s0v{i}[0] : view<1xi8> -> i8
%s2i{i} = view.load %s2v{i}[0] : view<1xi8> -> i8
%s4i{i} = view.load %s4v{i}[0] : view<1xi8> -> i8
%s6i{i} = view.load %s6v{i}[0] : view<1xi8> -> i8
%s0f{i} = scalar.sitofp %s0i{i} : i8 to f32
%s2f{i} = scalar.sitofp %s2i{i} : i8 to f32
%s4f{i} = scalar.sitofp %s4i{i} : i8 to f32
%s6f{i} = scalar.sitofp %s6i{i} : i8 to f32
%sc0_{i} = scalar.mulf %s0f{i}, %df{i} : f32
%sc2_{i} = scalar.mulf %s2f{i}, %df{i} : f32
%sc4_{i} = scalar.mulf %s4f{i}, %df{i} : f32
%sc6_{i} = scalar.mulf %s6f{i}, %df{i} : f32
%w0_{i} = func.call @head_q6k_decode8_f32(%ql0_{i}, %qhv_{i}, %sh0, %sh0, %sc0_{i}) : (vector<8xi8>, vector<8xi8>, i8, i8, f32) -> (vector<8xf32>)
%w1_{i} = func.call @head_q6k_decode8_f32(%ql1_{i}, %qhv_{i}, %sh0, %sh2, %sc2_{i}) : (vector<8xi8>, vector<8xi8>, i8, i8, f32) -> (vector<8xf32>)
%w2_{i} = func.call @head_q6k_decode8_f32(%ql0_{i}, %qhv_{i}, %sh4, %sh4, %sc4_{i}) : (vector<8xi8>, vector<8xi8>, i8, i8, f32) -> (vector<8xf32>)
%w3_{i} = func.call @head_q6k_decode8_f32(%ql1_{i}, %qhv_{i}, %sh4, %sh6, %sc6_{i}) : (vector<8xi8>, vector<8xi8>, i8, i8, f32) -> (vector<8xf32>)
%k_sb{i} = index.mul %sb{i}, %c256 : index
%k0_{i} = index.add %k_sb{i}, %k_in_sb : index
%k1_{i} = index.add %k0_{i}, %c32 : index
%k2_{i} = index.add %k0_{i}, %c64 : index
%k3_{i} = index.add %k0_{i}, %c96 : index
"""

HEAD_TOK = """%x0_{i}_{j} = vector.load %xv[%tk{j}, %k0_{i}] : view<[%x_rows]x2048xbf16> -> vector<8xbf16>
%x0f_{i}_{j} = vector.extf %x0_{i}_{j} : vector<8xbf16> to vector<8xf32>
%p0_{i}_{j} = vector.mulf %x0f_{i}_{j}, %w0_{i} : vector<8xf32>
%x1_{i}_{j} = vector.load %xv[%tk{j}, %k1_{i}] : view<[%x_rows]x2048xbf16> -> vector<8xbf16>
%x1f_{i}_{j} = vector.extf %x1_{i}_{j} : vector<8xbf16> to vector<8xf32>
%m1_{i}_{j} = vector.mulf %x1f_{i}_{j}, %w1_{i} : vector<8xf32>
%p1_{i}_{j} = vector.addf %p0_{i}_{j}, %m1_{i}_{j} : vector<8xf32>
%x2_{i}_{j} = vector.load %xv[%tk{j}, %k2_{i}] : view<[%x_rows]x2048xbf16> -> vector<8xbf16>
%x2f_{i}_{j} = vector.extf %x2_{i}_{j} : vector<8xbf16> to vector<8xf32>
%m2_{i}_{j} = vector.mulf %x2f_{i}_{j}, %w2_{i} : vector<8xf32>
%p2_{i}_{j} = vector.addf %p1_{i}_{j}, %m2_{i}_{j} : vector<8xf32>
%x3_{i}_{j} = vector.load %xv[%tk{j}, %k3_{i}] : view<[%x_rows]x2048xbf16> -> vector<8xbf16>
%x3f_{i}_{j} = vector.extf %x3_{i}_{j} : vector<8xbf16> to vector<8xf32>
%m3_{i}_{j} = vector.mulf %x3f_{i}_{j}, %w3_{i} : vector<8xf32>
%p3_{i}_{j} = vector.addf %p2_{i}_{j}, %m3_{i}_{j} : vector<8xf32>
%red_{i}_{j} = vector.reduce<addf> %p3_{i}_{j}, %zf : vector<8xf32>, f32
%a{i}_{j} = scalar.addf {prev}, %red_{i}_{j} : f32
"""


def head_dot4():
    L = [HEAD_PRE]
    for j in range(4):
        L.append(f"%cj{j} = index.constant {j} : index\n" if j else "")
        L.append(f"%tr{j} = index.add %t0, %{'cj' + str(j) if j else 'c0'} : index\n")
        L.append(f"%lv{j} = index.cmp ult, %tr{j}, %end : index\n")
        L.append(f"%tk{j} = scf.select %lv{j}, %tr{j}, %t0 : index\n")
    for i in range(2):
        L.append(f"%sbi{i} = index.constant {i} : index\n")
        L.append(HEAD_SB.format(i=i))
        for j in range(4):
            prev = "%zf" if i == 0 else f"%a0_{j}"
            L.append(HEAD_TOK.format(i=i, j=j, prev=prev))
    for j in range(4):
        L.append(f"%sum{j} = kernel.subgroup.reduce<addf> %a1_{j} : f32\n")
    L.append("func.return %sum0, %sum1, %sum2, %sum3 : f32, f32, f32, f32\n")
    return ("// @head_q6k_dot_row_m1 for rows t0..t0+3 (rows past %end use row t0):\n"
            "// each super-block's codes are loaded and decoded once, then each row\n"
            "// runs that function's x-load, mulf/addf chain, reduction and add.\n"
            "func.def inline @headr4_dot4(%x_rows: index, %t0: index, %end: index, %vocab_row: index, %lane: index, "
            "%input: buffer, %weight: buffer) -> (f32, f32, f32, f32) {\n" + ind("".join(L), 2) + "}\n\n")


HEAD_KERNEL = """// Launch contract of @head_q6_k_wmma_m16 / @head_q6_k_dot_m1: one wave per
// vocabulary row. A 4-row chunk loads and decodes the row's Q6_K codes once
// for all its live rows; a chunk with one live row calls
// @head_q6k_dot_row_m1 itself, as @head_q6_k_dot_m1 does.
kernel.def target(@head_rows4_metal) @head_q6_k_dot_r4(%live_rows: index) {
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  // 248320 rows / 8 waves per workgroup.
  %c31040 = index.constant 31040 : index
  %active = index.cmp ugt, %live_rows, %c0 : index
  %groups = scf.select %active, %c31040, %c0 : index
  %threads = index.constant 256 : index
  kernel.launch.config workgroups(%groups, %c1, %c1) workgroup_size(%threads, %c1, %c1) : index
} launch(%expanded: i1, %x_rows: index, %epoch: buffer, %input_arg: buffer, %weight_arg: buffer, %output_arg: buffer) {
  %rows = func.call pure @flash_next_output_capacity() : () -> (index)
  %count = func.call readonly @flash_next_token_count(%epoch, %rows) : (buffer, index) -> (index)
  %c0 = index.constant 0 : index
  %has_work = index.cmp ugt, %count, %c0 : index
  scf.if %has_work {
    %input, %weight, %output = buffer.assume.noalias %input_arg, %weight_arg, %output_arg : buffer, buffer, buffer
    %xr = index.assume %x_rows [range(%x_rows, 16, 32768)] : index
    %group = kernel.workgroup.id<x> : index
    %wave = kernel.subgroup.id : index
    %lane = kernel.subgroup.lane.id : index
    %c1 = index.constant 1 : index
    %c2 = index.constant 2 : index
    %c3 = index.constant 3 : index
    %c4 = index.constant 4 : index
    %c8 = index.constant 8 : index
    %col = index.madd %group, %c8, %wave : index
    %id = index.assume %col [range(%col, 0, 248319)] : index
    %leader = index.cmp eq, %lane, %c0 : index
    scf.for %t0 = [%c0 to %count step %c4] {
      %rem = index.sub %count, %t0 : index
      %one_row = index.cmp eq, %rem, %c1 : index
      scf.if %one_row {
        %sum = func.call @head_q6k_dot_row_m1(%xr, %t0, %id, %lane, %input, %weight) : (index, index, index, index, buffer, buffer) -> (f32)
        scf.if %leader {
          func.call @flash_next_store_logit(%expanded, %rows, %t0, %id, %sum, %output) : (i1, index, index, index, f32, buffer)
        }
      } else {
        %s0, %s1, %s2, %s3 = func.call @headr4_dot4(%xr, %t0, %count, %id, %lane, %input, %weight) : (index, index, index, index, index, buffer, buffer) -> (f32, f32, f32, f32)
        %u1 = index.add %t0, %c1 : index
        %u2 = index.add %t0, %c2 : index
        %u3 = index.add %t0, %c3 : index
        %l1 = index.cmp ult, %u1, %count : index
        %l2 = index.cmp ult, %u2, %count : index
        %l3 = index.cmp ult, %u3, %count : index
        %p1 = scalar.andi %leader, %l1 : i1
        %p2 = scalar.andi %leader, %l2 : i1
        %p3 = scalar.andi %leader, %l3 : i1
        scf.if %leader {
          func.call @flash_next_store_logit(%expanded, %rows, %t0, %id, %s0, %output) : (i1, index, index, index, f32, buffer)
        }
        scf.if %p1 {
          func.call @flash_next_store_logit(%expanded, %rows, %u1, %id, %s1, %output) : (i1, index, index, index, f32, buffer)
        }
        scf.if %p2 {
          func.call @flash_next_store_logit(%expanded, %rows, %u2, %id, %s2, %output) : (i1, index, index, index, f32, buffer)
        }
        scf.if %p3 {
          func.call @flash_next_store_logit(%expanded, %rows, %u3, %id, %s3, %output) : (i1, index, index, index, f32, buffer)
        }
      }
    }
  }
  kernel.return
}
"""

HEAD_HEADER = """// GENERATED by metal_variants/gen_rows4_rowdot.py; edit the generator.
//
// Metal provider of the full-vocabulary Q6_K head for packets of one to four
// live rows, with the launch contract of @head_q6_k_dot_m1
// (metal_variants/kernel/head_q6_k_dot.loom). That kernel loops the live rows
// inside each wave and calls @head_q6k_dot_row_m1 per row, so a 4-row packet
// loads and decodes every 1680 B vocabulary row four times. Here the decode
// is shared and each row keeps @head_q6k_dot_row_m1's operation chain.

func.decl pure @flash_next_output_capacity() -> (index)

func.decl readonly @flash_next_token_count(%epoch: buffer, %capacity: index) -> (index)

func.decl @flash_next_store_logit(%expanded: i1, %rows: index, %row: index, %id: index, %sum: f32, %output: buffer)

func.decl @head_q6k_dot_row_m1(%x_rows: index, %tok: index, %vocab_row: index, %lane: index, %input: buffer, %weight: buffer) -> (f32)

func.decl @head_q6k_ld8(%buf: buffer, %off: offset) -> (vector<8xi8>)

func.decl @head_q6k_decode8_f32(%ql: vector<8xi8>, %qh: vector<8xi8>, %sh_l: i8, %sh_h: i8, %sc: f32) -> (vector<8xf32>)

metal.target<apple9> @head_rows4_metal {subgroup_size = 32}

"""


def gen_head():
    return HEAD_HEADER + head_dot4() + HEAD_KERNEL


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in (("rows4_q8.loom", gen_q8()), ("rows4_hc.loom", gen_hc()), ("rows4_head.loom", gen_head())):
        (OUT / name).write_text(text)
        print(f"wrote {OUT / name} ({text.count(chr(10))} lines)")


main()
