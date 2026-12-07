#!/usr/bin/env python3
"""Generates the kernels of metal_prefill_stage2.py (make_pkg_metal.py flags).

usage: gen_prefill_stage2.py QWEN4_DIR [OUTDIR]

Every kernel gives 32 tokens by 256 outputs to a workgroup, one 32x32 tile to a
SIMD group: all eight read the same 32 tokens' activations, which are staged once
per 256 K columns (16 KiB), as kernel/hc_up_stage.loom does. The stage only
reorders storage. Operands, K order and the F32 chain are those of the kernel
replaced, so results are the same bits.

  hc_up_stage_sc.loom      @hc_up_stage_sc: @hc_up_stage_reg with the block scales
                           staged too (16 KiB): two 8-byte loads where a lane
                           issued eight 2-byte device loads per block
  hc_down_w2.loom          kernel/hc_down_one_pf.loom with two of its 128-column
                           windows in a stage: half of its barriers
  hc_down_w2_sc.loom       the same with the block scales staged (4,160 B)
  qwen4_shared_stage.loom  @q4_shared_stage, @q4_shared_stage_sc (scales staged,
                           4 KiB): the shared expert's gate and up
  q8_stage.loom            @q8_stage_KxN: dense Q8 in the split-scale layout

Data reuse (agent-driven-kernel-development.md, "keep the data you have already
paid for"): an activation is read from device memory once per 256 outputs, where
the dense and shared kernels read it once per 64 and 128.
"""
import pathlib
import re
import sys

K = pathlib.Path(sys.argv[1]) / "metal_variants" / "kernel"
OUT = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else K
BAR = "kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"


def piece(text, start):
    i = text.index(start)
    return text[i:text.index("\n}\n", i) + 3]


def func(text, name):
    return piece(text, f"func.def inline @{name}(")


def sub(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old, new)


def dent(t, n):
    return "".join(" " * n + l if l.strip() else l for l in t.splitlines(True))


up = (K / "hc_up_stage.loom").read_text()
down = (K / "hc_down_one_pf.loom").read_text()
shared = (K / "qwen4_shared_tensor_ops_pf2.loom").read_text()
dense = (K / "q8_matrix_tensor_ops_grpp.loom").read_text()
STEP = func(up, "hcus_k32")
GS = ", ".join(f"%g{i}" for i in range(8))


def step(name, width, scales=None):
    """The K32 step on staged activations; scales = (blocks, channels) of the scale stage."""
    t = sub(STEP, "@hcus_k32(", f"@{name}(")
    t = sub(t, "view<32x256xbf16>", f"view<32x{width}xbf16>", 5)
    if not scales:
        return t
    t = re.sub(r"(%\w+: vector<4x8xf32>\))", r"%scales: buffer, %fb: index, %ch_lo: index, %ch_hi: index, \1", t, count=1)
    for i in range(8):
        t = sub(t, f"  %sv_{i} = buffer.view %weight[%so_{i}] : buffer -> view<1xf16>\n"
                f"  %sh_{i} = view.load %sv_{i}[%c0] : view<1xf16> -> f16\n  %sf_{i} = scalar.extf %sh_{i} : f16 to f32\n", "")
    view = f"view<{scales[0]}x{scales[1]}xf16>"
    for h, e in (("lo", "0, %sf_1, %sf_2, %sf_3"), ("hi", "4, %sf_5, %sf_6, %sf_7")):
        pre = f"  %scv = buffer.view %scales[%origin] : buffer -> {view}\n" if h == "lo" else ""
        t = sub(t, f"  %s4_{h} = vector.from_elements %sf_{e} : vector<4xf32>\n",
                f"{pre}  %sh4_{h} = vector.load %scv[%fb, %ch_{h}] : {view} -> vector<4xf16>\n"
                f"  %s4_{h} = vector.extf %sh4_{h} : vector<4xf16> to vector<4xf32>\n")
    return t


def call(name, stage, weight, acc, sc=False):
    ex = "%scales, %fb, %ch_lo, %ch_hi, " if sc else ""
    ty = "buffer, index, index, index, " if sc else ""
    return (f"%upd = func.call @{name}({stage}, %origin, %fk, {weight}, %bd, {GS}, {ex}{acc}) : (buffer, offset, index, buffer, offset, "
            + "offset, " * 8 + ty + "vector<4x8xf32>) -> (vector<4x8xf32>)\n")


def permuted(h, src):
    """Stores of 16 activations in the order of a tile's lanes."""
    o = [f"%fl_e{h}_{i} = vector.extract {src}[{i}] : vector<16xbf16> -> bf16\n" for i in range(16)]
    for p in range(2):
        order = [4 * j + 2 * p + m for j in range(4) for m in range(2)]
        o.append(f"%fl_q{h}_{p} = vector.from_elements " + ", ".join(f"%fl_e{h}_{i}" for i in order) + " : vector<8xbf16>\n"
                 f"%fl_k{h}_{p} = index.constant {16 * h + 8 * p} : index\n%fl_o{h}_{p} = index.add %fl_c0, %fl_k{h}_{p} : index\n"
                 f"vector.store %fl_q{h}_{p}, %stage_view[%fl_row, %fl_o{h}_{p}] : vector<8xbf16>, view<32x256xbf16>\n")
    return "".join(o)


def scale_fill(view, row, blk):
    """This thread's channel: the scales of eight blocks. blk(b) = SSA lines and name of block b; %sx_row = the row's bytes."""
    o = []
    for b in range(8):
        pre, x = blk(b)
        o.append(pre + f"%sx_o{b} = index.scale {x}, %block_bytes : index, offset -> offset\n%sx_b{b} = index.add {row}, %sx_o{b} : offset\n"
                 f"%sx_v{b} = buffer.view %sx_weight[%sx_b{b}] : buffer -> view<1xf16>\n%sx_h{b} = view.load %sx_v{b}[%c0] : view<1xf16> -> f16\n"
                 f"view.store %sx_h{b}, {view[0]}[{view[2](b)}, %sx_ch] : f16, {view[1]}\n".replace("%sx_weight", view[3]))
    return "".join(o)


HEAD = ("// {what}\n// Written by metal_variants/gen_prefill_stage2.py; do not edit by hand.\n\n")

# ---------------------------------------------------------------- hc_up, scales staged
reg = up[up.index("kernel.def target(@hcus_metal) @hc_up_stage_reg("):]
term = func(up, "hcus_term")
term = sub(term, "@hcus_term(", "@hcusc_term(")
term = sub(term, "%weight: buffer, %streams", "%weight: buffer, %scales: buffer, %wch: index, %streams")
old = re.search(r"    %upd = func\.call @hcus_k32\(.*\n", term).group(0)
term = sub(term, old, "    %fb = index.madd %stream, %c8, %blk : index\n    " + call("hcusc_k32", "%stage", "%weight", "%acc", True))
term = sub(term, "  %d = scf.for %blk", "  %lr0, %llc0 = func.call @hcus_lane() : () -> (index, index)\n"
           "  %ch_lo = index.add %wch, %llc0 : index\n  %ch_hi = index.add %ch_lo, %c16 : index\n  %d = scf.for %blk")
body = sub(reg, "@hc_up_stage_reg(", "@hc_up_stage_sc(")
body = sub(body, "@hcus_term(", "@hcusc_term(")
body = sub(body, "%stage, %weight, %streams", "%stage, %weight, %scales, %wch, %streams")
old = re.search(r"func\.call @hcusc_term\(.*\) : \(", body).group(0)
i = body.index(old) + len(old)
j = body.index("\n", i)
tys = body[i:j]
n = tys.split(")")[0].split(", ")
at = old.split("(")[1].split(")")[0].split(", ").index("%scales")
n[at:at] = ["buffer", "index"]
body = body[:i] + ", ".join(n) + tys[tys.index(")"):] + body[j:]
fill = ["%wch = index.mul %wave, %c32 : index\n%sc_bytes = index.constant 16384 : offset\n"
        "%scales = buffer.alloca<workgroup> align(16) %sc_bytes : buffer\n"
        "%sc_view = buffer.view %scales[%origin] : buffer -> view<32x256xf16>\n"
        "%block_bytes = index.constant 34 : offset\n%sx_rb = index.constant 272 : offset\n%sx_h2 = index.constant 2048 : index\n"
        "%sx_ch = index.add %wi, %c0 : index\n%sx_col = index.add %channel_base, %wi : index\n"
        "scf.for %sx_s = [%c0 to %c4 step %c1] {\n"
        "%sx_rw = index.madd %sx_s, %sx_h2, %sx_col : index\n%sx_row = index.scale %sx_rw, %sx_rb : index, offset -> offset\n"
        "%sx_f0 = index.mul %sx_s, %c8 : index\n"]


def blk_up(b):
    return f"%sx_n{b} = index.constant {b} : index\n%sx_f_{b} = index.add %sx_f0, %sx_n{b} : index\n", f"%sx_n{b}"


fill.append(dent(scale_fill(("%sc_view", "view<32x256xf16>", lambda b: f"%sx_f_{b}", "%weight"), "%sx_row", blk_up), 2) + "}\n")
body = sub(body, "    " + BAR, dent("".join(fill), 4) + "    " + BAR)
(OUT / "hc_up_stage_sc.loom").write_text(
    HEAD.format(what="Prefill hyper-connection up projection: @hc_up_stage_reg with staged block scales.")
    + sub(up[up.index("config.decl"):up.index("func.def inline @hcus_lane")], "@hcus_metal", "@hcusc_metal")
    + "\n".join([func(up, "hcus_lane"), func(up, "hcus_rows"), step("hcusc_k32", 256, (32, 256)), term,
                 sub(body, "@hcus_metal", "@hcusc_metal")]).replace("@hcus_", "@hcusc_"))

# ---------------------------------------------------------------- hc_down
for sc in (False, True):
    p = "hcdw2sc" if sc else "hcdw2"
    t = down
    t = t.replace(func(down, "hc_down_one_pf_hc1_k32_lds8"), step("hc_down_one_pf_hc1_k32_lds8", 256, (8, 260) if sc else None))
    t = sub(t, "%stage_bytes = index.constant 8192 : offset", "%stage_bytes = index.constant 16384 : offset")
    i = t.index("template.def<@flash_next.hc_down_inject_body>")
    t, b = t[:i], t[i:]
    b = b.replace("view<32x128xbf16>", "view<32x256xbf16>")
    # a stage holds windows 2c and 2c+1 of the slice: 8 blocks, 28 between the fourth and the fifth
    b = sub(b, "  %chunks = index.div %stages_per_slice, %c2 : index\n", "  %chunks = index.div %stages_per_slice, %c4 : index\n")
    b = sub(b, "    %in_lk = index.mul %in_seg, %c16 : index\n    %in_lk_hi = index.add %in_lk, %c8 : index\n",
            "    %fl_c0 = index.mul %in_seg, %c32 : index\n    %in_win = index.div %in_seg, %c4 : index\n"
            "    %in_wseg = index.rem %in_seg, %c4 : index\n    %in_lk = index.mul %in_wseg, %c32 : index\n")
    b = sub(b, "%slab_k = index.constant 1024 : index", "%slab_k = index.constant 1024 : index\n  %slab2_k = index.constant 2048 : index")
    i, j = b.index("        %fn_kc = "), b.index("        %fn_stream = ")
    b = b[:i] + ("        %fn_kw = index.madd %fn_c, %c2, %in_win : index\n        %fn_kc = index.madd %fn_kw, %slab_k, %slice_k : index\n"
                 "        %fn_kb = index.add %fn_kc, %in_lk : index\n") + b[j:]
    i = b.index("        %fn_s16 = ")
    j = b.index("      }\n      kernel.barrier", i)
    one = b[i:j]
    k = one.index("        %fn_q_lo = ") if "        %fn_q_lo = " in one else None
    conv = one[:one.index("        %fn_sel_lo = ")]
    sel = re.search(r"        %fn_sel_lo = .*\n        %fn_sel_hi = .*\n", one).group(0)
    two = []
    for h in range(2):
        two.append(f"        %fn_k = index.add %fn_kb, %c{16 * h} : index\n        %fn_k_hi = index.add %fn_k, %c8 : index\n" + conv + sel
                   + "        %fn_nc = vector.concat<0> %fn_sel_lo, %fn_sel_hi : vector<8xbf16>, vector<8xbf16> -> vector<16xbf16>\n")
        two[-1] = re.sub(r"%fn_(k|k_hi|s16|g_lo|g_hi|s_lo|s_hi|sf_lo|sf_hi|u_lo|u_hi|n_lo|n_hi|nb_lo|nb_hi|sel_lo|sel_hi|nc)\b", rf"%fn_\1_h{h}", two[-1])
        two.append(dent(permuted(h, f"%fn_nc_h{h}"), 8).replace("%fl_row", "%in_ltok").replace("%stage_view", "%st_view"))
    b = b[:i] + "".join(two) + b[j:]
    old = "      " + BAR + "      %h = index.div %it, %chunks : index\n"
    sf = ""
    if sc:
        sf = ("%sx_c = index.rem %it, %chunks : index\n%sx_k = index.madd %sx_c, %slab2_k, %slice_k : index\n%sx_base = index.div %sx_k, %c32 : index\n"
              "%sx_live = index.cmp ult, %wi, %sx_n : index\nscf.if %sx_live {\n"
              "%sx_ch = index.assume %wi [ge(%wi, 0), lt(%wi, 260)] : index\n"
              "%sx_row = index.scale %sx_ch, %row_bytes : index, offset -> offset\n")

        def blk_dn(x):
            return (f"%sx_n{x} = index.constant {x} : index\n%sx_d{x} = index.constant {x + 28 * (x // 4)} : index\n"
                    f"%sx_p{x} = index.add %sx_base, %sx_d{x} : index\n", f"%sx_p{x}")
        sf += dent(scale_fill(("%sc_view", "view<8x260xf16>", lambda x: f"%sx_n{x}", "%fused_weight"), "%sx_row", blk_dn), 2) + "}\n"
        sf = dent(sf, 6)
        b = sub(b, "    %z8b = vector.splatf", "    %sc_bytes = index.constant 4160 : offset\n    %scales = buffer.alloca<workgroup> align(16) %sc_bytes : buffer\n"
                "    %sc_view = buffer.view %scales[%origin] : buffer -> view<8x260xf16>\n    %sx_n = index.constant 260 : index\n"
                "    %sx_r0, %sx_lc0 = func.call @hc_down_one_pf_hc_tops_lane() : () -> (index, index)\n"
                "    %sx_cl = index.add %t_base, %sx_lc0 : index\n    %ch_lo = index.min %sx_cl, %c256 : index\n"
                "    %sx_cu = index.add %sx_cl, %c16 : index\n    %ch_hi = index.min %sx_cu, %c256 : index\n    %z8b = vector.splatf")
    b = sub(b, old, sf + old)
    b = sub(b, "      %kc = index.madd %c, %slab_k, %slice_k : index\n", "      %kc = index.madd %c, %slab2_k, %slice_k : index\n")
    b = sub(b, "scf.for %w = [%c0 to %c4 step %c1]", "scf.for %w = [%c0 to %c8 step %c1]")
    b = sub(b, "        %blk = index.add %blk0, %w : index\n", "        %c28 = index.constant 28 : index\n        %w_hi = index.div %w, %c4 : index\n"
            "        %w_b = index.madd %w_hi, %c28, %w : index\n        %blk = index.add %blk0, %w_b : index\n")
    old = re.search(r"        %upd = func\.call @hc_down_one_pf_hc1_k32_lds8\(.*\n", b).group(0)
    if sc:
        b = sub(b, old, "        %fb = index.add %w, %c0 : index\n        " + call("hc_down_one_pf_hc1_k32_lds8", "%in_stage", "%fused_weight", "%sacc", True))
    t = (t + b).replace("hc_down_one_pf", p)
    t = re.sub(r"\A(//[^\n]*\n)+\n*", "", t)
    (OUT / f"hc_down_w2{'_sc' if sc else ''}.loom").write_text(
        HEAD.format(what="Prefill hyper-connection down projection: kernel/hc_down_one_pf.loom with two K windows"
                    + (" and their\n// block scales" if sc else "") + " in a stage.") + t)

# ---------------------------------------------------------------- activations of a K window
XFILL = ("%fl_seg = index.rem %wi, %c8 : index\n%fl_row = index.div %wi, %c8 : index\n%fl_c0 = index.mul %fl_seg, %c32 : index\n"
         "%fl_tb = index.add %row0, %fl_row : index\n%fl_tm = index.min %fl_tb, %last_row : index\n"
         "%fl_tok = index.assume %fl_tm [ge(%fl_tm, 0), lt(%fl_tm, %capacity)] : index\n"
         "%fl_k = index.madd %win, %c256, %fl_c0 : index\n"
         "%fl_v0 = vector.load %in_view[%fl_tok, %fl_k] : {IN} -> vector<16xbf16>\n" + permuted(0, "%fl_v0")
         + "%fl_kh = index.add %fl_k, %c16 : index\n%fl_v1 = vector.load %in_view[%fl_tok, %fl_kh] : {IN} -> vector<16xbf16>\n" + permuted(1, "%fl_v1"))
CONST = "".join(f"%c{i} = index.constant {i} : index\n" for i in (0, 1, 2, 3, 4, 8, 16, 24, 32, 256))

# ---------------------------------------------------------------- shared gate and up
args = "%span_arg: buffer, %input_arg: buffer, %gate_arg: buffer, %up_arg: buffer, %output_arg: buffer"
tpl = piece(shared, "template.def<@flash_next.q4_shared_64x128_body>")


def windows(sc):
    """One weight matrix, all of K."""
    n = "q4shst_pass" + ("_sc" if sc else "")
    fill = XFILL.replace("{IN}", "view<[%capacity]x[%inputs]xbf16>")
    pre = ""
    if sc:
        pre = ("%sc_view = buffer.view %scales[%origin] : buffer -> view<8x256xf16>\n%sx_col = index.add %col_base, %wi : index\n"
               "%sx_row = index.scale %sx_col, %row_bytes : index, offset -> offset\n%sx_ch = index.add %wi, %c0 : index\n"
               "%ch_lo = index.add %wch, %lc0 : index\n%ch_hi = index.add %ch_lo, %c16 : index\n")

        def blk(b):
            return (f"%sx_n{b} = index.constant {b} : index\n%sx_p{b} = index.madd %win, %c8, %sx_n{b} : index\n", f"%sx_p{b}")
        fill += scale_fill(("%sc_view", "view<8x256xf16>", lambda b: f"%sx_n{b}", "%weight"), "%sx_row", blk)
    return (f"func.def inline @{n}(%capacity: index, %inputs: index, %outputs: index, %last_row: index, %row0: index, %col_base: index, %wave: index, "
            "%wi: index, %stage: buffer, %scales: buffer, %input: buffer, %weight: buffer) -> (vector<4x8xf32>) {\n" + dent(
                "%origin = index.constant 0 : offset\n" + CONST + "%block_bytes = index.constant 34 : offset\n"
                "%blocks = index.div %inputs, %c32 : index\n%nwin = index.div %blocks, %c8 : index\n"
                "%row_bytes = index.scale %blocks, %block_bytes : index, offset -> offset\n"
                "%wch = index.mul %wave, %c32 : index\n%col0 = index.add %col_base, %wch : index\n%last_out = index.sub %outputs, %c1 : index\n"
                f"{GS} = func.call @q4shst_rows(%col0, %last_out, %row_bytes) : (index, index, offset) -> ({', '.join(['offset'] * 8)})\n"
                "%r0, %lc0 = func.call @q4shst_lane() : () -> (index, index)\n"
                "%stage_view = buffer.view %stage[%origin] : buffer -> view<32x256xbf16>\n"
                "%in_view = buffer.view %input[%origin] : buffer -> view<[%capacity]x[%inputs]xbf16>\n" + pre
                + "%init = vector.splatf 0.0 : vector<4x8xf32>\n"
                "%res = scf.for %win = [%c0 to %nwin step %c1](%acc = %init : vector<4x8xf32>) -> (vector<4x8xf32>) {\n"
                + dent(fill + BAR + "%blk0 = index.mul %win, %c8 : index\n"
                       "%nxt = scf.for %w = [%c0 to %c8 step %c1](%sacc = %acc : vector<4x8xf32>) -> (vector<4x8xf32>) pipeline(%c2) {\n"
                       "  %blk = index.add %blk0, %w : index\n  %bd = index.scale %blk, %block_bytes : index, offset -> offset\n"
                       "  %fk = index.mul %w, %c32 : index\n" + ("  %fb = index.add %w, %c0 : index\n" if sc else "")
                       + "  " + call("q4shst_k32" + ("_sc" if sc else ""), "%stage", "%weight", "%sacc", sc)
                       + "  scf.yield %upd : vector<4x8xf32>\n}\n" + BAR + "scf.yield %nxt : vector<4x8xf32>\n", 2)
                + "}\nfunc.return %res : vector<4x8xf32>\n", 2) + "}\n")


def shared_kernel(sc):
    name = "q4_shared_stage" + ("_sc" if sc else "")
    t = tpl[tpl.index("  %span, %input"):]
    t = sub(t, "  %tok_base = index.mul %wgy, %c64 : index\n  %col_base = index.mul %wgx, %c128 : index\n",
            "  %c256 = index.constant 256 : index\n  %tok_base = index.mul %wgy, %c32 : index\n  %col_base = index.mul %wgx, %c256 : index\n")
    i, j = t.index("    %sg_row = "), t.index("    %lane0 = ")
    ps = "q4shst_pass" + ("_sc" if sc else "")
    ty = ", ".join(["index"] * 8 + ["buffer"] * 4)
    t = t[:i] + ("    %row0 = index.add %tok_base, %c0 : index\n    %wave_off = index.mul %wave, %c32 : index\n"
                 "    %col0 = index.add %col_base, %wave_off : index\n    %wi0 = kernel.workitem.id<x> : index\n"
                 "    %wi = index.assume %wi0 [range(%wi0, 0, 255)] : index\n    %last_row = index.sub %end, %c1 : index\n"
                 "    %stage_bytes = index.constant 16384 : offset\n    %stage = buffer.alloca<workgroup> align(16) %stage_bytes : buffer\n"
                 + ("    %sc_bytes = index.constant 4096 : offset\n    %scales = buffer.alloca<workgroup> align(16) %sc_bytes : buffer\n" if sc else "")
                 + "".join(f"    %{r} = func.call @{ps}(%capacity, %inputs, %outputs, %last_row, %row0, %col_base, %wave, %wi, %stage, "
                           f"{'%scales' if sc else '%stage'}, %input, %{w}) : ({ty}) -> (vector<4x8xf32>)\n" for r, w in (("g", "gate"), ("u", "up")))
                 ) + t[j:]
    i = t.index("    %last_row = index.sub %end, %c1 : index\n", t.index("    %out_view"))
    t = t[:i] + t[i:].replace("    %last_row = index.sub %end, %c1 : index\n", "", 1)
    t = sub(t, "  template.return\n}\n", "  kernel.return\n}\n")
    return (f"kernel.def target(@q4shst_metal) @{name}(%active_rows: index) {{\n"
            "  %outputs = config.get @flash_next.moe.ffn_size : index\n  %c1 = index.constant 1 : index\n  %c31 = index.constant 31 : index\n"
            "  %c32 = index.constant 32 : index\n  %c255 = index.constant 255 : index\n  %c256 = index.constant 256 : index\n"
            "  %nt0 = index.add %outputs, %c255 : index\n  %nt = index.div %nt0, %c256 : index\n"
            "  %mt0 = index.add %active_rows, %c31 : index\n  %mt = index.div %mt0, %c32 : index\n"
            "  kernel.launch.config workgroups(%nt, %mt, %c1) workgroup_size(%c256, %c1, %c1) : index\n"
            f"}} launch({args}) {{\n") + t


head = shared[shared.index("config.decl"):shared.index("template.decl")]
lane = sub(func(up, "hcus_lane"), "@hcus_lane", "@q4shst_lane")
rows = func(up, "hcus_rows").replace("@hcus_", "@q4shst_")
silu = func(shared, "q4sh_tops_silu").replace("@q4sh_tops_", "@q4shst_")
(OUT / "qwen4_shared_stage.loom").write_text(
    HEAD.format(what="Prefill shared expert, gate and up, on staged activations. Results of @q4_shared_bf16_64x128.")
    + re.sub(r"//[^\n]*\n", "", head).rstrip() + "\n\nmetal.target<apple9> @q4shst_metal {subgroup_size = 32}\n\n"
    + "\n".join([lane, rows, silu, step("q4shst_k32", 256), step("q4shst_k32_sc", 256, (8, 256)), windows(False), windows(True),
                 shared_kernel(False).replace("@q4sh_tops_", "@q4shst_"), shared_kernel(True).replace("@q4sh_tops_", "@q4shst_")]))

# ---------------------------------------------------------------- dense Q8
gp = func(dense, "q8acc_pass_grpp")
i = gp.index("  %res = scf.for %blk")
pro, loop = gp[:i], gp[i:]
pro = pro[pro.index("{\n") + 2:]
pro = re.sub(r"  %tok_0_\d\w* = .*\n", "", pro)
pro = re.sub(r"  %(x_view|last_row|init|zf|zs4|last_out|r0x4) = .*\n", "", pro)
m = re.search(r"    %xk_0_0_0 = ", loop)
k = loop.index("    %ag_0_0 = ")
xl = []
for j in range(4):
    xl.append(f"    %xt_{j} = index.add %r0, %c{8 * j} : index\n    %xq_{j} = vector.load %stage_view[%xt_{j}, %kc] : view<32x256xbf16> -> vector<8xbf16>\n")
    for q in range(4):
        for e in range(2):
            xl.append(f"    %xe_0_{j}_{q}_{e} = vector.extract %xq_{j}[{2 * q + e}] : vector<8xbf16> -> bf16\n")
step_body = loop[loop.index("{\n") + 2:m.start()] + "".join(xl) + loop[k:loop.index("  }\n  func.return")]
step_body = sub(step_body, "    %kblk = index.mul %blk, %c32 : index\n    %ka_blk = index.add %kblk, %ka : index\n",
                "    %blk = index.madd %win, %c8, %w : index\n    %kb = index.mul %w, %c32 : index\n    %kc = index.add %kb, %kc0 : index\n")
epi = piece(dense, "template.def<@tensor_ops.q8_bf16.tile_128x256_grpp>")
e0 = epi.index("      %r_0_0_0 = ")
epi = epi[e0:epi.index("    }\n  }\n  template.return")]
win = ("func.def inline @q8stage_pass(%capacity: index, %inputs: index, %outputs: index, %last_row: index, %row0: index, %col0: index, %row_bytes: offset, "
       "%stage: buffer, %input: buffer, %weight: buffer) -> (vector<4x8xf32>) {\n" + pro
       + dent("%c256 = index.constant 256 : index\n%nwin = index.div %blocks, %c8 : index\n%kc_lo = index.mul %col_half, %c8 : index\n"
              "%kc0 = index.madd %col_pair, %c16, %kc_lo : index\n%wi0 = kernel.workitem.id<x> : index\n"
              "%wi = index.assume %wi0 [range(%wi0, 0, 255)] : index\n%stage_view = buffer.view %stage[%origin] : buffer -> view<32x256xbf16>\n"
              "%in_view = buffer.view %input[%origin] : buffer -> view<[%capacity]x[%inputs]xbf16>\n%init = vector.splatf 0.0 : vector<4x8xf32>\n"
              "%res = scf.for %win = [%c0 to %nwin step %c1](%wacc = %init : vector<4x8xf32>) -> (vector<4x8xf32>) {\n"
              + dent(XFILL.replace("{IN}", "view<[%capacity]x[%inputs]xbf16>") + BAR
                     + "%nxt = scf.for %w = [%c0 to %c8 step %c1](%acc = %wacc : vector<4x8xf32>) -> (vector<4x8xf32>) pipeline(%c2) {\n", 2)
              + step_body + "  }\n" + dent(BAR + "scf.yield %nxt : vector<4x8xf32>\n", 2) + "}\nfunc.return %res : vector<4x8xf32>\n", 2) + "}\n")


def dense_kernel(kk, nn):
    return (f"kernel.def target(@q8stage_metal) @q8_stage_{kk}x{nn}(%active_rows: index) {{\n"
            f"  %c1 = index.constant 1 : index\n  %c31 = index.constant 31 : index\n  %c32 = index.constant 32 : index\n  %c256 = index.constant 256 : index\n"
            f"  %nt = index.constant {nn // 256} : index\n  %mt0 = index.add %active_rows, %c31 : index\n  %mt = index.div %mt0, %c32 : index\n"
            "  kernel.launch.config workgroups(%nt, %mt, %c1) workgroup_size(%c256, %c1, %c1) : index\n"
            "} launch(%span_arg: buffer, %input_arg: buffer, %weight_arg: buffer, %output_arg: buffer) {\n" + dent(
                "%span, %input, %weight, %output = buffer.assume.noalias %span_arg, %input_arg, %weight_arg, %output_arg : buffer, buffer, buffer, buffer\n"
                "%capacity = config.get @flash_next.token_count : index\n%end = func.call @flash_next_token_count(%span, %capacity) : (buffer, index) -> (index)\n"
                f"%inputs = index.constant {kk} : index\n%outputs = index.constant {nn} : index\n%origin = index.constant 0 : offset\n" + CONST
                + f"%row_bytes = index.constant {kk // 32 * 34} : offset\n"
                "%wgx = kernel.workgroup.id<x> : index\n%wgy = kernel.workgroup.id<y> : index\n%row0 = index.mul %wgy, %c32 : index\n"
                "%active = index.cmp ult, %row0, %end : index\nscf.if %active {\n" + dent(
                    "%wave0 = kernel.subgroup.id : index\n%wave = index.assume %wave0 [range(%wave0, 0, 7)] : index\n"
                    "%col_base = index.mul %wgx, %c256 : index\n%col0 = index.madd %wave, %c32, %col_base : index\n"
                    "%last_row = index.sub %end, %c1 : index\n%stage_bytes = index.constant 16384 : offset\n"
                    "%stage = buffer.alloca<workgroup> align(16) %stage_bytes : buffer\n"
                    "%res = func.call @q8stage_pass(%capacity, %inputs, %outputs, %last_row, %row0, %col0, %row_bytes, %stage, %input, %weight) : "
                    "(index, index, index, index, index, index, offset, buffer, buffer, buffer) -> (vector<4x8xf32>)\n"
                    "%lane0 = kernel.subgroup.lane.id : index\n%lane = index.assume %lane0 [range(%lane0, 0, 31)] : index\n"
                    "%half_lane = index.div %lane, %c2 : index\n%row_low = index.rem %half_lane, %c4 : index\n%row_quad = index.div %lane, %c16 : index\n"
                    "%r0 = index.madd %row_quad, %c4, %row_low : index\n%col_pair = index.rem %lane, %c2 : index\n%lane_octet = index.div %lane, %c8 : index\n"
                    "%col_half = index.rem %lane_octet, %c2 : index\n%c0_lo = index.mul %col_pair, %c4 : index\n%lc0 = index.madd %col_half, %c8, %c0_lo : index\n"
                    "%out_view = buffer.view %output[%origin] : buffer -> view<[%end]x[%outputs]xbf16>\n%last_group = index.sub %outputs, %c4 : index\n"
                    "%k3 = index.constant 3 : index\n%k24 = index.constant 24 : index\n", 2)
                + dent(re.sub(r"(?m)^      ", "", epi), 2) + "}\nkernel.return\n", 2) + "}\n")


SHAPES = ((512, 2048), (2048, 4096), (4096, 2048))
(OUT / "q8_stage.loom").write_text(
    HEAD.format(what="Prefill dense Q8 projections (split-scale weights) on staged activations. Results of @flash_next_q8_matrix_256.")
    + "config.decl @flash_next.token_count : %value: index where [range(%value, 1, 32768)]\n\n"
    "func.decl @flash_next_token_count(%epoch: buffer, %capacity: index) -> (index)\n\nmetal.target<apple9> @q8stage_metal {subgroup_size = 32}\n\n"
    + win + "\n" + "\n".join(dense_kernel(k_, n_) for k_, n_ in SHAPES))
print("wrote", *sorted(f.name for f in (OUT / x for x in ("hc_up_stage_sc.loom", "hc_down_w2.loom", "hc_down_w2_sc.loom", "qwen4_shared_stage.loom", "q8_stage.loom"))))
