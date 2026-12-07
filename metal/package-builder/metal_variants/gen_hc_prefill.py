#!/usr/bin/env python3
"""Generates the prefill hyper-connection kernels of make_pkg_metal.py
--metal-hc-{up,down}-* (metal_hc_prefill.py), bitwise equal by construction to
the providers whose text they reuse:

  kernel/hc_up_reg.loom       from kernel/hc_tensor_ops_up1_pf2.loom
  kernel/hc_down_one.loom     from kernel/hc_tensor_ops_dn1.loom
  kernel/hc_down_one_pf.loom
  kernel/hc_down_roll.loom    from kernel/hc_tensor_ops_up1.loom
  kernel/hc_down_one_pf_i16.loom from kernel/hc_down_one_pf.loom

hc_up_reg: @hc_up_reg computes what @hc_matrix_up_scaled_q4 computes. The
provider splits the four streams of a 32x32 output tile between two SIMD groups,
which meet at a barrier over a 16 KiB exchange. Here one SIMD group adds all
four streams of its tile in registers, in the same order, so there is no
workgroup memory and no barrier, and a pass issues its stream, gamma and
inverse-RMS loads before its K loop. 256-thread workgroups of 4x2 tiles.
@hc_up_reg_np has no pipeline(2) on the K loop.

hc_down_roll: the current 2x1 provider with the K32 blocks of a stage in a loop.
Unrolled, all blocks' loads and operands share one basic block and spill.

hc_down_one: hc_tensor_ops_dn1's 1x1 tiles with the K32 blocks in a loop and one
8,192-byte stage instead of two of 8,704. Both double-stage providers (dn1 and
hc_down_db) lost to the 9,216-byte one at 4096 tokens, so this tests the tiling
at the same workgroup memory. hc_down_one_pf: that loop as scf.for pipeline(2).

hc_down_one_pf_i16: hc_down_one_pf with 32x16x32 products in the ninth SIMD group,
which makes the 4 injection outputs: half the products, and the same bits, because
a 32x32x32 product is eight 16x16x16 ones and this leaves out those of columns 16-31.

usage: gen_hc_prefill.py QWEN4_DIR
"""
import pathlib
import re
import sys

K = pathlib.Path(sys.argv[1]) / "metal_variants" / "kernel"
NOTE = "// Written by metal_variants/gen_hc_prefill.py; do not edit by hand.\n"
CONFIG = ("config.decl @flash_next.hidden : %value: index where [range(%value, 256, 16384), multiple_of(%value, 256)]\n"
          "config.decl @flash_next.token_count : %value: index where [range(%value, 1, 32768)]\n\n"
          "func.decl @flash_next_token_count(%epoch: buffer, %capacity: index) -> (index)\n\n")


def piece(text, start):
    i = text.index(start)
    return text[i:text.index("\n}\n", i) + 3]


def sub(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old, new)


def func(text, name):
    return piece(text, f"func.def inline @{name}(")


# ---- hc_up_reg
src = (K / "hc_tensor_ops_up1_pf2.loom").read_text()
UP_ARGS = ("%span_arg: buffer, %streams_arg: buffer, %inv_rms_arg: buffer, %gamma_arg: buffer, "
           "%input_arg: buffer, %weight_arg: buffer, %output_arg: buffer")
TERM_T = "(index, index, index, index, index, index, index, index, buffer, buffer, buffer, buffer, buffer) -> (vector<8x4xf32>)"


def term(name, pf):
    """@hc1_up_term with its stream, gamma and inverse-RMS loads before the K loop."""
    t = func(src, "hc1_up_term").replace("@hc1_up_term(", f"@{name}(")
    if not pf:
        t = sub(t, " pipeline(%c2) {", " {")
    init = "  %init = vector.splatf 0.0 : vector<4x8xf32>\n"
    head, rest = t.split(init)
    end = rest.index("  }\n") + 4
    loop, rest = rest[:end], rest[end:]
    keep, early = [], []
    for line in rest.splitlines(keepends=True):
        load = re.match(r"  %(st_\d|ir_\d|gm_\d) = (vector|view)\.load ", line)
        setup = re.match(r"  (%r0, %lc0 =|%streams_view =|%ir_view =|%gamma_view =|%fc[01] =)", line)
        (early if load or setup else keep).append(line)
    assert sum(".load " in line for line in early) == 14
    return head + "".join(early) + init + loop + "".join(keep)


def up_kernel(name, term_name):
    o = [f"kernel.def target(@hc_up_reg_metal) @{name}(%active_rows: index) {{\n"
         "  %c1 = index.constant 1 : index\n"
         "  %c64 = index.constant 64 : index\n"
         "  %c127 = index.constant 127 : index\n"
         "  %c128 = index.constant 128 : index\n"
         "  %hidden_g = config.get @flash_next.hidden : index\n"
         "  %groups = index.div %hidden_g, %c64 : index\n"
         "  %threads = index.constant 256 : index\n"
         "  %padded = index.add %active_rows, %c127 : index\n"
         "  %rows = index.div %padded, %c128 : index\n"
         "  kernel.launch.config workgroups(%groups, %rows, %c1) workgroup_size(%threads, %c1, %c1) : index\n"
         f"}} launch({UP_ARGS}) {{\n"]
    body = piece(src, "template.def<@flash_next.hc_matrix_up_scaled_body>")
    a = body.index("  %span, %streams")
    prologue = body[a:body.index("    %lds_bytes")]
    prologue = sub(prologue, "  %c64 = index.constant 64 : index\n",
                   "  %c64 = index.constant 64 : index\n  %c128 = index.constant 128 : index\n")
    prologue = sub(prologue, "  %first = index.mul %batch, %c64 : index\n",
                   "  %wave0 = kernel.subgroup.id : index\n"
                   "  %wave = index.assume %wave0 [range(%wave0, 0, 7)] : index\n"
                   "  %th = index.div %wave, %c2 : index\n"
                   "  %fh = index.rem %wave, %c2 : index\n"
                   "  %first = index.mul %batch, %c128 : index\n"
                   "  %row0 = index.madd %th, %c32, %first : index\n")
    prologue = sub(prologue, "index.cmp ult, %first, %end", "index.cmp ult, %row0, %end")
    o.append(prologue)
    o.append("    %channel_base = index.mul %group, %c64 : index\n"
             "    %f0 = index.madd %fh, %c32, %channel_base : index\n")
    a = body.index("    %last_row = ")
    o.append(body[a:body.index("    %s_a = ")])
    o.append("    %zero8 = vector.splatf 0.0 : vector<8x4xf32>\n"
             "    %sum = scf.for %s = [%c0 to %c4 step %c1](%acc = %zero8 : vector<8x4xf32>) -> (vector<8x4xf32>) {\n"
             f"      %wt = func.call @{term_name}(%s, %f0, %tk_0, %tk_1, %tk_2, %tk_3, %capacity, %hidden_u, "
             f"%input, %weight, %streams, %inv_rms, %gamma) : {TERM_T}\n"
             "      %next = vector.addf %acc, %wt : vector<8x4xf32>\n"
             "      scf.yield %next : vector<8x4xf32>\n"
             "    }\n")
    epilogue = body[body.index("      %quarter = "):body.index("  template.return")]
    for i in range(8):
        epilogue = sub(epilogue, f"      %pr_{i} = vector.load %xch[%unit, %c{i}, %lane, %c0] : view<4x8x32x4xf32> -> vector<4xf32>\n"
                       f"      %w2_{i} = vector.extract %wt_a[%c{i}] : vector<8x4xf32> -> vector<4xf32>\n"
                       f"      %w3_{i} = vector.extract %wt_b[%c{i}] : vector<8x4xf32> -> vector<4xf32>\n"
                       f"      %sm2_{i} = vector.addf %pr_{i}, %w2_{i} : vector<4xf32>\n"
                       f"      %sum_{i} = vector.addf %sm2_{i}, %w3_{i} : vector<4xf32>\n",
                       f"      %sum_{i} = vector.extract %sum[%c{i}] : vector<8x4xf32> -> vector<4xf32>\n")
    # The text ends with the closing braces of the two ifs; keep the outer one.
    assert epilogue.endswith("      }\n    }\n  }\n"), epilogue[-60:]
    o.append(epilogue[:-len("    }\n  }\n")] + "  }\n  kernel.return\n}\n")
    return "".join(o)


# name: K loop pipeline(2)
VARIANTS = {"hc_up_reg": True, "hc_up_reg_np": False}
out = ["// Prefill hyper-connection up projection + stream mix, one SIMD group per\n"
       "// 32x32 output tile, no workgroup memory. Results of @hc_matrix_up_scaled_q4.\n", NOTE, "\n", CONFIG,
       "metal.target<apple9> @hc_up_reg_metal {subgroup_size = 32}\n\n"]
for name in ("hc_tops_lane", "hc_tops_rows", "hc1_k32_dev"):
    out.append(func(src, name) + "\n")
for name, pf in VARIANTS.items():
    out.append(term(f"{name}_term", pf) + "\n")
    out.append(up_kernel(name, f"{name}_term") + "\n")
text = re.sub(r"@(hc_tops_lane|hc_tops_rows|hc1_k32_dev)\b", r"@hcur_\1", "".join(out))
(K / "hc_up_reg.loom").write_text(text)
print("wrote", K / "hc_up_reg.loom")

# ---- hc_down
DN_DECL = ("template.decl @flash_next.hc_down_inject_body(%epoch_arg: buffer, %streams_arg: buffer, %inv_rms_arg: buffer, "
           "%gamma_arg: buffer, %fused_weight_arg: buffer, %partial_arg: buffer, %inj_partial_arg: buffer)\n\n")


def grouped_rows(t):
    """@hc_tops_rows with one clamp per run of four rows."""
    lines = func(t, "hc_tops_rows").splitlines(keepends=True)
    ret = [line for line in lines if "func.return" in line]
    assert len(ret) == 1
    return (lines[0]
            + "  %c3 = index.constant 3 : index\n"
            + "  %c16 = index.constant 16 : index\n"
            + "  %r0, %lc0 = func.call @hc_tops_lane() : () -> (index, index)\n"
            + "  %last4 = index.sub %last, %c3 : index\n"
            + "  %lb0 = index.add %base, %lc0 : index\n"
            + "  %m0 = index.min %lb0, %last4 : index\n"
            + "  %g0 = index.scale %m0, %row_bytes : index, offset -> offset\n"
            + "  %lb4 = index.add %lb0, %c16 : index\n"
            + "  %m4 = index.min %lb4, %last4 : index\n"
            + "  %g4 = index.scale %m4, %row_bytes : index, offset -> offset\n"
            + "".join(f"  %g{i + j} = index.add %g{i + j - 1}, %row_bytes : offset\n" for i in (0, 4) for j in (1, 2, 3))
            + ret[0] + "}\n")


def down_file(name, source, helper, body, comment):
    t = "".join([comment, NOTE, "\n", CONFIG, DN_DECL, func(source, "hc_tops_lane"), "\n", grouped_rows(source), "\n",
                 func(source, helper), "\n", body])
    t = re.sub(r"@(hc_tops_lane|hc_tops_rows|hc_tops_k32|hc1_k32_lds8)\b", rf"@{name}_\1", t)
    t = re.sub(r"priority\(40\) @\w+\(", f"priority(41) @{name}_body(", t)
    print("wrote", K / f"{name}.loom")
    return t



dn1 = (K / "hc_tensor_ops_dn1.loom").read_text()
b = piece(dn1, "template.def<@flash_next.hc_down_inject_body>")
b = b[:b.index("    scf.if %is_down {\n      %f0_h")] + b[b.index("    %res = scf.for %it"):]
b = sub(b, "%stage_bytes = index.constant 17408 : offset", "%stage_bytes = index.constant 8704 : offset")
b = sub(b, "view<2x32x136xbf16>", "view<32x136xbf16>", 3)
b = sub(b, "%st_view[%fn_buf, ", "%st_view[", 2)
b = sub(b, "        %fn_buf = index.rem %nit, %c2 : index\n", "")
b = sub(b, "      %nit = index.add %it, %c1 : index\n      %has_next = index.cmp ult, %nit, %iters : index\n"
        "      %fill_next = scalar.andi %has_next, %is_down : i1\n      scf.if %fill_next {\n",
        "      scf.if %is_down {\n")
b = sub(b, "index.div %nit, %chunks", "index.div %it, %chunks")
b = sub(b, "index.rem %nit, %chunks", "index.rem %it, %chunks")
b = sub(b, "      %h = index.div %it, %chunks : index\n",
        "      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n      %h = index.div %it, %chunks : index\n")
b = sub(b, "      %buf = index.rem %it, %c2 : index\n      %sb = index.scale %buf, %buf_bytes : index, offset -> offset\n", "")
b = sub(b, "    %buf_bytes = index.constant 8704 : offset\n", "")
b = sub(b, "(%in_stage, %sb, %fk,", "(%in_stage, %origin, %fk,")
assert b.count("kernel.barrier") == 2
UNROLL = " unroll schedule(linear) {\n"
for name, loop in (("hc_down_one", " {\n"), ("hc_down_one_pf", " pipeline(%c2) {\n")):
    t = down_file(name, dn1, "hc1_k32_lds8", sub(b, UNROLL, loop),
                  "// @hc_down_sk8_regw_9w_fused: 1x1 tensor-op tiles over one 8,192-byte stage, K32 blocks in a loop.\n")
    t = sub(t, "index.constant 8704 : offset", "index.constant 8192 : offset")
    (K / f"{name}.loom").write_text(sub(t, "32x136xbf16>", "32x128xbf16>", 8))

cur = (K / "hc_tensor_ops_up1.loom").read_text()
t = down_file("hc_down_roll", cur, "hc_tops_k32", sub(piece(cur, "template.def<@flash_next.hc_down_inject_body>"), UNROLL, " {\n"),
              "// @hc_down_sk8_regw_9w_fused: the 2x1 tensor-op provider with its two K32 blocks in a loop.\n")
(K / "hc_down_roll.loom").write_text(t)


# ---- hc_down_one_pf_i16
one = (K / "hc_down_one_pf.loom").read_text()
h = func(one, "hc_down_one_pf_hc1_k32_lds8").replace("@hc_down_one_pf_hc1_k32_lds8(", "@hc_down_one_pf_hc1_k32_n16(")
h = sub(h, ", %g4: offset, %g5: offset, %g6: offset, %g7: offset", "")
n = h.count("\n")
h = re.sub(r"  %(?:so|co|cl|cv|cd|cb|sv|sh|sf)_[4-7](?:_\d)? = .*\n", "", h)         # rows 16-31 of the weights
h = re.sub(r"  %(?:s4_hi|sc_hi|wg_[2367]|w_c8_[13]|w_c16_1|w_c32|pb_[13]|ab_[13]|nb_[13]|acc_[13]) = .*\n", "", h)
assert n - h.count("\n") == 4 * 13 + 2 + 4 + 2 + 2 + 8
h = sub(h, "  %w_c16_0 = vector.concat<0> %w_c8_0, %w_c8_1 :", "  %w_c16_0 = vector.concat<0> %w_c8_0, %w_c8_2 :")
h = sub(h, "%rhs = vector.fragment<rhs> %w_c32 shape [%c32, %c32] : vector<32xbf16>", "%rhs = vector.fragment<rhs> %w_c16_0 shape [%c32, %c16] : vector<16xbf16>")
h = sub(h, "%z32 = vector.splatf 0.0 : vector<32xf32>", "%z16 = vector.splatf 0.0 : vector<16xf32>")
h = sub(h, "vector.fragment<init> %z32 shape [%c32, %c32] : vector<32xf32>", "vector.fragment<init> %z16 shape [%c32, %c16] : vector<16xf32>")
h = sub(h, "%zero_frag : vector<32xbf16>, vector<32xbf16>, vector<32xf32>", "%zero_frag : vector<32xbf16>, vector<16xbf16>, vector<16xf32>")
h = sub(h, "%pb_0 = vector.slice %p[0] : vector<32xf32>", "%pb_0 = vector.slice %p[0] : vector<16xf32>")
h = sub(h, "%pb_2 = vector.slice %p[16] : vector<32xf32>", "%pb_2 = vector.slice %p[8] : vector<16xf32>")      # rows 16-31
h = sub(h, "vector.extract %acc_1[%c2]", "vector.extract %acc_0[%c2]")
h = sub(h, "into %acc_1[%c2]", "into %acc_0[%c2]")
h = sub(h, "func.return %acc_3 :", "func.return %acc_2 :")
loop = one[one.index("      %nxt = scf.for %w = "):one.index("      %last_c = index.sub %chunks")]
deep = "".join("  " + line for line in loop.splitlines(keepends=True))
wide, inj = (re.sub(r"%(w|sacc|blk|bd|fk|upd)\b", rf"%{p}_\1", deep.replace("%nxt = ", f"%{p}_nxt = ")) for p in ("dn", "ij"))
inj = sub(inj, "@hc_down_one_pf_hc1_k32_lds8(", "@hc_down_one_pf_hc1_k32_n16(")
inj = sub(inj, ", %g4, %g5, %g6, %g7", "")
inj = sub(inj, "offset, offset, offset, offset, offset, offset, offset, offset, vector<4x8xf32>", "offset, offset, offset, offset, vector<4x8xf32>")
t = sub(one, loop, "      %nxt = scf.if %is_down -> (vector<4x8xf32>) {\n" + wide + "        scf.yield %dn_nxt : vector<4x8xf32>\n      } else {\n"
        + inj + "        scf.yield %ij_nxt : vector<4x8xf32>\n      }\n")
t = sub(t, "template.def<@flash_next.hc_down_inject_body>", h + "\ntemplate.def<@flash_next.hc_down_inject_body>")
t = sub(t, "K32 blocks in a loop.\n", "K32 blocks in a loop,\n// 32x16x32 tiles for the injection outputs.\n")
(K / "hc_down_one_pf_i16.loom").write_text(t.replace("hc_down_one_pf", "hc_down_one_pf_i16"))
