#!/usr/bin/env python3
"""Generates kernel/hc_up_stage.loom (make_pkg_metal.py --metal-hc-up-stage,
--metal-hc-up-stage-reg; metal_prefill_stage.py).

usage: gen_hc_up_stage.py QWEN4_DIR

@hc_up_stage and @hc_up_stage_reg compute what @hc_matrix_up_scaled_q4 computes,
bit for bit, with the activation staging of kernel/hc_down_one_pf.loom: K is 256,
so all of it for 32 tokens fits one 16 KiB stage, filled once behind one barrier.
Every stream and feature tile of the workgroup then reads its 8 columns of a row
as one 16-byte load, where the current provider issues four 4-byte device loads.
The stage only reorders storage; operands, K order, the F32 chain and the order
of the stream sums are the current provider's.

  hc_up_stage      128 features; two SIMD groups per 32x32 tile, two streams
                   each, meeting at the current 16 KiB exchange (32 KiB in all)
  hc_up_stage_reg  256 features; one SIMD group per tile adds the four streams in
                   registers (16 KiB in all, no barrier after the fill)
"""
import pathlib
import re
import sys

K = pathlib.Path(sys.argv[1]) / "metal_variants" / "kernel"
src = (K / "hc_tensor_ops_up1_pf2.loom").read_text()
down = (K / "hc_down_one_pf.loom").read_text()
reg = (K / "hc_up_reg.loom").read_text()


def piece(text, start):
    i = text.index(start)
    return text[i:text.index("\n}\n", i) + 3]


def func(text, name):
    return piece(text, f"func.def inline @{name}(")


def sub(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old, new)


# The K32 step on staged activations. Its weight half is the current step's.
step = func(down, "hc_down_one_pf_hc1_k32_lds8")
dev = func(src, "hc1_k32_dev")


def weights(t):
    return t[t.index("  %so_0 = "):t.index("  %rhs = ")]


assert weights(step) == weights(dev)
assert step[step.index("  %ag_0 = "):] == dev[dev.index("  %ag_0 = "):]
step = sub(step, "@hc_down_one_pf_hc1_k32_lds8(", "@hcus_k32(")
step = sub(step, "view<32x128xbf16>", "view<32x256xbf16>", 5)

rows = sub(func(down, "hc_down_one_pf_hc_tops_rows"), "hc_down_one_pf_hc_tops", "hcus", 2)
lane = sub(func(src, "hc_tops_lane"), "@hc_tops_lane", "@hcus_lane")

# One stream of a tile: the current @hc1_up_term on the stage.
term = func(src, "hc1_up_term")
term = sub(term, "@hc1_up_term(", "@hcus_term(")
term = sub(term, "%input: buffer, %weight", "%stage: buffer, %weight")
for i in range(4):
    term = sub(term, f"  %x{i} = index.scale %t{i}, %in_row_bytes : index, offset -> offset\n", "")
term = sub(term, "  %in_row_bytes = index.constant 512 : offset\n  %in_blk_bytes = index.constant 64 : offset\n",
           "  %c32 = index.constant 32 : index\n")
term = sub(term, "    %xb = index.scale %blk, %in_blk_bytes : index, offset -> offset\n", "    %fk = index.mul %blk, %c32 : index\n")
old = re.search(r"    %upd = func\.call @hc1_k32_dev\(.*\n", term).group(0)
g = ", ".join(f"%g{i}" for i in range(8))
term = sub(term, old, f"    %upd = func.call @hcus_k32(%stage, %origin, %fk, %weight, %bd, {g}, %acc) : (buffer, offset, index, buffer, "
           "offset, " + "offset, " * 8 + "vector<4x8xf32>) -> (vector<4x8xf32>)\n")
term = sub(term, "@hc_tops_rows(", "@hcus_rows(")
term = sub(term, "@hc_tops_lane(", "@hcus_lane(")

# 256 threads: thread 8t+s stages columns 32s..32s+31 of token t in the order of
# the tile's lanes. A token past the end repeats the last one, as now.
fill = ["    %stage_bytes = index.constant 16384 : offset\n"
        "    %stage = buffer.alloca<workgroup> align(16) %stage_bytes : buffer\n"
        "    %stage_view = buffer.view %stage[%origin] : buffer -> view<32x256xbf16>\n"
        "    %input_view = buffer.view %input[%origin] : buffer -> view<[%capacity]x256xbf16>\n"
        "    %wi0 = kernel.workitem.id<x> : index\n"
        "    %wi = index.assume %wi0 [range(%wi0, 0, 255)] : index\n"
        "    %fl_row = index.div %wi, %c8 : index\n"
        "    %fl_seg = index.rem %wi, %c8 : index\n"
        "    %fl_c0 = index.mul %fl_seg, %c32 : index\n"
        "    %fl_c16 = index.add %fl_c0, %c16 : index\n"
        "    %fl_tb = index.add %row0, %fl_row : index\n"
        "    %fl_tm = index.min %fl_tb, %last_row : index\n"
        "    %fl_tok = index.assume %fl_tm [ge(%fl_tm, 0), lt(%fl_tm, %capacity)] : index\n"]
for h in range(2):
    fill.append(f"    %fl_v{h} = vector.load %input_view[%fl_tok, %fl_c{16 * h}] : view<[%capacity]x256xbf16> -> vector<16xbf16>\n")
    for i in range(16):
        fill.append(f"    %fl_e{h}_{i} = vector.extract %fl_v{h}[{i}] : vector<16xbf16> -> bf16\n")
    for p in range(2):
        order = [4 * j + 2 * p + m for j in range(4) for m in range(2)]
        fill.append(f"    %fl_q{h}_{p} = vector.from_elements " + ", ".join(f"%fl_e{h}_{i}" for i in order) + " : vector<8xbf16>\n"
                    f"    %fl_k{h}_{p} = index.constant {16 * h + 8 * p} : index\n"
                    f"    %fl_o{h}_{p} = index.add %fl_c0, %fl_k{h}_{p} : index\n"
                    f"    vector.store %fl_q{h}_{p}, %stage_view[%fl_row, %fl_o{h}_{p}] : vector<8xbf16>, view<32x256xbf16>\n")
fill.append("    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n")
FILL = "".join(fill)


def launch(name, features):
    t = piece(reg, "kernel.def target(@hc_up_reg_metal) @hc_up_reg(")
    t = t[:t.index("launch(")]
    t = sub(t, "@hc_up_reg_metal", "@hcus_metal")
    t = sub(t, "@hc_up_reg(", f"@{name}(")
    t = sub(t, "  %c64 = index.constant 64 : index\n  %c127 = index.constant 127 : index\n  %c128 = index.constant 128 : index\n",
            f"  %features = index.constant {features} : index\n  %c31 = index.constant 31 : index\n  %c32 = index.constant 32 : index\n")
    t = sub(t, "%hidden_g, %c64 :", "%hidden_g, %features :")
    t = sub(t, "%active_rows, %c127 :", "%active_rows, %c31 :")
    return sub(t, "%padded, %c128 :", "%padded, %c32 :")


body = piece(src, "template.def<@flash_next.hc_matrix_up_scaled_body>")
args = re.search(r"tensor_ops_1x1\((.*)\) \{", body.split("\n")[0]).group(1)
body = "launch(" + args + ") {\n" + body[body.index("  %span, %streams"):]
body = sub(body, "@hc_tops_lane(", "@hcus_lane(")
body = sub(body, "@hc1_up_term(", "@hcus_term(", 2)
body = sub(body, "%hidden_u, %input, %weight, %streams", "%hidden_u, %stage, %weight, %streams", 2)
body = sub(body, "  template.return\n}\n", "  kernel.return\n}\n")
body = sub(body, "  %first = index.mul %batch, %c64 : index\n", "  %row0 = index.mul %batch, %c32 : index\n")
body = sub(body, "index.cmp ult, %first, %end", "index.cmp ult, %row0, %end")
body = sub(body, "    %row0 = index.madd %th, %c32, %first : index\n", "")

# -- two SIMD groups per tile: unit = the feature tile
xch = sub(body, "    %channel_base = index.mul %group, %c64 : index\n", "    %c128 = index.constant 128 : index\n"
          "    %channel_base = index.mul %group, %c128 : index\n")
xch = sub(xch, "    %th = index.div %unit, %c2 : index\n    %fh = index.rem %unit, %c2 : index\n"
          "    %f0 = index.madd %fh, %c32, %channel_base : index\n", "    %f0 = index.madd %unit, %c32, %channel_base : index\n")
i = xch.index("    %s_a = ")
xch = xch[:i] + FILL + xch[i:]

# -- one SIMD group per tile: the sum loop and epilogue of @hc_up_reg
i, j = body.index("    %lds_bytes = "), body.index("    %last_row = ")
one = (body[:i] + "    %c256 = index.constant 256 : index\n"
       "    %wave0 = kernel.subgroup.id : index\n"
       "    %wave = index.assume %wave0 [range(%wave0, 0, 7)] : index\n"
       "    %channel_base = index.mul %group, %c256 : index\n"
       "    %f0 = index.madd %wave, %c32, %channel_base : index\n" + body[j:body.index("    %s_a = ")] + FILL)
tail = piece(reg, "kernel.def target(@hc_up_reg_metal) @hc_up_reg(")
tail = tail[tail.index("    %zero8 = "):]
tail = sub(tail, "@hc_up_reg_term(", "@hcus_term(")
one += sub(tail, "%hidden_u, %input, %weight, %streams", "%hidden_u, %stage, %weight, %streams")

out = ("// Prefill hyper-connection up projection + stream mix on staged activations.\n"
       "// Results of @hc_matrix_up_scaled_q4.\n"
       "// Written by metal_variants/gen_hc_up_stage.py; do not edit by hand.\n\n"
       + reg[reg.index("config.decl"):reg.index("metal.target")] + "metal.target<apple9> @hcus_metal {subgroup_size = 32}\n\n"
       + lane + "\n" + rows + "\n" + step + "\n" + term + "\n"
       + launch("hc_up_stage", 128) + xch + "\n" + launch("hc_up_stage_reg", 256) + one)
(K / "hc_up_stage.loom").write_text(out)
print("wrote", K / "hc_up_stage.loom")
