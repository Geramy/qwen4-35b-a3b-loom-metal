#!/usr/bin/env python3
"""Generates kernel/gdn_fusion_slab_pf2.loom and kernel/gdn_fusion_slab_grp_pf2.loom
(make_pkg_metal.py --metal-gdn-slab, metal_prefill_stage.py).

usage: gen_gdn_slab.py QWEN4_DIR

@gdn_fused_projection as @qsa_fused_attn_q_norm_rope is laid out: the eight SIMD
groups of a workgroup take one 32-token slab of the 128-token tile and all 256
channels (two heads) at once, one 32x32 tile and one K loop each, then publish
the slab. The current provider takes one head of the whole tile at a time, which
needs a 33,792-byte stage; that is over the 32,768-byte threadgroup limit, so the
stage lives in device memory. Here the stage is a ring of 36 rows by 264 BF16
(19,008 bytes): tile row r is at r % 36, so a slab overwrites everything but the
three rows before it, which its convolution reads.

The K loop is that of kernel/gdn_fusion_tensor_ops_1x1_pf2.loom (or _grp_pf2) and
the epilogue is the shipped @gdn_fused_convolve_head with its rows clipped to the
slab: same operands, operation order and SIMD-group sums, bitwise equal outputs.
"""
import pathlib
import sys

Q = pathlib.Path(sys.argv[1])
K = Q / "metal_variants" / "kernel"
shipped = (Q / "pkg" / "program" / "kernel" / "gdn_fusion.loom").read_text()


def func(text, name):
    i = text.index(f"func.def inline @{name}(")
    return text[i:text.index("\n}\n", i) + 3]


def sub(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old, new)


# ---- epilogue
conv = func(shipped, "gdn_fused_convolve_head")
conv = sub(conv, "@gdn_fused_convolve_head(", "@gdn_slab_convolve_head(")
conv = sub(conv, "%head: index, %stage: buffer", "%head: index, %stage_col: index, %slab_begin: index, %slab_end: index, %stage: buffer")
conv = sub(conv, "  %tile = index.constant 128 : index\n", "  %tile = index.constant 128 : index\n  %ring = index.constant 36 : index\n")
conv = sub(conv, "view<128x132xbf16>", "view<36x264xbf16>", 7)
conv = sub(conv, "  %local_channel = index.mul %lane, %c4 : index\n",
           "  %local_channel = index.mul %lane, %c4 : index\n"
           "  %column = index.add %stage_col, %local_channel : index\n")
# The three rows a wave publishes at each end of a segment, where they are in this slab.
for flag, begin in (("prefix", "local_begin"), ("suffix", "tail_begin")):
    off = "wave" if flag == "prefix" else "tail_row"
    old = (f"        %row_value = index.add %{begin}, %{off} : index\n"
           "        %row = index.assume %row_value [range(%row_value, 0, 127)] : index\n")
    assert conv.count(old) == 1
    i = conv.index(f"      scf.if %{flag} {{\n")
    j = conv.index("\n      }\n", i) + len("\n      }\n")
    body = conv[i:j].replace("        ", "          ")
    head, rest = body.split(old.replace("        ", "          "))
    body = (head + old
            + "        %above = index.cmp uge, %row, %slab_begin : index\n"
            "        %below = index.cmp ult, %row, %slab_end : index\n"
            "        %in_slab = scalar.andi %above, %below : i1\n"
            "        scf.if %in_slab {\n"
            "          %stage_row = index.rem %row, %ring : index\n"
            + rest[:-len("      }\n")] + "        }\n      }\n")
    if flag == "suffix":
        # its operands are computed first
        for v in ("%tail_begin = ", "%tail_row = "):
            assert f"          {v}" in body
            body = body.replace(f"          {v}", f"        {v}")
    body = sub(body, "%stage_view[%row, %local_channel]", "%stage_view[%stage_row, %column]")
    conv = conv[:i] + body + conv[j:]
conv = sub(conv, "      %wave_begin = index.add %interior_begin, %wave : index\n"
           "      scf.for %row3 = [%wave_begin to %local_end step %c8] {\n",
           "      %clip_begin = index.max %interior_begin, %slab_begin : index\n"
           "      %clip_end = index.min %local_end, %slab_end : index\n"
           "      %wave_begin = index.add %clip_begin, %wave : index\n"
           "      scf.for %row3 = [%wave_begin to %clip_end step %c8] {\n")
old = "        %row0 = index.sub %row3, %c3 : index\n"
conv = sub(conv, old, old + "".join(f"        %stage_row{i} = index.rem %row{i}, %ring : index\n" for i in range(4)))
for i in range(4):
    conv = sub(conv, f"%stage_view[%row{i}, %local_channel]", f"%stage_view[%stage_row{i}, %column]")
assert conv.count("%local_channel") == 3, conv.count("%local_channel")

helpers = "\n".join(func(shipped, f"gdn_fused_{n}") for n in ("activate", "publish")) + "\n" + conv
for n in ("activate", "publish"):
    helpers = sub(helpers, f"@gdn_fused_{n}(", f"@gdn_slab_{n}(", 2)
assert "@gdn_fused_" not in helpers

BODY = """  %sh_sz = index.constant 19008 : offset
  %shared_buf = buffer.alloca<workgroup> align(16) %sh_sz : buffer
  %c0 = index.constant 0 : index
  %c128 = index.constant 128 : index
  %wave_col = index.mul %wave, %c32 : index
  %pcol0 = index.add %cbase, %wave_col : index
  scf.for %tile_index = [%worker to %tiles step %workers] {
    %first = index.mul %tile_index, %tile : index
    scf.for %slab = [%c0 to %c4 step %c1] {
      %slab_begin = index.mul %slab, %c32 : index
      %slab_end = index.add %slab_begin, %c32 : index
      %row0 = index.add %first, %slab_begin : index
      %slab_live = index.cmp ult, %row0, %end : index
      scf.if %slab_live {
        %res = func.call @gdn_tops1_q8_pass(%inputs, %outputs, %end, %row0, %pcol0, %split_scales, %row_bytes, %input, %weight) : (index, index, index, index, index, i1, offset, buffer, buffer) -> (vector<4x8xf32>)
        func.call @gdn_slab_stage(%res, %first, %end, %slab_begin, %wave_col, %shared_buf) : (vector<4x8xf32>, index, index, index, index, buffer) -> ()
        kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
        scf.for %h = [%c0 to %c2 step %c1] {
          %head = index.add %head0, %h : index
          %stage_col = index.mul %h, %c128 : index
          func.call @gdn_slab_convolve_head(%capacity, %span_capacity, %verification, %first, %tile_index, %head, %stage_col, %slab_begin, %slab_end, %shared_buf, %epoch, %conv, %halo, %output, %norm, %capture, %capture_origin) : (index, index, index, index, index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, offset)
        }
        kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      }
    }
  }
  template.return
}
"""

for suffix in ("pf2", "grp_pf2"):
    src = (K / f"gdn_fusion_tensor_ops_1x1_{suffix}.loom").read_text()
    stage = func(src, "gdn_tops1_stage")
    stage = sub(stage, "@gdn_tops1_stage(", "@gdn_slab_stage(")
    stage = sub(stage, "view<128x132xbf16>", "view<36x264xbf16>", 9)
    stage = sub(stage, "  %k24 = index.constant 24 : index\n", "  %k24 = index.constant 24 : index\n  %ring = index.constant 36 : index\n")
    for q in range(4):
        for g in range(2):
            t = f"{q}_{g}"
            old = f"  %tok_{t} = index.add %first, %row_{t} : index\n"
            stage = sub(stage, old, old + f"  %ring_{t} = index.rem %row_{t}, %ring : index\n")
            stage = sub(stage, f"%stage_e[%row_{t}, ", f"%stage_e[%ring_{t}, ")
    text = src[src.index("config.decl"):]
    i = text.index("func.decl @gdn_fused_convolve_head(")
    text = text[:i] + "func.decl @flash_next_span_publishes(%verification: index, %epoch: buffer, %span: index) -> (i1)\n" \
        + text[text.index("\n", i) + 1:]
    i = text.index("// Rounds one 32x32 tile to BF16 into the 128x132 stage")
    j = text.index("template.def<@flash_next.gdn_fused_projection_body>")
    text = (text[:i] + "// Rounds one 32x32 tile to BF16 into the ring, at tile rows row_off.. and columns\n"
            "// col_off.. (rows at or beyond the live count are zero).\n" + stage
            + "\n// The shipped epilogue (gdn_fusion.loom) for tile rows slab_begin..slab_end-1.\n" + helpers + "\n" + text[j:])
    i = text.index("  // Shared 33,792 B workgroup memory")
    text = text[:i] + BODY
    text = sub(text, "@gdn_fused_projection_tensor_ops_1x1(", "@gdn_fused_projection_slab(")
    assert "128x132" not in text and "@gdn_fused_convolve_head" not in text
    head = ("// @gdn_fused_projection, one 32-token slab of both heads at a time, 19,008 bytes of workgroup memory.\n"
            "// Written by metal_variants/gen_gdn_slab.py; do not edit by hand.\n\n")
    out = K / f"gdn_fusion_slab_{suffix}.loom"
    out.write_text(head + text)
    print("wrote", out)
