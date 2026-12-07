#!/usr/bin/env python3
"""Generates the 2x1 SIMD-group tiling of the dense Q8_0 prefill tensor-op
provider (@flash_next.q8_schedule, 128x256 panels):

  kernel/q8_matrix_tensor_ops_2x1.loom   every launch takes the 2x1 tile
  kernel/q8_matrix_tensor_ops_2x1k.loom  input width >= 4096 takes the 2x1
                                         tile, narrower inputs the shipped
                                         1x1 tile (@tensor_ops.q8_bf16.tile_128x256)

The shipped provider (kernel/q8_matrix_tensor_ops.loom) arranges the 8 SIMD
groups as 4 (rows) x 2 (channel tiles) and runs 4 passes of 64 channels per
panel; each pass is a full K loop over one 32x32 tile (@tensor_ops_q8_pass).
Every SIMD group therefore loads and converts its 32 channels' Q8_0 codes and
scales once per 32 rows, and every pass re-reads the panel's 128 activation
rows.

The 2x1 tile arranges the 8 SIMD groups as 2 (rows of 64) x 4 (channel tiles
of 32) and runs 2 passes of 128 channels per panel. Each SIMD group keeps two
32x32 accumulators (rows row0.. and row0+32..) that share one converted
weight fragment per K block; the activation fragments are built per row tile
exactly as in the 1x1 pass. Per output element the operation chain is the
shipped one: one 32x32x32 BF16 tensor operation from zero on the same operand
fragments, then fmaf with the same F32 scale, blocks ascending from +0.0, one
BF16 rounding at the store. Bitwise equal to the shipped provider by
construction.

Both files are text transforms of the shipped 1x1 pass and tile body (read
from kernel/q8_matrix_tensor_ops.loom); the generator asserts that every
renamed value family is present, so a change in the shipped provider fails
here instead of producing a different kernel. The providers have priority 41
in the same family, requirement and predicates, so they are chosen over the
shipped priority-40 provider when linked; the files are linked after
shared/motif/cache/cohort.loom (loom-link 16-bit SSA encoding limit).

usage: gen_q8_matrix_2x1.py QWEN4_DIR
"""
import pathlib
import re
import sys

Q = pathlib.Path(sys.argv[1])
K = Q / "metal_variants" / "kernel"
src = (K / "q8_matrix_tensor_ops.loom").read_text().split("\n")


def block(start_pat):
    """Lines of the top-level definition starting with start_pat through its '}'."""
    i = next(n for n, l in enumerate(src) if l.startswith(start_pat))
    j = next(n for n in range(i, len(src)) if src[n] == "}")
    return src[i:j + 1]


def decl(start_pat):
    return next(l for l in src if l.startswith(start_pat))


addrs = block("func.def inline @tensor_ops_q8_addrs(")
pass1 = block("func.def inline @tensor_ops_q8_pass(")
tile1 = block("template.def<@tensor_ops.q8_bf16.tile_128x256> device @tensor_ops_q8_bf16_tile_128x256(")
prov1 = block("template.def<@flash_next.q8_schedule> device requires")

# ---- the 2x1 pass ---------------------------------------------------------
ROW_FAMILIES = ("tok", "xk", "xp", "xe", "ag", "a", "lhs", "p", "pb", "ab", "nb", "acc")
row_re = re.compile(r"%(" + "|".join(ROW_FAMILIES) + r")_0(?=[_\b ,:\[\]]|$)")


def to_row1(line):
    """Second row tile: row-tile-indexed values renamed _0 -> _1, the row base
    and the loop-carried accumulator renamed; shared weight values unchanged."""
    out = row_re.sub(lambda m: f"%{m.group(1)}_1", line)
    out = out.replace("%row0", "%row1").replace("%acc[", "%acc1[")
    return out


def is_tok(line):
    return re.match(r"\s+%tok_0_\d", line) is not None


def is_act(line):
    return re.match(r"\s+%(xk|xp|xe|ag|a|lhs)_0[_ ]", line) is not None


def is_acc(line):
    return re.match(r"\s+%(p|pb|ab|nb|acc)_0_0[_ ]", line) is not None


p2 = []
hdr = pass1[0]
assert hdr.endswith("-> (vector<4x8xf32>) {"), hdr
p2.append(hdr.replace("@tensor_ops_q8_pass(", "@tensor_ops_q8_pass_2x1(")
          .replace("-> (vector<4x8xf32>) {", "-> (vector<4x8xf32>, vector<4x8xf32>) {"))
body = pass1[1:]
tok = [l for l in body if is_tok(l)]
act = [l for l in body if is_act(l)]
acc = [l for l in body if is_acc(l)]
assert len(tok) == 16 and len(act) == 16 * 4 + 8 + 4 + 2 + 1 + 1, (len(tok), len(act))
assert len(acc) == 1 + 4 * 4, len(acc)
loop_hdr = ("  %res = scf.for %blk = [%c0 to %blocks step %c1](%acc = %init : vector<4x8xf32>) "
            "-> (vector<4x8xf32>) {")
yield1 = "    scf.yield %acc_0_0_3 : vector<4x8xf32>"
ret1 = "  func.return %res : vector<4x8xf32>"
for need in (loop_hdr, yield1, ret1):
    assert body.count(need) == 1, need
last_tok = max(i for i, l in enumerate(body) if is_tok(l))
last_act = max(i for i, l in enumerate(body) if is_act(l))
last_acc = max(i for i, l in enumerate(body) if is_acc(l))
for i, l in enumerate(body):
    if l == loop_hdr:
        p2.append("  %res, %res1 = scf.for %blk = [%c0 to %blocks step %c1](%acc = %init : vector<4x8xf32>, "
                  "%acc1 = %init : vector<4x8xf32>) -> (vector<4x8xf32>, vector<4x8xf32>) {")
        continue
    if l == yield1:
        p2.append("    scf.yield %acc_0_0_3, %acc_1_0_3 : vector<4x8xf32>, vector<4x8xf32>")
        continue
    if l == ret1:
        p2.append("  func.return %res, %res1 : vector<4x8xf32>, vector<4x8xf32>")
        continue
    p2.append(l.replace("@tensor_ops_q8_addrs(", "@tensor_ops_q8_2x1_addrs("))
    if i == last_tok:
        p2.append("  %row1 = index.add %row0, %c32 : index")
        p2 += [to_row1(t) for t in tok]
    if i == last_act:
        p2 += [to_row1(a) for a in act]
    if i == last_acc:
        p2 += [to_row1(a) for a in acc]
p2_text = "\n".join(p2)
assert "@tensor_ops_q8_addrs(" not in p2_text and "%acc_1_0_3 = " in p2_text and "%lhs_1 = " in p2_text
assert "%p_1_0 = vector.mma %lhs_1, %rhs_0, %zero_frag" in p2_text
assert "%rhs_1" not in p2_text and "%sc_1" not in p2_text

# ---- the 2x1 tile body ----------------------------------------------------
t2 = []
call1 = ("      %res = func.call @tensor_ops_q8_pass(%inputs, %outputs, %end, %row0, %col0, %split_scales, "
         "%row_bytes, %input, %weight) : (index, index, index, index, index, i1, offset, buffer, buffer) "
         "-> (vector<4x8xf32>)")
row0_l = "    %row0 = index.add %first, %sg_row_off : index"
consts = {"  %c_gr = index.constant 4 : index": "  %c_gr = index.constant 2 : index",
          "  %c_rows = index.constant 32 : index": "  %c_rows = index.constant 64 : index",
          "  %c_pass_cols = index.constant 64 : index": "  %c_pass_cols = index.constant 128 : index",
          "  %c_passes = index.constant 4 : index": "  %c_passes = index.constant 2 : index"}
for need in [call1, row0_l, *consts]:
    assert tile1.count(need) == 1, need
ci = tile1.index(call1)
end_pass = tile1.index("    }", ci)  # closes scf.for %pass
stores = tile1[ci + 1:end_pass]
assert stores and all("_0_0_" in l or l.strip() in ("}", "") for l in stores if "=" in l or "store" in l)
store_re = re.compile(r"%([a-z]+)_0_0_")
stores2 = [store_re.sub(lambda m: f"%{m.group(1)}_1_0_", l).replace("%res[", "%res1[")
           .replace("%row0", "%row1") for l in stores]
for i, l in enumerate(tile1):
    if i == 0:
        t2.append(l.replace("template.def<@tensor_ops.q8_bf16.tile_128x256> device @tensor_ops_q8_bf16_tile_128x256(",
                            "template.def<@tensor_ops.q8_bf16.tile_128x256_2x1> device "
                            "@tensor_ops_q8_bf16_tile_128x256_2x1("))
        continue
    if l in consts:
        t2.append(consts[l])
        continue
    if l == row0_l:
        t2.append(l)
        t2.append("    %row1 = index.add %row0, %c32_i : index")
        continue
    if l == call1:
        t2.append("      %res, %res1 = func.call @tensor_ops_q8_pass_2x1(%inputs, %outputs, %end, %row0, %col0, "
                  "%split_scales, %row_bytes, %input, %weight) : (index, index, index, index, index, i1, offset, "
                  "buffer, buffer) -> (vector<4x8xf32>, vector<4x8xf32>)")
        continue
    if i == end_pass:
        t2 += stores2
    t2.append(l)
assert "  %c32_i = index.constant 32 : index" in tile1

# ---- providers ------------------------------------------------------------
REQ = decl("template.def<@flash_next.q8_schedule> device requires")
assert " priority(40) @flash_next_q8_128x256_tensor_ops(" in REQ
head2 = REQ.replace(" priority(40) @flash_next_q8_128x256_tensor_ops(", " priority(41) @flash_next_q8_128x256_tensor_ops_2x1(")
ARGS = "(%split_scales, %capacity, %input_width, %output_width, %span_arg, %input_arg, %weight_arg, %output_arg)"
TYS = "(i1, index, index, index, buffer, buffer, buffer, buffer)"
assert prov1[1] == f"  template.apply<@tensor_ops.q8_bf16.tile_128x256>{ARGS} : {TYS}", prov1[1]
prov_all = [head2, f"  template.apply<@tensor_ops.q8_bf16.tile_128x256_2x1>{ARGS} : {TYS}",
            "  template.return", "}"]
prov_k = [head2.replace("@flash_next_q8_128x256_tensor_ops_2x1(", "@flash_next_q8_128x256_tensor_ops_2x1k("),
          "  %wide_k = index.constant 4096 : index",
          "  %wide = index.cmp uge, %input_width, %wide_k : index",
          "  scf.if %wide {",
          f"    template.apply<@tensor_ops.q8_bf16.tile_128x256_2x1>{ARGS} : {TYS}",
          "  } else {",
          f"    template.apply<@tensor_ops.q8_bf16.tile_128x256>{ARGS} : {TYS}",
          "  }",
          "  template.return", "}"]

COMMON = """// Generated by metal_variants/gen_q8_matrix_2x1.py from
// kernel/q8_matrix_tensor_ops.loom; do not edit by hand.
//
// 2x1 SIMD-group tiling of the Metal neural-accelerator provider of the dense
// Q8_0 prefill schedule @flash_next.q8_schedule (128x256 panels). Same family,
// requirement, predicates, grid, 256 threads and launch contract as the
// shipped priority-40 provider (q8_matrix_tensor_ops.loom); priority 41.
//
// Each panel is 128 tokens x 256 channels, the 8 SIMD groups as 2 (rows of
// 64) x 4 (channel tiles of 32), 2 passes of 128 channels per panel. A SIMD
// group holds two 32x32 F32 accumulators (rows row0.. and row0+32..) that
// share one converted weight fragment per K block. Per output element the
// chain is the shipped one: a 32x32x32 BF16 tensor operation from zero, then
// fmaf with the F32 scale, blocks ascending from +0.0, one BF16 rounding.
// Rows at or beyond the live count and channels at or beyond the output
// width read clamped addresses and are never written.
"""
MODE = {
    "2x1": "//\n// Every launch takes the 2x1 tile.\n",
    "2x1k": ("//\n// Launches with input width >= 4096 take the 2x1 tile; narrower ones take\n"
             "// the shipped 1x1 tile (@tensor_ops.q8_bf16.tile_128x256).\n"),
}

for mode, prov in (("2x1", prov_all), ("2x1k", prov_k)):
    out = (COMMON + MODE[mode]).split("\n")
    out.append(decl("template.decl @flash_next.q8_schedule("))
    out.append("")
    if mode == "2x1k":
        out.append(decl("template.decl @tensor_ops.q8_bf16.tile_128x256("))
        out.append("")
    out.append(decl("template.decl @tensor_ops.q8_bf16.tile_128x256(")
               .replace("@tensor_ops.q8_bf16.tile_128x256(", "@tensor_ops.q8_bf16.tile_128x256_2x1("))
    out.append("")
    out.append("// Q8_0 scale and code offsets (q8_matrix_tensor_ops.loom @tensor_ops_q8_addrs, verbatim).")
    out += [l.replace("@tensor_ops_q8_addrs(", "@tensor_ops_q8_2x1_addrs(") for l in addrs]
    out.append("")
    out.append("// Two 32x32 tiles (rows row0.. and row0+32.., channels col0..) of C = X * W^T")
    out.append("// sharing each K block's weight fragment; per tile the 1x1 pass of")
    out.append("// q8_matrix_tensor_ops.loom (@tensor_ops_q8_pass).")
    out += p2
    out.append("")
    out += t2
    out.append("")
    out.append("// Selected over the shipped priority-40 provider where the target lowers the")
    out.append("// 32x32x32 BF16 tensor operation natively (Apple family 10).")
    out += prov
    text = "\n".join(out) + "\n"
    (K / f"q8_matrix_tensor_ops_{mode}.loom").write_text(text)
    print(f"wrote {K / f'q8_matrix_tensor_ops_{mode}.loom'}: {text.count(chr(10))} lines")
