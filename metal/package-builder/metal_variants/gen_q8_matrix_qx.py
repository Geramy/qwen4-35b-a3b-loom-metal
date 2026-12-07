#!/usr/bin/env python3
"""Generates kernel/q8_matrix_tensor_ops_qx_<choice>.loom: traversal and
read-ahead variants of the dense Q8_0 prefill tensor-op provider
(@flash_next.q8_schedule, 128x256 panels, kernel/q8_matrix_tensor_ops.loom).

Every file holds the same five tile templates and one priority-41 provider
applying the chosen one, with the shipped provider's requirement and
predicates, so it replaces the shipped priority-40 provider where linked:

  sw1    panel order row-major: consecutive workgroups walk the row tiles of
         one 256-channel weight panel
  sw4    the AMD provider's 4-column panel swizzle, @pfmoe_q8_bf16_swizzle_panel
         of kernel/q8_matrix_pfmoe.loom (copied, renamed): consecutive
         workgroups walk all row tiles of four weight panels
  pf2    shipped order; the K loop of the pass reads one block ahead
         (scf.for pipeline(2), docs/src/workflows/tune-loop-schedules.md)
  pf2u2  pf2 with unroll(2) schedule(recurrence)
  1x2    each SIMD group computes two adjacent 32-channel tiles from one
         activation fragment, 2 passes of 128 channels per panel instead of 4
         of 64: half the activation reads

The shipped order (consecutive workgroups walk the columns of one row tile)
is sw8 for output width 2048. Every variant keeps the shipped 1x1 pass: same
operand fragments, tensor operation, F32 fmaf chain in ascending K and BF16
rounding per output, so outputs are bitwise those of the shipped provider.

usage: gen_q8_matrix_qx.py QWEN4_DIR SOURCE_PKG
"""
import pathlib
import re
import sys

Q = pathlib.Path(sys.argv[1])
PKG = pathlib.Path(sys.argv[2])
K = Q / "metal_variants" / "kernel"
src = (K / "q8_matrix_tensor_ops.loom").read_text().split("\n")
pfmoe = (PKG / "program" / "kernel" / "q8_matrix_pfmoe.loom").read_text().split("\n")


def block(lines, start):
    i = next(n for n, l in enumerate(lines) if l.startswith(start))
    j = next(n for n in range(i, len(lines)) if lines[n] == "}")
    return lines[i:j + 1]


def decl(start):
    return next(l for l in src if l.startswith(start))


addrs = block(src, "func.def inline @tensor_ops_q8_addrs(")
pass1 = block(src, "func.def inline @tensor_ops_q8_pass(")
tile1 = block(src, "template.def<@tensor_ops.q8_bf16.tile_128x256> device @tensor_ops_q8_bf16_tile_128x256(")
prov1 = block(src, "template.def<@flash_next.q8_schedule> device requires")
swz = block(pfmoe, "func.def inline @pfmoe_q8_bf16_swizzle_panel(")
assert swz[0] == ("func.def inline @pfmoe_q8_bf16_swizzle_panel(%panel: index, %row_tiles: index, "
                  "%col_tiles: index, %sw_cols: index) -> (index, index) {"), swz[0]

LOOP = ("  %res = scf.for %blk = [%c0 to %blocks step %c1](%acc = %init : vector<4x8xf32>) "
        "-> (vector<4x8xf32>) {")
assert pass1.count(LOOP) == 1
for c in ("%c2", "%c3"):
    assert sum(l.startswith(f"  {c} = index.constant") for l in pass1) == 1, c
POLICY = {"pf2": "pipeline(%c2)", "pf2u2": "pipeline(%c2) unroll(%c2) schedule(recurrence)"}


def pass_variant(name):
    out = []
    for l in pass1:
        if l == LOOP:
            l = LOOP[:-1] + POLICY[name] + " {"
        out.append(l.replace("@tensor_ops_q8_pass(", f"@qx_q8_pass_{name}(")
                   .replace("@tensor_ops_q8_addrs(", "@qx_q8_addrs("))
    assert sum("@qx_q8_addrs(" in l for l in out) == 8
    return out


ORDER = ["    %group = index.rem %panel, %col_tiles : index",
         "    %batch = index.div %panel, %col_tiles : index"]
PANEL_LOOP = "  scf.for %panel = [%worker to %panels step %workers] {"
for need in ORDER + [PANEL_LOOP]:
    assert tile1.count(need) == 1, need
assert sum("@tensor_ops_q8_pass(" in l for l in tile1) == 1
SW = {"sw1": 1, "sw4": 4}


def tile_variant(name):
    out = []
    for i, l in enumerate(tile1):
        if i == 0:
            l = l.replace("template.def<@tensor_ops.q8_bf16.tile_128x256> device "
                          "@tensor_ops_q8_bf16_tile_128x256(",
                          f"template.def<@tensor_ops.q8_bf16.tile_128x256_qx_{name}> device "
                          f"@tensor_ops_q8_bf16_tile_128x256_qx_{name}(")
            assert f"_qx_{name}(" in l
        if name in SW:
            if l == PANEL_LOOP:
                out.append(f"  %qx_sw = index.constant {SW[name]} : index")
            if l == ORDER[0]:
                out.append("    %batch, %group = func.call @qx_q8_swizzle_panel(%panel, %row_tiles, "
                           "%col_tiles, %qx_sw) : (index, index, index, index) -> (index, index)")
                continue
            if l == ORDER[1]:
                continue
            l = l.replace("@tensor_ops_q8_pass(", "@qx_q8_pass_sw(")
        else:
            l = l.replace("@tensor_ops_q8_pass(", f"@qx_q8_pass_{name}(")
        out.append(l)
    return out



# ---- 1x2: two column tiles per SIMD group from one activation fragment ------
COL_FAMS = r"%(?:ch|so|co|cl|cv|cd|cb|sv|sh|sf|s4|sc|wg|w|rhs|p|pb|ab|nb|acc)_0\w*"
COL_DEF = re.compile(r"^\s+" + COL_FAMS + r"(?:, " + COL_FAMS + r")? = ")
COL_TOK = re.compile(COL_FAMS)


def col_copy(line):
    out = COL_TOK.sub(lambda m: m.group(0) + "_k1", line)
    out = re.sub(r"%acc\[", "%acc1[", out)
    return re.sub(r"%col0(?!\w)", "%col0b", out)


def pass_1x2():
    hdr = pass1[0]
    assert hdr.endswith("-> (vector<4x8xf32>) {"), hdr
    out = [hdr.replace("@tensor_ops_q8_pass(", "@qx_q8_pass_1x2(")
           .replace("-> (vector<4x8xf32>) {", "-> (vector<4x8xf32>, vector<4x8xf32>) {")]
    yld, ret = "    scf.yield %acc_0_0_3 : vector<4x8xf32>", "  func.return %res : vector<4x8xf32>"
    for need in (LOOP, yld, ret):
        assert pass1.count(need) == 1, need
    seen_ch = False
    ncopy = 0
    for l in pass1[1:]:
        l = l.replace("@tensor_ops_q8_addrs(", "@qx_q8_addrs(")
        if l == LOOP:
            out.append("  %res, %res1 = scf.for %blk = [%c0 to %blocks step %c1](%acc = %init : vector<4x8xf32>, "
                       "%acc1 = %init : vector<4x8xf32>) -> (vector<4x8xf32>, vector<4x8xf32>) {")
            continue
        if l == yld:
            out.append("    scf.yield %acc_0_0_3, %acc_0_0_3_k1 : vector<4x8xf32>, vector<4x8xf32>")
            continue
        if l == ret:
            out.append("  func.return %res, %res1 : vector<4x8xf32>, vector<4x8xf32>")
            continue
        if COL_DEF.match(l):
            if not seen_ch:
                assert l.strip().startswith("%ch_0_0_0_b = "), l
                out.append("  %col0b = index.add %col0, %c32 : index")
                seen_ch = True
            out.append(l)
            out.append(col_copy(l))
            ncopy += 1
            continue
        assert not COL_TOK.search(l) or "%acc" in l, l
        out.append(l)
    text = "\n".join(out)
    assert "%p_0_0_k1 = vector.mma %lhs_0, %rhs_0_k1, %zero_frag" in text
    assert "%ab_0_0_0_k1 = vector.extract %acc1[%c0]" in text
    assert "%col0b" in text and ncopy > 100, ncopy
    return out


def tile_1x2():
    call = ("      %res = func.call @tensor_ops_q8_pass(%inputs, %outputs, %end, %row0, %col0, %split_scales, "
            "%row_bytes, %input, %weight) : (index, index, index, index, index, i1, offset, buffer, buffer) "
            "-> (vector<4x8xf32>)")
    col0 = "      %col0 = index.add %pass_col, %sg_col_off : index"
    consts = {"  %c_cols = index.constant 32 : index": "  %c_cols = index.constant 64 : index",
              "  %c_pass_cols = index.constant 64 : index": "  %c_pass_cols = index.constant 128 : index",
              "  %c_passes = index.constant 4 : index": "  %c_passes = index.constant 2 : index"}
    for need in [call, col0, "  %c32_i = index.constant 32 : index", "  %c_gr = index.constant 4 : index", *consts]:
        assert tile1.count(need) == 1, need
    ci = tile1.index(call)
    end_pass = tile1.index("    }", ci)
    stores = tile1[ci + 1:end_pass]
    defined = {m.group(1) for l in stores for m in [re.match(r"^\s+(%\w+) = ", l)] if m}
    assert len(defined) > 50
    tok = re.compile(r"(%\w+)")

    def copy(l):
        l = l.replace("%res[", "%res1[")
        return tok.sub(lambda m: m.group(1) + "_k1" if m.group(1) in defined
                       else ("%col0b" if m.group(1) == "%col0" else m.group(1)), l)
    out = []
    for i, l in enumerate(tile1):
        if i == 0:
            l = l.replace("template.def<@tensor_ops.q8_bf16.tile_128x256> device @tensor_ops_q8_bf16_tile_128x256(",
                          "template.def<@tensor_ops.q8_bf16.tile_128x256_qx_1x2> device "
                          "@tensor_ops_q8_bf16_tile_128x256_qx_1x2(")
        l = consts.get(l, l)
        if l == call:
            l = ("      %res, %res1 = func.call @qx_q8_pass_1x2(%inputs, %outputs, %end, %row0, %col0, %split_scales, "
                 "%row_bytes, %input, %weight) : (index, index, index, index, index, i1, offset, buffer, buffer) "
                 "-> (vector<4x8xf32>, vector<4x8xf32>)")
        if i == end_pass:
            out += [copy(s) for s in stores]
        out.append(l)
        if l == col0:
            out.append("      %col0b = index.add %col0, %c32_i : index")
    text = "\n".join(out)
    assert text.count("vector.store") == 16 and "%res1[%c0]" in text
    return out


REQ = prov1[0]
assert " priority(40) @flash_next_q8_128x256_tensor_ops(" in REQ
ARGS = "(%split_scales, %capacity, %input_width, %output_width, %span_arg, %input_arg, %weight_arg, %output_arg)"
TYS = "(i1, index, index, index, buffer, buffer, buffer, buffer)"
assert prov1[1] == f"  template.apply<@tensor_ops.q8_bf16.tile_128x256>{ARGS} : {TYS}", prov1[1]

CHOICES = ("sw1", "sw4", "pf2", "pf2u2", "1x2")
TEXT = {
    "sw1": "panel order row-major: consecutive workgroups walk the row tiles of one\n// 256-channel weight panel",
    "sw4": "the AMD provider's 4-column panel swizzle: consecutive workgroups walk all\n// row tiles of four 256-channel weight panels",
    "pf2": "the pass's K loop reads one K block ahead (scf.for pipeline(2))",
    "1x2": "two adjacent 32-channel tiles per SIMD group from one activation\n// fragment, 2 passes of 128 channels per panel",
    "pf2u2": "the pass's K loop reads one K block ahead, two blocks per iteration\n// (scf.for pipeline(2) unroll(2) schedule(recurrence))",
}

for choice in CHOICES:
    out = [f"// Generated by metal_variants/gen_q8_matrix_qx.py from",
           "// kernel/q8_matrix_tensor_ops.loom; do not edit by hand.",
           "//",
           "// Dense Q8_0 prefill schedule @flash_next.q8_schedule (128x256 panels) on the",
           "// Apple family 10 neural accelerators: the shipped 1x1 pass and tile with",
           f"// {TEXT[choice]}.",
           "// Same family, requirement, predicates, grid, 256 threads and launch contract",
           "// as the shipped priority-40 provider; priority 41. Bitwise equal to it: only",
           "// the order of panels or of the pass's loads changes.",
           ""]
    out.append(decl("template.decl @flash_next.q8_schedule("))
    out.append("")
    for c in CHOICES:
        out.append(decl("template.decl @tensor_ops.q8_bf16.tile_128x256(")
                   .replace("@tensor_ops.q8_bf16.tile_128x256(", f"@tensor_ops.q8_bf16.tile_128x256_qx_{c}("))
        out.append("")
    out.append("// Q8_0 scale and code offsets (q8_matrix_tensor_ops.loom @tensor_ops_q8_addrs, verbatim).")
    out += [l.replace("@tensor_ops_q8_addrs(", "@qx_q8_addrs(") for l in addrs]
    out.append("")
    out.append("// Panel order of q8_matrix_pfmoe.loom @pfmoe_q8_bf16_swizzle_panel, verbatim:")
    out.append("// groups of sw_cols column tiles, row tiles within a group, columns fastest.")
    out += [l.replace("@pfmoe_q8_bf16_swizzle_panel(", "@qx_q8_swizzle_panel(") for l in swz]
    out.append("")
    out.append("// The shipped pass (@tensor_ops_q8_pass), verbatim.")
    out += [l.replace("@tensor_ops_q8_pass(", "@qx_q8_pass_sw(").replace("@tensor_ops_q8_addrs(", "@qx_q8_addrs(")
            for l in pass1]
    for p in POLICY:
        out.append("")
        out.append(f"// The shipped pass with its K loop scheduled as {POLICY[p]}.")
        out += pass_variant(p)
    out.append("")
    out.append("// The shipped pass for two adjacent column tiles sharing the activation")
    out.append("// fragment; per tile the shipped chain.")
    out += pass_1x2()
    for c in CHOICES:
        out.append("")
        out += tile_1x2() if c == "1x2" else tile_variant(c)
    out.append("")
    out.append("// Selected over the shipped priority-40 provider where the target lowers the")
    out.append("// 32x32x32 BF16 tensor operation natively (Apple family 10).")
    out.append(REQ.replace(" priority(40) @flash_next_q8_128x256_tensor_ops(",
                           f" priority(41) @flash_next_q8_128x256_tensor_ops_qx_{choice}("))
    out.append(f"  template.apply<@tensor_ops.q8_bf16.tile_128x256_qx_{choice}>{ARGS} : {TYS}")
    out += ["  template.return", "}"]
    text = "\n".join(out) + "\n"
    assert "@tensor_ops_q8_pass(" not in text and "@tensor_ops_q8_addrs(" not in text
    path = K / f"q8_matrix_tensor_ops_qx_{choice}.loom"
    path.write_text(text)
    print(f"wrote {path}: {text.count(chr(10))} lines")
