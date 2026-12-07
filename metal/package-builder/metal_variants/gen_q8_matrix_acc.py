#!/usr/bin/env python3
"""Generates kernel/q8_matrix_tensor_ops_acc.loom: dense Q8_0 prefill tiles
(@flash_next.q8_schedule, 128x256 panels) built from the shipped tensor-op
provider kernel/q8_matrix_tensor_ops.loom, with

  grp  four consecutive output channels addressed as the one scale and code
       group they are stored in: one clamped group index per four channels
       instead of four clamped channel indices, one 4xf16 scale load instead
       of four f16 loads. Same operands, tensor operation and F32 fmaf chain:
       bitwise equal to the shipped tile.
  acc  grp, with the weights converted to F16 (code x scale, rounded once) and
       the sum over K kept in the F32 accumulator of the tensor operation
       (BF16 x F16 + F32) instead of scaling and adding each block's product
       on the shader cores. Not bitwise: each weight carries one F16 rounding.

Each as a plain K loop and, with suffix p, as scf.for pipeline(2). One
provider (priority 42, over the priority-41 qx ones) applies CHOICE.

The passes need the split scale/code layout (%split_scales true, as at every
launch site); other layouts run the shipped pass, copied.

usage: gen_q8_matrix_acc.py QWEN4_DIR CHOICE [OUT]
"""
import pathlib
import re
import sys

Q = pathlib.Path(sys.argv[1])
CHOICE = sys.argv[2]
K = Q / "metal_variants" / "kernel"
OUT = pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 else K / f"q8_matrix_tensor_ops_{CHOICE}.loom"
PRIO = 42
src = (K / "q8_matrix_tensor_ops.loom").read_text().split("\n")
CHOICES = ("grp", "grpp", "acc", "accp")
assert CHOICE in CHOICES


def block(start):
    i = next(n for n, l in enumerate(src) if l.startswith(start))
    j = next(n for n in range(i, len(src)) if src[n] == "}")
    return src[i:j + 1]


def decl(start):
    return next(l for l in src if l.startswith(start))


addrs = block("func.def inline @tensor_ops_q8_addrs(")
pass1 = block("func.def inline @tensor_ops_q8_pass(")
tile1 = block("template.def<@tensor_ops.q8_bf16.tile_128x256> device @tensor_ops_q8_bf16_tile_128x256(")
prov1 = block("template.def<@flash_next.q8_schedule> device requires")
LOOP = ("  %res = scf.for %blk = [%c0 to %blocks step %c1](%acc = %init : vector<4x8xf32>) "
        "-> (vector<4x8xf32>) {")
assert pass1.count(LOOP) == 1
CH = re.compile(r"^\s+%ch_0_\d_\d")
WDEF = re.compile(r"^\s+%(?:so|cl|cv|cd|cb|sv|sh|sf|s4|sc|wg|w|rhs)_0\w*(?:, %co_0\w*)? = ")
TAIL = re.compile(r"^\s+%(?:p|pb|ab|nb|acc)_0\w* = ")
ADDR = re.compile(r"^\s+%so_0_\d_\d, %co_0_\d_\d = func.call @tensor_ops_q8_addrs\(")

# The shipped right-operand chunk order that weights() reproduces.
SHIPPED_WG = ["%wg_0_0 = vector.from_elements %cb_0_0_0_0, %cb_0_0_1_0, %cb_0_0_2_0, %cb_0_0_3_0 : vector<4xbf16>",
              "%wg_0_1 = vector.from_elements %cb_0_0_0_2, %cb_0_0_1_2, %cb_0_0_2_2, %cb_0_0_3_2 : vector<4xbf16>",
              "%wg_0_2 = vector.from_elements %cb_0_1_0_0, %cb_0_1_1_0, %cb_0_1_2_0, %cb_0_1_3_0 : vector<4xbf16>",
              "%wg_0_4 = vector.from_elements %cb_0_0_0_1, %cb_0_0_1_1, %cb_0_0_2_1, %cb_0_0_3_1 : vector<4xbf16>",
              "%wg_0_7 = vector.from_elements %cb_0_1_0_3, %cb_0_1_1_3, %cb_0_1_2_3, %cb_0_1_3_3 : vector<4xbf16>"]
for s in SHIPPED_WG:
    assert pass1.count("    " + s) == 1, s


def weights(acc):
    """The right operand of one K block: channel group j holds channels
    col0 + 16 j + lc0 .. + 3."""
    o = ["    %s_blk = index.scale %blk, %b8 : index, offset -> offset",
         "    %c_blk = index.scale %blk, %b128 : index, offset -> offset"]
    t = "f16" if acc else "bf16"
    for j in range(2):
        o += [f"    %so_{j} = index.add %sb_{j}, %s_blk : offset",
              f"    %sv_{j} = buffer.view %weight[%so_{j}] : buffer -> view<4xf16>",
              f"    %sh_{j} = vector.load %sv_{j}[%c0] : view<4xf16> -> vector<4xf16>",
              f"    %co_{j} = index.add %cb_{j}, %c_blk : offset",
              f"    %cv_{j} = buffer.view %weight[%co_{j}] : buffer -> view<128xi8>"]
        for i in range(4):
            o += [f"    %cd_{j}_{i} = vector.load %cv_{j}[%ci{i}] : view<128xi8> -> vector<4xi8>",
                  f"    %cf_{j}_{i} = vector.sitofp %cd_{j}_{i} : vector<4xi8> to vector<4x{t}>"]
            o += [f"    %e_{j}_{i}_{e} = vector.extract %cf_{j}_{i}[%c{e}] : vector<4x{t}> -> {t}" for e in range(4)]
        if acc:
            o.append(f"    %sd_{j} = vector.concat<0> %sh_{j}, %sh_{j} : vector<4xf16>, vector<4xf16> -> vector<8xf16>")
        else:
            o += [f"    %sf_{j} = vector.extf %sh_{j} : vector<4xf16> to vector<4xf32>",
                  f"    %sc_0_{j} = vector.concat<0> %sf_{j}, %sf_{j} : vector<4xf32>, vector<4xf32> -> vector<8xf32>"]
    for c, (j, ks) in enumerate([(0, (0, 2)), (1, (0, 2)), (0, (1, 3)), (1, (1, 3))]):
        for h, k in enumerate(ks):
            o.append(f"    %wg_{c}_{h} = vector.from_elements " +
                     ", ".join(f"%e_{j}_{i}_{k}" for i in range(4)) + f" : vector<4x{t}>")
        n = f"%wr_{c}" if acc else f"%w8_{c}"
        o.append(f"    {n} = vector.concat<0> %wg_{c}_0, %wg_{c}_1 : vector<4x{t}>, vector<4x{t}> -> vector<8x{t}>")
        if acc:
            o.append(f"    %w8_{c} = vector.mulf %wr_{c}, %sd_{j} : vector<8xf16>")
    for c in range(2):
        o.append(f"    %w16_{c} = vector.concat<0> %w8_{2 * c}, %w8_{2 * c + 1} : "
                 f"vector<8x{t}>, vector<8x{t}> -> vector<16x{t}>")
    o += [f"    %w32 = vector.concat<0> %w16_0, %w16_1 : vector<16x{t}>, vector<16x{t}> -> vector<32x{t}>",
          f"    %rhs_0 = vector.fragment<rhs> %w32 shape [%c32, %c32] : vector<32x{t}>"]
    return o


def pass_variant(name):
    acc, pipe = name.startswith("acc"), name in ("grpp", "accp")
    o = []
    done_w = done_ch = False
    for l in pass1:
        if CH.match(l):
            if not done_ch:
                o += ["  %b8 = index.constant 8 : offset", "  %b128 = index.constant 128 : offset",
                      "  %ci0 = index.constant 0 : index", "  %ci1 = index.constant 32 : index",
                      "  %ci2 = index.constant 64 : index", "  %ci3 = index.constant 96 : index",
                      "  %grp_b = index.scale %c4, %row_bytes : index, offset -> offset",
                      "  %plane_b = index.scale %blocks, %b8 : index, offset -> offset",
                      "  %code_b = index.add %plane_b, %r0_off : offset"]
                for j in range(2):
                    o += [f"  %lg_{j}_b = index.add %col0, %c{16 * j} : index",
                          f"  %lg_{j}_r = index.add %lg_{j}_b, %lc0 : index",
                          f"  %lg_{j}_m = index.min %lg_{j}_r, %last_grp : index",
                          f"  %lg_{j} = index.div %lg_{j}_m, %c4 : index",
                          f"  %sb_{j} = index.scale %lg_{j}, %grp_b : index, offset -> offset",
                          f"  %cb_{j} = index.add %sb_{j}, %code_b : offset"]
                done_ch = True
            continue
        if l == LOOP:
            pol = "pipeline(%c2) " if pipe else ""
            ty = "vector<32xf32>" if acc else "vector<4x8xf32>"
            it = "%acc = %zero_frag" if acc else "%acc = %init"
            o.append(f"  %res{'f' if acc else ''} = scf.for %blk = [%c0 to %blocks step %c1]"
                     f"({it} : {ty}) -> ({ty}) {pol}{{")
            continue
        if ADDR.match(l) or WDEF.match(l):
            if not done_w:
                o += weights(acc)
                done_w = True
            continue
        if acc and TAIL.match(l):
            if "vector.mma" in l:
                o.append("    %p_0_0 = vector.mma %lhs_0, %rhs_0, %acc : "
                         "vector<32xbf16>, vector<32xf16>, vector<32xf32>")
            continue
        if acc and l.strip().startswith("scf.yield %acc_0_0_3"):
            o.append("    scf.yield %p_0_0 : vector<32xf32>")
            continue
        if acc and l.strip().startswith("func.return %res "):
            prev = "%init"
            for i in range(4):
                o += [f"  %rs_{i} = vector.slice %resf[{8 * i}] : vector<32xf32> -> vector<8xf32>",
                      f"  %ri_{i} = vector.insert %rs_{i} into {prev}[%c{i}] : vector<8xf32>, vector<4x8xf32>"]
                prev = f"%ri_{i}"
            o.append(f"  func.return {prev} : vector<4x8xf32>")
            continue
        o.append(l.replace("@tensor_ops_q8_pass(", f"@q8acc_pass_{name}("))
    text = "\n".join(o)
    assert done_w and done_ch and "tensor_ops_q8_addrs" not in text
    assert text.count("vector.mma") == 1 and text.count("vector.load") == 16 + 8 + 2
    assert text.count("vector.fmaf") == (0 if acc else 4)
    return o


CALL = next(l for l in tile1 if "@tensor_ops_q8_pass(" in l)
m = re.match(r"^(\s+)%res = func.call @tensor_ops_q8_pass(\(.*\)) : (\(.*\)) -> \(vector<4x8xf32>\)$", CALL)
assert m, CALL


def tile_variant(name):
    pad, args, tys = m.groups()
    o = []
    for i, l in enumerate(tile1):
        if i == 0:
            l = l.replace("template.def<@tensor_ops.q8_bf16.tile_128x256> device "
                          "@tensor_ops_q8_bf16_tile_128x256(",
                          f"template.def<@tensor_ops.q8_bf16.tile_128x256_{name}> device "
                          f"@tensor_ops_q8_bf16_tile_128x256_{name}(")
            assert f"_{name}(" in l
        if l == CALL:
            o += [f"{pad}%res = scf.if %split_scales -> (vector<4x8xf32>) {{",
                  f"{pad}  %res_s = func.call @q8acc_pass_{name}{args} : {tys} -> (vector<4x8xf32>)",
                  f"{pad}  scf.yield %res_s : vector<4x8xf32>", f"{pad}}} else {{",
                  f"{pad}  %res_o = func.call @q8acc_shipped_pass{args} : {tys} -> (vector<4x8xf32>)",
                  f"{pad}  scf.yield %res_o : vector<4x8xf32>", f"{pad}}}"]
            continue
        o.append(l)
    return o


REQ = prov1[0]
ARGS = "(%split_scales, %capacity, %input_width, %output_width, %span_arg, %input_arg, %weight_arg, %output_arg)"
TYS = "(i1, index, index, index, buffer, buffer, buffer, buffer)"
assert prov1[1] == f"  template.apply<@tensor_ops.q8_bf16.tile_128x256>{ARGS} : {TYS}"
BF = "rhs = bf16"
assert REQ.count(BF) == 1, REQ[:200]

out = ["// Generated by metal_variants/gen_q8_matrix_acc.py from",
       "// kernel/q8_matrix_tensor_ops.loom; do not edit by hand.", "//",
       "// Dense Q8_0 prefill tiles on the Apple family 10 neural accelerators; the",
       f"// provider at the end applies {CHOICE}. Operand layout as in the source file.", "//",
       "// grp, grpp: four channels addressed as one group; bitwise equal to the",
       "//   shipped tile. acc, accp: F16 weights, sum over K in the tensor",
       "//   operation's F32 accumulator. Suffix p: scf.for pipeline(2).", ""]
out += [decl("template.decl @flash_next.q8_schedule("), ""]
for c in CHOICES:
    out += [decl("template.decl @tensor_ops.q8_bf16.tile_128x256(").replace(
        "tile_128x256(", f"tile_128x256_{c}("), ""]


def ren(ls):
    return [l.replace("@tensor_ops_q8_pass(", "@q8acc_shipped_pass(").replace(
        "@tensor_ops_q8_addrs(", "@q8acc_addrs(") for l in ls]


out += ren(addrs) + [""] + ren(pass1)
for c in CHOICES:
    out += [""] + pass_variant(c) + [""] + tile_variant(c)
req = REQ.replace(" priority(40) @flash_next_q8_128x256_tensor_ops(",
                  f" priority({PRIO}) @flash_next_q8_128x256_tensor_ops_{CHOICE}(")
assert f"_{CHOICE}(" in req
if CHOICE.startswith("acc"):
    req = req.replace(BF, "rhs = f16")
out += ["", req, f"  template.apply<@tensor_ops.q8_bf16.tile_128x256_{CHOICE}>{ARGS} : {TYS}",
        "  template.return", "}"]
OUT.write_text("\n".join(out) + "\n")
print(f"wrote {OUT}: {len(out)} lines")
