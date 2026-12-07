"""Writes metal_variants/kernel/vision_tops.loom: the matrix products of the
vision encoder on the neural accelerators (wired by metal_vision_tops.py,
make_pkg_metal.py --metal-vision-tops; apple10 only).

usage: gen_vision_tops.py [OUT_FILE]

The shipped encoder (shared/motif/vision/qwen3_8) multiplies 16x16x16 BF16
tiles, which the Metal target runs as eight 8x8 simdgroup_matrix steps with
shuffles; its K/V kernel stages 41,472 bytes, over the 32,768 of a Metal
threadgroup, so that stage lives in device memory.

Operand types. Weights are the checkpoint's BF16. Every activation the shipped
kernels round to BF16 is F16 here: 11 bits instead of 8, the same bytes, and a
native conversion. All of them fit F16 (largest 665 in the encoder, limit
65504). TF32 would keep 11 bits too, but truncates and takes twice the
registers: tmp/vt/accuracy.py puts its feature error at about four times F16's.

Launches, per block (norm and Q live in residual banks that are dead then):
  @vt_norm      normalized rows, F16 [rows,1152], into the block's output bank
  @vt_qkv       Q, K, V with rotary, F16 [16 heads, rows, 72] each; Q goes to
                the second half of the output bank, K and V to their own banks
  @vt_attention context F16 [rows,1152]
  @vt_attn_out  + residual, F32
  @vt_norm      into the input bank, dead once @vt_attn_out has run
  @vt_ffn_up    GELU, F16 [rows,4304]
  @vt_ffn_down  + residual, F32
and after the last block @vt_norm, @vt_merger_up, @vt_merger_down.

Operand layout (loom/target/metal/test/tensor_ops_matmul.loom:1-7): a row-major
grid of 16x16 blocks; lane L holds element 8b+e of block b at row
r0 + 8*(e/4), column lc0 + e%4, r0 = ((L/2)%4) + 4*(L/16),
lc0 = 4*(L%2) + 8*((L/8)%2).

Dense pass. 32 rows x 32 columns per SIMD group, operands straight from device
memory, the K loop read ahead by one block: the pass of
qsa_index_matrix_tensor_ops.loom (gen_qsa_prep_tensor_ops.py bf16_pass) with
another K. Contraction order 4*(k%8) + p(k/8), p = (0,2,1,3), so that a lane
reads four contiguous weights and contiguous pairs of activations. Workgroups
of 128 rows x 128 columns, x = column group, so neighbouring workgroups read
the same activation rows (agent-driven-kernel-development.md:108-140); no
workgroup memory and no barrier.

Attention. One SIMD group owns 16 queries of one head and walks the head's keys
32 at a time, with everything in registers: the 16x32 result of Q K^T has the
layout of the left operand of P V, so the probabilities go from one product to
the next without a store, a shuffle or a barrier. Softmax is online as in the
shipped kernel, with p = 2^15 exp(score - running maximum) as F16 (the factor
keeps small p out of the subnormal range and cancels in sum(p v) / sum(p), both
over the F16 values), as in qsa_attention_prefill_b256.loom. 72 channels are
two K32 blocks and a K16 block half of zeros. x = query group: neighbouring
workgroups stream the same head's K and V.

A row's result depends on its own image only: tiles never mix rows, and rows at
or beyond the live count are clamped copies that are not stored.
"""
import pathlib
import sys

OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else \
    pathlib.Path(__file__).resolve().parent / "kernel" / "vision_tops.loom"

HEAD = """// Vision encoder matrix products on the Metal neural accelerators. Written by
// metal_variants/gen_vision_tops.py (operand types, layout and reuse documented
// there); do not edit by hand. Opt-in: make_pkg_metal.py --metal-vision-tops.

metal.target<apple9> @vision_tops_metal {subgroup_size = 32}

config.decl @qwen38.vision.image_height : %value: index where [range(%value, 32, 6400), multiple_of(%value, 32)]

config.decl @qwen38.vision.image_width : %value: index where [range(%value, 32, 6400), multiple_of(%value, 32)]

config.decl @qwen38.vision.group_count : %value: index where [range(%value, 1, 16384)]

func.decl pure @qwen38_vision_rows() -> (index)
"""


class E:
    def __init__(self, depth=1):
        self.lines, self.depth, self.n = [], depth, 0

    def __call__(self, s):
        if s.startswith("}"):
            self.depth -= 1
        self.lines.append("  " * self.depth + s)
        if s.endswith("{"):
            self.depth += 1

    def consts(self, *values):
        for v in values:
            self(f"%c{v} = index.constant {v} : index")

    def vec(self, dst, names, ty):
        """vector<len(names) x ty> from scalars, in fours."""
        parts = []
        for i in range(0, len(names), 4):
            g = f"{dst}_g{i // 4}"
            self(f"{g} = vector.from_elements {', '.join(names[i:i + 4])} : vector<4x{ty}>")
            parts.append(g)
        self.join(dst, parts, ty)

    def join(self, dst, parts, ty, n=4):
        level = 0
        while len(parts) > 1:
            out = []
            for i in range(0, len(parts), 2):
                d = dst if len(parts) == 2 else f"{dst}_j{level}_{i // 2}"
                self(f"{d} = vector.concat<0> {parts[i]}, {parts[i + 1]} : vector<{n}x{ty}>, vector<{n}x{ty}> -> vector<{2 * n}x{ty}>")
                out.append(d)
            parts, n, level = out, 2 * n, level + 1

    def text(self):
        return "\n".join(self.lines) + "\n"


def lane(e):
    """r0, lc0 and the read origins of the operand layout."""
    e("%lane0 = kernel.subgroup.lane.id : index")
    e("%lane = index.assume %lane0 [range(%lane0, 0, 31)] : index")
    e("%half_lane = index.div %lane, %c2 : index")
    e("%row_low = index.rem %half_lane, %c4 : index")
    e("%row_quad = index.div %lane, %c16 : index")
    e("%r0 = index.madd %row_quad, %c4, %row_low : index")
    e("%col_pair = index.rem %lane, %c2 : index")
    e("%lane_octet = index.div %lane, %c8 : index")
    e("%col_half = index.rem %lane_octet, %c2 : index")
    e("%lc7 = index.mul %col_pair, %c4 : index")
    e("%lc0 = index.madd %col_half, %c8, %lc7 : index")
    e("%ka_lo = index.mul %col_half, %c2 : index")
    e("%ka = index.madd %col_pair, %c16, %ka_lo : index")
    e("%r0x4 = index.mul %r0, %c4 : index")


def pairs(e, p, view, vty, ty, rows, base, names):
    """For each row name: four vec2 reads at base + 4i; element 0 belongs to the
    16 left columns of the fragment, element 1 to the 16 right ones."""
    out = {}
    for j, r in enumerate(rows):
        for i in range(4):
            e(f"%{p}k{j}_{i} = index.add {base}, %c{4 * i} : index")
            e(f"%{p}p{j}_{i} = vector.load {view}[{r}, %{p}k{j}_{i}] : {vty} -> vector<2x{ty}>")
            for q in range(2):
                e(f"%{p}e{j}_{i}_{q} = vector.extract %{p}p{j}_{i}[{q}] : vector<2x{ty}> -> {ty}")
                out[j, i, q] = f"%{p}e{j}_{i}_{q}"
    return out


def contract32(e, p, view, vty, ty, rows, base):
    """Right operand [32 contraction, 32 columns]: rows = the eight rows of the
    view that are this lane's columns; reads four contiguous elements of each."""
    el = {}
    for c, r in enumerate(rows):
        e(f"%{p}l{c} = vector.load {view}[{r}, {base}] : {vty} -> vector<4x{ty}>")
        for q in range(4):
            e(f"%{p}x{c}_{q} = vector.extract %{p}l{c}[{q}] : vector<4x{ty}> -> {ty}")
            el[c, q] = f"%{p}x{c}_{q}"
    order = []
    for kb in range(2):
        for nb in range(2):
            for er in range(2):
                order += [el[4 * nb + i, 2 * er + kb] for i in range(4)]
    e.vec(f"%{p}v", order, ty)
    e(f"%{p} = vector.fragment<rhs> %{p}v shape [%c32, %c32] : vector<32x{ty}>")


def dense_pass(k):
    """func @vt_pass_K: 32x32 F32 tile of x[rows, K] (F16) by w[outputs, K] (BF16)."""
    e = E()
    sig = ("%rows: index, %outputs: index, %row0: index, %chl: index, %chr: index, "
           "%input: buffer, %weight: buffer")
    e.consts(0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, k // 32)
    e("%origin = index.constant 0 : offset")
    lane(e)
    xt, wt = f"view<[%rows]x{k}xf16>", f"view<[%outputs]x{k}xbf16>"
    e(f"%x_view = buffer.view %input[%origin] : buffer -> {xt}")
    e(f"%w_view = buffer.view %weight[%origin] : buffer -> {wt}")
    e("%last_row = index.sub %rows, %c1 : index")
    toks, chs = [], []
    for j in range(4):
        e(f"%tk{j}_a = index.add %row0, %r0 : index")
        e(f"%tk{j}_b = index.add %tk{j}_a, %c{8 * j} : index")
        e(f"%tk{j}_m = index.min %tk{j}_b, %last_row : index")
        e(f"%tk{j} = index.assume %tk{j}_m [ge(%tk{j}_m, 0), lt(%tk{j}_m, %rows)] : index")
        toks.append(f"%tk{j}")
    for h, b in enumerate(("%chl", "%chr")):
        for i in range(4):
            e(f"%ch{h}{i}_r = index.add {b}, %c{i} : index")
            e(f"%ch{h}{i} = index.assume %ch{h}{i}_r [ge(%ch{h}{i}_r, 0), lt(%ch{h}{i}_r, %outputs)] : index")
            chs.append(f"%ch{h}{i}")
    e("%z32 = vector.splatf 0.0 : vector<32xf32>")
    e("%zero = vector.fragment<init> %z32 shape [%c32, %c32] : vector<32xf32>")
    e(f"%sum = scf.for %blk = [%c0 to %c{k // 32} step %c1](%acc = %zero : vector<32xf32>) -> (vector<32xf32>) pipeline(%c2) {{")
    e("%kb = index.mul %blk, %c32 : index")
    e("%kw = index.add %kb, %r0x4 : index")
    e("%kx = index.add %kb, %ka : index")
    contract32(e, "rhs", "%w_view", wt, "bf16", chs, "%kw")
    x = pairs(e, "x", "%x_view", xt, "f16", toks, "%kx", "x")
    order = []
    for mb in range(2):
        for q in range(2):
            for er in range(2):
                order += [x[2 * mb + er, i, q] for i in range(4)]
    e.vec("%lv", order, "f16")
    e("%lhs = vector.fragment<lhs> %lv shape [%c32, %c32] : vector<32xf16>")
    e("%next = vector.mma %lhs, %rhs, %acc : vector<32xf16>, vector<32xbf16>, vector<32xf32>")
    e("scf.yield %next : vector<32xf32>")
    e("}")
    result = "%sum"
    if k % 32:
        # The last 16 of K, in contraction order 2*(k%8) + k/8.
        assert k % 32 == 16
        e(f"%tb = index.constant {k - 16} : index")
        e("%r0x2 = index.mul %r0, %c2 : index")
        e("%tkw = index.add %tb, %r0x2 : index")
        e("%lc7x2 = index.mul %lc7, %c2 : index")
        e("%tkx_a = index.add %tb, %lc7x2 : index")
        e("%tkx = index.add %tkx_a, %col_half : index")
        el = {}
        for c, r in enumerate(chs):
            e(f"%tw{c} = vector.load %w_view[{r}, %tkw] : {wt} -> vector<2xbf16>")
            for q in range(2):
                e(f"%twx{c}_{q} = vector.extract %tw{c}[{q}] : vector<2xbf16> -> bf16")
                el[c, q] = f"%twx{c}_{q}"
        e.vec("%trv", [el[4 * nb + i, er] for nb in range(2) for er in range(2) for i in range(4)], "bf16")
        e("%trhs = vector.fragment<rhs> %trv shape [%c16, %c32] : vector<16xbf16>")
        tx = []
        for j, r in enumerate(toks):
            for i in range(4):
                e(f"%tx{j}_{i}k = index.add %tkx, %c{2 * i} : index")
                e(f"%tx{j}_{i} = view.load %x_view[{r}, %tx{j}_{i}k] : {xt} -> f16")
                tx.append(f"%tx{j}_{i}")
        e.vec("%tlv", tx, "f16")
        e("%tlhs = vector.fragment<lhs> %tlv shape [%c32, %c16] : vector<16xf16>")
        e("%tsum = vector.mma %tlhs, %trhs, %sum : vector<16xf16>, vector<16xbf16>, vector<32xf32>")
        result = "%tsum"
    e(f"func.return {result} : vector<32xf32>")
    return f"func.def inline @vt_pass_{k}({sig}) -> (vector<32xf32>) {{\n{e.text()}}}\n"


def gelu_func():
    """tanh GELU of the shipped kernels. The clamp is exact: tanh(+-16) is +-1 in
    F32, and the argument otherwise reaches 1e7, outside what a fast tanh must handle."""
    e = E()
    for n, v in (("half", "0.5"), ("one", "1.0"), ("coef", "0.044714999999999998"), ("scale", "0.79788456080286541"),
                 ("hi", "16.0"), ("lo", "-16.0")):
        e(f"%{n} = vector.splatf {v} : vector<4xf32>")
    e("%sq = vector.mulf %x, %x : vector<4xf32>")
    e("%cu = vector.mulf %sq, %x : vector<4xf32>")
    e("%sc = vector.mulf %coef, %cu : vector<4xf32>")
    e("%in = vector.addf %x, %sc : vector<4xf32>")
    e("%an = vector.mulf %scale, %in : vector<4xf32>")
    e("%cl = vector.minnumf %an, %hi : vector<4xf32>")
    e("%ch = vector.maxnumf %cl, %lo : vector<4xf32>")
    e("%th = vector.tanhf<afn> %ch : vector<4xf32>")
    e("%fa = vector.addf %one, %th : vector<4xf32>")
    e("%hx = vector.mulf %half, %x : vector<4xf32>")
    e("%y = vector.mulf %hx, %fa : vector<4xf32>")
    e("func.return %y : vector<4xf32>")
    return f"func.def inline @vt_gelu(%x: vector<4xf32>) -> (vector<4xf32>) {{\n{e.text()}}}\n"


def grid(name, args, tiles, rows_div):
    """Launch configuration of a dense kernel: ceil(tiles/4) x ceil(rows/128) of 256 threads."""
    e = E()
    e.consts(1, 127, 128, 256)
    e("%rows0 = func.call pure @qwen38_vision_rows() : () -> (index)")
    if rows_div == 1:
        e("%rows = index.assume %rows0 [range(%rows0, 4, 65536), multiple_of(%rows0, 4)] : index")
    else:
        e(f"%c{rows_div} = index.constant {rows_div} : index")
        e(f"%rows = index.div %rows0, %c{rows_div} : index")
    e("%padded = index.add %rows, %c127 : index")
    e("%ny = index.div %padded, %c128 : index")
    e(f"%nx = index.constant {(tiles + 3) // 4} : index")
    e("kernel.launch.config workgroups(%nx, %ny, %c1) workgroup_size(%c256, %c1, %c1) : index")
    sig = ", ".join(f"%{a}: buffer" for a in args)
    return f"kernel.def target(@vision_tops_metal) @{name}() {{\n{e.text()}}} launch({sig}) {{\n"


def rows_decl(e, rows_div=1):
    e("%rows0 = func.call pure @qwen38_vision_rows() : () -> (index)")
    if rows_div == 1:
        e("%rows = index.assume %rows0 [range(%rows0, 4, 65536), multiple_of(%rows0, 4)] : index")
    else:
        e(f"%rowsq = index.div %rows0, %c{rows_div} : index")
        e("%rows = index.assume %rowsq [range(%rowsq, 1, 16384)] : index")


def dense(name, k, outputs, args, epilogue, rows_div=1, qkv=False, noalias=True):
    """args[0] = activations, args[1] = weights, args[2] = F32 bias."""
    tiles = (outputs + 31) // 32
    e = E()
    e.consts(*sorted({0, 1, 2, 3, 4, 8, 16, 18, 24, 32, 36, 64, 72, 128, 256, 1152, tiles, outputs, outputs - 4} | {rows_div}))
    e("%origin = index.constant 0 : offset")
    rows_decl(e, rows_div)
    a = [f"%{x}" for x in args]
    if noalias:
        n = [x + "_na" for x in a]
        e(f"{', '.join(n)} = buffer.assume.noalias {', '.join(a)} : {', '.join(['buffer'] * len(a))}")
        a = n
    b = dict(zip(args, a))
    lane(e)
    e(f"%bias_view = buffer.view {a[2]}[%origin] : buffer -> view<{outputs}xf32>")
    epilogue.views(e, b)
    e("%wg_x = kernel.workgroup.id<x> : index")
    e("%wg_y = kernel.workgroup.id<y> : index")
    e("%wave0 = kernel.subgroup.id : index")
    e("%wave = index.assume %wave0 [range(%wave0, 0, 7)] : index")
    e("%sg_row = index.rem %wave, %c4 : index")
    e("%sg_col = index.div %wave, %c4 : index")
    e("%first = index.mul %wg_y, %c128 : index")
    e("%row0 = index.madd %sg_row, %c32, %first : index")
    e("%tile_a = index.madd %wg_x, %c4, %sg_col : index")
    e("%row_live = index.cmp ult, %row0, %rows : index")
    e("scf.if %row_live {")
    e("scf.for %pass = [%c0 to %c2 step %c1] {")
    e("%tile = index.madd %pass, %c2, %tile_a : index")
    e(f"%tile_live = index.cmp ult, %tile, %c{tiles} : index")
    e("scf.if %tile_live {")
    if qkv:
        # Column j < 16 of a tile is the left half of rotary pair 16 * tile + j,
        # column j + 16 the right half; 36 pairs a head, 16 heads a projection.
        e("%proj = index.div %tile, %c36 : index")
        e("%ptile = index.rem %tile, %c36 : index")
        e("%pair0 = index.madd %ptile, %c16, %lc0 : index")
        e("%head = index.div %pair0, %c36 : index")
        e("%p0 = index.rem %pair0, %c36 : index")
        e("%chl_a = index.madd %head, %c72, %p0 : index")
        e("%chl_b = index.madd %proj, %c1152, %chl_a : index")
        e("%chr_b = index.add %chl_b, %c36 : index")
    else:
        e("%chl_b = index.madd %tile, %c32, %lc0 : index")
        if outputs % 32:
            e("%chr_a = index.add %chl_b, %c16 : index")
            e(f"%right_live = index.cmp ult, %chr_a, %c{outputs} : index")
            e("%chr_b = scf.select %right_live, %chr_a, %chl_b : index")
        else:
            e("%chr_b = index.add %chl_b, %c16 : index")
    for s in ("chl", "chr"):
        e(f"%{s} = index.assume %{s}_b [ge(%{s}_b, 0), le(%{s}_b, {outputs - 4})] : index")
    e(f"%res = func.call @vt_pass_{k}(%rows, %c{outputs}, %row0, %chl, %chr, {a[0]}, {a[1]}) : "
      "(index, index, index, index, index, buffer, buffer) -> (vector<32xf32>)")
    for bc, s in enumerate(("chl", "chr")):
        e(f"%b{bc} = vector.load %bias_view[%{s}] : view<{outputs}xf32> -> vector<4xf32>")
    epilogue.prepare(e)
    for br in range(2):
        for er in range(2):
            g = f"{br}{er}"
            e(f"%t{g}_a = index.add %row0, %r0 : index")
            e(f"%t{g}_r = index.add %t{g}_a, %c{16 * br + 8 * er} : index")
            e(f"%live{g} = index.cmp ult, %t{g}_r, %rows : index")
            e(f"scf.if %live{g} {{")
            e(f"%t{g} = index.assume %t{g}_r [ge(%t{g}_r, 0), lt(%t{g}_r, %rows)] : index")
            v = []
            for bc in range(2):
                e(f"%s{g}{bc} = vector.slice %res[{8 * (2 * br + bc) + 4 * er}] : vector<32xf32> -> vector<4xf32>")
                e(f"%v{g}{bc} = vector.addf %s{g}{bc}, %b{bc} : vector<4xf32>")
                v.append(f"%v{g}{bc}")
            epilogue.row(e, g, f"%t{g}", v, right="%right_live" if outputs % 32 else None)
            e("}")
    for _ in range(3):
        e("}")
    e("kernel.return")
    return grid(name, args, tiles, rows_div) + e.text() + "}\n"


class Store:
    """bias, then optionally GELU and F16, or an F32 residual add, or plain F32."""

    def __init__(self, dst, columns, ty, gelu=False, residual=None):
        self.dst, self.columns, self.ty, self.gelu, self.residual = dst, columns, ty, gelu, residual

    def views(self, e, b):
        self.vt = f"view<[%rows]x{self.columns}x{self.ty}>"
        e(f"%out_view = buffer.view {b[self.dst]}[%origin] : buffer -> {self.vt}")
        if self.residual and self.residual != self.dst:
            e(f"%res_view = buffer.view {b[self.residual]}[%origin] : buffer -> {self.vt}")
        self.rv = "%res_view" if self.residual and self.residual != self.dst else "%out_view"

    def prepare(self, e):
        pass

    def row(self, e, g, t, v, right):
        for bc, s in enumerate(("%chl", "%chr")):
            x, p = v[bc], f"{g}{bc}"
            if right and bc:
                e(f"scf.if {right} {{")
            if self.gelu:
                e(f"%y{p} = func.call @vt_gelu({x}) : (vector<4xf32>) -> (vector<4xf32>)")
                x = f"%y{p}"
            if self.residual:
                e(f"%r{p} = vector.load {self.rv}[{t}, {s}] : {self.vt} -> vector<4xf32>")
                e(f"%y{p} = vector.addf %r{p}, {x} : vector<4xf32>")
                x = f"%y{p}"
            if self.ty == "f16":
                e(f"%h{p} = vector.fptrunc {x} : vector<4xf32> to vector<4xf16>")
                x = f"%h{p}"
            e(f"vector.store {x}, %out_view[{t}, {s}] : vector<4x{self.ty}>, {self.vt}")
            if right and bc:
                e("}")


class Qkv:
    """Rotary embedding of Q and K, F16 stores into [16 heads, rows, 72]."""
    VT = "view<16x[%rows]x72xf16>"

    def views(self, e, b):
        e("%image_height = config.get @qwen38.vision.image_height : index")
        e("%image_width = config.get @qwen38.vision.image_width : index")
        e("%patch_height0 = index.div %image_height, %c16 : index")
        e("%patch_width0 = index.div %image_width, %c16 : index")
        e("%patch_height = index.assume %patch_height0 [range(%patch_height0, 2, 400), multiple_of(%patch_height0, 2)] : index")
        e("%patch_width = index.assume %patch_width0 [range(%patch_width0, 2, 400), multiple_of(%patch_width0, 2)] : index")
        e("%pair_rows = index.mul %patch_height, %patch_width : index")
        e("%block_width = index.div %patch_width, %c2 : index")
        e("%half_bank = index.constant 2304 : offset")
        e("%q_off = index.scale %rows, %half_bank : index, offset -> offset")
        e(f"%q_view = buffer.view {b['bank']}[%q_off] : buffer -> {self.VT}")
        e(f"%k_view = buffer.view {b['key']}[%origin] : buffer -> {self.VT}")
        e(f"%v_view = buffer.view {b['value']}[%origin] : buffer -> {self.VT}")
        e("%log_step = scalar.constant -0.51168557622089905 : f32")

    def prepare(self, e):
        e("%head_in = index.assume %head [range(%head, 0, 15)] : index")
        e("%pl = index.assume %p0 [range(%p0, 0, 32), multiple_of(%p0, 4)] : index")
        e("%pr = index.add %pl, %c36 : index")
        e("%is_q = index.cmp eq, %proj, %c0 : index")
        e("%is_k = index.cmp eq, %proj, %c1 : index")
        e("%rotates = index.cmp ult, %proj, %c2 : index")
        for i in range(4):
            e(f"%pi{i} = index.add %pl, %c{i} : index")
            e(f"%uy{i} = index.cmp ult, %pi{i}, %c18 : index")
            e(f"%ax{i} = index.rem %pi{i}, %c18 : index")
            e(f"%axi{i} = index.cast %ax{i} : index to i32")
            e(f"%axf{i} = scalar.uitofp %axi{i} : i32 to f32")
            e(f"%lf{i} = scalar.mulf %axf{i}, %log_step : f32")
            e(f"%fr{i} = scalar.expf<afn> %lf{i} : f32")

    def row(self, e, g, t, v, right):
        l, r = v
        e(f"%xl{g}, %xr{g} = scf.if %rotates -> (vector<4xf32>, vector<4xf32>) {{")
        e(f"%lr{g} = index.rem {t}, %pair_rows : index")
        e(f"%mb{g} = index.div %lr{g}, %c4 : index")
        e(f"%wb{g} = index.rem %lr{g}, %c4 : index")
        e(f"%by{g} = index.div %mb{g}, %block_width : index")
        e(f"%bx{g} = index.rem %mb{g}, %block_width : index")
        e(f"%dy{g} = index.div %wb{g}, %c2 : index")
        e(f"%dx{g} = index.rem %wb{g}, %c2 : index")
        for c in "yx":
            e(f"%p{c}{g} = index.madd %b{c}{g}, %c2, %d{c}{g} : index")
            e(f"%p{c}i{g} = index.cast %p{c}{g} : index to i32")
            e(f"%p{c}f{g} = scalar.uitofp %p{c}i{g} : i32 to f32")
        for i in range(4):
            e(f"%co{g}{i} = scf.select %uy{i}, %pyf{g}, %pxf{g} : f32")
            e(f"%an{g}{i} = scalar.mulf %co{g}{i}, %fr{i} : f32")
        e(f"%an{g} = vector.from_elements {', '.join(f'%an{g}{i}' for i in range(4))} : vector<4xf32>")
        e(f"%si{g} = vector.sinf<afn> %an{g} : vector<4xf32>")
        e(f"%cs{g} = vector.cosf<afn> %an{g} : vector<4xf32>")
        e(f"%lc{g} = vector.mulf {l}, %cs{g} : vector<4xf32>")
        e(f"%rs{g} = vector.mulf {r}, %si{g} : vector<4xf32>")
        e(f"%ls{g} = vector.mulf {l}, %si{g} : vector<4xf32>")
        e(f"%rc{g} = vector.mulf {r}, %cs{g} : vector<4xf32>")
        e(f"%ol{g} = vector.subf %lc{g}, %rs{g} : vector<4xf32>")
        e(f"%or{g} = vector.addf %ls{g}, %rc{g} : vector<4xf32>")
        e(f"scf.yield %ol{g}, %or{g} : vector<4xf32>, vector<4xf32>")
        e("} else {")
        e(f"scf.yield {l}, {r} : vector<4xf32>, vector<4xf32>")
        e("}")
        e(f"%hl{g} = vector.fptrunc %xl{g} : vector<4xf32> to vector<4xf16>")
        e(f"%hr{g} = vector.fptrunc %xr{g} : vector<4xf32> to vector<4xf16>")

        def put(view):
            e(f"vector.store %hl{g}, {view}[%head_in, {t}, %pl] : vector<4xf16>, {self.VT}")
            e(f"vector.store %hr{g}, {view}[%head_in, {t}, %pr] : vector<4xf16>, {self.VT}")
        e("scf.if %is_q {")
        put("%q_view")
        e("} else {")
        e("scf.if %is_k {")
        put("%k_view")
        e("} else {")
        put("%v_view")
        e("}")
        e("}")


def norm_kernel():
    c = E()
    c.consts(1, 4, 288)
    c("%rows0 = func.call pure @qwen38_vision_rows() : () -> (index)")
    c("%groups = index.div %rows0, %c4 : index")
    c("kernel.launch.config workgroups(%groups, %c1, %c1) workgroup_size(%c288, %c1, %c1) : index")
    e = E()
    e.consts(0, 1, 4)
    e("%origin = index.constant 0 : offset")
    rows_decl(e)
    names = ["residual", "statistics", "weight", "bias", "output"]
    e(", ".join(f"%{n}_na" for n in names) + " = buffer.assume.noalias " + ", ".join(f"%{n}" for n in names)
      + " : " + ", ".join(["buffer"] * 5))
    e("%residual_view = buffer.view %residual_na[%origin] : buffer -> view<[%rows]x1152xf32>")
    e("%statistics_view = buffer.view %statistics_na[%origin] : buffer -> view<[%rows]x2xf32>")
    e("%weight_view = buffer.view %weight_na[%origin] : buffer -> view<1152xf32>")
    e("%bias_view = buffer.view %bias_na[%origin] : buffer -> view<1152xf32>")
    e("%output_view = buffer.view %output_na[%origin] : buffer -> view<[%rows]x1152xf16>")
    e("%wg = kernel.workgroup.id<x> : index")
    e("%item0 = kernel.workitem.id<x> : index")
    e("%item = index.assume %item0 [range(%item0, 0, 287)] : index")
    e("%column = index.mul %item, %c4 : index")
    e("%scale = vector.load %weight_view[%column] : view<1152xf32> -> vector<4xf32>")
    e("%shift = vector.load %bias_view[%column] : view<1152xf32> -> vector<4xf32>")
    e("scf.for %r = [%c0 to %c4 step %c1] unroll {")
    e("%row_a = index.madd %wg, %c4, %r : index")
    e("%row = index.assume %row_a [ge(%row_a, 0), lt(%row_a, %rows)] : index")
    e("%mean = view.load %statistics_view[%row, %c0] : view<[%rows]x2xf32> -> f32")
    e("%inverse = view.load %statistics_view[%row, %c1] : view<[%rows]x2xf32> -> f32")
    e("%mean4 = vector.splat %mean : vector<4xf32>")
    e("%inverse4 = vector.splat %inverse : vector<4xf32>")
    e("%x = vector.load %residual_view[%row, %column] : view<[%rows]x1152xf32> -> vector<4xf32>")
    e("%centered = vector.subf %x, %mean4 : vector<4xf32>")
    e("%normalized = vector.mulf %centered, %inverse4 : vector<4xf32>")
    e("%scaled = vector.mulf %normalized, %scale : vector<4xf32>")
    e("%shifted = vector.addf %scaled, %shift : vector<4xf32>")
    e("%half = vector.fptrunc %shifted : vector<4xf32> to vector<4xf16>")
    e("vector.store %half, %output_view[%row, %column] : vector<4xf16>, view<[%rows]x1152xf16>")
    e("}")
    e("kernel.return")
    sig = ", ".join(f"%{n}: buffer" for n in names)
    return f"kernel.def target(@vision_tops_metal) @vt_norm() {{\n{c.text()}}} launch({sig}) {{\n{e.text()}}}\n"


def geometry(e):
    e("%image_height = config.get @qwen38.vision.image_height : index")
    e("%image_width = config.get @qwen38.vision.image_width : index")
    e("%patch_height0 = index.div %image_height, %c16 : index")
    e("%patch_width0 = index.div %image_width, %c16 : index")
    e("%patch_height = index.assume %patch_height0 [range(%patch_height0, 2, 400), multiple_of(%patch_height0, 2)] : index")
    e("%patch_width = index.assume %patch_width0 [range(%patch_width0, 2, 400), multiple_of(%patch_width0, 2)] : index")
    e("%pr0 = index.mul %patch_height, %patch_width : index")
    e("%n = index.assume %pr0 [range(%pr0, 4, 65536), multiple_of(%pr0, 4)] : index")


def attention(name="vt_attention", held=False):
    """held: the query tile stays in registers instead of being read again for every key tile."""
    c = E()
    c.consts(1, 16, 127, 128, 256)
    geometry(c)
    c("%groups = config.get @qwen38.vision.group_count : index")
    c("%padded = index.add %n, %c127 : index")
    c("%nx = index.div %padded, %c128 : index")
    c("kernel.launch.config workgroups(%nx, %c16, %groups) workgroup_size(%c256, %c1, %c1) : index")
    e = E()
    e.consts(*sorted(set(range(0, 5)) | {8, 12, 16, 24, 31, 32, 64, 72, 128, 144, 1152}))
    e("%origin = index.constant 0 : offset")
    for i in (1, 8, 32):
        e(f"%i{i} = scalar.constant {i} : i32")
    geometry(e)
    rows_decl(e)
    e("%bank_na, %key_na, %value_na, %context_na = buffer.assume.noalias %bank, %key, %value, %context : buffer, buffer, buffer, buffer")
    lane(e)
    e("%wg_x = kernel.workgroup.id<x> : index")
    e("%head0 = kernel.workgroup.id<y> : index")
    e("%head = index.assume %head0 [range(%head0, 0, 15)] : index")
    e("%group = kernel.workgroup.id<z> : index")
    e("%wave0 = kernel.subgroup.id : index")
    e("%wave = index.assume %wave0 [range(%wave0, 0, 7)] : index")
    e("%first_row = index.mul %group, %n : index")
    e("%plane_row = index.madd %head, %rows, %first_row : index")
    e("%row_stride = index.constant 144 : offset")
    e("%plane_off = index.scale %plane_row, %row_stride : index, offset -> offset")
    e("%half_bank = index.constant 2304 : offset")
    e("%q_base = index.scale %rows, %half_bank : index, offset -> offset")
    e("%q_off = index.add %q_base, %plane_off : offset")
    e("%ctx_off = index.scale %first_row, %half_bank : index, offset -> offset")
    pt, ct = "view<[%n]x72xf16>", "view<[%n]x1152xf16>"
    e(f"%q_view = buffer.view %bank_na[%q_off] : buffer -> {pt}")
    e(f"%k_view = buffer.view %key_na[%plane_off] : buffer -> {pt}")
    e(f"%v_view = buffer.view %value_na[%plane_off] : buffer -> {pt}")
    e(f"%ctx_view = buffer.view %context_na[%ctx_off] : buffer -> {ct}")
    e("%q_first = index.mul %wg_x, %c128 : index")
    e("%q_row0 = index.madd %wave, %c16, %q_first : index")
    e("%last_row = index.sub %n, %c1 : index")
    e("%last_four = index.sub %n, %c4 : index")
    e("%sg_live = index.cmp ult, %q_row0, %n : index")
    e("scf.if %sg_live {")
    for j in range(2):
        e(f"%qr{j}_a = index.add %q_row0, %r0 : index")
        e(f"%qr{j}_r = index.add %qr{j}_a, %c{8 * j} : index")
        e(f"%qr{j}_m = index.min %qr{j}_r, %last_row : index")
        e(f"%qr{j} = index.assume %qr{j}_m [ge(%qr{j}_m, 0), lt(%qr{j}_m, %n)] : index")
    e("%lc_low = index.cmp ult, %lc0, %c8 : index")
    e("%z4h = vector.splatf 0.0 : vector<4xf16>")
    e("%z4 = vector.splatf 0.0 : vector<4xf32>")
    e("%z8 = vector.splatf 0.0 : vector<8xf32>")
    e("%z16 = vector.splatf 0.0 : vector<16xf32>")
    e("%zf = scalar.constant 0.0 : f32")
    e("%zh = scalar.constant 0.0 : f16")
    e("%low = scalar.constant -1000000000.0 : f32")
    e("%low4 = vector.splatf -1000000000.0 : vector<4xf32>")
    e("%scale4 = vector.splatf 0.11785113019775793 : vector<4xf32>")
    e("%bias4 = vector.splatf 10.397207708399179 : vector<4xf32>")
    e("%s_init = vector.fragment<init> %z16 shape [%c16, %c32] : vector<16xf32>")
    e("%c64_tail = index.add %c64, %lc7 : index")
    e("%chan_tail = index.add %c64, %r0 : index")

    def query():
        for b in range(2):
            e(f"%qk{b} = index.add %ka, %c{32 * b} : index")
            x = pairs(e, f"q{b}", "%q_view", pt, "f16", ["%qr0", "%qr1"], f"%qk{b}", "q")
            e.vec(f"%ql{b}v", [x[er, i, q] for q in range(2) for er in range(2) for i in range(4)], "f16")
            e(f"%ql{b} = vector.fragment<lhs> %ql{b}v shape [%c16, %c32] : vector<16xf16>")
        for j in range(2):
            e(f"%qt{j}_l = vector.load %q_view[%qr{j}, %c64_tail] : {pt} -> vector<4xf16>")
            e(f"%qt{j} = scf.select %lc_low, %qt{j}_l, %z4h : vector<4xf16>")
        e("%qltv = vector.concat<0> %qt0, %qt1 : vector<4xf16>, vector<4xf16> -> vector<8xf16>")
        e("%qlt = vector.fragment<lhs> %qltv shape [%c16, %c16] : vector<8xf16>")
    if held:
        query()
    e("%n31 = index.add %n, %c31 : index")
    # At least two tiles: a lone tile's loop folds away, and the compiler may then move its multiplies, which all lanes must
    # execute, under the per-lane store condition. The tile past the last key adds exactly zero.
    e("%tiles_n = index.div %n31, %c32 : index")
    e("%tiles = index.max %tiles_n, %c2 : index")
    e("%fm0, %fm1, %fs0, %fs1, %fo0, %fo1, %fo2 = scf.for %kt = [%c0 to %tiles step %c1](%m0 = %low : f32, %m1 = %low : f32, "
      "%s0 = %zf : f32, %s1 = %zf : f32, %o0 = %z16 : vector<16xf32>, %o1 = %z16 : vector<16xf32>, %o2 = %z8 : vector<8xf32>) -> "
      "(f32, f32, f32, f32, vector<16xf32>, vector<16xf32>, vector<8xf32>) {")
    if not held:
        query()
    e("%key0 = index.mul %kt, %c32 : index")
    keys = []
    for h in range(2):
        e(f"%kg{h}_a = index.add %key0, %lc0 : index")
        e(f"%kg{h} = index.add %kg{h}_a, %c{16 * h} : index")
        e(f"%kv{h} = index.cmp ult, %kg{h}, %n : index")
        e(f"%kc{h} = index.min %kg{h}, %last_four : index")
        for i in range(4):
            e(f"%kr{h}{i}_r = index.add %kc{h}, %c{i} : index")
            e(f"%kr{h}{i} = index.assume %kr{h}{i}_r [ge(%kr{h}{i}_r, 0), lt(%kr{h}{i}_r, %n)] : index")
            keys.append(f"%kr{h}{i}")
    acc = "%s_init"
    for b in range(2):
        e(f"%kb{b} = index.add %r0x4, %c{32 * b} : index")
        contract32(e, f"kf{b}", "%k_view", pt, "f16", keys, f"%kb{b}")
        e(f"%sc{b} = vector.mma %ql{b}, %kf{b}, {acc} : vector<16xf16>, vector<32xf16>, vector<16xf32>")
        acc = f"%sc{b}"
    tail = []
    for h in range(2):
        for i in range(4):
            e(f"%kt{h}{i} = view.load %k_view[%kr{h}{i}, %chan_tail] : {pt} -> f16")
        tail += [f"%kt{h}{i}" for i in range(4)] + ["%zh"] * 4
    e.vec("%ktv", tail, "f16")
    e("%kft = vector.fragment<rhs> %ktv shape [%c16, %c32] : vector<16xf16>")
    e(f"%score = vector.mma %qlt, %kft, {acc} : vector<8xf16>, vector<16xf16>, vector<16xf32>")
    for er in range(2):
        for h in range(2):
            x = f"{er}{h}"
            e(f"%ra{x} = vector.slice %score[{8 * h + 4 * er}] : vector<16xf32> -> vector<4xf32>")
            e(f"%rb{x} = vector.mulf %ra{x}, %scale4 : vector<4xf32>")
            e(f"%rs{x} = scf.select %kv{h}, %rb{x}, %low4 : vector<4xf32>")
        e(f"%mv{er} = vector.maxnumf %rs{er}0, %rs{er}1 : vector<4xf32>")
        for i in range(4):
            e(f"%mv{er}_{i} = vector.extract %mv{er}[{i}] : vector<4xf32> -> f32")
        e(f"%ma{er} = scalar.maxnumf %mv{er}_0, %mv{er}_1 : f32")
        e(f"%mb{er} = scalar.maxnumf %mv{er}_2, %mv{er}_3 : f32")
        e(f"%mc{er} = scalar.maxnumf %ma{er}, %mb{er} : f32")
        e(f"%mx{er}, %mxu{er} = kernel.subgroup.shuffle<xor> %mc{er}, %i1, %i32 : f32, i32, i32")
        e(f"%md{er} = scalar.maxnumf %mc{er}, %mx{er} : f32")
        e(f"%my{er}, %myu{er} = kernel.subgroup.shuffle<xor> %md{er}, %i8, %i32 : f32, i32, i32")
        e(f"%me{er} = scalar.maxnumf %md{er}, %my{er} : f32")
        e(f"%nm{er} = scalar.maxnumf %m{er}, %me{er} : f32")
        e(f"%od{er} = scalar.subf %m{er}, %nm{er} : f32")
        e(f"%os{er} = scalar.expf<afn> %od{er} : f32")
        e(f"%os4{er} = vector.splat %os{er} : vector<4xf32>")
        e(f"%nm4{er} = vector.splat %nm{er} : vector<4xf32>")
        for h in range(2):
            x = f"{er}{h}"
            e(f"%df{x} = vector.subf %rs{x}, %nm4{er} : vector<4xf32>")
            e(f"%db{x} = vector.addf %df{x}, %bias4 : vector<4xf32>")
            e(f"%ex{x} = vector.expf<afn> %db{x} : vector<4xf32>")
            e(f"%pf{x} = vector.fptrunc %ex{x} : vector<4xf32> to vector<4xf16>")
            e(f"%pm{x} = scf.select %kv{h}, %pf{x}, %z4h : vector<4xf16>")
            e(f"%pe{x} = vector.extf %pm{x} : vector<4xf16> to vector<4xf32>")
        e(f"%pa{er} = vector.addf %pe{er}0, %pe{er}1 : vector<4xf32>")
        for i in range(4):
            e(f"%pa{er}_{i} = vector.extract %pa{er}[{i}] : vector<4xf32> -> f32")
        e(f"%pb{er} = scalar.addf %pa{er}_0, %pa{er}_1 : f32")
        e(f"%pc{er} = scalar.addf %pa{er}_2, %pa{er}_3 : f32")
        e(f"%pd{er} = scalar.addf %pb{er}, %pc{er} : f32")
        e(f"%sr{er} = scalar.mulf %s{er}, %os{er} : f32")
        e(f"%ns{er} = scalar.addf %sr{er}, %pd{er} : f32")
    e.join("%plv", ["%pm00", "%pm10", "%pm01", "%pm11"], "f16")
    e("%plhs = vector.fragment<lhs> %plv shape [%c16, %c32] : vector<16xf16>")
    e("%os8 = vector.concat<0> %os40, %os41 : vector<4xf32>, vector<4xf32> -> vector<8xf32>")
    e("%os16 = vector.concat<0> %os8, %os8 : vector<8xf32>, vector<8xf32> -> vector<16xf32>")
    vr = []
    for a in range(4):
        e(f"%vr{a}_a = index.add %key0, %r0 : index")
        e(f"%vr{a}_r = index.add %vr{a}_a, %c{8 * a} : index")
        e(f"%vr{a}_m = index.min %vr{a}_r, %last_row : index")
        e(f"%vr{a} = index.assume %vr{a}_m [ge(%vr{a}_m, 0), lt(%vr{a}_m, %n)] : index")
        vr.append(f"%vr{a}")
    for b in range(2):
        for bc in range(2):
            e(f"%vo{b}{bc} = index.constant {32 * b + 16 * bc} : index")
            e(f"%vc{b}{bc} = index.add %lc0, %vo{b}{bc} : index")
        parts = []
        for br in range(2):
            for bc in range(2):
                for er in range(2):
                    d = f"%vl{b}{br}{bc}{er}"
                    e(f"{d} = vector.load %v_view[{vr[2 * br + er]}, %vc{b}{bc}] : {pt} -> vector<4xf16>")
                    parts.append(d)
        e.join(f"%vf{b}v", parts, "f16")
        e(f"%vf{b} = vector.fragment<rhs> %vf{b}v shape [%c32, %c32] : vector<32xf16>")
        e(f"%oi{b}v = vector.mulf %o{b}, %os16 : vector<16xf32>")
        e(f"%oi{b} = vector.fragment<init> %oi{b}v shape [%c16, %c32] : vector<16xf32>")
        e(f"%no{b} = vector.mma %plhs, %vf{b}, %oi{b} : vector<16xf16>, vector<32xf16>, vector<16xf32>")
    # Channels 64..71. Lanes of columns 8..15 repeat them and store nothing.
    parts = []
    for br in range(2):
        for er in range(2):
            d = f"%vt{br}{er}"
            e(f"{d} = vector.load %v_view[{vr[2 * br + er]}, %c64_tail] : {pt} -> vector<4xf16>")
            parts.append(d)
    e.join("%vftv", parts, "f16")
    e("%vft = vector.fragment<rhs> %vftv shape [%c32, %c16] : vector<16xf16>")
    e("%oi2v = vector.mulf %o2, %os8 : vector<8xf32>")
    e("%oi2 = vector.fragment<init> %oi2v shape [%c16, %c16] : vector<8xf32>")
    e("%no2 = vector.mma %plhs, %vft, %oi2 : vector<16xf16>, vector<16xf16>, vector<8xf32>")
    e("scf.yield %nm0, %nm1, %ns0, %ns1, %no0, %no1, %no2 : f32, f32, f32, f32, vector<16xf32>, vector<16xf32>, vector<8xf32>")
    e("}")
    e("%ctx_col0 = index.mul %head, %c72 : index")
    for er in range(2):
        e(f"%ta{er}, %tau{er} = kernel.subgroup.shuffle<xor> %fs{er}, %i1, %i32 : f32, i32, i32")
        e(f"%tb{er} = scalar.addf %fs{er}, %ta{er} : f32")
        e(f"%tc{er}, %tcu{er} = kernel.subgroup.shuffle<xor> %tb{er}, %i8, %i32 : f32, i32, i32")
        e(f"%td{er} = scalar.addf %tb{er}, %tc{er} : f32")
        e(f"%sum4{er} = vector.splat %td{er} : vector<4xf32>")
    for er in range(2):
        e(f"%live{er} = index.cmp ult, %qr{er}_r, %n : index")
        e(f"scf.if %live{er} {{")
        for b, bc, src, n16, at in [(b, bc, f"%fo{b}", 16, 8 * bc + 4 * er) for b in range(2) for bc in range(2)] + [(2, 0, "%fo2", 8, 4 * er)]:
            x = f"{er}{b}{bc}"
            if b == 2:
                e("scf.if %lc_low {")
            e(f"%cs{x} = vector.slice {src}[{at}] : vector<{n16}xf32> -> vector<4xf32>")
            e(f"%cd{x} = vector.divf %cs{x}, %sum4{er} : vector<4xf32>")
            e(f"%ch{x} = vector.fptrunc %cd{x} : vector<4xf32> to vector<4xf16>")
            if b == 2:
                e(f"%cc{x} = index.add %ctx_col0, %c64_tail : index")
            else:
                e(f"%cb{x} = index.constant {32 * b + 16 * bc} : index")
                e(f"%ca{x} = index.add %ctx_col0, %lc0 : index")
                e(f"%cc{x} = index.add %ca{x}, %cb{x} : index")
            e(f"vector.store %ch{x}, %ctx_view[%qr{er}, %cc{x}] : vector<4xf16>, {ct}")
            if b == 2:
                e("}")
        e("}")
    e("}")
    e("kernel.return")
    return (f"kernel.def target(@vision_tops_metal) @{name}() {{\n{c.text()}}} "
            f"launch(%bank: buffer, %key: buffer, %value: buffer, %context: buffer) {{\n{e.text()}}}\n")


def module():
    parts = [HEAD, gelu_func()] + [dense_pass(k) for k in (1152, 4304, 4608)]
    parts.append(norm_kernel())
    parts.append(dense("vt_qkv", 1152, 3456, ["bank", "weight", "bias", "key", "value"], Qkv(), qkv=True))
    parts.append(attention())
    parts.append(dense("vt_attn_out", 1152, 1152, ["context", "weight", "bias", "residual", "output"],
                       Store("output", 1152, "f32", residual="residual")))
    parts.append(dense("vt_ffn_up", 1152, 4304, ["input", "weight", "bias", "activation"],
                       Store("activation", 4304, "f16", gelu=True)))
    parts.append(dense("vt_ffn_down", 4304, 1152, ["activation", "weight", "bias", "residual"],
                       Store("residual", 1152, "f32", residual="residual")))
    parts.append(dense("vt_merger_up", 4608, 4608, ["input", "weight", "bias", "activation"],
                       Store("activation", 4608, "f16", gelu=True), rows_div=4))
    parts.append(dense("vt_merger_down", 4608, 2048, ["activation", "weight", "bias", "output"],
                       Store("output", 2048, "f32"), rows_div=4))
    return "\n".join(parts)


if __name__ == "__main__":
    OUT.write_text(module())
    print(OUT)
