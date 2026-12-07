"""Writes metal_variants/kernel/q8_matrix_int8.loom: the int8 tensor-op
(i8 x i8 -> i32 matmul2d) route for the dense Q8_0 prefill projection served
today by @flash_next_q8_matrix_256 (q8_projection.loom) and its BF16 tensor-op
provider (metal_variants/kernel/q8_matrix_tensor_ops.loom). Wired by
make_pkg_metal.py --metal-q8-int8.

usage: gen_q8_matrix_int8.py [--unroll U] [--suffix S] [OUT_FILE]
  --unroll U  K32 steps per K-loop iteration (1 or 2; default 1)
  --suffix S  appended to every kernel, template and target symbol, so
              several variants can be linked into one bench module

Contract (W8A8 over Q8_0 blocks, llama.cpp's q8_0 activation scheme):
  a[t, b]  = absmax_k |x[t, 32b + k]| / 127          (F32, per token and K32 block)
  q[t, 32b + k] = clamp(round(x / a[t, b]), -127, 127) (int8)
  out[t, c] = bf16(sum_b f32(scale[c, b]) * (a[t, b] * f32(sum_k code[c, b, k] * q[t, 32b + k])))
The block sum is one 32x32x32 i8 tensor operation from a zero int32
accumulator (|sum| <= 32*127*127 = 516,128, exact; no wrap); then per element
sitofp, * a (activation scale), fmaf * w (weight scale) into F32, in the order
of hc_matrix_down_int8 (hyperconnection.loom:2549-2556). Quantization math is
@hc_quantize_chunk's (hyperconnection.loom:2355-2385), including the
FMA-corrected max/127 and the zero block for a subnormal scale.

Two kernels, launched in a command.serial by the edited
@flash_next_project_dense_q8:

@flash_next_q8_act_i8 (pre-pass): one SIMD group per (32-token tile, K32
block), lane = token. Each lane quantizes its token's block, the group
transposes the 32x32 codes through 1 KB of workgroup memory (8 KB per
workgroup), and each lane stores the 32 bytes the GEMM lane of the same index
loads, so the GEMM reads its whole right operand with two 16-byte loads.
Rows at or beyond the live count get zero codes and a zero scale. Layout:
  codes  [tile][block][lane 0..31][32 B in fragment element order]
  scales [tile][block][token 0..31] F32
with tiles = 4 * ceil(capacity / 128).

@flash_next_q8_matrix_i8 (GEMM): D = W * X^T per 32x32 tile, so the Q8_0
codes are the LEFT operand (rows = channels) and need no byte transpose: with
the K permutation below, each lane's 8 K values of one channel row are the 8
contiguous code bytes at 8*(lc0/4) of the 32-byte block (one 8-byte load per
channel row). Panel = 128 tokens x 256 channels, 8 SIMD groups as 4x2, each
owning 1x1 tiles of 32x32 per pass, 4 passes per panel (the 1x1 form of
q8_matrix_tensor_ops.loom); no workgroup memory. Output stores are scalar
BF16 (the tile is channel-major in registers): 32 per lane per pass.

Operand layout (target/metal/test/tensor_ops_matmul.loom:1-7): lane L holds
element 4q + j (q = 0..7, j = 0..3) of a 32x32 operand at
  row = r0 + 8*(q%2) + 16*(q/4),  col = lc0 + j + 16*((q/2)%2),
  r0 = ((L/2)%4) + 4*(L/16),      lc0 = 4*(L%2) + 8*((L/8)%2).
K permutation (both operands): fragment k < 16, k = 4g + j -> physical 8g + j;
k = 16 + 4g + j -> physical 8g + 4 + j.
"""
import argparse
import pathlib

p = argparse.ArgumentParser()
p.add_argument("out", nargs="?", default=str(pathlib.Path(__file__).resolve().parent / "kernel" / "q8_matrix_int8.loom"))
p.add_argument("--unroll", type=int, default=1, choices=(1, 2))
p.add_argument("--suffix", default="")
args = p.parse_args()
S = args.suffix
U = args.unroll


def lane_coords(pad="  "):
    return "\n".join(pad + l for l in """%lane0 = kernel.subgroup.lane.id : index
%lane = index.assume %lane0 [range(%lane0, 0, 31)] : index
%half_lane = index.div %lane, %c2 : index
%row_low = index.rem %half_lane, %c4 : index
%row_quad = index.div %lane, %c16 : index
%r0 = index.madd %row_quad, %c4, %row_low : index
%col_pair = index.rem %lane, %c2 : index
%lane_octet = index.div %lane, %c8 : index
%col_half = index.rem %lane_octet, %c2 : index
%c0_lo = index.mul %col_pair, %c4 : index
%lc0 = index.madd %col_half, %c8, %c0_lo : index""".split("\n")) + "\n"


CONSTS = "\n".join(f"  %c{v} = index.constant {v} : index" for v in (0, 1, 2, 3, 4, 8, 16, 24, 32)) + "\n"

# ---------------------------------------------------------------- pre-pass

PREPASS = f"""
// Pre-pass body: quantize the live activation rows [end x K] (BF16) per token
// and K32 block to int8 codes plus an F32 scale, in the GEMM's operand layout.
// Grid: x = ceil(blocks / 8) (one SIMD group per block), y = 32-token tiles.
template.def<@flash_next.q8_act_i8_body{S}> device @flash_next_q8_act_i8_tile32{S}(%capacity: index, %input_width: index, %span_arg: buffer, %input_arg: buffer, %codes_arg: buffer, %scales_arg: buffer) {{
  %span, %input, %codes, %scales = buffer.assume.noalias %span_arg, %input_arg, %codes_arg, %scales_arg : buffer, buffer, buffer, buffer
  %inputs = index.assume %input_width [range(%input_width, 32, 32768), multiple_of(%input_width, 32)] : index
  %origin = index.constant 0 : offset
  %hdr = buffer.view %span[%origin] : buffer -> view<3xi32>
  %cw = view.load %hdr[0] : view<3xi32> -> i32
  %cv = index.cast %cw : i32 to index
  %end = index.assume %cv [range(%cv, 0, %capacity)] : index
{CONSTS}  %c127 = index.constant 127 : index
  %c128 = index.constant 128 : index
  %blocks = index.div %inputs, %c32 : index
  %cap_pad = index.add %capacity, %c127 : index
  %cap_panels = index.div %cap_pad, %c128 : index
  %tiles_cap = index.mul %cap_panels, %c4 : index
  %group = kernel.workgroup.id<x> : index
  %tile0 = kernel.workgroup.id<y> : index
  %last_tile = index.sub %tiles_cap, %c1 : index
  %tile = index.assume %tile0 [ge(%tile0, 0), le(%tile0, %last_tile)] : index
  %wave0 = kernel.subgroup.id : index
  %wave = index.assume %wave0 [range(%wave0, 0, 7)] : index
{lane_coords()}  %blk_raw = index.madd %group, %c8, %wave : index
  %blk_live = index.cmp ult, %blk_raw, %blocks : index
  %last_blk = index.sub %blocks, %c1 : index
  %blk_m = index.min %blk_raw, %last_blk : index
  %blk = index.assume %blk_m [ge(%blk_m, 0), le(%blk_m, %last_blk)] : index
  %row = index.madd %tile, %c32, %lane : index
  %row_live = index.cmp ult, %row, %end : index
  %end1 = index.max %end, %c1 : index
  %last_row = index.sub %end1, %c1 : index
  %row_m = index.min %row, %last_row : index
  %row_c = index.assume %row_m [ge(%row_m, 0), le(%row_m, %last_row)] : index
  %x_view = buffer.view %input[%origin] : buffer -> view<[%end1]x[%blocks]x32xbf16>
"""
for i in range(4):
    PREPASS += f"""  %xh{i} = vector.load %x_view[%row_c, %blk, %c{8 * i}] : view<[%end1]x[%blocks]x32xbf16> -> vector<8xbf16>
  %xf{i} = vector.extf %xh{i} : vector<8xbf16> to vector<8xf32>
  %xa{i} = vector.absf %xf{i} : vector<8xf32>
"""
PREPASS += """  %xm01 = vector.maxnumf %xa0, %xa1 : vector<8xf32>
  %xm23 = vector.maxnumf %xa2, %xa3 : vector<8xf32>
  %xm = vector.maxnumf %xm01, %xm23 : vector<8xf32>
  %c0_f32 = scalar.constant 0.0 : f32
  %c1_f32 = scalar.constant 1.0 : f32
  %minimum = scalar.constant 1.1754943508222875e-38 : f32
  %maximum = vector.reduce<maxnumf> %xm, %c0_f32 : vector<8xf32>, f32
  // @hc_quantize_chunk: exact max/127 for every finite BF16 maximum.
  %scale_reciprocal = scalar.constant 0.0078740157186985016 : f32
  %negative_divisor = scalar.constant -127.0 : f32
  %estimate = scalar.mulf %maximum, %scale_reciprocal : f32
  %remainder = scalar.fmaf %estimate, %negative_divisor, %maximum : f32
  %unbounded_scale = scalar.fmaf %remainder, %scale_reciprocal, %estimate : f32
  // A subnormal scale is a zero block; dead rows are zero blocks too.
  %normal_scale = scalar.cmpf oge, %unbounded_scale, %minimum : f32
  %normal = scalar.andi %normal_scale, %row_live : i1
  %scale = scf.select %normal, %unbounded_scale, %c0_f32 : f32
  %denominator = scf.select %normal, %scale, %c1_f32 : f32
  %reciprocal = scalar.divf<arcp> %c1_f32, %denominator : f32
  %inverse = scf.select %normal, %reciprocal, %c0_f32 : f32
  %inverses = vector.splat %inverse : vector<8xf32>
  %lowest = vector.splatf -127.0 : vector<8xf32>
  %highest = vector.splatf 127.0 : vector<8xf32>
  %stage_bytes = index.constant 8192 : offset
  %stage = buffer.alloca<workgroup> align(16) %stage_bytes : buffer
  %stage_words = buffer.view %stage[%origin] : buffer -> view<8x32x8xi32>
  %stage_bytes_view = buffer.view %stage[%origin] : buffer -> view<8x32x32xi8>
"""
for i in range(4):
    PREPASS += f"""  %qs{i} = vector.mulf %xf{i}, %inverses : vector<8xf32>
  %qr{i} = vector.roundf %qs{i} : vector<8xf32>
  %ql{i} = vector.maxnumf %qr{i}, %lowest : vector<8xf32>
  %qb{i} = vector.minnumf %ql{i}, %highest : vector<8xf32>
  %qc{i} = vector.fptosi %qb{i} : vector<8xf32> to vector<8xi8>
  %qw{i} = vector.bitcast %qc{i} : vector<8xi8> to vector<2xi32>
  %sw{i} = index.constant {2 * i} : index
  vector.store %qw{i}, %stage_words[%wave, %lane, %sw{i}] : vector<2xi32>, view<8x32x8xi32>
"""
PREPASS += """  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  // Lane L gathers element 4q + j of its right operand: token
  // lc0 + j + 16*((q/2)%2), physical K 8*(r0/4) + r0%4 + 16*(q%2) + 4*(q/4).
  %r0_hi = index.div %r0, %c4 : index
  %r0_lo = index.rem %r0, %c4 : index
  %pbase = index.madd %r0_hi, %c8, %r0_lo : index
"""
for q in range(8):
    PREPASS += f"  %ph{q} = index.constant {16 * (q % 2) + 4 * (q // 4)} : index\n"
    PREPASS += f"  %pk{q} = index.add %pbase, %ph{q} : index\n"
for h in range(2):
    for j in range(4):
        PREPASS += f"  %tj{h}{j}c = index.constant {j + 16 * h} : index\n"
        PREPASS += f"  %tj{h}{j} = index.add %lc0, %tj{h}{j}c : index\n"
elems = []
for q in range(8):
    for j in range(4):
        h = (q // 2) % 2
        PREPASS += f"  %ge{q}{j} = view.load %stage_bytes_view[%wave, %tj{h}{j}, %pk{q}] : view<8x32x32xi8> -> i8\n"
        elems.append(f"%ge{q}{j}")
PREPASS += f"""  %glo = vector.from_elements {", ".join(elems[:16])} : vector<16xi8>
  %ghi = vector.from_elements {", ".join(elems[16:])} : vector<16xi8>
  %glo_w = vector.bitcast %glo : vector<16xi8> to vector<4xi32>
  %ghi_w = vector.bitcast %ghi : vector<16xi8> to vector<4xi32>
  %code_view = buffer.view %codes[%origin] : buffer -> view<[%tiles_cap]x[%blocks]x256xi32>
  %scale_view = buffer.view %scales[%origin] : buffer -> view<[%tiles_cap]x[%blocks]x32xf32>
  %lane_word = index.mul %lane, %c8 : index
  %lane_word_hi = index.add %lane_word, %c4 : index
  scf.if %blk_live {{
    vector.store %glo_w, %code_view[%tile, %blk, %lane_word] : vector<4xi32>, view<[%tiles_cap]x[%blocks]x256xi32>
    vector.store %ghi_w, %code_view[%tile, %blk, %lane_word_hi] : vector<4xi32>, view<[%tiles_cap]x[%blocks]x256xi32>
    view.store %scale, %scale_view[%tile, %blk, %lane] : f32, view<[%tiles_cap]x[%blocks]x32xf32>
  }}
  template.return
}}

kernel.def target(@flash_next_q8_i8_metal{S}) @flash_next_q8_act_i8{S}(%workload_count: index, %input_width: index) {{
  %capacity = config.get @flash_next.token_count : index
  %count = index.assume %workload_count [range(%workload_count, 0, %capacity)] : index
  %c1 = index.constant 1 : index
  %c7 = index.constant 7 : index
  %c8 = index.constant 8 : index
  %c31 = index.constant 31 : index
  %c32 = index.constant 32 : index
  %threads = index.constant 256 : index
  %blocks = index.div %input_width, %c32 : index
  %block_pad = index.add %blocks, %c7 : index
  %block_groups = index.div %block_pad, %c8 : index
  %row_pad = index.add %count, %c31 : index
  %tiles = index.div %row_pad, %c32 : index
  kernel.launch.config workgroups(%block_groups, %tiles, %c1) workgroup_size(%threads, %c1, %c1) : index
}} launch(%input_width: index, %span: buffer, %input: buffer, %codes: buffer, %scales: buffer) {{
  %capacity = config.get @flash_next.token_count : index
  template.apply<@flash_next.q8_act_i8_body{S}>(%capacity, %input_width, %span, %input, %codes, %scales) : (index, index, buffer, buffer, buffer, buffer)
  kernel.return
}}
"""

# ---------------------------------------------------------------- GEMM pass


def kstep(t, blk, acc_in):
    """One K32 step: loads, one i8 tensor op, rescale into acc. Returns (text, acc_out)."""
    o = []
    o.append(f"    %cs{t} = index.scale {blk}, %code_step : index, offset -> offset")
    o.append(f"    %ss{t} = index.scale {blk}, %scale_step : index, offset -> offset")
    for i in range(4):
        o.append(f"    %co{t}_{i} = index.add %cb{i}, %cs{t} : offset")
        o.append(f"    %cv{t}_{i} = buffer.view %weight[%co{t}_{i}] : buffer -> view<2xi32>")
        o.append(f"    %cw{t}_{i} = vector.load %cv{t}_{i}[%c0] : view<2xi32> -> vector<2xi32>")
        o.append(f"    %wb{t}_{i} = vector.bitcast %cw{t}_{i} : vector<2xi32> to vector<8xi8>")
        o.append(f"    %wl{t}_{i} = vector.slice %wb{t}_{i}[0] : vector<8xi8> -> vector<4xi8>")
        o.append(f"    %wh{t}_{i} = vector.slice %wb{t}_{i}[4] : vector<8xi8> -> vector<4xi8>")
        o.append(f"    %so{t}_{i} = index.add %sb{i}, %ss{t} : offset")
        o.append(f"    %sv{t}_{i} = buffer.view %weight[%so{t}_{i}] : buffer -> view<1xf16>")
        o.append(f"    %sh{t}_{i} = view.load %sv{t}_{i}[%c0] : view<1xf16> -> f16")
        o.append(f"    %sf{t}_{i} = scalar.extf %sh{t}_{i} : f16 to f32")
        o.append(f"    %sq{t}_{i} = vector.splat %sf{t}_{i} : vector<4xf32>")
    # Left operand groups q = 0..7: (row r0, lo), (r0+8, lo), (r0, hi), (r0+8, hi),
    # (r0+16, lo), (r0+24, lo), (r0+16, hi), (r0+24, hi).
    o.append(f"    %l8a{t} = vector.concat<0> %wl{t}_0, %wl{t}_1 : vector<4xi8>, vector<4xi8> -> vector<8xi8>")
    o.append(f"    %l8b{t} = vector.concat<0> %wh{t}_0, %wh{t}_1 : vector<4xi8>, vector<4xi8> -> vector<8xi8>")
    o.append(f"    %l8c{t} = vector.concat<0> %wl{t}_2, %wl{t}_3 : vector<4xi8>, vector<4xi8> -> vector<8xi8>")
    o.append(f"    %l8d{t} = vector.concat<0> %wh{t}_2, %wh{t}_3 : vector<4xi8>, vector<4xi8> -> vector<8xi8>")
    o.append(f"    %l16a{t} = vector.concat<0> %l8a{t}, %l8b{t} : vector<8xi8>, vector<8xi8> -> vector<16xi8>")
    o.append(f"    %l16b{t} = vector.concat<0> %l8c{t}, %l8d{t} : vector<8xi8>, vector<8xi8> -> vector<16xi8>")
    o.append(f"    %l32{t} = vector.concat<0> %l16a{t}, %l16b{t} : vector<16xi8>, vector<16xi8> -> vector<32xi8>")
    o.append(f"    %lhs{t} = vector.fragment<lhs> %l32{t} shape [%c32, %c32] : vector<32xi8>")
    # Right operand: the pre-pass stored this lane's 32 bytes contiguously.
    o.append(f"    %rlw{t} = vector.load %code_view[%tile, {blk}, %lane_word] : view<[%tiles_cap]x[%blocks]x256xi32> -> vector<4xi32>")
    o.append(f"    %rhw{t} = vector.load %code_view[%tile, {blk}, %lane_word_hi] : view<[%tiles_cap]x[%blocks]x256xi32> -> vector<4xi32>")
    o.append(f"    %rl{t} = vector.bitcast %rlw{t} : vector<4xi32> to vector<16xi8>")
    o.append(f"    %rh{t} = vector.bitcast %rhw{t} : vector<4xi32> to vector<16xi8>")
    o.append(f"    %r32{t} = vector.concat<0> %rl{t}, %rh{t} : vector<16xi8>, vector<16xi8> -> vector<32xi8>")
    o.append(f"    %rhs{t} = vector.fragment<rhs> %r32{t} shape [%c32, %c32] : vector<32xi8>")
    o.append(f"    %al{t} = vector.load %scale_view[%tile, {blk}, %lc0] : view<[%tiles_cap]x[%blocks]x32xf32> -> vector<4xf32>")
    o.append(f"    %ah{t} = vector.load %scale_view[%tile, {blk}, %lc16] : view<[%tiles_cap]x[%blocks]x32xf32> -> vector<4xf32>")
    o.append(f"    %p{t} = vector.mma %lhs{t}, %rhs{t}, %zero_frag : vector<32xi8>, vector<32xi8>, vector<32xi32>")
    # Block b of the 32-lane result: elements 0-3 channel r0 + 16*(b/2), 4-7
    # channel r0 + 8 + 16*(b/2); tokens lc0 + 16*(b%2) + j for both halves.
    o.append(f"    %w8a{t} = vector.concat<0> %sq{t}_0, %sq{t}_1 : vector<4xf32>, vector<4xf32> -> vector<8xf32>")
    o.append(f"    %w8b{t} = vector.concat<0> %sq{t}_2, %sq{t}_3 : vector<4xf32>, vector<4xf32> -> vector<8xf32>")
    o.append(f"    %a8a{t} = vector.concat<0> %al{t}, %al{t} : vector<4xf32>, vector<4xf32> -> vector<8xf32>")
    o.append(f"    %a8b{t} = vector.concat<0> %ah{t}, %ah{t} : vector<4xf32>, vector<4xf32> -> vector<8xf32>")
    acc = acc_in
    for b in range(4):
        a8 = f"%a8a{t}" if b % 2 == 0 else f"%a8b{t}"
        w8 = f"%w8a{t}" if b // 2 == 0 else f"%w8b{t}"
        o.append(f"    %pb{t}_{b} = vector.slice %p{t}[{8 * b}] : vector<32xi32> -> vector<8xi32>")
        o.append(f"    %pf{t}_{b} = vector.sitofp %pb{t}_{b} : vector<8xi32> to vector<8xf32>")
        o.append(f"    %pa{t}_{b} = vector.mulf %pf{t}_{b}, {a8} : vector<8xf32>")
        o.append(f"    %ab{t}_{b} = vector.extract {acc}[%c{b}] : vector<4x8xf32> -> vector<8xf32>")
        o.append(f"    %nb{t}_{b} = vector.fmaf %pa{t}_{b}, {w8}, %ab{t}_{b} : vector<8xf32>")
        o.append(f"    %acc{t}_{b} = vector.insert %nb{t}_{b} into {acc}[%c{b}] : vector<8xf32>, vector<4x8xf32>")
        acc = f"%acc{t}_{b}"
    return "\n".join(o) + "\n", acc


PASS = f"""
// One 32-channel x 32-token tile over all K32 blocks: F32 accumulator,
// element 8b + e as the result of the i8 tensor operation.
func.def inline @q8_i8_pass{S}(%inputs: index, %outputs: index, %blocks: index, %tiles_cap: index, %tile: index, %col0: index, %group_bytes: offset, %code_plane: offset, %codes: buffer, %scales: buffer, %weight: buffer) -> (vector<4x8xf32>) {{
  %origin = index.constant 0 : offset
{CONSTS}{lane_coords()}  %lc16 = index.add %lc0, %c16 : index
  %lane_word = index.mul %lane, %c8 : index
  %lane_word_hi = index.add %lane_word, %c4 : index
  %b2 = index.constant 2 : offset
  %b32 = index.constant 32 : offset
  %code_step = index.constant 128 : offset
  %scale_step = index.constant 8 : offset
  // 8*(lc0/4) = 2*lc0: this lane's 8-byte run of each 32-byte code block.
  %run = index.scale %lc0, %b2 : index, offset -> offset
  %last_out = index.sub %outputs, %c1 : index
"""
for i in range(4):
    PASS += f"""  %chb{i} = index.add %col0, %r0 : index
  %chr{i} = index.add %chb{i}, %c{8 * i} : index
  %ch{i} = index.min %chr{i}, %last_out : index
  %cg{i} = index.div %ch{i}, %c4 : index
  %wg{i} = index.rem %ch{i}, %c4 : index
  %go{i} = index.scale %cg{i}, %group_bytes : index, offset -> offset
  %wsc{i} = index.scale %wg{i}, %b2 : index, offset -> offset
  %sb{i} = index.add %go{i}, %wsc{i} : offset
  %wcd{i} = index.scale %wg{i}, %b32 : index, offset -> offset
  %cp{i} = index.add %go{i}, %code_plane : offset
  %cr{i} = index.add %cp{i}, %wcd{i} : offset
  %cb{i} = index.add %cr{i}, %run : offset
"""
PASS += """  %code_view = buffer.view %codes[%origin] : buffer -> view<[%tiles_cap]x[%blocks]x256xi32>
  %scale_view = buffer.view %scales[%origin] : buffer -> view<[%tiles_cap]x[%blocks]x32xf32>
  %zi = scalar.constant 0 : i32
  %z32 = vector.splat %zi : vector<32xi32>
  %zero_frag = vector.fragment<init> %z32 shape [%c32, %c32] : vector<32xi32>
  %init = vector.splatf 0.0 : vector<4x8xf32>
"""
if U == 1:
    body, acc = kstep("", "%blk", "%acc")
    PASS += f"""  %res = scf.for %blk = [%c0 to %blocks step %c1](%acc = %init : vector<4x8xf32>) -> (vector<4x8xf32>) {{
{body}    scf.yield {acc} : vector<4x8xf32>
  }}
  func.return %res : vector<4x8xf32>
}}
"""
else:
    b0, a0 = kstep("u", "%blk0", "%acc")
    b1, a1 = kstep("v", "%blk1", a0)
    bt, at = kstep("t", "%blk", "%acc")
    PASS += f"""  %pairs = index.div %blocks, %c2 : index
  %even = index.mul %pairs, %c2 : index
  %last_blk = index.sub %blocks, %c1 : index
  %res2 = scf.for %blk = [%c0 to %even step %c2](%acc = %init : vector<4x8xf32>) -> (vector<4x8xf32>) {{
    // blk + 1 < even <= blocks by construction.
    %blk0 = index.assume %blk [ge(%blk, 0), le(%blk, %last_blk)] : index
    %blk1_r = index.add %blk, %c1 : index
    %blk1 = index.assume %blk1_r [ge(%blk1_r, 0), le(%blk1_r, %last_blk)] : index
{b0}{b1}    scf.yield {a1} : vector<4x8xf32>
  }}
  %res = scf.for %blk = [%even to %blocks step %c1](%acc = %res2 : vector<4x8xf32>) -> (vector<4x8xf32>) {{
{bt}    scf.yield {at} : vector<4x8xf32>
  }}
  func.return %res : vector<4x8xf32>
}}
"""

# ---------------------------------------------------------------- GEMM provider + kernel

STORES = ""
for b in range(4):
    STORES += f"""          %rv{b} = vector.extract %res[%c{b}] : vector<4x8xf32> -> vector<8xf32>
          %ro{b} = vector.fptrunc %rv{b} : vector<8xf32> to vector<8xbf16>
"""
    for e in range(8):
        tok = f"%tk{b % 2}{e % 4}"
        ch = f"%ck{(e // 4) + 2 * (b // 2)}"
        live = f"%lv{b}_{e}"
        STORES += f"""          {live} = scalar.andi {tok}_live, {ch}_live : i1
          scf.if {live} {{
            %os{b}_{e} = vector.extract %ro{b}[%c{e}] : vector<8xbf16> -> bf16
            view.store %os{b}_{e}, %out_view[{tok}, {ch}] : bf16, view<[%end]x[%outputs]xbf16>
          }}
"""

INDEX = ""
for h in range(2):
    for j in range(4):
        INDEX += f"""          %tk{h}{j}_o = index.constant {j + 16 * h} : index
          %tk{h}{j}_r = index.add %tok_base, %tk{h}{j}_o : index
          %tk{h}{j}_live = index.cmp ult, %tk{h}{j}_r, %end : index
          %tk{h}{j}_m = index.min %tk{h}{j}_r, %last_live : index
          %tk{h}{j} = index.assume %tk{h}{j}_m [ge(%tk{h}{j}_m, 0), le(%tk{h}{j}_m, %last_live)] : index
"""
for i in range(4):
    INDEX += f"""          %ck{i}_o = index.constant {8 * i} : index
          %ck{i}_r = index.add %ch_base, %ck{i}_o : index
          %ck{i}_live = index.cmp ult, %ck{i}_r, %outputs : index
          %ck{i}_m = index.min %ck{i}_r, %last_out : index
          %ck{i} = index.assume %ck{i}_m [ge(%ck{i}_m, 0), le(%ck{i}_m, %last_out)] : index
"""

GEMM = f"""
template.def<@flash_next.q8_i8_schedule{S}> device requires [#target.matrix.mma<m = 32, n = 32, k = 32, lhs = i8, rhs = i8, accumulator = i32>] priority(40) @flash_next_q8_i8_128x256_tensor_ops{S}(%capacity: index, %input_width: index, %output_width: index, %span_arg: buffer, %codes_arg: buffer, %scales_arg: buffer, %weight_arg: buffer, %output_arg: buffer) {{
  %span, %codes, %scales, %weight, %output = buffer.assume.noalias %span_arg, %codes_arg, %scales_arg, %weight_arg, %output_arg : buffer, buffer, buffer, buffer, buffer
  %inputs = index.assume %input_width [range(%input_width, 32, 32768), multiple_of(%input_width, 32)] : index
  %outputs = index.assume %output_width [range(%output_width, 4, 1048576), multiple_of(%output_width, 4)] : index
  %origin = index.constant 0 : offset
  %hdr = buffer.view %span[%origin] : buffer -> view<3xi32>
  %cw = view.load %hdr[0] : view<3xi32> -> i32
  %cv = index.cast %cw : i32 to index
  %end = index.assume %cv [range(%cv, 0, %capacity)] : index
  %worker = kernel.workgroup.id<x> : index
  %workers = kernel.workgroup.count<x> : index
  %wave0 = kernel.subgroup.id : index
  %wave = index.assume %wave0 [range(%wave0, 0, 7)] : index
{CONSTS}  %c5 = index.constant 5 : index
  %c6 = index.constant 6 : index
  %c7 = index.constant 7 : index
  %c64 = index.constant 64 : index
  %c127 = index.constant 127 : index
  %c128 = index.constant 128 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
{lane_coords()}  %r_pad = index.add %end, %c127 : index
  %c_pad = index.add %outputs, %c255 : index
  %row_tiles = index.div %r_pad, %c128 : index
  %col_tiles = index.div %c_pad, %c256 : index
  %panels = index.mul %row_tiles, %col_tiles : index
  %blocks = index.div %inputs, %c32 : index
  %block_bytes = index.constant 34 : offset
  %row_bytes = index.scale %blocks, %block_bytes : index, offset -> offset
  %group_bytes = index.scale %c4, %row_bytes : index, offset -> offset
  %plane_bytes = index.constant 8 : offset
  %code_plane = index.scale %blocks, %plane_bytes : index, offset -> offset
  %cap_pad = index.add %capacity, %c127 : index
  %cap_panels = index.div %cap_pad, %c128 : index
  %tiles_cap = index.mul %cap_panels, %c4 : index
  %sg_row = index.rem %wave, %c4 : index
  %sg_col = index.div %wave, %c4 : index
  %sg_row_off = index.mul %sg_row, %c32 : index
  %sg_col_off = index.mul %sg_col, %c32 : index
  %end1 = index.max %end, %c1 : index
  %last_row = index.sub %end1, %c1 : index
  %last_out = index.sub %outputs, %c1 : index
  %out_view = buffer.view %output[%origin] : buffer -> view<[%end]x[%outputs]xbf16>
  scf.for %panel = [%worker to %panels step %workers] {{
    %group = index.rem %panel, %col_tiles : index
    %batch = index.div %panel, %col_tiles : index
    %first = index.mul %batch, %c128 : index
    %cbase = index.mul %group, %c256 : index
    %row0 = index.add %first, %sg_row_off : index
    %tile_live = index.cmp ult, %row0, %end : index
    scf.if %tile_live {{
      %last_live = index.sub %end, %c1 : index
      %tile_m = index.div %row0, %c32 : index
      %last_tile = index.sub %tiles_cap, %c1 : index
      %tile = index.assume %tile_m [ge(%tile_m, 0), le(%tile_m, %last_tile)] : index
      %tok_base = index.add %row0, %lc0 : index
      scf.for %pass = [%c0 to %c4 step %c1] {{
        %pass_col = index.madd %pass, %c64, %cbase : index
        %col0 = index.add %pass_col, %sg_col_off : index
        %col_live = index.cmp ult, %col0, %outputs : index
        scf.if %col_live {{
          %res = func.call @q8_i8_pass{S}(%inputs, %outputs, %blocks, %tiles_cap, %tile, %col0, %group_bytes, %code_plane, %codes, %scales, %weight) : (index, index, index, index, index, index, offset, offset, buffer, buffer, buffer) -> (vector<4x8xf32>)
          %ch_base = index.add %col0, %r0 : index
{INDEX}{STORES}        }}
      }}
    }}
  }}
  template.return
}}

kernel.def target(@flash_next_q8_i8_metal{S}) @flash_next_q8_matrix_i8{S}(%workload_count: index, %outputs: index) {{
  %capacity = config.get @flash_next.token_count : index
  %count = index.assume %workload_count [range(%workload_count, 0, %capacity)] : index
  %c1 = index.constant 1 : index
  %c127 = index.constant 127 : index
  %c128 = index.constant 128 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %rounded_rows = index.add %count, %c127 : index
  %rounded_columns = index.add %outputs, %c255 : index
  %row_tiles = index.div %rounded_rows, %c128 : index
  %column_tiles = index.div %rounded_columns, %c256 : index
  %panels = index.mul %row_tiles, %column_tiles : index
  %units = target.execution.unit.count : index
  %workers = func.call pure @flash_next_token_workers(%panels, %c1, %units) : (index, index, index) -> (index)
  kernel.launch.config workgroups(%workers, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%inputs: index, %outputs: index, %span: buffer, %codes: buffer, %scales: buffer, %weight: buffer, %output: buffer) {{
  %capacity = config.get @flash_next.token_count : index
  template.apply<@flash_next.q8_i8_schedule{S}>(%capacity, %inputs, %outputs, %span, %codes, %scales, %weight, %output) : (index, index, index, buffer, buffer, buffer, buffer, buffer)
  kernel.return
}}
"""

HEADER = f"""// Int8 tensor-op route (i8 x i8 -> i32 matmul2d) for the dense Q8_0
// prefill projection of @flash_next_project_dense_q8 (q8_projection.loom),
// beside the BF16 tensor-op provider of q8_matrix_tensor_ops.loom. Generated by
// metal_variants/gen_q8_matrix_int8.py (unroll {U}); see its docstring for the
// contract, the operand layout and the K permutation.
//
// W8A8: Q8_0 codes are int8 with one F16 scale per 32 K; activations are
// quantized per token and K32 block to int8 with an F32 scale by
// @flash_next_q8_act_i8 (the @hc_quantize_chunk math). Per K32 step one
// 32x32x32 i8 tensor operation from zero gives exact int32 block sums, then
// out += f32(sum) * a_scale(token) fma w_scale(channel) in F32. Output BF16.
// Not bitwise with the BF16 provider (activation quantization).
//
// Requires split Q8_0 scales (per four channels a scale plane then a code
// plane, the layout of every production call site); the launch template
// keeps the BF16 route for any other layout.

config.decl @flash_next.token_count : %value: index where [range(%value, 1, 32768)]

func.decl pure @flash_next_token_workers(%capacity: index, %groups_per_token: index, %units: index) -> (index)

metal.target<apple9> @flash_next_q8_i8_metal{S} {{subgroup_size = 32}}

template.decl @flash_next.q8_act_i8_body{S}(%capacity: index, %input_width: index, %span: buffer, %input: buffer, %codes: buffer, %scales: buffer)
template.decl @flash_next.q8_i8_schedule{S}(%capacity: index, %input_width: index, %output_width: index, %span: buffer, %codes: buffer, %scales: buffer, %weight: buffer, %output: buffer)
"""

pathlib.Path(args.out).write_text(HEADER + PREPASS + PASS + GEMM)
print("wrote", args.out)
