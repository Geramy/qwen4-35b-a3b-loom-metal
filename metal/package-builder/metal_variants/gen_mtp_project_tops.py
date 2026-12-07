#!/usr/bin/env python3
"""Generates kernel/mtp_project_tops.loom, the neural-accelerator provider of
@flash_next.mtp_project (make_pkg_metal.py --metal-mtp-project-tops;
metal_mtp_project_tops.py).

The contraction is the 1x1 Q8_0 pass with read-ahead of
kernel/gdn_fusion_tensor_ops_1x1_pf2.loom, taken as is except for its weight
addresses: the predictor interleaves two projections, so a row is 4352 bytes of
34-byte blocks and the hidden half starts 2176 bytes in.

usage: gen_mtp_project_tops.py QWEN4_DIR
"""
import pathlib
import sys

K = pathlib.Path(sys.argv[1]) / "metal_variants" / "kernel"

HEAD = """\
// Written by metal_variants/gen_mtp_project_tops.py; do not edit by hand.
// Metal neural-accelerator body of the predictor's embedding and hidden
// projections (mtp_matrix.loom): same grid (16 groups of 128 channels, 256
// threads), row panels and rounding of each projection to BF16 before the sum.
// A workgroup contracts 128 rows x 128 channels: its 8 SIMD groups are 4 (rows)
// x 2 (channel tiles), each running two 32x32 passes. Sums are F32 with each
// block's scale applied outside the tensor operation, so results are not
// bitwise equal to the shipped body's. Rows at or beyond the live count are
// never written.

config.decl @flash_next.token_count : %value: index where [range(%value, 1, 32768)]

func.decl @flash_next_token_count(%epoch: buffer, %capacity: index) -> (index)

template.decl @flash_next.mtp_project(%is_hidden: i1, %epoch: buffer, %input: buffer, %weight: buffer, %embedding: buffer, %output: buffer)

func.def inline @mtp_tops_q8_addrs(%weight_origin: offset, %row_bytes: offset, %channel: index, %blk: index) -> (offset, offset) {
  %blk_b = index.constant 34 : offset
  %sc_b = index.constant 2 : offset
  %ro = index.scale %channel, %row_bytes : index, offset -> offset
  %bd = index.scale %blk, %blk_b : index, offset -> offset
  %rb = index.add %ro, %bd : offset
  %so = index.add %weight_origin, %rb : offset
  %co = index.add %so, %sc_b : offset
  func.return %so, %co : offset, offset
}

"""

TEMPLATE = """\
template.def<@flash_next.mtp_project> device requires [#target.matrix.mma<m = 32, n = 32, k = 32, lhs = bf16, rhs = bf16, accumulator = f32>] priority(40) @flash_next_mtp_project_tensor_ops(%is_hidden: i1, %epoch: buffer, %input_arg: buffer, %weight_arg: buffer, %embedding: buffer, %output_arg: buffer) {
  %input, %weight, %output = buffer.assume.noalias %input_arg, %weight_arg, %output_arg : buffer, buffer, buffer
  %tokens = config.get @flash_next.token_count : index
  %token_end = func.call @flash_next_token_count(%epoch, %tokens) : (buffer, index) -> (index)
  %origin = index.constant 0 : offset
  %half_origin = index.constant 2176 : offset
  %row_bytes = index.constant 4352 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  %c24 = index.constant 24 : index
  %c32 = index.constant 32 : index
  %c127 = index.constant 127 : index
  %c128 = index.constant 128 : index
  %width = index.constant 2048 : index
  %streams = scf.select %is_hidden, %c4, %c1 : index
  %weight_origin = scf.select %is_hidden, %half_origin, %origin : offset
  %end = index.mul %token_end, %streams : index
  %rounded = index.add %end, %c127 : index
  %tiles = index.div %rounded, %c128 : index
  %group = kernel.workgroup.id<x> : index
  %worker = kernel.workgroup.id<y> : index
  %workers = kernel.workgroup.count<y> : index
  %wave0 = kernel.subgroup.id : index
  %wave = index.assume %wave0 [range(%wave0, 0, 7)] : index
  %lane0 = kernel.subgroup.lane.id : index
  %lane = index.assume %lane0 [range(%lane0, 0, 31)] : index
  %half_lane = index.div %lane, %c2 : index
  %row_low = index.rem %half_lane, %c4 : index
  %row_quad = index.div %lane, %c16 : index
  %r0 = index.madd %row_quad, %c4, %row_low : index
  %col_pair = index.rem %lane, %c2 : index
  %lane_octet = index.div %lane, %c8 : index
  %col_half = index.rem %lane_octet, %c2 : index
  %c0_lo = index.mul %col_pair, %c4 : index
  %lc0 = index.madd %col_half, %c8, %c0_lo : index
  %sg_row = index.rem %wave, %c4 : index
  %sg_col = index.div %wave, %c4 : index
  %sg_row_off = index.mul %sg_row, %c32 : index
  %cbase = index.mul %group, %c128 : index
  %last_token = index.sub %tokens, %c1 : index
  %output_view = buffer.view %output[%origin] : buffer -> view<[%end]x2048xbf16>
  %embedding_view = buffer.view %embedding[%origin] : buffer -> view<[%tokens]x2048xbf16>
  scf.for %tile_index = [%worker to %tiles step %workers] {
    %first = index.mul %tile_index, %c128 : index
    %row0 = index.add %first, %sg_row_off : index
    scf.for %pass = [%c0 to %c2 step %c1] {
      %ct = index.madd %pass, %c2, %sg_col : index
      %col0 = index.madd %ct, %c32, %cbase : index
      %res = func.call @mtp_tops_q8_pass(%width, %width, %end, %row0, %col0, %weight_origin, %row_bytes, %input, %weight) : (index, index, index, index, index, offset, offset, buffer, buffer) -> (vector<4x8xf32>)
      %row_lane = index.add %row0, %r0 : index
      %col_lane = index.add %col0, %lc0 : index
STORES    }
  }
  template.return
}
"""

# One of the eight 1x4 pieces of a lane's share of a tile: result row i, half j.
STORE = """\
      %r_I_J = vector.extract %res[%cI] : vector<4x8xf32> -> vector<8xf32>
      %v_I_J = vector.slice %r_I_J[S] : vector<8xf32> -> vector<4xf32>
      %o_I_J = vector.fptrunc %v_I_J : vector<4xf32> to vector<4xbf16>
      %row_I_J = index.add %row_lane, %cROW : index
      %col_I_J = index.add %col_lane, %cCOL : index
      %live_I_J = index.cmp ult, %row_I_J, %end : index
      scf.if %live_I_J {
        scf.if %is_hidden {
          %tv_I_J = index.div %row_I_J, %c4 : index
          %token_I_J = index.assume %tv_I_J [range(%tv_I_J, 0, %last_token)] : index
          %e_I_J = vector.load %embedding_view[%token_I_J, %col_I_J] : view<[%tokens]x2048xbf16> -> vector<4xbf16>
          %ef_I_J = vector.extf %e_I_J : vector<4xbf16> to vector<4xf32>
          %hf_I_J = vector.extf %o_I_J : vector<4xbf16> to vector<4xf32>
          %sum_I_J = vector.addf %ef_I_J, %hf_I_J : vector<4xf32>
          %out_I_J = vector.fptrunc %sum_I_J : vector<4xf32> to vector<4xbf16>
          vector.store %out_I_J, %output_view[%row_I_J, %col_I_J] : vector<4xbf16>, view<[%end]x2048xbf16>
        } else {
          vector.store %o_I_J, %output_view[%row_I_J, %col_I_J] : vector<4xbf16>, view<[%end]x2048xbf16>
        }
      }
"""

text = (K / "gdn_fusion_tensor_ops_1x1_pf2.loom").read_text()
i = text.index("func.def inline @gdn_tops1_q8_pass(")
body = text[i:text.index("\n}\n", i) + 3]
for old, new, count in (
        ("@gdn_tops1_q8_pass(", "@mtp_tops_q8_pass(", 1),
        ("%split_scales: i1, %row_bytes: offset", "%weight_origin: offset, %row_bytes: offset", 1),
        ("@gdn_tops_q8_addrs(%split_scales, %blocks, %row_bytes, ", "@mtp_tops_q8_addrs(%weight_origin, %row_bytes, ", 8),
        (" : (i1, index, offset, index, index) -> (offset, offset)", " : (offset, offset, index, index) -> (offset, offset)", 8)):
    assert body.count(old) == count, (old, body.count(old))
    body = body.replace(old, new)
assert "split_scales" not in body and "gdn_" not in body and body.count("pipeline(%c2)") == 1

stores = ""
for i in range(4):
    for j in range(2):
        row, col = 16 * (i // 2) + 8 * j, 16 * (i % 2)
        s = STORE.replace("_I_J", f"_{i}_{j}").replace("%cI]", f"%k{i}]").replace("[S]", f"[{4 * j}]")
        stores += s.replace("%cROW", f"%c{row}").replace("%cCOL", f"%c{col}")
ks = "".join(f"  %k{i} = index.constant {i} : index\n" for i in range(4))
main = TEMPLATE.replace("STORES", stores).replace("  %width = index.constant", ks + "  %width = index.constant")
out = K / "mtp_project_tops.loom"
out.write_text(HEAD + body + "\n" + main)
print("wrote", out)
