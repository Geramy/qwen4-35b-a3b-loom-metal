"""Writes metal_variants/kernel/qsa_score_tops.loom: the prefill block scorer
@qsa_score_tiled (and _short) with its products on the neural accelerators
(wired by metal_qsa_score_tops.py, make_pkg_metal.py --metal-qsa-score-tops;
apple10 only).

usage: gen_qsa_score_tops.py [OUT_FILE]

The shipped kernel multiplies 16x16x16 BF16 tiles, which Metal runs as 8x8
simdgroup_matrix steps. This one keeps its launch, its work split and its data
reuse (agent-driven-kernel-development.md:108-140): a workgroup stages 64 pooled
keys once for 512 queries, one SIMD group scores 8 queries of every 32 against
half of those keys. Only the tile differs: 32 rows (8 queries x 4 heads) x 32
keys, K = 32, BF16 x BF16 as shipped, summed in F32.

Operand layout (loom/target/metal/test/tensor_ops_matmul.loom:1-7): lane L holds
element 8b+e of 16x16 block b at row r0 + 8*(e/4), column lc0 + e%4. So:
- rows are head * 8 + query: a lane's four rows are one query's four heads, and
  the sum over heads needs no shuffle;
- column c of a tile is key 8*((c%16)/4) + 4*(c/16) + c%4, and contraction k is
  channel 8*((k%16)/4) + 4*(k/16) + k%4: a lane's eight keys and eight query
  channels are consecutive, so every load and the score store are 16 or 32 bytes.
The stage is [channel][key], filled two keys at a time as 32-bit words.

A row's scores do not depend on the other rows of its tile; the same cells are
stored as by the shipped kernel.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "kernel" / "qsa_score_tops.loom"
SOURCE = (HERE.parent / "pkg" / "program" / "kernel" / "qsa_score_tiled.loom").read_text()

HEAD = """// Prefill block scorer on the Metal neural accelerators. Written by
// metal_variants/gen_qsa_score_tops.py (tile, operand layout and reuse documented
// there); do not edit by hand. Opt-in: make_pkg_metal.py --metal-qsa-score-tops.

"""


class E:
    def __init__(self, depth=1):
        self.lines, self.depth = [], depth

    def __call__(self, s):
        if s.startswith("}"):
            self.depth -= 1
        self.lines.append("  " * self.depth + s)
        if s.endswith("{"):
            self.depth += 1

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


def cut(start, end):
    i = SOURCE.index(start)
    return SOURCE[i:SOURCE.index(end, i)]


def body():
    e = E(6)
    for c in (3, 5, 6, 7, 20):
        e(f"%c{c} = index.constant {c} : index")
    e("%origin = index.constant 0 : offset")
    e("%query_words = buffer.view %queries[%origin] : buffer -> view<[%tokens]x4x64xi32>")
    e("%cache_origin = func.call @flash_next_cache_origin(%rows, %resident_row, %index_origin) : (buffer, index, offset) -> (offset)")
    e("%physical_blocks = index.div %pool, %c4 : index")
    e("%key_view = buffer.view %arena[%cache_origin] : buffer -> view<[%physical_blocks]x128xbf16>")
    e("%outputs = buffer.view %scores[%origin] : buffer -> view<[%query_capacity]x[%blocks]xf32>")
    e("%shared_bytes = index.constant 16384 : offset")
    e("%shared = buffer.alloca<workgroup> align(16) %shared_bytes : buffer")
    e("%stage = buffer.view %shared[%origin] : buffer -> view<128x32xi32>")
    e("%thread = kernel.workitem.id<x> : index")
    e("%lane0 = kernel.subgroup.lane.id : index")
    e("%lane = index.assume %lane0 [range(%lane0, 0, 31)] : index")
    e("%wave0 = kernel.subgroup.id : index")
    e("%wave = index.assume %wave0 [range(%wave0, 0, 7)] : index")
    e("%stage_pair_v = index.div %thread, %c8 : index")
    e("%stage_pair = index.assume %stage_pair_v [range(%stage_pair_v, 0, 31)] : index")
    e("%stage_packet = index.rem %thread, %c8 : index")
    e("%stage_channel = index.mul %stage_packet, %c16 : index")
    e("%padding = vector.splatf 0.0 : vector<16xbf16>")
    e("%pair_block = index.madd %stage_pair, %c2, %key_begin : index")
    for j in range(2):
        e(f"%block{j} = index.add %pair_block, %c{j} : index")
        e(f"%valid{j} = index.cmp ult, %block{j}, %complete : index")
        e(f"%packet{j} = scf.if %valid{j} -> (vector<16xbf16>) {{")
        e(f"%logical{j}_v = index.mul %block{j}, %c4 : index")
        e(f"%logical{j} = index.assume %logical{j}_v [lt(%logical{j}_v, %capacity)] : index")
        e(f"%token{j} = func.call @flash_next_physical_token(%rows, %resident_row, %logical{j}) : (buffer, index, index) -> (index)")
        e(f"%physical{j} = index.div %token{j}, %c4 : index")
        e(f"%loaded{j} = vector.load %key_view[%physical{j}, %stage_channel] : view<[%physical_blocks]x128xbf16> -> vector<16xbf16>")
        e(f"scf.yield %loaded{j} : vector<16xbf16>")
        e("} else {")
        e("scf.yield %padding : vector<16xbf16>")
        e("}")
    for c in range(16):
        e(f"%fa{c} = vector.extract %packet0[{c}] : vector<16xbf16> -> bf16")
        e(f"%fb{c} = vector.extract %packet1[{c}] : vector<16xbf16> -> bf16")
    quads = []
    for c in range(0, 16, 2):
        e(f"%quad{c} = vector.from_elements %fa{c}, %fb{c}, %fa{c + 1}, %fb{c + 1} : vector<4xbf16>")
        quads.append(f"%quad{c}")
    e.join("%pairs", quads, "bf16")
    e("%words = vector.bitcast %pairs : vector<32xbf16> to vector<16xi32>")
    for c in range(16):
        e(f"%word{c} = vector.extract %words[{c}] : vector<16xi32> -> i32")
        e(f"%ch{c}_c = index.constant {c} : index")
        e(f"%ch{c} = index.add %stage_channel, %ch{c}_c : index")
        e(f"view.store %word{c}, %stage[%ch{c}, %stage_pair] : i32, view<128x32xi32>")
    e("kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    e("%w_key = index.rem %wave, %c2 : index")
    e("%w_q = index.div %wave, %c2 : index")
    e("%half_lane = index.div %lane, %c2 : index")
    e("%row_low = index.rem %half_lane, %c4 : index")
    e("%row_quad = index.div %lane, %c16 : index")
    e("%r0 = index.madd %row_quad, %c4, %row_low : index")
    e("%col_pair = index.rem %lane, %c2 : index")
    e("%lane_octet = index.div %lane, %c8 : index")
    e("%col_half = index.rem %lane_octet, %c2 : index")
    e("%octet = index.madd %col_half, %c2, %col_pair : index")
    e("%octet4 = index.mul %octet, %c4 : index")
    e("%key_channel = index.madd %row_quad, %c8, %row_low : index")
    e("%stage_key = index.madd %w_key, %c16, %octet4 : index")
    e("%panel_key = index.mul %stage_key, %c2 : index")
    e("%block_begin = index.add %key_begin, %panel_key : index")
    e("%block_end = index.add %block_begin, %c8 : index")
    e("%z32 = vector.splatf 0.0 : vector<32xf32>")
    e("%initial = vector.fragment<init> %z32 shape [%c32, %c32] : vector<32xf32>")
    e("%relative_begin_value = index.sub %intersection_begin, %group_begin : index")
    e("%relative_begin = index.assume %relative_begin_value [range(%relative_begin_value, 0, 511)] : index")
    e("%first_phase_group = index.div %relative_begin, %c32 : index")
    e("%first_base = index.mul %first_phase_group, %c32 : index")
    e("%w_q_off = index.mul %w_q, %c8 : index")
    e("%first_phase = index.add %first_base, %w_q_off : index")
    e("%phase_end_value = index.sub %intersection_end, %group_begin : index")
    e("%phase_end = index.assume %phase_end_value [range(%phase_end_value, 1, 512)] : index")
    e("scf.for %phase = [%first_phase to %phase_end step %c32] {")
    e("%tile_token = index.add %group_begin, %phase : index")
    e("%token = index.add %tile_token, %r0 : index")
    e("%live_lo = index.cmp uge, %token, %intersection_begin : index")
    e("%live_hi = index.cmp ult, %token, %intersection_end : index")
    e("%live = scalar.andi %live_lo, %live_hi : i1")
    e("%safe_v = scf.select %live, %token, %c0 : index")
    e("%safe = index.assume %safe_v [range(%safe_v, 0, 32767), lt(%safe_v, %tokens)] : index")
    e("%product = scf.for %window = [%c0 to %channels step %c32](%sum = %initial : vector<32xf32>) -> (vector<32xf32>) {")
    e("%window_word = index.div %window, %c2 : index")
    e("%query_word = index.add %window_word, %octet4 : index")
    for h in range(4):
        e(f"%qw{h} = vector.load %query_words[%safe, %c{h}, %query_word] : view<[%tokens]x4x64xi32> -> vector<4xi32>")
        e(f"%q{h} = vector.bitcast %qw{h} : vector<4xi32> to vector<8xbf16>")
        for s in range(2):
            e(f"%q{h}_{s} = vector.slice %q{h}[{4 * s}] : vector<8xbf16> -> vector<4xbf16>")
    e("%key_row = index.add %window, %key_channel : index")
    for kb in range(2):
        for er in range(2):
            e(f"%kr{kb}{er} = index.add %key_row, %c{4 * kb + 16 * er} : index")
            e(f"%kw{kb}{er} = vector.load %stage[%kr{kb}{er}, %stage_key] : view<128x32xi32> -> vector<4xi32>")
            e(f"%k{kb}{er} = vector.bitcast %kw{kb}{er} : vector<4xi32> to vector<8xbf16>")
            for s in range(2):
                e(f"%k{kb}{er}_{s} = vector.slice %k{kb}{er}[{4 * s}] : vector<8xbf16> -> vector<4xbf16>")
    e.join("%lv", [f"%q{er + 2 * mb}_{kb}" for mb in range(2) for kb in range(2) for er in range(2)], "bf16")
    e.join("%rv", [f"%k{kb}{er}_{nb}" for kb in range(2) for nb in range(2) for er in range(2)], "bf16")
    e("%lhs = vector.fragment<lhs> %lv shape [%c32, %c32] : vector<32xbf16>")
    e("%rhs = vector.fragment<rhs> %rv shape [%c32, %c32] : vector<32xbf16>")
    e("%next = vector.mma %lhs, %rhs, %sum : vector<32xbf16>, vector<32xbf16>, vector<32xf32>")
    e("scf.yield %next : vector<32xf32>")
    e("}")
    e("%z4 = vector.splatf 0.0 : vector<4xf32>")
    for nb in range(2):
        for h in range(4):
            e(f"%r{nb}{h} = vector.slice %product[{8 * (2 * (h // 2) + nb) + 4 * (h % 2)}] : vector<32xf32> -> vector<4xf32>")
            e(f"%h{nb}{h} = vector.maxnumf %r{nb}{h}, %z4 : vector<4xf32>")
        e(f"%p{nb}0 = vector.addf %h{nb}0, %h{nb}1 : vector<4xf32>")
        e(f"%p{nb}1 = vector.addf %h{nb}2, %h{nb}3 : vector<4xf32>")
        e(f"%s{nb} = vector.addf %p{nb}0, %p{nb}1 : vector<4xf32>")
    e("scf.if %live {")
    e("%relative = index.sub %token, %span_begin : index")
    e("%position = index.add %first, %relative : index")
    e("%visible_v = index.add %position, %c1 : index")
    e("%visible = index.assume %visible_v [range(%visible_v, 1, %capacity)] : index")
    e("%query_complete_v = index.div %visible, %c4 : index")
    e("%query_complete = index.assume %query_complete_v [range(%query_complete_v, 0, %cap_blks_st)] : index")
    e("%query_lo = index.cmp ugt, %query_complete, %budget : index")
    e("%query_hi = index.cmp ule, %query_complete, %max_complete : index")
    e("%query_sparse = scalar.andi %query_lo, %query_hi : i1")
    e("scf.if %query_sparse {")
    e("%row_v = index.sub %token, %query_begin : index")
    e("%row = index.assume %row_v [ge(%row_v, 0), lt(%row_v, %query_capacity)] : index")
    e("%whole = index.cmp ule, %block_end, %query_complete : index")
    e("scf.if %whole {")
    e("%score = vector.concat<0> %s0, %s1 : vector<4xf32>, vector<4xf32> -> vector<8xf32>")
    e("%first_block = index.assume %block_begin [ge(%block_begin, 0), lt(%block_begin, %blocks)] : index")
    e("vector.store %score, %outputs[%row, %first_block] : vector<8xf32>, view<[%query_capacity]x[%blocks]xf32>")
    e("} else {")
    for i in range(8):
        e(f"%b{i}_v = index.add %block_begin, %c{i} : index")
        e(f"%b{i}_live = index.cmp ult, %b{i}_v, %query_complete : index")
        e(f"scf.if %b{i}_live {{")
        e(f"%b{i} = index.assume %b{i}_v [ge(%b{i}_v, 0), lt(%b{i}_v, %blocks)] : index")
        e(f"%v{i} = vector.extract %s{i // 4}[{i % 4}] : vector<4xf32> -> f32")
        e(f"view.store %v{i}, %outputs[%row, %b{i}] : f32, view<[%query_capacity]x[%blocks]xf32>")
        e("}")
    for _ in range(4):
        e("}")
    e("kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    return e.text()


def module():
    t = cut("config.decl @flash_next.token_count", "amdgpu.target<") + "metal.target<apple9> @qsa_score_tops_metal {subgroup_size = 32}\n\n"
    prologue = cut("func.def inline @qsa_score_tiled_impl", "            %origin = index.constant 0 : offset\n")
    assert prologue.rstrip().endswith("scf.if %active {")
    t += prologue.replace("@qsa_score_tiled_impl", "@qsa_score_tops_impl") + body()
    tail = "          }\n        }\n      }\n    }\n  }\n    func.return\n}\n\n"
    assert tail in SOURCE
    t += tail
    for name, end in (("qsa_score_tiled", "kernel.def target(@qsa_score_tiled_wave32) @qsa_score_tiled_short("),
                      ("qsa_score_tiled_short", "\n\nkernel.def target(@qsa_score_tiled_wave32) @qsa_score_regq(")):
        k = cut(f"kernel.def target(@qsa_score_tiled_wave32) @{name}(", end)
        for old, new in (("target(@qsa_score_tiled_wave32)", "target(@qsa_score_tops_metal)"), (f"@{name}(", f"@{name}_tops("),
                         ("@qsa_score_tiled_impl(", "@qsa_score_tops_impl(")):
            assert k.count(old) == 1, (name, old)
            k = k.replace(old, new)
        t += k.rstrip() + "\n\n"
    return HEAD + t.rstrip() + "\n"


if __name__ == "__main__":
    OUT.write_text(module())
    print(OUT)
