"""Writes metal_variants/kernel/q8_matrix_stg.loom: workgroup-staged variants
of the Apple family 10 BF16 tensor-op body of the dense Q8_0 prefill
projection @flash_next_q8_matrix_256 (q8_projection.loom), whose current
provider is metal_variants/kernel/q8_matrix_tensor_ops.loom. Wired by
make_pkg_metal.py --metal-q8-stg (metal_q8_stg.py).

usage: gen_q8_matrix_stg.py [OUT_FILE]

Each kernel has the launch signature of @flash_next_q8_matrix_256, so the
launch template only swaps the kernel symbol. A workgroup owns one 128-token x
64-channel panel (one pass of the current 128x256 panel; the four passes of
the current body share no data, only L1), 8 SIMD groups as 4 (rows) x 2
(channel tiles) of 32x32, workgroups = token_workers(panels) like the
shipped kernel, persistent over panels.

  @flash_next_q8_stg_p1   the current per-SIMD-group pass, copied verbatim
                          from q8_matrix_tensor_ops.loom (@tensor_ops_q8_pass,
                          @tensor_ops_q8_addrs), on 128x64 panels.
  @flash_next_q8_stg_w2   weights staged: per iteration the workgroup's
                          64-channel x 2 K32 weight panel is converted ONCE
                          (sitofp i8 -> bf16, f16 scale -> f32) by all 256
                          threads into a double-buffered stage
                          (17,408 B); activations are loaded from device by
                          each SIMD group as in the current pass.
  @flash_next_q8_stg_aw1  weights, scales and activations staged, one K32
                          block per iteration (25,088 B).

Stages are fragment-native: chunk j (elements 8j..8j+7) of lane L's 32-element
operand vector lives at [j][L] x 16 B, so a SIMD group reads each operand
with four conflict-free 16-byte threadgroup loads and concatenates them.
One workgroup barrier per iteration; the device loads of iteration i+1 are
issued before the tensor ops of iteration i and stored after them.

Bitwise argument: each SIMD group builds the same 32-element left and right
operand vectors as the current pass (same lane mapping, same K permutation
fragment index k -> physical 4*(k%8) + p(k/8), p = (0, 2, 1, 3)), from the
same values (vector.sitofp of the same i8 codes; the activations themselves;
the f16 scale extended to f32), runs the same 32x32x32 BF16 tensor operation
from a zero accumulator, and applies acc = fmaf(p, f32(scale), acc) to the
same accumulator slices with the same scales in ascending K. Rows at or
beyond the live count and channels at or beyond the output width read
clamped addresses and are never written (SIMD groups whose 32 rows are all
dead skip their tensor ops; they still fill and reach every barrier).

Operand layout (q8_matrix_tensor_ops.loom header): lane L, element e of
16x16 block b at row ((L/2)%4) + 4*(L/16) + 8*((e%8)/4) and column
4*(L%2) + 8*((L/8)%2) + e%4; r0 = ((L/2)%4) + 4*(L/16),
lc0 = 4*(L%2) + 8*((L/8)%2).
  left (tokens x K), chunk j: rows r0 + 16*(j/2) and +8; K ka + {0,4,8,12}
    (j even) or ka + {1,5,9,13} (j odd), ka = 16*(L%2) + 2*((L/8)%2).
  right (K x channels), chunk j: channels lc0 + 16*(j%2) + {0..3}; physical
    K 4*r0 + {0, 2} (j < 2) or 4*r0 + {1, 3} (j >= 2).
"""
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "kernel" / "q8_matrix_stg.loom"
SRC = (HERE / "kernel" / "q8_matrix_tensor_ops.loom").read_text().split("\n")

ACC = "vector<4x8xf32>"
CONFIGS = ("p1", "w2", "aw1")
MMA_REQ = "#target.matrix.mma<m = 32, n = 32, k = 32, lhs = bf16, rhs = bf16, accumulator = f32>"
SIG = ("(%split_scales: i1, %capacity: index, %input_width: index, %output_width: index, "
       "%span_arg: buffer, %input_arg: buffer, %weight_arg: buffer, %output_arg: buffer)")


# ------------------------------------------------------------ verbatim copies
def func_text(name):
    i = next(n for n, l in enumerate(SRC) if l.startswith(f"func.def inline @{name}("))
    j = next(n for n in range(i, len(SRC)) if SRC[n] == "}")
    return SRC[i:j + 1]


ADDRS = func_text("tensor_ops_q8_addrs")
PASS = func_text("tensor_ops_q8_pass")


def renamed(lines):
    text = "\n".join(lines)
    text = text.replace("@tensor_ops_q8_addrs(", "@q8stg_q8_addrs(").replace("@tensor_ops_q8_pass(", "@q8stg_q8_pass(")
    return text


def pass_stmts(pattern):
    """Statements of the current pass whose result name matches pattern."""
    out = [l for l in PASS if re.match(r"^\s+(%[\w]+) = ", l) and re.match(pattern, re.match(r"^\s+(%[\w]+) = ", l).group(1))]
    assert out, pattern
    return out


# Left operand of the current pass: tokens, activation loads, fragment.
TOK = pass_stmts(r"%tok_0_\d_(b|r|m)$|%tok_0_\d$")
assert len(TOK) == 16, len(TOK)
LHS = pass_stmts(r"%(xk|xp|xe|ag|a_0_c\d+|lhs)_")
assert sum(1 for l in LHS if "vector.load %x_view" in l) == 16 and LHS[-1].strip().startswith("%lhs_0 = vector.fragment<lhs>")
# Accumulation of the current pass: the tensor op and the four fmaf slices.
ACCUM = pass_stmts(r"%(p_0_0|pb_0_0_\d|ab_0_0_\d|nb_0_0_\d|acc_0_0_\d)$")
assert len(ACCUM) == 17 and ACCUM[0].strip().startswith("%p_0_0 = vector.mma %lhs_0, %rhs_0, %zero_frag")
assert sum("vector.fmaf" in l for l in ACCUM) == 4
assert [re.search(r"vector.fmaf %pb_0_0_\d, (%sc_0_\d),", l).group(1) for l in ACCUM if "vector.fmaf" in l] == \
    ["%sc_0_0", "%sc_0_1", "%sc_0_0", "%sc_0_1"]


def accum(tag, acc_in, rhs, sc0, sc1, lhs="%lhs_0"):
    """The current pass's tensor op + fmaf chain with renamed operands."""
    text = "\n".join(ACCUM)
    for n in sorted(set(re.findall(r"%(?:p_0_0|pb_0_0_\d|ab_0_0_\d|nb_0_0_\d|acc_0_0_\d)\b", text)), key=len, reverse=True):
        text = re.sub(re.escape(n) + r"(?![\w])", n + tag, text)
    text = re.sub(r"%acc\[", acc_in + "[", text)
    text = text.replace("%rhs_0,", rhs + ",").replace("%sc_0_0,", sc0 + ",").replace("%sc_0_1,", sc1 + ",")
    text = text.replace("%lhs_0,", lhs + ",")
    return text, f"%acc_0_0_3{tag}"


def lhs_device(tag, ka_blk):
    """The current pass's activation loads and left fragment, renamed."""
    text = "\n".join(LHS)
    names = sorted(set(re.findall(r"%(?:xk|xp|xe|ag|a_0_c\d+|lhs)_[\w]*", text)), key=len, reverse=True)
    for n in names:
        text = re.sub(re.escape(n) + r"(?![\w])", n + tag, text)
    text = re.sub(r"%ka_blk(?![\w])", ka_blk, text)
    return text, "%lhs_0" + tag


# ------------------------------------------------------------ common pieces
def consts(vals, pad="  "):
    return "".join(f"{pad}%c{v} = index.constant {v} : index\n" for v in vals)


LANE = """  %lane0 = kernel.subgroup.lane.id : index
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
"""

PROLOGUE = """  %span, %input, %weight, %output = buffer.assume.noalias %span_arg, %input_arg, %weight_arg, %output_arg : buffer, buffer, buffer, buffer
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
""" + consts((0, 1, 2, 3, 4, 8, 12, 16, 17, 18, 19, 24, 32, 63, 64, 127, 128)) + """  %r_pad = index.add %end, %c127 : index
  %c_pad = index.add %outputs, %c63 : index
  %row_tiles = index.div %r_pad, %c128 : index
  %col_tiles = index.div %c_pad, %c64 : index
  %panels = index.mul %row_tiles, %col_tiles : index
  %block_bytes = index.constant 34 : offset
  %blocks = index.div %inputs, %c32 : index
  %last_blk = index.sub %blocks, %c1 : index
  %row_bytes = index.scale %blocks, %block_bytes : index, offset -> offset
  %sg_row = index.rem %wave, %c4 : index
  %sg_col = index.div %wave, %c4 : index
  %sg_row_off = index.mul %sg_row, %c32 : index
  %sg_col_off = index.mul %sg_col, %c32 : index
""" + LANE + """  %end1 = index.max %end, %c1 : index
  %last_row = index.sub %end1, %c1 : index
  %last_out = index.sub %outputs, %c1 : index
  %last_group = index.sub %outputs, %c4 : index
  %out_view = buffer.view %output[%origin] : buffer -> view<[%end]x[%outputs]xbf16>
  %x_view = buffer.view %input[%origin] : buffer -> view<[%end]x[%inputs]xbf16>
  %z32 = vector.splatf 0.0 : vector<32xf32>
  %zero_frag = vector.fragment<init> %z32 shape [%c32, %c32] : vector<32xf32>
  %init = vector.splatf 0.0 : vector<4x8xf32>
"""


def stores(res, pad="        "):
    """The current body's eight guarded vector<4xbf16> stores of one 32x32 tile."""
    o = []
    for b in range(4):
        o.append(f"%rv_{b} = vector.extract {res}[%c{b}] : {ACC} -> vector<8xf32>")
        for h in range(2):
            t = f"_{b}_{h}"
            ro = 16 * (b // 2) + 8 * h
            co = 16 * (b % 2)
            o += [f"%t{t}_b = index.add %row0, %c{ro} : index",
                  f"%t{t} = index.add %t{t}_b, %r0 : index",
                  f"%n{t}_b = index.add %col0, %c{co} : index",
                  f"%n{t} = index.add %n{t}_b, %lc0 : index",
                  f"%tl{t} = index.cmp ult, %t{t}, %end : index",
                  f"%ne{t} = index.add %n{t}, %c4 : index",
                  f"%nl{t} = index.cmp ule, %ne{t}, %outputs : index",
                  f"%live{t} = scalar.andi %tl{t}, %nl{t} : i1",
                  f"scf.if %live{t} {{",
                  f"  %v{t} = vector.slice %rv_{b}[{4 * h}] : vector<8xf32> -> vector<4xf32>",
                  f"  %o{t} = vector.fptrunc %v{t} : vector<4xf32> to vector<4xbf16>",
                  f"  %ckt{t} = index.assume %t{t} [ge(%t{t}, 0), le(%t{t}, %last_row)] : index",
                  f"  %ckn{t} = index.assume %n{t} [ge(%n{t}, 0), le(%n{t}, %last_group)] : index",
                  f"  vector.store %o{t}, %out_view[%ckt{t}, %ckn{t}] : vector<4xbf16>, view<[%end]x[%outputs]xbf16>",
                  "}"]
    return "".join(pad + l + "\n" for l in o)


def panel_head():
    return """  scf.for %panel = [%worker to %panels step %workers] {
    %group = index.rem %panel, %col_tiles : index
    %batch = index.div %panel, %col_tiles : index
    %first = index.mul %batch, %c128 : index
    %cbase = index.mul %group, %c64 : index
    %row0 = index.add %first, %sg_row_off : index
    %col0 = index.add %cbase, %sg_col_off : index
    %tile_live = index.cmp ult, %row0, %end : index
"""


def provider(cfg, body):
    return (f"template.def<@flash_next.q8_stg_{cfg}> device requires [{MMA_REQ}] priority(40) "
            f"@flash_next_q8_stg_{cfg}_tensor_ops{SIG} {{\n" + PROLOGUE + body + "  template.return\n}\n")


# ------------------------------------------------------------ staged fill
def wfill_consts(kb_expr, pad="  "):
    """Per-thread weight-fill coordinates. Thread (s = wave % 4, lane): channel
    tile ct = s / 2, task t = 32 * (s % 2) + lane, channel group g = t / 8 of
    the tile (channels 4g..4g+3), K quad r0f = t % 8 (physical K 4*r0f..+3).
    Destination lane: r0 = r0f, lc0 = 4 * (g % 4); chunks (g / 4) and
    2 + (g / 4)."""
    o = ["%wf_s = index.rem %wave, %c4 : index",
         "%wf_ct = index.div %wf_s, %c2 : index",
         "%wf_sp = index.rem %wf_s, %c2 : index",
         "%wf_t = index.madd %wf_sp, %c32, %lane : index",
         "%wf_g = index.div %wf_t, %c8 : index",
         "%wf_r0 = index.rem %wf_t, %c8 : index",
         "%wf_bc = index.div %wf_g, %c4 : index",
         "%wf_gl = index.rem %wf_g, %c4 : index",
         "%wf_cp = index.rem %wf_gl, %c2 : index",
         "%wf_ch = index.div %wf_gl, %c2 : index",
         "%wf_rq = index.div %wf_r0, %c4 : index",
         "%wf_rl = index.rem %wf_r0, %c4 : index",
         "%wf_l1 = index.mul %wf_rq, %c16 : index",
         "%wf_l2 = index.madd %wf_rl, %c2, %wf_l1 : index",
         "%wf_l3 = index.add %wf_l2, %wf_cp : index",
         "%wf_l4 = index.madd %wf_ch, %c8, %wf_l3 : index",
         "%wf_lane = index.assume %wf_l4 [range(%wf_l4, 0, 31)] : index",
         "%wf_j0 = index.assume %wf_bc [range(%wf_bc, 0, 1)] : index",
         "%wf_j1r = index.add %wf_bc, %c2 : index",
         "%wf_j1 = index.assume %wf_j1r [range(%wf_j1r, 2, 3)] : index",
         "%wf_ctc = index.assume %wf_ct [range(%wf_ct, 0, 1)] : index",
         "%wf_g4 = index.mul %wf_g, %c4 : index",
         "%wf_ct32 = index.mul %wf_ct, %c32 : index",
         "%wf_loc = index.add %wf_ct32, %wf_g4 : index",
         "%wf_sq = index.rem %wf_r0, %c4 : index",
         "%wf_sl = index.add %wf_loc, %wf_sq : index",
         "%wf_sidx = index.assume %wf_sl [range(%wf_sl, 0, 63)] : index",
         "%wf_sown = index.cmp ult, %wf_r0, %c4 : index",
         "%wf_b4 = index.constant 4 : offset",
         "%wf_run = index.scale %wf_r0, %wf_b4 : index, offset -> offset"]
    if kb_expr is not None:
        o += [f"%wf_kb0 = index.div %wave, %c4 : index",
              "%wf_kb = index.assume %wf_kb0 [range(%wf_kb0, 0, 1)] : index"]
    return "".join(pad + l + "\n" for l in o)


def wfill_panel(pad="    "):
    """Per-panel weight-fill channels (clamped like the current pass)."""
    o = ["%wf_cb = index.add %cbase, %wf_loc : index"]
    for i in range(4):
        o += [f"%wf_c{i}r = index.add %wf_cb, %c{i} : index",
              f"%wf_c{i} = index.min %wf_c{i}r, %last_out : index"]
    o += ["%wf_csr = index.add %wf_cb, %wf_sq : index",
          "%wf_cs = index.min %wf_csr, %last_out : index"]
    return "".join(pad + l + "\n" for l in o)


def wfill_loads(tag, blk, pad):
    """Device loads of one thread's weight task for K32 block blk: four 4-byte
    code runs (channels c0..c3, physical K 4*r0f..+3) and one f16 scale."""
    o = []
    for i in range(4):
        o += [f"%wl_so{i}{tag}, %wl_co{i}{tag} = func.call @q8stg_q8_addrs(%split_scales, %blocks, %row_bytes, %wf_c{i}, {blk}) : (i1, index, offset, index, index) -> (offset, offset)",
              f"%wl_cl{i}{tag} = index.add %wl_co{i}{tag}, %wf_run : offset",
              f"%wl_cv{i}{tag} = buffer.view %weight[%wl_cl{i}{tag}] : buffer -> view<4xi8>",
              f"%wl_cd{i}{tag} = vector.load %wl_cv{i}{tag}[%c0] : view<4xi8> -> vector<4xi8>"]
    o += [f"%wl_sso{tag}, %wl_sco{tag} = func.call @q8stg_q8_addrs(%split_scales, %blocks, %row_bytes, %wf_cs, {blk}) : (i1, index, offset, index, index) -> (offset, offset)",
          f"%wl_sv{tag} = buffer.view %weight[%wl_sso{tag}] : buffer -> view<1xf16>",
          f"%wl_sh{tag} = view.load %wl_sv{tag}[%c0] : view<1xf16> -> f16"]
    return "".join(pad + l + "\n" for l in o), [f"%wl_cd{i}{tag}" for i in range(4)] + [f"%wl_sh{tag}"]


def wfill_stores(tag, vals, wview, wtype, sview, stype, widx, sidx, pad):
    """Convert one weight task (same vector.sitofp / scalar.extf as the current
    pass) and store its two right-operand chunks and its scale."""
    cd = vals[:4]
    o = []
    for i in range(4):
        o.append(f"%ws_cb{i}{tag} = vector.sitofp {cd[i]} : vector<4xi8> to vector<4xbf16>")
        for e in range(4):
            o.append(f"%ws_e{i}{e}{tag} = vector.extract %ws_cb{i}{tag}[{e}] : vector<4xbf16> -> bf16")
    ev = ", ".join([f"%ws_e{i}0{tag}" for i in range(4)] + [f"%ws_e{i}2{tag}" for i in range(4)])
    od = ", ".join([f"%ws_e{i}1{tag}" for i in range(4)] + [f"%ws_e{i}3{tag}" for i in range(4)])
    o += [f"%ws_k02{tag} = vector.from_elements {ev} : vector<8xbf16>",
          f"%ws_k13{tag} = vector.from_elements {od} : vector<8xbf16>",
          f"vector.store %ws_k02{tag}, {wview}[{widx('%wf_j0')}] : vector<8xbf16>, {wtype}",
          f"vector.store %ws_k13{tag}, {wview}[{widx('%wf_j1')}] : vector<8xbf16>, {wtype}",
          f"%ws_sf{tag} = scalar.extf {vals[4]} : f16 to f32",
          "scf.if %wf_sown {",
          f"  view.store %ws_sf{tag}, {sview}[{sidx}] : f32, {stype}",
          "}"]
    return "".join(pad + l + "\n" for l in o)


def afill_consts(pad="  "):
    """Per-thread activation-fill coordinates (SIMD groups 0-3). Thread
    (rt = wave % 4, lane): r0a = lane / 4, half h = (lane / 2) % 2, row pair
    rp = lane % 2: rows rt*32 + r0a + 16*rp and +8, physical K 16h..16h+15.
    Destination lanes La (col_half 0) and La + 8 (col_half 1), chunks 2*rp
    (even K) and 2*rp + 1 (odd K)."""
    o = ["%af_rt = index.rem %wave, %c4 : index",
         "%af_rtc = index.assume %af_rt [range(%af_rt, 0, 3)] : index",
         "%af_r0 = index.div %lane, %c4 : index",
         "%af_hq = index.div %lane, %c2 : index",
         "%af_h = index.rem %af_hq, %c2 : index",
         "%af_rp = index.rem %lane, %c2 : index",
         "%af_k = index.mul %af_h, %c16 : index",
         "%af_rq = index.div %af_r0, %c4 : index",
         "%af_rl = index.rem %af_r0, %c4 : index",
         "%af_l1 = index.mul %af_rq, %c16 : index",
         "%af_l2 = index.madd %af_rl, %c2, %af_l1 : index",
         "%af_l3 = index.add %af_l2, %af_h : index",
         "%af_la = index.assume %af_l3 [range(%af_l3, 0, 23)] : index",
         "%af_l4 = index.add %af_l3, %c8 : index",
         "%af_lb = index.assume %af_l4 [range(%af_l4, 8, 31)] : index",
         "%af_j0r = index.mul %af_rp, %c2 : index",
         "%af_j0 = index.assume %af_j0r [range(%af_j0r, 0, 2)] : index",
         "%af_j1r = index.add %af_j0r, %c1 : index",
         "%af_j1 = index.assume %af_j1r [range(%af_j1r, 1, 3)] : index",
         "%af_rofs0 = index.mul %af_rt, %c32 : index",
         "%af_rofs1 = index.add %af_rofs0, %af_r0 : index",
         "%af_rp16 = index.mul %af_rp, %c16 : index",
         "%af_rofs = index.add %af_rofs1, %af_rp16 : index",
         "%xb_view = buffer.view %input[%origin] : buffer -> view<[%end1]x[%blocks]x32xbf16>"]
    return "".join(pad + l + "\n" for l in o)


def afill_panel(pad="    "):
    o = ["%af_ra = index.add %first, %af_rofs : index",
         "%af_rbr = index.add %af_ra, %c8 : index"]
    for n, src in (("1", "%af_ra"), ("2", "%af_rbr")):
        o += [f"%af_m{n} = index.min {src}, %last_row : index",
              f"%af_t{n} = index.assume %af_m{n} [ge(%af_m{n}, 0), le(%af_m{n}, %last_row)] : index"]
    return "".join(pad + l + "\n" for l in o)


def afill_loads(tag, blk, pad):
    o = [f"%al_x1{tag} = vector.load %xb_view[%af_t1, {blk}, %af_k] : view<[%end1]x[%blocks]x32xbf16> -> vector<16xbf16>",
         f"%al_x2{tag} = vector.load %xb_view[%af_t2, {blk}, %af_k] : view<[%end1]x[%blocks]x32xbf16> -> vector<16xbf16>"]
    return "".join(pad + l + "\n" for l in o), [f"%al_x1{tag}", f"%al_x2{tag}"]


def afill_stores(tag, vals, aview, atype, aidx, pad):
    x1, x2 = vals
    o = []
    for r, x in (("1", x1), ("2", x2)):
        for e in range(16):
            o.append(f"%as_e{r}_{e}{tag} = vector.extract {x}[{e}] : vector<16xbf16> -> bf16")
    chunks = {  # (lane, j) -> element offsets within each row's 16 values
        ("%af_la", "%af_j0"): (0, 4, 8, 12), ("%af_la", "%af_j1"): (1, 5, 9, 13),
        ("%af_lb", "%af_j0"): (2, 6, 10, 14), ("%af_lb", "%af_j1"): (3, 7, 11, 15)}
    for n, ((ln, j), offs) in enumerate(chunks.items()):
        els = ", ".join([f"%as_e1_{e}{tag}" for e in offs] + [f"%as_e2_{e}{tag}" for e in offs])
        o += [f"%as_q{n}{tag} = vector.from_elements {els} : vector<8xbf16>",
              f"vector.store %as_q{n}{tag}, {aview}[{aidx(j, ln)}] : vector<8xbf16>, {atype}"]
    return "".join(pad + l + "\n" for l in o)


def frag_load(tag, view, vtype, idx, kind, pad):
    """Four 16-byte threadgroup loads of this lane's chunks -> fragment."""
    o = []
    for j in range(4):
        o.append(f"%{kind}q{j}{tag} = vector.load {view}[{idx(j)}] : {vtype} -> vector<8xbf16>")
    o += [f"%{kind}h0{tag} = vector.concat<0> %{kind}q0{tag}, %{kind}q1{tag} : vector<8xbf16>, vector<8xbf16> -> vector<16xbf16>",
          f"%{kind}h1{tag} = vector.concat<0> %{kind}q2{tag}, %{kind}q3{tag} : vector<8xbf16>, vector<8xbf16> -> vector<16xbf16>",
          f"%{kind}v{tag} = vector.concat<0> %{kind}h0{tag}, %{kind}h1{tag} : vector<16xbf16>, vector<16xbf16> -> vector<32xbf16>",
          f"%{kind}f{tag} = vector.fragment<{'lhs' if kind == 'a' else 'rhs'}> %{kind}v{tag} shape [%c32, %c32] : vector<32xbf16>"]
    return "".join(pad + l + "\n" for l in o), f"%{kind}f{tag}"


def scale_load(tag, sview, stype, sidx_lo, sidx_hi, pad):
    o = [f"%sl_lo{tag} = vector.load {sview}[{sidx_lo}] : {stype} -> vector<4xf32>",
         f"%sl_hi{tag} = vector.load {sview}[{sidx_hi}] : {stype} -> vector<4xf32>",
         f"%sc_lo{tag} = vector.concat<0> %sl_lo{tag}, %sl_lo{tag} : vector<4xf32>, vector<4xf32> -> vector<8xf32>",
         f"%sc_hi{tag} = vector.concat<0> %sl_hi{tag}, %sl_hi{tag} : vector<4xf32>, vector<4xf32> -> vector<8xf32>"]
    return "".join(pad + l + "\n" for l in o), f"%sc_lo{tag}", f"%sc_hi{tag}"


def indent(text, pad):
    return "".join(pad + l.strip() + "\n" if l.strip() else "\n" for l in text.split("\n"))


# ------------------------------------------------------------ p1
def body_p1():
    return panel_head() + """    scf.if %tile_live {
      %res = func.call @q8stg_q8_pass(%inputs, %outputs, %end, %row0, %col0, %split_scales, %row_bytes, %input, %weight) : (index, index, index, index, index, i1, offset, buffer, buffer) -> (vector<4x8xf32>)
""" + stores("%res") + "    }\n  }\n"


# ------------------------------------------------------------ aw1
AW1_A = "view<2x4x4x32x8xbf16>"
AW1_W = "view<2x2x4x32x8xbf16>"
AW1_S = "view<2x64xf32>"


def body_aw1():
    o = ["  %stage_bytes = index.constant 25088 : offset",
         "  %stage = buffer.alloca<workgroup> align(16) %stage_bytes : buffer",
         f"  %st_a = buffer.view %stage[%origin] : buffer -> {AW1_A}",
         "  %w_off = index.constant 16384 : offset",
         f"  %st_w = buffer.view %stage[%w_off] : buffer -> {AW1_W}",
         "  %s_off = index.constant 24576 : offset",
         f"  %st_s = buffer.view %stage[%s_off] : buffer -> {AW1_S}",
         "  %is_act = index.cmp ult, %wave, %c4 : index",
         "  %sg_rowc = index.assume %sg_row [range(%sg_row, 0, 3)] : index",
         "  %sg_colc = index.assume %sg_col [range(%sg_col, 0, 1)] : index",
         "  %s_lo0 = index.mul %sg_col, %c32 : index",
         "  %s_lo1 = index.add %s_lo0, %lc0 : index",
         "  %s_lo = index.assume %s_lo1 [range(%s_lo1, 0, 60)] : index",
         "  %s_hi1 = index.add %s_lo1, %c16 : index",
         "  %s_hi = index.assume %s_hi1 [range(%s_hi1, 16, 60)] : index",
         "  %zx16 = vector.splatf 0.0 : vector<16xbf16>",
         "  %zi8 = scalar.constant 0 : i8",
         "  %zc4 = vector.splat %zi8 : vector<4xi8>",
         "  %zf16 = scalar.constant 0.0 : f16"]
    o = "\n".join(o) + "\n"
    o += wfill_consts(None) + afill_consts()
    o += panel_head() + wfill_panel() + afill_panel()

    def aidx(buf):
        return lambda j, ln: f"{buf}, %af_rtc, {j}, {ln}, %c0"

    def widx(buf):
        return lambda j: f"{buf}, %wf_ctc, {j}, %wf_lane, %c0"

    def fill(tag, blk, buf, pad):
        """Loads (role-selected, yielded) and the matching stores."""
        al, av = afill_loads(tag, blk, pad + "  ")
        wl, wv = wfill_loads(tag, blk, pad + "  ")
        res = [f"%fv{i}{tag}" for i in range(7)]
        types = "vector<16xbf16>, vector<16xbf16>, vector<4xi8>, vector<4xi8>, vector<4xi8>, vector<4xi8>, f16"
        load = (f"{pad}{', '.join(res)} = scf.if %is_act -> ({types}) {{\n" + al +
                f"{pad}  scf.yield {av[0]}, {av[1]}, %zc4, %zc4, %zc4, %zc4, %zf16 : {types}\n"
                f"{pad}}} else {{\n" + wl +
                f"{pad}  scf.yield %zx16, %zx16, {', '.join(wv)} : {types}\n{pad}}}\n")
        store = (f"{pad}scf.if %is_act {{\n" + afill_stores(tag, res[:2], "%st_a", AW1_A, aidx(buf), pad + "  ") +
                 f"{pad}}} else {{\n" +
                 wfill_stores(tag, res[2:], "%st_w", AW1_W, "%st_s", AW1_S, widx(buf), f"{buf}, %wf_sidx", pad + "  ") +
                 f"{pad}}}\n")
        return load, store

    pl, ps = fill("_pf", "%c0", "%c0", "    ")
    o += pl + ps
    o += "    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
    o += f"    %res = scf.for %blk = [%c0 to %blocks step %c1](%acc = %init : {ACC}) -> ({ACC}) {{\n"
    o += """      %buf0 = index.rem %blk, %c2 : index
      %buf = index.assume %buf0 [range(%buf0, 0, 1)] : index
      %nxt0 = index.add %blk, %c1 : index
      %nbuf0 = index.rem %nxt0, %c2 : index
      %nbuf = index.assume %nbuf0 [range(%nbuf0, 0, 1)] : index
      %nxt1 = index.min %nxt0, %last_blk : index
      %nxt = index.assume %nxt1 [ge(%nxt1, 0), le(%nxt1, %last_blk)] : index
"""
    nl, ns = fill("_nf", "%nxt", "%nbuf", "      ")
    o += nl
    al, af = frag_load("_c", "%st_a", AW1_A, lambda j: f"%buf, %sg_rowc, %c{j}, %lane, %c0", "a", "        ")
    wl, wf = frag_load("_c", "%st_w", AW1_W, lambda j: f"%buf, %sg_colc, %c{j}, %lane, %c0", "w", "        ")
    sl, s0, s1 = scale_load("_c", "%st_s", AW1_S, "%buf, %s_lo", "%buf, %s_hi", "        ")
    acc_text, acc_out = accum("_c", "%acc", wf, s0, s1, lhs=af)
    o += f"      %step = scf.if %tile_live -> ({ACC}) {{\n" + al + wl + sl + indent(acc_text, "        ")
    o += f"        scf.yield {acc_out} : {ACC}\n      }} else {{\n        scf.yield %acc : {ACC}\n      }}\n"
    o += ns
    o += "      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
    o += f"      scf.yield %step : {ACC}\n    }}\n"
    o += "    scf.if %tile_live {\n" + stores("%res") + "    }\n  }\n"
    return o


# ------------------------------------------------------------ w2
W2_W = "view<2x2x2x4x32x8xbf16>"
W2_S = "view<2x2x64xf32>"


def body_w2():
    o = ["  %stage_bytes = index.constant 17408 : offset",
         "  %stage = buffer.alloca<workgroup> align(16) %stage_bytes : buffer",
         f"  %st_w = buffer.view %stage[%origin] : buffer -> {W2_W}",
         "  %s_off = index.constant 16384 : offset",
         f"  %st_s = buffer.view %stage[%s_off] : buffer -> {W2_S}",
         "  %sg_colc = index.assume %sg_col [range(%sg_col, 0, 1)] : index",
         "  %s_lo0 = index.mul %sg_col, %c32 : index",
         "  %s_lo1 = index.add %s_lo0, %lc0 : index",
         "  %s_lo = index.assume %s_lo1 [range(%s_lo1, 0, 60)] : index",
         "  %s_hi1 = index.add %s_lo1, %c16 : index",
         "  %s_hi = index.assume %s_hi1 [range(%s_hi1, 16, 60)] : index",
         "  %ka_lo = index.mul %col_half, %c2 : index",
         "  %ka = index.madd %col_pair, %c16, %ka_lo : index",
         "  %c14 = index.constant 14 : index",
         "  %ka_max = index.sub %inputs, %c14 : index",
         "  %c_it = index.add %blocks, %c1 : index",
         "  %iters = index.div %c_it, %c2 : index"]
    o = "\n".join(o) + "\n" + wfill_consts("kb")
    o += panel_head() + wfill_panel()
    o += "".join("    " + l.strip() + "\n" for l in TOK)

    def widx(buf):
        return lambda j: f"{buf}, %wf_kb, %wf_ctc, {j}, %wf_lane, %c0"

    def fill(tag, it, buf, pad):
        o = [f"{pad}%fb0{tag} = index.madd {it}, %c2, %wf_kb : index",
             f"{pad}%fb1{tag} = index.min %fb0{tag}, %last_blk : index",
             f"{pad}%fb{tag} = index.assume %fb1{tag} [ge(%fb1{tag}, 0), le(%fb1{tag}, %last_blk)] : index"]
        wl, wv = wfill_loads(tag, f"%fb{tag}", pad)
        store = wfill_stores(tag, wv, "%st_w", W2_W, "%st_s", W2_S, widx(buf), f"{buf}, %wf_kb, %wf_sidx", pad)
        return "".join(l + "\n" for l in o) + wl, store

    pl, ps = fill("_pf", "%c0", "%c0", "    ")
    o += pl + ps
    o += "    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
    o += f"    %res = scf.for %it = [%c0 to %iters step %c1](%acc = %init : {ACC}) -> ({ACC}) {{\n"
    o += """      %buf0 = index.rem %it, %c2 : index
      %buf = index.assume %buf0 [range(%buf0, 0, 1)] : index
      %nxt = index.add %it, %c1 : index
      %nbuf0 = index.rem %nxt, %c2 : index
      %nbuf = index.assume %nbuf0 [range(%nbuf0, 0, 1)] : index
"""
    nl, ns = fill("_nf", "%nxt", "%nbuf", "      ")
    o += nl

    def kstep(kb, acc_in, pad):
        t = f"_k{kb}"
        # 2*it + kb < blocks: it < ceil(blocks / 2), and kb = 1 runs only
        # under the %has1 guard.
        s = [f"%kbr{t} = index.madd %it, %c2, %c{kb} : index",
             f"%kb{t} = index.assume %kbr{t} [ge(%kbr{t}, 0), lt(%kbr{t}, %blocks)] : index",
             f"%kblk{t} = index.mul %kb{t}, %c32 : index",
             # ka <= 18, so the last pair (ka_blk + 12, + 13) ends inside the
             # block: ka_blk + 14 <= 32 * (kb + 1) <= inputs.
             f"%kar{t} = index.add %kblk{t}, %ka : index",
             f"%ka_blk{t} = index.assume %kar{t} [ge(%kar{t}, 0), le(%kar{t}, %ka_max)] : index"]
        text = "".join(pad + l + "\n" for l in s)
        lt, lhs = lhs_device(t, f"%ka_blk{t}")
        text += indent(lt, pad)
        wl, wf = frag_load(t, "%st_w", W2_W, lambda j: f"%buf, %c{kb}, %sg_colc, %c{j}, %lane, %c0", "w", pad)
        sl, s0, s1 = scale_load(t, "%st_s", W2_S, f"%buf, %c{kb}, %s_lo", f"%buf, %c{kb}, %s_hi", pad)
        at, ao = accum(t, acc_in, wf, s0, s1, lhs=lhs)
        return text + wl + sl + indent(at, pad), ao

    k0, a0 = kstep(0, "%acc", "        ")
    k1, a1 = kstep(1, a0, "          ")
    o += f"      %step = scf.if %tile_live -> ({ACC}) {{\n" + k0
    o += "        %kb1_n = index.madd %it, %c2, %c1 : index\n"
    o += "        %has1 = index.cmp ult, %kb1_n, %blocks : index\n"
    o += f"        %two = scf.if %has1 -> ({ACC}) {{\n" + k1 + f"          scf.yield {a1} : {ACC}\n"
    o += f"        }} else {{\n          scf.yield {a0} : {ACC}\n        }}\n"
    o += f"        scf.yield %two : {ACC}\n      }} else {{\n        scf.yield %acc : {ACC}\n      }}\n"
    o += ns
    o += "      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
    o += f"      scf.yield %step : {ACC}\n    }}\n"
    o += "    scf.if %tile_live {\n" + stores("%res") + "    }\n  }\n"
    return o


# ------------------------------------------------------------ kernels
def kernel(cfg):
    return f"""
kernel.def target(@q8stg_metal) @flash_next_q8_stg_{cfg}(%workload_count: index, %outputs: index, %tile_rows: index, %tile_columns: index) {{
  %capacity = config.get @flash_next.token_count : index
  %count = index.assume %workload_count [range(%workload_count, 0, %capacity)] : index
  %c1 = index.constant 1 : index
  %c63 = index.constant 63 : index
  %c64 = index.constant 64 : index
  %c127 = index.constant 127 : index
  %c128 = index.constant 128 : index
  %rounded_rows = index.add %count, %c127 : index
  %rounded_columns = index.add %outputs, %c63 : index
  %row_tiles = index.div %rounded_rows, %c128 : index
  %column_tiles = index.div %rounded_columns, %c64 : index
  %panels = index.mul %row_tiles, %column_tiles : index
  %units = target.execution.unit.count : index
  %workers = func.call pure @flash_next_token_workers(%panels, %c1, %units) : (index, index, index) -> (index)
  %threads = index.constant 256 : index
  kernel.launch.config workgroups(%workers, %c1, %c1) workgroup_size(%threads, %c1, %c1) : index
}} launch(%split_scales: i1, %inputs: index, %outputs: index, %tile_rows: index, %tile_columns: index, %wave_rows: index, %wave_columns: index, %depth: index, %span: buffer, %input: buffer, %weight: buffer, %output: buffer) {{
  %capacity = config.get @flash_next.token_count : index
  template.apply<@flash_next.q8_stg_{cfg}>(%split_scales, %capacity, %inputs, %outputs, %span, %input, %weight, %output) : (i1, index, index, index, buffer, buffer, buffer, buffer)
  kernel.return
}}
"""


HEADER = """// Workgroup-staged Apple family 10 tensor-op kernels for the dense Q8_0
// prefill projection (the launch contract of @flash_next_q8_matrix_256,
// q8_projection.loom). Generated by metal_variants/gen_q8_matrix_stg.py; see
// its docstring for the stage layouts and the bitwise argument.
//
// Contract (the pfmoe contract of q8_matrix_tensor_ops.loom):
//   out[t, c] = bf16(sum_b f32(scale[c, b]) * sum_k bf16(code[c, b, k]) * x[t, 32b + k])
// per K32 block one 32x32x32 BF16 tensor operation from zero, then
// acc = fmaf(p, f32(scale), acc) in ascending K: the operation chain of
// @tensor_ops_q8_pass, so outputs are bitwise those of the current provider.
//
// A workgroup owns 128 tokens x 64 channels (8 SIMD groups as 4 x 2 tiles
// of 32 x 32); p1 = the current pass verbatim; w2 = weights and scales staged
// once per workgroup, two K32 blocks per barrier; aw1 = weights, scales and
// activations staged, one K32 block per barrier. Requires the 32x32x32 BF16
// tensor operation (apple10).

config.decl @flash_next.token_count : %value: index where [range(%value, 1, 32768)]

func.decl pure @flash_next_token_workers(%capacity: index, %groups_per_token: index, %units: index) -> (index)

metal.target<apple9> @q8stg_metal {subgroup_size = 32}
"""


def generate():
    out = [HEADER]
    out += [f"template.decl @flash_next.q8_stg_{c}{SIG.replace('_arg', '')}\n" for c in CONFIGS]
    out.append("\n// Copied verbatim from q8_matrix_tensor_ops.loom (renamed).\n" + renamed(ADDRS) + "\n\n" + renamed(PASS) + "\n\n")
    out.append(provider("p1", body_p1()) + "\n")
    out.append(provider("w2", body_w2()) + "\n")
    out.append(provider("aw1", body_aw1()))
    for c in CONFIGS:
        out.append(kernel(c))
    text = "".join(out)
    OUT.write_text(text)
    print("wrote", OUT, text.count("\n"), "lines")


generate()
