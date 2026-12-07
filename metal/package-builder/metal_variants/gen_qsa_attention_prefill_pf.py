"""Generates the software-pipelined variants of the QSA prefill attention
tensor-op provider (metal_variants/kernel/qsa_attention_prefill_tensor_ops_<v>.loom).

usage: gen_qsa_attention_prefill_pf.py OUT_FILE [base|hv|pf|pf2]

base is the current provider (byte-identical to the output of
gen_qsa_attention_prefill_tensor_ops.py; the generator asserts this when that
file sits beside it). The variants keep every arithmetic operation, operand
and order of the current provider and change only when device loads are
issued and where the window membership bytes live:
  hv   V loads of a step issued at the top of the step (before Q.K^T).
  pf   K loads of step s+1 issued right after step s's Q.K^T products and
       carried into step s+1; V loads hoisted as in hv.
  pf2  K as in pf; V loads of step s+1 issued right after step s's P.V
       products and carried into step s+1.
All three place the window membership bytes inside the partial-score area
(they are dead before the first partial-score store of a window), which
shrinks workgroup memory from 24,864 to 20,624 bytes.
"""
import os
import pathlib
import sys

VARIANTS = {
    "base": dict(alias=False, hoist_v=False, pf_k=False, pf_v=False),
    "hv": dict(alias=True, hoist_v=True, pf_k=False, pf_v=False),
    "pf": dict(alias=True, hoist_v=True, pf_k=True, pf_v=False),
    "pf2": dict(alias=True, hoist_v=False, pf_k=True, pf_v=True),
}

P = [0, 2, 1, 3]  # K permutation p of q8_matrix_tensor_ops.loom (an involution)


def row_of(k):
    """Row j and column block bcol of element chunk k (elements 4k..4k+3)."""
    return 2 * (k // 4) + (k % 2), (k // 2) % 2


class E:
    def __init__(self):
        self.lines = []
        self.ind = 1

    def __call__(self, s):
        self.lines.append("  " * self.ind + s)

    def push(self):
        self.ind += 1

    def pop(self):
        self.ind -= 1


HEADER = r"""// Metal neural-accelerator body of the sparse QSA prefill attention
// @qsa_attention_prefill (qsa_split_attention.loom). The shipped kernel's
// launch region applies @flash_next.qsa_attention_prefill_body, whose default
// provider is the shipped body, unchanged; this provider is chosen where the
// target lowers the 32x32x32 BF16 and F16 tensor operations natively (Apple
// family 10). Same grid (query_count x kv_heads workgroups), 128 threads and
// arguments as the shipped body.
//
// Contract (the shipped kernel's): for token t, query head h of KV head g and
// its visible block set B(t) (all complete blocks, or its 512 selected blocks
// once more than 512 are complete, plus the causal tail block),
//   out[t, h, :] = bf16(bf16(sum_k p_k v_k / sum_k p_k) / (1 + exp(-gate)))
//   p_k = exp((q.k_k - max) / 16) over the keys k of B(t).
// Q.K^T and P.V are 32x32x32 tensor operations with F32 accumulation (BF16
// Q and K; F16 P and V), with an online F32 softmax. Results are not
// bitwise those of the shipped body (different summation order); they match
// an F64 reference within the BF16 output rounding.
//
// Query tiling. A work item (tile, group) is the 32 rows of eight
// consecutive packed tokens (tile) times four query heads (group: heads
// 4*group..4*group+3 of the KV head, G = ceil(heads per KV head / 4) groups;
// rows of heads past the KV head's last are computed but never stored).
// Workgroup x visits items x, x + workgroup count, ... below
// ceil(live tokens / 8) * G, so coverage holds for any head ratio and grid. Rows sharing a resident row form a segment;
// a segment visits the union of its tokens' block sets, built per window of
// 512 logical blocks in workgroup memory as ascending (block, membership)
// descriptors, so every K/V block is loaded once per tile instead of once
// per token. A token's mask comes from the descriptor (selected or complete
// block) or its causal tail. Values of keys no segment token sees are zeroed
// before arithmetic; scores of keys a row does not see never enter the
// softmax.
//
// SIMD group w owns output channels 64w..64w+63. Each step covers 32 keys
// (eight descriptors): every group contracts its two 32-channel slices of
// Q.K^T, the four partial score tiles are summed in a fixed order through
// workgroup memory (so all groups hold identical scores), and each group
// applies the softmax and its two P.V products. Operand layout (every 32x32
// operand a row-major grid of 16x16 blocks, lane L holding element e of
// block b at row ((L/2)%4) + 4*(L/16) + 8*((e%8)/4) and column
// 4*(L%2) + 8*((L/8)%2) + e%4, element 8*b+e) and the contraction-index
// permutation 4*(k%8) + p(k/8), p = (0, 2, 1, 3), are those of
// q8_matrix_tensor_ops.loom. With score column n holding key 4*(n%8) + p(n/8)
// of the step, the score accumulator is directly the P operand, and each
// lane's V rows are the four keys of one cache block (one 8-byte load per
// channel) while its K columns are 8-byte runs of one key.
//
// Workgroup memory (24,864 bytes): partial scores 16,384; window membership
// bytes 4,096; descriptors 2,048; physical blocks 2,048; token table 128;
// scan totals 16.
"""


VARIANT_HEADER = r"""//
// SOFTWARE-PIPELINED VARIANT ({name}; gen_qsa_attention_prefill_pf.py). Every
// arithmetic operation, operand vector and order is the provider's above; only
// the issue points of device loads and the workgroup memory layout differ, so
// outputs are bitwise those of qsa_attention_prefill_tensor_ops.loom.
// {loads}
// The window membership bytes live at the start of the partial-score area:
// they are last read before the descriptor barrier of a window, and the first
// partial-score store of the window follows that barrier. Workgroup memory
// (20,624 bytes): partial scores 16,384 (membership bytes 4,096 inside);
// descriptors 2,048; physical blocks 2,048; token table 128; scan totals 16.
"""

LOADS = {
    "hv": "V loads of a step are issued at the top of the step, before Q.K^T.",
    "pf": ("K loads of step s+1 are issued after step s's Q.K^T products and\n"
           "// carried into step s+1; V loads of a step are issued at its top."),
    "pf2": ("K loads of step s+1 are issued after step s's Q.K^T products and V\n"
            "// loads of step s+1 after step s's P.V products; both are carried into\n"
            "// step s+1. Step 0's loads are issued before the step loop."),
}


def emit(out_path, variant="base"):
    opts = VARIANTS[variant]
    e = E()
    o = []
    o.append(HEADER if variant == "base" else
             HEADER.rstrip("\n") + "\n" + VARIANT_HEADER.format(name=variant, loads=LOADS[variant]))
    o.append("config.decl @flash_next.token_count : %value: index where [range(%value, 1, 32768)]\n")
    o.append("config.decl @flash_next.context_capacity : %value: index where [range(%value, 64, 1048576), multiple_of(%value, 64)]\n")
    o.append("config.decl @flash_next.heads : %value: index where [range(%value, 1, 128)]\n")
    o.append("config.decl @flash_next.kv_heads : %value: index where [range(%value, 1, 32)]\n")
    o.append("config.decl @flash_next.pool_capacity : %value: index where [range(%value, 64, 2147483584), multiple_of(%value, 64)]\n")
    o.append("func.decl @flash_next_token_count(%epoch: buffer, %capacity: index) -> (index)\n")
    o.append("func.decl @flash_next_token_binding(%mapping: buffer, %token: index) -> (index, index, index, index)\n")
    o.append("func.decl @flash_next_physical_token(%rows: buffer, %row: index, %position: index) -> (index)\n")
    o.append("func.decl @flash_next_cache_origin(%rows: buffer, %row: index, %plane_origin: offset) -> (offset)\n")
    params = ("%key_origin: offset, %value_origin: offset, %epoch: buffer, %mapping: buffer, "
              "%rows: buffer, %queries: buffer, %gates: buffer, %arena: buffer, %selected: buffer, "
              "%output: buffer")
    o.append(f"template.decl @flash_next.qsa_attention_prefill_body({params})\n")
    o.append(
        "template.def<@flash_next.qsa_attention_prefill_body> device requires "
        "[#target.matrix.mma<m = 32, n = 32, k = 32, lhs = bf16, rhs = bf16, accumulator = f32>, "
        "#target.matrix.mma<m = 32, n = 32, k = 32, lhs = f16, rhs = f16, accumulator = f32>] "
        f"priority(40) @qsa_attention_prefill_tensor_ops({params}) {{")

    # ---- constants -------------------------------------------------------
    for v in list(range(20)) + [31, 32, 128, 256, 384, 511, 512]:
        e(f"%c{v} = index.constant {v} : index")
    for v in list(range(17)) + [21, 31, 32, 255, 512]:
        e(f"%i{v} = scalar.constant {v} : i32")
    e("%i_big = scalar.constant 2147483647 : i32")
    e("%i_pad = scalar.constant -4096 : i32")
    e("%one_i8 = scalar.constant 1 : i8")
    e("%origin = index.constant 0 : offset")
    e("%f0 = scalar.constant 0.0 : f32")
    e("%f1 = scalar.constant 1.0 : f32")
    e("%lowest = scalar.constant -1e+30 : f32")
    e("%scale = scalar.constant 0.0625 : f32")
    e("%z4f = vector.splatf 0.0 : vector<4xf32>")
    e("%low4 = vector.splatf -1e+30 : vector<4xf32>")
    e("%scale4 = vector.splatf 0.0625 : vector<4xf32>")
    e("%one4 = vector.splatf 1.0 : vector<4xf32>")
    e("%z4h = vector.splatf 0.0 : vector<4xf16>")
    e("%z4i = vector.splati 0 : vector<4xi32>")
    e("%one4i = vector.splati 1 : vector<4xi32>")
    e("%ff4i = vector.splati 255 : vector<4xi32>")
    e("%sh12_4i = vector.splati 12 : vector<4xi32>")
    e("%iota4i = vector.from_elements %i0, %i1, %i2, %i3 : vector<4xi32>")
    e("%z32f = vector.splatf 0.0 : vector<32xf32>")
    e("%zacc = vector.fragment<init> %z32f shape [%c32, %c32] : vector<32xf32>")
    e("%zq2 = vector.splatf 0.0 : vector<2xbf16>")
    # ---- geometry ----------------------------------------------------------
    e("%tokens = config.get @flash_next.token_count : index")
    e("%cap = config.get @flash_next.context_capacity : index")
    e("%cfg_heads = config.get @flash_next.heads : index")
    e("%pool = config.get @flash_next.pool_capacity : index")
    e("%pblocks = index.div %pool, %c4 : index")
    e("%end = func.call @flash_next_token_count(%epoch, %tokens) : (buffer, index) -> (index)")
    e("%wgx = kernel.workgroup.id<x> : index")
    e("%kvh = kernel.workgroup.id<y> : index")
    e("%sg0 = kernel.subgroup.id : index")
    e("%sg = index.assume %sg0 [range(%sg0, 0, 3)] : index")
    e("%lane0 = kernel.subgroup.lane.id : index")
    e("%lane = index.assume %lane0 [range(%lane0, 0, 31)] : index")
    e("%tid = index.madd %sg, %c32, %lane : index")
    e("%cfg_kv = config.get @flash_next.kv_heads : index")
    e("%qpk = index.div %cfg_heads, %cfg_kv : index")
    e("%qpk_p3 = index.add %qpk, %c3 : index")
    e("%ngrp = index.div %qpk_p3, %c4 : index")
    e("%wgn = kernel.workgroup.count<x> : index")
    e("%end_p7 = index.add %end, %c7 : index")
    e("%ntiles = index.div %end_p7, %c8 : index")
    e("%nitems = index.mul %ntiles, %ngrp : index")
    # lane layout
    e("%half_lane = index.div %lane, %c2 : index")
    e("%row_low = index.rem %half_lane, %c4 : index")
    e("%row_quad = index.div %lane, %c16 : index")
    e("%r0 = index.madd %row_quad, %c4, %row_low : index")
    e("%cp = index.rem %lane, %c2 : index")
    e("%lane_oct = index.div %lane, %c8 : index")
    e("%ch = index.rem %lane_oct, %c2 : index")
    e("%cp4 = index.mul %cp, %c4 : index")
    e("%lc0 = index.madd %ch, %c8, %cp4 : index")
    e("%r0_i = index.cast %r0 : index to i32")
    e("%r0_hi = index.div %r0, %c4 : index")
    e("%r0_lo = index.rem %r0, %c4 : index")
    e("%r0_e0 = index.mul %r0_lo, %c4 : index")
    e("%r0_e = index.assume %r0_e0 [range(%r0_e0, 0, 12)] : index")
    e("%ch2 = index.mul %ch, %c2 : index")
    e("%ch2_i = index.cast %ch2 : index to i32")
    e("%ch2p1_i = scalar.addi %ch2_i, %i1 : i32")
    e("%cp16 = index.mul %cp, %c16 : index")
    e("%qd_lane = index.add %cp16, %ch2 : index")
    e("%sg2 = index.mul %sg, %c2 : index")
    e("%head_base0 = index.mul %kvh, %qpk : index")
    # ---- workgroup memory --------------------------------------------------
    lay = (dict(total=20624, planes=0, desc=16384, phys=18432, tab=20480, tot=20608) if opts["alias"] else
           dict(total=24864, planes=16384, desc=20480, phys=22528, tab=24576, tot=24704))
    e(f"%shared_bytes = index.constant {lay['total']} : offset")
    e("%shared = buffer.alloca<workgroup> align(16) %shared_bytes : buffer")
    e("%xs = buffer.view %shared[%origin] : buffer -> view<4x8x32x4xf32>")
    e(f"%planes_off = index.constant {lay['planes']} : offset")
    e("%planes = buffer.view %shared[%planes_off] : buffer -> view<512x8xi8>")
    e("%planes_w = buffer.view %shared[%planes_off] : buffer -> view<1024xi32>")
    e(f"%desc_off = index.constant {lay['desc']} : offset")
    e("%desc = buffer.view %shared[%desc_off] : buffer -> view<512xi32>")
    e(f"%phys_off = index.constant {lay['phys']} : offset")
    e("%physv = buffer.view %shared[%phys_off] : buffer -> view<512xi32>")
    e(f"%tab_off = index.constant {lay['tab']} : offset")
    e("%tab = buffer.view %shared[%tab_off] : buffer -> view<4x8xi32>")
    e(f"%tot_off = index.constant {lay['tot']} : offset")
    e("%tots = buffer.view %shared[%tot_off] : buffer -> view<4xi32>")
    e("%q_view = buffer.view %queries[%origin] : buffer -> view<[%tokens]x[%cfg_heads]x256xbf16>")
    e("%gate_v = buffer.view %gates[%origin] : buffer -> view<[%tokens]x[%cfg_heads]x512xbf16>")
    e("%out_v = buffer.view %output[%origin] : buffer -> view<[%tokens]x[%cfg_heads]x256xbf16>")
    e("%sel_v = buffer.view %selected[%origin] : buffer -> view<[%tokens]x512xi32>")
    e("scf.for %item = [%wgx to %nitems step %wgn] {")
    e.push()
    e("%tile = index.div %item, %ngrp : index")
    e("%grp = index.rem %item, %ngrp : index")
    e("%tok0 = index.mul %tile, %c8 : index")
    e("%grp4 = index.mul %grp, %c4 : index")
    e("%head_base = index.add %head_base0, %grp4 : index")
    # ---- token table ---------------------------------------------------------
    e("%is_tab = index.cmp ult, %tid, %c8 : index")
    e("scf.if %is_tab {")
    e.push()
    e("%tt = index.add %tok0, %tid : index")
    e("%tt_live = index.cmp ult, %tt, %end : index")
    e("%t_comp, %t_tail, %t_flags, %t_row = scf.if %tt_live -> (i32, i32, i32, i32) {")
    e.push()
    e("%tt_ok = index.assume %tt [ge(%tt, 0), lt(%tt, %tokens)] : index")
    e("%position, %row, %begin, %first = func.call @flash_next_token_binding(%mapping, %tt_ok) : (buffer, index) -> (index, index, index, index)")
    e("%vis_val = index.add %position, %c1 : index")
    e("%vis = index.assume %vis_val [range(%vis_val, 1, %cap)] : index")
    e("%complete = index.div %vis, %c4 : index")
    e("%tail = index.rem %vis, %c4 : index")
    e("%sparse = index.cmp ugt, %complete, %c512 : index")
    e("%comp_w = index.cast %complete : index to i32")
    e("%tail_w = index.cast %tail : index to i32")
    e("%sp_w = scf.select %sparse, %i3, %i1 : i32")
    e("%row_w = index.cast %row : index to i32")
    e("scf.yield %comp_w, %tail_w, %sp_w, %row_w : i32, i32, i32, i32")
    e.pop()
    e("} else {")
    e("  scf.yield %i0, %i0, %i0, %i0 : i32, i32, i32, i32")
    e("}")
    e("%tid_ok = index.assume %tid [range(%tid, 0, 7)] : index")
    e("view.store %t_comp, %tab[%c0, %tid_ok] : i32, view<4x8xi32>")
    e("view.store %t_tail, %tab[%c1, %tid_ok] : i32, view<4x8xi32>")
    e("view.store %t_flags, %tab[%c2, %tid_ok] : i32, view<4x8xi32>")
    e("view.store %t_row, %tab[%c3, %tid_ok] : i32, view<4x8xi32>")
    e.pop()
    e("}")
    e("kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    for t in range(8):
        e(f"%comp_{t} = view.load %tab[%c0, %c{t}] : view<4x8xi32> -> i32")
        e(f"%tail_{t} = view.load %tab[%c1, %c{t}] : view<4x8xi32> -> i32")
        e(f"%flag_{t} = view.load %tab[%c2, %c{t}] : view<4x8xi32> -> i32")
        e(f"%row_{t} = view.load %tab[%c3, %c{t}] : view<4x8xi32> -> i32")
        e(f"%live_{t}_b = scalar.andi %flag_{t}, %i1 : i32")
        e(f"%sp_{t}_s = scalar.shrui %flag_{t}, %i1 : i32")
        e(f"%sp_{t} = scalar.cmpi ne, %sp_{t}_s, %i0 : i32")
        e(f"%live_{t}_m = scalar.shli %live_{t}_b, %i{t} : i32")
        e(f"%has_tail_{t} = scalar.cmpi ugt, %tail_{t}, %i0 : i32")
        e(f"%ht_{t} = scf.select %has_tail_{t}, %i1, %i0 : i32")
        e(f"%nblk_{t} = scalar.addi %comp_{t}, %ht_{t} : i32")
    e("%lm01 = scalar.ori %live_0_m, %live_1_m : i32")
    e("%lm23 = scalar.ori %live_2_m, %live_3_m : i32")
    e("%lm45 = scalar.ori %live_4_m, %live_5_m : i32")
    e("%lm67 = scalar.ori %live_6_m, %live_7_m : i32")
    e("%lm03 = scalar.ori %lm01, %lm23 : i32")
    e("%lm47 = scalar.ori %lm45, %lm67 : i32")
    e("%live_mask = scalar.ori %lm03, %lm47 : i32")
    # my token (row r0)
    e("%my_tok_raw = index.add %tok0, %r0 : index")
    e("%my_live = index.cmp ult, %my_tok_raw, %end : index")
    e("%my_tok_c = scf.select %my_live, %my_tok_raw, %tok0 : index")
    e("%my_tok = index.assume %my_tok_c [ge(%my_tok_c, 0), lt(%my_tok_c, %tokens)] : index")
    e("%r0_tab = index.assume %r0 [range(%r0, 0, 7)] : index")
    e("%my_comp_all = view.load %tab[%c0, %r0_tab] : view<4x8xi32> -> i32")
    e("%my_tail_all = view.load %tab[%c1, %r0_tab] : view<4x8xi32> -> i32")
    # ---- Q fragments --------------------------------------------------------
    for j in range(4):
        e(f"%qg_{j} = index.add %grp4, %c{j} : index")
        e(f"%hv_{j} = index.cmp ult, %qg_{j}, %qpk : index")
        e(f"%qh_{j}_add = index.add %head_base, %c{j} : index")
        e(f"%qh_{j}_raw = scf.select %hv_{j}, %qh_{j}_add, %head_base0 : index")
        e(f"%qh_{j} = index.assume %qh_{j}_raw [ge(%qh_{j}_raw, 0), lt(%qh_{j}_raw, %cfg_heads)] : index")
    for cc in range(2):
        e(f"%qc_{cc}_raw = index.add %sg2, %c{cc} : index")
        e(f"%qc_{cc} = index.mul %qc_{cc}_raw, %c32 : index")
        e(f"%qd_{cc} = index.add %qc_{cc}, %qd_lane : index")
        loads = []
        for j in range(4):
            for cs in range(4):
                n = f"q2_{cc}_{j}_{cs}"
                e(f"%{n}_d0 = index.add %qd_{cc}, %c{4 * cs} : index")
                e(f"%{n}_d = index.assume %{n}_d0 [range(%{n}_d0, 0, 254)] : index")
                loads.append(n)
        e(", ".join(f"%qa_{cc}_{i}" for i in range(16)) + f" = scf.if %my_live -> ({', '.join(['vector<2xbf16>'] * 16)}) {{")
        e.push()
        for n in loads:
            j, cs = int(n.split('_')[2]), int(n.split('_')[3])
            e(f"%{n}_l = vector.load %q_view[%my_tok, %qh_{j}, %{n}_d] : view<[%tokens]x[%cfg_heads]x256xbf16> -> vector<2xbf16>")
        e("scf.yield " + ", ".join(f"%{n}_l" for n in loads) + " : " + ", ".join(['vector<2xbf16>'] * 16))
        e.pop()
        e("} else {")
        e("  scf.yield " + ", ".join(["%zq2"] * 16) + " : " + ", ".join(['vector<2xbf16>'] * 16))
        e("}")
        # names of results: %qf_cc_v#i
        chunks = []
        for k in range(8):
            j, bcol = row_of(k)
            els = []
            for cs in range(4):
                idx = j * 4 + cs
                nm = f"qe_{cc}_{k}_{cs}"
                e(f"%{nm} = vector.extract %qa_{cc}_{idx}[{bcol}] : vector<2xbf16> -> bf16")
                els.append(f"%{nm}")
            e(f"%qk_{cc}_{k} = vector.from_elements {', '.join(els)} : vector<4xbf16>")
            chunks.append(f"%qk_{cc}_{k}")
        emit_concat(e, chunks, f"qv_{cc}", "bf16")
        e(f"%qfrag_{cc} = vector.fragment<lhs> %qv_{cc} shape [%c32, %c32] : vector<32xbf16>")
    # ---- segments -------------------------------------------------------------
    carried = ["%o_0", "%o_1", "%m_0", "%m_1", "%m_2", "%m_3", "%l_0", "%l_1", "%l_2", "%l_3"]
    ctypes = ["vector<32xf32>"] * 2 + ["f32"] * 8
    init = ["%z32f", "%z32f", "%lowest", "%lowest", "%lowest", "%lowest", "%f0", "%f0", "%f0", "%f0"]
    seg_res = ["%fo_0", "%fo_1", "%fm_0", "%fm_1", "%fm_2", "%fm_3", "%fl_0", "%fl_1", "%fl_2", "%fl_3"]
    e(f"%seg_left, {', '.join(seg_res)} = scf.while(%rem = %live_mask : i32, "
      + ", ".join(f"{a} = {b} : {t}" for a, b, t in zip(["%so_0", "%so_1", "%sm_0", "%sm_1", "%sm_2", "%sm_3", "%sl_0", "%sl_1", "%sl_2", "%sl_3"], init, ctypes))
      + f") -> (i32, {', '.join(ctypes)}) {{")
    e.push()
    e("%more = scalar.cmpi ne, %rem, %i0 : i32")
    e("scf.condition %more, %rem, %so_0, %so_1, %sm_0, %sm_1, %sm_2, %sm_3, %sl_0, %sl_1, %sl_2, %sl_3 : i1, i32, " + ", ".join(ctypes))
    e.pop()
    e("} do(%rem: i32, " + ", ".join(f"{a}: {t}" for a, t in zip(carried, ctypes)) + ") {")
    e.push()
    e("%lead = scalar.cttzi %rem : i32")
    e("%lead_i = index.cast %lead : i32 to index")
    e("%lead_ok = index.assume %lead_i [range(%lead_i, 0, 7)] : index")
    e("%seg_row_w = view.load %tab[%c3, %lead_ok] : view<4x8xi32> -> i32")
    segbits = []
    for t in range(8):
        e(f"%rb_{t} = scalar.shrui %rem, %i{t} : i32")
        e(f"%rb1_{t} = scalar.andi %rb_{t}, %i1 : i32")
        e(f"%rs_{t} = scalar.cmpi eq, %row_{t}, %seg_row_w : i32")
        e(f"%rsb_{t} = scf.select %rs_{t}, %rb1_{t}, %i0 : i32")
        e(f"%in_{t} = scalar.cmpi ne, %rsb_{t}, %i0 : i32")
        e(f"%sbit_{t} = scalar.shli %rsb_{t}, %i{t} : i32")
        segbits.append(f"%sbit_{t}")
    emit_or_tree(e, segbits, "seg")
    e("%seg_not = scalar.xori %seg, %i255 : i32")
    e("%rem_next = scalar.andi %rem, %seg_not : i32")
    # per-segment constants
    e("%seg_row_v = index.cast %seg_row_w : i32 to index")
    e("%seg_row = index.assume %seg_row_v [range(%seg_row_v, 0, 2147483647)] : index")
    e("%key_base = func.call @flash_next_cache_origin(%rows, %seg_row, %key_origin) : (buffer, index, offset) -> (offset)")
    e("%val_base = func.call @flash_next_cache_origin(%rows, %seg_row, %value_origin) : (buffer, index, offset) -> (offset)")
    e("%kv_head_stride = index.constant 4096 : offset")
    e("%kh_off = index.scale %kvh, %kv_head_stride : index, offset -> offset")
    e("%key_h_base = index.add %key_base, %kh_off : offset")
    e("%val_h_base = index.add %val_base, %kh_off : offset")
    e("%key_h_lay = encoding.layout.strided [4096, 64, 16, 1] : encoding<layout>")
    e("%val_h_lay = encoding.layout.strided [4096, 4, 1] : encoding<layout>")
    e("%keys_h = buffer.view %arena[%key_h_base] : buffer -> view<[%pblocks]x16x4x16xbf16, %key_h_lay>")
    e("%vals_h = buffer.view %arena[%val_h_base] : buffer -> view<[%pblocks]x256x4xf16, %val_h_lay>")
    e("%fb_ptok = func.call @flash_next_physical_token(%rows, %seg_row, %c0) : (buffer, index, index) -> (index)")
    e("%fb_pblk = index.div %fb_ptok, %c4 : index")
    e("%fb_phys = index.cast %fb_pblk : index to i32")
    e("%my_in_s = scalar.shrui %seg, %r0_i : i32")
    e("%my_in_b = scalar.andi %my_in_s, %i1 : i32")
    e("%my_in = scalar.cmpi ne, %my_in_b, %i0 : i32")
    e("%my_comp = scf.select %my_in, %my_comp_all, %i_big : i32")
    e("%my_tail = scf.select %my_in, %my_tail_all, %i0 : i32")
    e("%my_comp4 = vector.splat %my_comp : vector<4xi32>")
    for bcol in range(2):
        e(f"%tlk_{bcol}_c = scalar.cmpi ult, %ch2{'p1' if bcol else ''}_i, %my_tail : i32")
        e(f"%tlk_{bcol} = scf.select %tlk_{bcol}_c, %i1, %i0 : i32")
        e(f"%tl4_{bcol} = vector.splat %tlk_{bcol} : vector<4xi32>")
    e("%r0_4i = vector.splat %r0_i : vector<4xi32>")
    nb = []
    for t in range(8):
        e(f"%nbs_{t} = scf.select %in_{t}, %nblk_{t}, %i0 : i32")
        nb.append(f"%nbs_{t}")
    emit_tree(e, nb, "maxc_w", "scalar.maxui", "i32")
    e("%maxc = index.cast %maxc_w : i32 to index")
    e("%maxc_p = index.add %maxc, %c511 : index")
    e("%nwin = index.div %maxc_p, %c512 : index")
    # ---- windows ---------------------------------------------------------------
    win_args = ["%wo_0", "%wo_1", "%wm_0", "%wm_1", "%wm_2", "%wm_3", "%wl_0", "%wl_1", "%wl_2", "%wl_3"]
    win_res = ["%xo_0", "%xo_1", "%xm_0", "%xm_1", "%xm_2", "%xm_3", "%xl_0", "%xl_1", "%xl_2", "%xl_3"]
    e(f"{', '.join(win_res)} = scf.for %win = [%c0 to %nwin step %c1]("
      + ", ".join(f"{a} = {b} : {t}" for a, b, t in zip(win_args, carried, ctypes))
      + f") -> ({', '.join(ctypes)}) {{")
    e.push()
    e("%w0 = index.mul %win, %c512 : index")
    e("%w0_i = index.cast %w0 : index to i32")
    # clear membership bytes
    e("%clr0 = index.mul %tid, %c8 : index")
    e("%clr0_ok = index.assume %clr0 [range(%clr0, 0, 1016)] : index")
    e("%clr1_raw = index.add %clr0, %c4 : index")
    e("%clr1_ok = index.assume %clr1_raw [range(%clr1_raw, 0, 1020)] : index")
    e("vector.store %z4i, %planes_w[%clr0_ok] : vector<4xi32>, view<1024xi32>")
    e("vector.store %z4i, %planes_w[%clr1_ok] : vector<4xi32>, view<1024xi32>")
    e("kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    # sparse scan
    for t in range(8):
        e(f"%scan_{t} = scalar.andi %in_{t}, %sp_{t} : i1")
        e(f"scf.if %scan_{t} {{")
        e.push()
        e(f"%stok_{t}_raw = index.add %tok0, %c{t} : index")
        e(f"%stok_{t} = index.assume %stok_{t}_raw [ge(%stok_{t}_raw, 0), lt(%stok_{t}_raw, %tokens)] : index")
        for it in range(4):
            n = f"s_{t}_{it}"
            e(f"%{n}_e0 = index.add %tid, %c{128 * it} : index")
            e(f"%{n}_e = index.assume %{n}_e0 [range(%{n}_e0, 0, 511)] : index")
            e(f"%{n}_id = view.load %sel_v[%stok_{t}, %{n}_e] : view<[%tokens]x512xi32> -> i32")
            e(f"%{n}_rel = scalar.subi %{n}_id, %w0_i : i32")
            e(f"%{n}_in = scalar.cmpi ult, %{n}_rel, %i512 : i32")
            e(f"scf.if %{n}_in {{")
            e(f"  %{n}_ri = index.cast %{n}_rel : i32 to index")
            e(f"  %{n}_rok = index.assume %{n}_ri [range(%{n}_ri, 0, 511)] : index")
            e(f"  view.store %one_i8, %planes[%{n}_rok, %c{t}] : i8, view<512x8xi8>")
            e("}")
        e.pop()
        e("}")
    e("kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    # classify 4 blocks per thread
    e("%blk0 = index.mul %tid, %c4 : index")
    incl = []
    for i in range(4):
        n = f"b{i}"
        e(f"%{n}_rel = index.add %blk0, %c{i} : index")
        e(f"%{n}_rok = index.assume %{n}_rel [range(%{n}_rel, 0, 511)] : index")
        e(f"%{n} = index.add %w0, %{n}_rel : index")
        e(f"%{n}_i = index.cast %{n} : index to i32")
        e(f"%{n}_pl = vector.load %planes[%{n}_rok, %c0] : view<512x8xi8> -> vector<8xi8>")
        e(f"%{n}_pw = vector.bitcast %{n}_pl : vector<8xi8> to vector<2xi32>")
        for hw in range(2):
            e(f"%{n}_w{hw} = vector.extract %{n}_pw[{hw}] : vector<2xi32> -> i32")
            parts = []
            for bit in range(4):
                if bit == 0:
                    e(f"%{n}_w{hw}_b0 = scalar.andi %{n}_w{hw}, %i1 : i32")
                else:
                    e(f"%{n}_w{hw}_s{bit} = scalar.shrui %{n}_w{hw}, %i{7 * bit} : i32")
                    e(f"%{n}_w{hw}_b{bit} = scalar.andi %{n}_w{hw}_s{bit}, %i{1 << bit} : i32")
                parts.append(f"%{n}_w{hw}_b{bit}")
            emit_or_tree(e, parts, f"{n}_m{hw}")
        e(f"%{n}_m1s = scalar.shli %{n}_m1, %i4 : i32")
        e(f"%{n}_pm = scalar.ori %{n}_m0, %{n}_m1s : i32")
        dparts = []
        tparts = []
        for t in range(8):
            e(f"%{n}_lt{t} = scalar.cmpi ult, %{n}_i, %comp_{t} : i32")
            e(f"%{n}_dn{t}b = scf.select %sp_{t}, %i0, %rsb_{t} : i32")
            e(f"%{n}_dn{t}c = scf.select %{n}_lt{t}, %{n}_dn{t}b, %i0 : i32")
            e(f"%{n}_dn{t} = scalar.shli %{n}_dn{t}c, %i{t} : i32")
            dparts.append(f"%{n}_dn{t}")
            e(f"%{n}_eq{t} = scalar.cmpi eq, %{n}_i, %comp_{t} : i32")
            e(f"%{n}_tv{t}a = scf.select %in_{t}, %tail_{t}, %i0 : i32")
            e(f"%{n}_tv{t} = scf.select %{n}_eq{t}, %{n}_tv{t}a, %i0 : i32")
            tparts.append(f"%{n}_tv{t}")
        emit_or_tree(e, dparts, f"{n}_dm")
        emit_tree(e, tparts, f"{n}_tmax", "scalar.maxui", "i32")
        e(f"%{n}_fm = scalar.ori %{n}_pm, %{n}_dm : i32")
        e(f"%{n}_full = scalar.cmpi ne, %{n}_fm, %i0 : i32")
        e(f"%{n}_tpw = scalar.shli %i1, %{n}_tmax : i32")
        e(f"%{n}_tav = scalar.subi %{n}_tpw, %i1 : i32")
        e(f"%{n}_av = scf.select %{n}_full, %i15, %{n}_tav : i32")
        e(f"%{n}_hast = scalar.cmpi ne, %{n}_tmax, %i0 : i32")
        e(f"%{n}_inc_b = scalar.ori %{n}_full, %{n}_hast : i1")
        e(f"%{n}_inmax = index.cmp ult, %{n}, %maxc : index")
        e(f"%{n}_inc = scalar.andi %{n}_inc_b, %{n}_inmax : i1")
        e(f"%{n}_cnt = scf.select %{n}_inc, %i1, %i0 : i32")
        e(f"%{n}_bs = scalar.shli %{n}_i, %i12 : i32")
        e(f"%{n}_as = scalar.shli %{n}_av, %i8 : i32")
        e(f"%{n}_i0 = scalar.ori %{n}_bs, %{n}_as : i32")
        e(f"%{n}_info = scalar.ori %{n}_i0, %{n}_fm : i32")
        incl.append(f"%{n}_cnt")
    e("%cnt01 = scalar.addi %b0_cnt, %b1_cnt : i32")
    e("%cnt23 = scalar.addi %b2_cnt, %b3_cnt : i32")
    e("%cnt = scalar.addi %cnt01, %cnt23 : i32")
    # subgroup inclusive scan
    prev = "%cnt"
    e("%lane_i = index.cast %lane : index to i32")
    for d in [1, 2, 4, 8, 16]:
        e(f"%up{d}, %upu{d} = kernel.subgroup.shuffle<up> {prev}, %i{d}, %i32 : i32, i32, i32")
        e(f"%upok{d} = scalar.cmpi uge, %lane_i, %i{d} : i32")
        e(f"%upv{d} = scf.select %upok{d}, %up{d}, %i0 : i32")
        e(f"%scan{d} = scalar.addi {prev}, %upv{d} : i32")
        prev = f"%scan{d}"
    e(f"%sg_tot = kernel.subgroup.broadcast {prev} from %i31 : i32, i32")
    e("%is_l0 = index.cmp eq, %lane, %c0 : index")
    e("scf.if %is_l0 {")
    e("  view.store %sg_tot, %tots[%sg] : i32, view<4xi32>")
    e("}")
    e("kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    for s in range(4):
        e(f"%tot{s} = view.load %tots[%c{s}] : view<4xi32> -> i32")
    e("%tot01 = scalar.addi %tot0, %tot1 : i32")
    e("%tot012 = scalar.addi %tot01, %tot2 : i32")
    e("%total = scalar.addi %tot012, %tot3 : i32")
    e("%sg_i = index.cast %sg : index to i32")
    e("%pre1 = scalar.cmpi ugt, %sg_i, %i0 : i32")
    e("%pre2 = scalar.cmpi ugt, %sg_i, %i1 : i32")
    e("%pre3 = scalar.cmpi ugt, %sg_i, %i2 : i32")
    e("%pv1 = scf.select %pre1, %tot0, %i0 : i32")
    e("%pv2 = scf.select %pre2, %tot1, %i0 : i32")
    e("%pv3 = scf.select %pre3, %tot2, %i0 : i32")
    e("%pv12 = scalar.addi %pv1, %pv2 : i32")
    e("%sg_off = scalar.addi %pv12, %pv3 : i32")
    e(f"%excl0 = scalar.subi {prev}, %cnt : i32")
    e("%excl = scalar.addi %excl0, %sg_off : i32")
    pos = "%excl"
    for i in range(4):
        n = f"b{i}"
        e(f"scf.if %{n}_inc {{")
        e.push()
        e(f"%{n}_pos_i = index.cast {pos} : i32 to index")
        e(f"%{n}_pos = index.assume %{n}_pos_i [range(%{n}_pos_i, 0, 511)] : index")
        e(f"%{n}_lg_v = index.mul %{n}, %c4 : index")
        e(f"%{n}_lg = index.assume %{n}_lg_v [range(%{n}_lg_v, 0, 1048572), lt(%{n}_lg_v, %cap)] : index")
        e(f"%{n}_pt = func.call @flash_next_physical_token(%rows, %seg_row, %{n}_lg) : (buffer, index, index) -> (index)")
        e(f"%{n}_pb = index.div %{n}_pt, %c4 : index")
        e(f"%{n}_pbw = index.cast %{n}_pb : index to i32")
        e(f"view.store %{n}_info, %desc[%{n}_pos] : i32, view<512xi32>")
        e(f"view.store %{n}_pbw, %physv[%{n}_pos] : i32, view<512xi32>")
        e.pop()
        e("}")
        e(f"%pos{i + 1} = scalar.addi {pos}, %{n}_cnt : i32")
        pos = f"%pos{i + 1}"
    e("%tot_p7 = scalar.addi %total, %i7 : i32")
    e("%tot_r8 = scalar.andi %tot_p7, %i_pad8 : i32".replace("%i_pad8", "%i_m8"))
    e("%npad = scalar.subi %tot_r8, %total : i32")
    e("%tid_i = index.cast %tid : index to i32")
    e("%is_pad = scalar.cmpi ult, %tid_i, %npad : i32")
    e("scf.if %is_pad {")
    e.push()
    e("%pad_pos_w = scalar.addi %total, %tid_i : i32")
    e("%pad_pos_i = index.cast %pad_pos_w : i32 to index")
    e("%pad_pos = index.assume %pad_pos_i [range(%pad_pos_i, 0, 511)] : index")
    e("view.store %i_pad, %desc[%pad_pos] : i32, view<512xi32>")
    e("view.store %fb_phys, %physv[%pad_pos] : i32, view<512xi32>")
    e.pop()
    e("}")
    e("kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    e("%nsteps_w = scalar.shrui %tot_r8, %i3 : i32")
    e("%nsteps = index.cast %nsteps_w : i32 to index")
    # ---- steps -------------------------------------------------------------------
    st_args = ["%to_0", "%to_1", "%tm_0", "%tm_1", "%tm_2", "%tm_3", "%tl_0", "%tl_1", "%tl_2", "%tl_3"]
    st_res = ["%yo_0", "%yo_1", "%ym_0", "%ym_1", "%ym_2", "%ym_3", "%yl_0", "%yl_1", "%yl_2", "%yl_3"]
    if variant == "base":
        e(f"{', '.join(st_res)} = scf.for %step = [%c0 to %nsteps step %c1]("
          + ", ".join(f"{a} = {b} : {t}" for a, b, t in zip(st_args, win_args, ctypes))
          + f") -> ({', '.join(ctypes)}) {{")
        e.push()
        emit_step(e)
        e.pop()
        e("}")
    else:
        emit_steps_pipelined(e, opts, st_args, st_res, win_args, ctypes)
    e(f"scf.yield {', '.join(st_res)} : {', '.join(ctypes)}")
    e.pop()
    e("}")
    e(f"scf.yield %rem_next, {', '.join(win_res)} : i32, {', '.join(ctypes)}")
    e.pop()
    e("}")
    # ---- epilogue ------------------------------------------------------------------
    emit_epilogue(e)
    # the next item rewrites the token table and the window planes
    e("kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    e.pop()
    e("}")
    e("template.return")
    o.append("\n".join(e.lines))
    o.append("}\n")
    text = "\n".join(o)
    text = text.replace("%i_m8", "%i_mask8")
    text = text.replace('  %i_big = scalar.constant', '  %i_mask8 = scalar.constant -8 : i32\n  %i_big = scalar.constant', 1)
    with open(out_path, "w") as f:
        f.write(text)


def emit_concat(e, chunks, name, ty):
    """Concatenates eight vector<4xty> into vector<32xty>."""
    lvl = chunks
    width = 4
    step = 0
    while len(lvl) > 1:
        nxt = []
        for i in range(0, len(lvl), 2):
            n = f"%{name}_c{step}_{i // 2}" if len(lvl) > 2 else f"%{name}"
            e(f"{n} = vector.concat<0> {lvl[i]}, {lvl[i + 1]} : vector<{width}x{ty}>, vector<{width}x{ty}> -> vector<{2 * width}x{ty}>")
            nxt.append(n)
        lvl = nxt
        width *= 2
        step += 1


def emit_or_tree(e, parts, name):
    emit_tree(e, parts, name, "scalar.ori", "i32")


def emit_tree(e, parts, name, op, ty):
    lvl = parts
    step = 0
    while len(lvl) > 1:
        nxt = []
        for i in range(0, len(lvl), 2):
            if i + 1 < len(lvl):
                n = f"%{name}_t{step}_{i // 2}" if len(lvl) > 2 else f"%{name}"
                e(f"{n} = {op} {lvl[i]}, {lvl[i + 1]} : {ty}")
                nxt.append(n)
            else:
                nxt.append(lvl[i])
        lvl = nxt
        step += 1
    if lvl[0] != f"%{name}":
        e(f"%{name} = {op} {lvl[0]}, {lvl[0]} : {ty}")


def emit_step(e):
    e("%sbase = index.mul %step, %c8 : index")
    e("%kb0 = index.add %sbase, %cp4 : index")
    e("%kb = index.assume %kb0 [range(%kb0, 0, 508)] : index")
    e("%info4 = vector.load %desc[%kb] : view<512xi32> -> vector<4xi32>")
    e("%phys4 = vector.load %physv[%kb] : view<512xi32> -> vector<4xi32>")
    for cs in range(4):
        e(f"%pk{cs}_w = vector.extract %phys4[{cs}] : vector<4xi32> -> i32")
        e(f"%pk{cs}_v = index.cast %pk{cs}_w : i32 to index")
        e(f"%pk{cs} = index.assume %pk{cs}_v [ge(%pk{cs}_v, 0), lt(%pk{cs}_v, %pblocks)] : index")
    # S partial over this group's two channel slices
    acc = "%zacc"
    for cc in range(2):
        e(f"%kc_{cc}_raw = index.add %sg2, %c{cc} : index")
        e(f"%kc_{cc}_h0 = index.mul %kc_{cc}_raw, %c2 : index")
        e(f"%kc_{cc}_h1 = index.add %kc_{cc}_h0, %r0_hi : index")
        e(f"%kh_{cc} = index.assume %kc_{cc}_h1 [range(%kc_{cc}_h1, 0, 15)] : index")
        for cs in range(4):
            for bcol in range(2):
                e(f"%km_{cc}_{cs}_{bcol}_r = index.add %ch2, %c{bcol} : index")
                e(f"%km_{cc}_{cs}_{bcol} = index.assume %km_{cc}_{cs}_{bcol}_r [range(%km_{cc}_{cs}_{bcol}_r, 0, 3)] : index")
                e(f"%kl_{cc}_{cs}_{bcol} = vector.load %keys_h[%pk{cs}, %kh_{cc}, %km_{cc}_{cs}_{bcol}, %r0_e] : view<[%pblocks]x16x4x16xbf16, %key_h_lay> -> vector<4xbf16>")
        chunks = []
        for k in range(8):
            j, bcol = row_of(k)
            els = []
            for cs in range(4):
                nm = f"ke_{cc}_{k}_{cs}"
                e(f"%{nm} = vector.extract %kl_{cc}_{cs}_{bcol}[{P[j]}] : vector<4xbf16> -> bf16")
                els.append(f"%{nm}")
            e(f"%kk_{cc}_{k} = vector.from_elements {', '.join(els)} : vector<4xbf16>")
            chunks.append(f"%kk_{cc}_{k}")
        emit_concat(e, chunks, f"kv_{cc}", "bf16")
        e(f"%kfrag_{cc} = vector.fragment<rhs> %kv_{cc} shape [%c32, %c32] : vector<32xbf16>")
        e(f"%spart_{cc} = vector.mma %qfrag_{cc}, %kfrag_{cc}, {acc} : vector<32xbf16>, vector<32xbf16>, vector<32xf32>")
        acc = f"%spart_{cc}"
    emit_exchange_softmax(e, acc)
    # V operand: the lane's rows are the four keys of descriptor r0 of the step
    e("%vb0 = index.add %sbase, %r0 : index")
    e("%vb = index.assume %vb0 [range(%vb0, 0, 511)] : index")
    e("%vinfo = view.load %desc[%vb] : view<512xi32> -> i32")
    e("%vphys_w = view.load %physv[%vb] : view<512xi32> -> i32")
    e("%vphys_v = index.cast %vphys_w : i32 to index")
    e("%vphys = index.assume %vphys_v [ge(%vphys_v, 0), lt(%vphys_v, %pblocks)] : index")
    e("%vav0 = scalar.shrui %vinfo, %i8 : i32")
    e("%vav = scalar.andi %vav0, %i15 : i32")
    e("%vav4 = vector.splat %vav : vector<4xi32>")
    e("%vavs4 = vector.shrui %vav4, %iota4i : vector<4xi32>")
    e("%vavb4 = vector.andi %vavs4, %one4i : vector<4xi32>")
    e("%vmask = vector.cmpi ne, %vavb4, %z4i : vector<4xi32> -> vector<4xi1>")
    outs = []
    for cc in range(2):
        e(f"%vc_{cc}_raw = index.add %sg2, %c{cc} : index")
        e(f"%vc_{cc} = index.mul %vc_{cc}_raw, %c32 : index")
        e(f"%vd_{cc} = index.add %vc_{cc}, %lc0 : index")
        for bcol in range(2):
            for cs in range(4):
                n = f"vl_{cc}_{bcol}_{cs}"
                e(f"%{n}_d0 = index.add %vd_{cc}, %c{16 * bcol + cs} : index")
                e(f"%{n}_d = index.assume %{n}_d0 [range(%{n}_d0, 0, 255)] : index")
                e(f"%{n}_r = vector.load %vals_h[%vphys, %{n}_d, %c0] : view<[%pblocks]x256x4xf16, %val_h_lay> -> vector<4xf16>")
                e(f"%{n} = vector.select %vmask, %{n}_r, %z4h : vector<4xf16>")
        chunks = []
        for k in range(8):
            j, bcol = row_of(k)
            els = []
            for cs in range(4):
                nm = f"ve_{cc}_{k}_{cs}"
                e(f"%{nm} = vector.extract %vl_{cc}_{bcol}_{cs}[{P[j]}] : vector<4xf16> -> f16")
                els.append(f"%{nm}")
            e(f"%vk_{cc}_{k} = vector.from_elements {', '.join(els)} : vector<4xf16>")
            chunks.append(f"%vk_{cc}_{k}")
        emit_concat(e, chunks, f"vv_{cc}", "f16")
        e(f"%vfrag_{cc} = vector.fragment<rhs> %vv_{cc} shape [%c32, %c32] : vector<32xf16>")
        e(f"%pvr_{cc} = vector.mma %pfrag, %vfrag_{cc}, %zacc : vector<32xf16>, vector<32xf16>, vector<32xf32>")
        e(f"%on_{cc} = vector.fmaf %to_{cc}, %alv, %pvr_{cc} : vector<32xf32>")
        outs.append(f"%on_{cc}")
    e("kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    e(f"scf.yield %on_0, %on_1, %nm0, %nm1, %nm2, %nm3, %nl0, %nl1, %nl2, %nl3 : vector<32xf32>, vector<32xf32>, f32, f32, f32, f32, f32, f32, f32, f32")


def emit_exchange_softmax(e, acc):
    """Partial-score exchange, masks and online softmax of one step (the
    provider's text; defines %nm*, %nl*, %pfrag and %alv)."""
    for k in range(8):
        e(f"%spk{k} = vector.slice {acc}[{4 * k}] : vector<32xf32> -> vector<4xf32>")
        e(f"vector.store %spk{k}, %xs[%sg, %c{k}, %lane, %c0] : vector<4xf32>, view<4x8x32x4xf32>")
    e("kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    for k in range(8):
        for s in range(4):
            e(f"%sx{k}_{s} = vector.load %xs[%c{s}, %c{k}, %lane, %c0] : view<4x8x32x4xf32> -> vector<4xf32>")
        e(f"%sa{k}_01 = vector.addf %sx{k}_0, %sx{k}_1 : vector<4xf32>")
        e(f"%sa{k}_012 = vector.addf %sa{k}_01, %sx{k}_2 : vector<4xf32>")
        e(f"%s{k} = vector.addf %sa{k}_012, %sx{k}_3 : vector<4xf32>")
    # validity of this lane's eight key columns for its token
    e("%fm4 = vector.andi %info4, %ff4i : vector<4xi32>")
    e("%bl4 = vector.shrui %info4, %sh12_4i : vector<4xi32>")
    e("%fsh4 = vector.shrui %fm4, %r0_4i : vector<4xi32>")
    e("%fbit4 = vector.andi %fsh4, %one4i : vector<4xi32>")
    e("%isc4 = vector.cmpi eq, %bl4, %my_comp4 : vector<4xi32> -> vector<4xi1>")
    for bcol in range(2):
        e(f"%th4_{bcol} = vector.select %isc4, %tl4_{bcol}, %z4i : vector<4xi32>")
        e(f"%va4_{bcol} = vector.ori %fbit4, %th4_{bcol} : vector<4xi32>")
        e(f"%vm_{bcol} = vector.cmpi ne, %va4_{bcol}, %z4i : vector<4xi32> -> vector<4xi1>")
    for k in range(8):
        j, bcol = row_of(k)
        e(f"%ms{k} = vector.select %vm_{bcol}, %s{k}, %low4 : vector<4xf32>")
    rows = {0: (0, 2), 1: (1, 3), 2: (4, 6), 3: (5, 7)}
    for j in range(4):
        ka, kb = rows[j]
        e(f"%mx{j}_v = vector.maxnumf %ms{ka}, %ms{kb} : vector<4xf32>")
        for q in range(4):
            e(f"%mx{j}_{q} = vector.extract %mx{j}_v[{q}] : vector<4xf32> -> f32")
        e(f"%mx{j}_a = scalar.maxnumf %mx{j}_0, %mx{j}_1 : f32")
        e(f"%mx{j}_b = scalar.maxnumf %mx{j}_2, %mx{j}_3 : f32")
        e(f"%mx{j}_l = scalar.maxnumf %mx{j}_a, %mx{j}_b : f32")
        e(f"%mx{j}_x1, %mx{j}_u1 = kernel.subgroup.shuffle<xor> %mx{j}_l, %i1, %i32 : f32, i32, i32")
        e(f"%mx{j}_m1 = scalar.maxnumf %mx{j}_l, %mx{j}_x1 : f32")
        e(f"%mx{j}_x8, %mx{j}_u8 = kernel.subgroup.shuffle<xor> %mx{j}_m1, %i8, %i32 : f32, i32, i32")
        e(f"%mx{j} = scalar.maxnumf %mx{j}_m1, %mx{j}_x8 : f32")
        e(f"%nm{j} = scalar.maxnumf %tm_{j}, %mx{j} : f32")
        e(f"%dm{j} = scalar.subf %tm_{j}, %nm{j} : f32")
        e(f"%dms{j} = scalar.mulf %dm{j}, %scale : f32")
        e(f"%al{j} = scalar.expf<afn> %dms{j} : f32")
        e(f"%nm4_{j} = vector.splat %nm{j} : vector<4xf32>")
        e(f"%al4_{j} = vector.splat %al{j} : vector<4xf32>")
    for k in range(8):
        j, bcol = row_of(k)
        e(f"%df{k} = vector.subf %s{k}, %nm4_{j} : vector<4xf32>")
        e(f"%dsc{k} = vector.mulf %df{k}, %scale4 : vector<4xf32>")
        e(f"%ex{k} = vector.expf<afn> %dsc{k} : vector<4xf32>")
        e(f"%p{k} = vector.select %vm_{bcol}, %ex{k}, %z4f : vector<4xf32>")
        e(f"%ph{k} = vector.fptrunc %p{k} : vector<4xf32> to vector<4xf16>")
    for j in range(4):
        ka, kb = rows[j]
        e(f"%ps{j}_v = vector.addf %p{ka}, %p{kb} : vector<4xf32>")
        for q in range(4):
            e(f"%ps{j}_{q} = vector.extract %ps{j}_v[{q}] : vector<4xf32> -> f32")
        e(f"%ps{j}_a = scalar.addf %ps{j}_0, %ps{j}_1 : f32")
        e(f"%ps{j}_b = scalar.addf %ps{j}_2, %ps{j}_3 : f32")
        e(f"%ps{j} = scalar.addf %ps{j}_a, %ps{j}_b : f32")
        e(f"%lsc{j} = scalar.mulf %tl_{j}, %al{j} : f32")
        e(f"%nl{j} = scalar.addf %lsc{j}, %ps{j} : f32")
    emit_concat(e, [f"%ph{k}" for k in range(8)], "pv", "f16")
    e("%pfrag = vector.fragment<lhs> %pv shape [%c32, %c32] : vector<32xf16>")
    emit_concat(e, [f"%al4_{row_of(k)[0]}" for k in range(8)], "alv", "f32")


ZK = "%z4k"
KTYPE = "vector<4xbf16>"
VTYPE = "vector<4xf16>"
K_KEYS = [(cc, cs, bcol) for cc in range(2) for cs in range(4) for bcol in range(2)]
V_KEYS = [(cc, bcol, cs) for cc in range(2) for bcol in range(2) for cs in range(4)]


def emit_k_loads(e, sb, tag):
    """Raw K loads of the step whose descriptor base is %sb (the provider's
    addresses); returns their names in K_KEYS order."""
    e(f"%kb{tag}0 = index.add {sb}, %cp4 : index")
    e(f"%kb{tag} = index.assume %kb{tag}0 [range(%kb{tag}0, 0, 508)] : index")
    e(f"%phys4{tag} = vector.load %physv[%kb{tag}] : view<512xi32> -> vector<4xi32>")
    for cs in range(4):
        e(f"%pk{tag}{cs}_w = vector.extract %phys4{tag}[{cs}] : vector<4xi32> -> i32")
        e(f"%pk{tag}{cs}_v = index.cast %pk{tag}{cs}_w : i32 to index")
        e(f"%pk{tag}{cs} = index.assume %pk{tag}{cs}_v [ge(%pk{tag}{cs}_v, 0), lt(%pk{tag}{cs}_v, %pblocks)] : index")
    names = {}
    for cc in range(2):
        e(f"%kc{tag}_{cc}_raw = index.add %sg2, %c{cc} : index")
        e(f"%kc{tag}_{cc}_h0 = index.mul %kc{tag}_{cc}_raw, %c2 : index")
        e(f"%kc{tag}_{cc}_h1 = index.add %kc{tag}_{cc}_h0, %r0_hi : index")
        e(f"%kh{tag}_{cc} = index.assume %kc{tag}_{cc}_h1 [range(%kc{tag}_{cc}_h1, 0, 15)] : index")
        for cs in range(4):
            for bcol in range(2):
                m = f"%km{tag}_{cc}_{cs}_{bcol}"
                e(f"{m}_r = index.add %ch2, %c{bcol} : index")
                e(f"{m} = index.assume {m}_r [range({m}_r, 0, 3)] : index")
                n = f"%kl{tag}_{cc}_{cs}_{bcol}"
                e(f"{n} = vector.load %keys_h[%pk{tag}{cs}, %kh{tag}_{cc}, {m}, %r0_e] : view<[%pblocks]x16x4x16xbf16, %key_h_lay> -> vector<4xbf16>")
                names[(cc, cs, bcol)] = n
    return [names[k] for k in K_KEYS]


def emit_k_mma(e, knames):
    """The provider's K operand assembly and Q.K^T products from raw K loads."""
    kl = dict(zip(K_KEYS, knames))
    acc = "%zacc"
    for cc in range(2):
        chunks = []
        for k in range(8):
            j, bcol = row_of(k)
            els = []
            for cs in range(4):
                nm = f"ke_{cc}_{k}_{cs}"
                e(f"%{nm} = vector.extract {kl[(cc, cs, bcol)]}[{P[j]}] : vector<4xbf16> -> bf16")
                els.append(f"%{nm}")
            e(f"%kk_{cc}_{k} = vector.from_elements {', '.join(els)} : vector<4xbf16>")
            chunks.append(f"%kk_{cc}_{k}")
        emit_concat(e, chunks, f"kv_{cc}", "bf16")
        e(f"%kfrag_{cc} = vector.fragment<rhs> %kv_{cc} shape [%c32, %c32] : vector<32xbf16>")
        e(f"%spart_{cc} = vector.mma %qfrag_{cc}, %kfrag_{cc}, {acc} : vector<32xbf16>, vector<32xbf16>, vector<32xf32>")
        acc = f"%spart_{cc}"
    return acc


def emit_v_loads(e, sb, tag):
    """Raw V loads (and the descriptor word) of descriptor r0 of the step whose
    base is %sb (the provider's addresses); returns (info, names in V_KEYS order)."""
    e(f"%vb{tag}0 = index.add {sb}, %r0 : index")
    e(f"%vb{tag} = index.assume %vb{tag}0 [range(%vb{tag}0, 0, 511)] : index")
    e(f"%vinfo{tag} = view.load %desc[%vb{tag}] : view<512xi32> -> i32")
    e(f"%vphys{tag}_w = view.load %physv[%vb{tag}] : view<512xi32> -> i32")
    e(f"%vphys{tag}_v = index.cast %vphys{tag}_w : i32 to index")
    e(f"%vphys{tag} = index.assume %vphys{tag}_v [ge(%vphys{tag}_v, 0), lt(%vphys{tag}_v, %pblocks)] : index")
    names = {}
    for cc in range(2):
        e(f"%vc{tag}_{cc}_raw = index.add %sg2, %c{cc} : index")
        e(f"%vc{tag}_{cc} = index.mul %vc{tag}_{cc}_raw, %c32 : index")
        e(f"%vd{tag}_{cc} = index.add %vc{tag}_{cc}, %lc0 : index")
        for bcol in range(2):
            for cs in range(4):
                n = f"%vl{tag}_{cc}_{bcol}_{cs}"
                e(f"{n}_d0 = index.add %vd{tag}_{cc}, %c{16 * bcol + cs} : index")
                e(f"{n}_d = index.assume {n}_d0 [range({n}_d0, 0, 255)] : index")
                e(f"{n}_r = vector.load %vals_h[%vphys{tag}, {n}_d, %c0] : view<[%pblocks]x256x4xf16, %val_h_lay> -> vector<4xf16>")
                names[(cc, bcol, cs)] = f"{n}_r"
    return f"%vinfo{tag}", [names[k] for k in V_KEYS]


def emit_v_mma(e, vinfo, vnames):
    """The provider's V masking, operand assembly, P.V products and output
    update from raw V loads."""
    vr = dict(zip(V_KEYS, vnames))
    e(f"%vav0 = scalar.shrui {vinfo}, %i8 : i32")
    e("%vav = scalar.andi %vav0, %i15 : i32")
    e("%vav4 = vector.splat %vav : vector<4xi32>")
    e("%vavs4 = vector.shrui %vav4, %iota4i : vector<4xi32>")
    e("%vavb4 = vector.andi %vavs4, %one4i : vector<4xi32>")
    e("%vmask = vector.cmpi ne, %vavb4, %z4i : vector<4xi32> -> vector<4xi1>")
    for cc in range(2):
        for bcol in range(2):
            for cs in range(4):
                e(f"%vl_{cc}_{bcol}_{cs} = vector.select %vmask, {vr[(cc, bcol, cs)]}, %z4h : vector<4xf16>")
        chunks = []
        for k in range(8):
            j, bcol = row_of(k)
            els = []
            for cs in range(4):
                nm = f"ve_{cc}_{k}_{cs}"
                e(f"%{nm} = vector.extract %vl_{cc}_{bcol}_{cs}[{P[j]}] : vector<4xf16> -> f16")
                els.append(f"%{nm}")
            e(f"%vk_{cc}_{k} = vector.from_elements {', '.join(els)} : vector<4xf16>")
            chunks.append(f"%vk_{cc}_{k}")
        emit_concat(e, chunks, f"vv_{cc}", "f16")
        e(f"%vfrag_{cc} = vector.fragment<rhs> %vv_{cc} shape [%c32, %c32] : vector<32xf16>")
        e(f"%pvr_{cc} = vector.mma %pfrag, %vfrag_{cc}, %zacc : vector<32xf16>, vector<32xf16>, vector<32xf32>")
        e(f"%on_{cc} = vector.fmaf %to_{cc}, %alv, %pvr_{cc} : vector<32xf32>")


def emit_guarded_loads(e, cond, results, types, body, zeros):
    """results = scf.if cond { body() } else { zeros }: the loads of a step
    that may not exist (no descriptor is read past the window's last step)."""
    e(f"{', '.join(results)} = scf.if {cond} -> ({', '.join(types)}) {{")
    e.push()
    names = body()
    e(f"scf.yield {', '.join(names)} : {', '.join(types)}")
    e.pop()
    e("} else {")
    e(f"  scf.yield {', '.join(zeros)} : {', '.join(types)}")
    e("}")


def emit_steps_pipelined(e, opts, st_args, st_res, win_args, ctypes):
    """The step loop of a window with the variant's load issue points. Carried
    loads (pf_k: K of the step; pf_v: V and its descriptor word) enter the
    loop as extra iteration arguments, step 0's issued before the loop."""
    pf_k, pf_v, hoist_v = opts["pf_k"], opts["pf_v"], opts["hoist_v"]
    kt, vt = [KTYPE] * 16, [VTYPE] * 16 + ["i32"]
    args, inits, types, res = list(st_args), list(win_args), list(ctypes), list(st_res)
    if pf_k or pf_v:
        e(f"{ZK} = vector.splatf 0.0 : vector<4xbf16>")
        e("%has0 = index.cmp ult, %c0, %nsteps : index")
    if pf_k:
        k0 = [f"%k0_{i}" for i in range(16)]
        emit_guarded_loads(e, "%has0", k0, kt, lambda: emit_k_loads(e, "%c0", "f"), [ZK] * 16)
        args += [f"%kcar_{i}" for i in range(16)]
        inits += k0
        types += kt
        res += [f"%kfin_{i}" for i in range(16)]
    if pf_v:
        v0 = [f"%v0_{i}" for i in range(16)] + ["%v0_info"]
        emit_guarded_loads(e, "%has0", v0, vt, lambda: emit_v_loads(e, "%c0", "f")[1] + ["%vinfof"],
                           ["%z4h"] * 16 + ["%i0"])
        args += [f"%vcar_{i}" for i in range(16)] + ["%vcar_info"]
        inits += v0
        types += vt
        res += [f"%vfin_{i}" for i in range(16)] + ["%vfin_info"]
    e(f"{', '.join(res)} = scf.for %step = [%c0 to %nsteps step %c1]("
      + ", ".join(f"{a} = {b} : {t}" for a, b, t in zip(args, inits, types))
      + f") -> ({', '.join(types)}) {{")
    e.push()
    e("%sbase = index.mul %step, %c8 : index")
    e("%kb0 = index.add %sbase, %cp4 : index")
    e("%kb = index.assume %kb0 [range(%kb0, 0, 508)] : index")
    e("%info4 = vector.load %desc[%kb] : view<512xi32> -> vector<4xi32>")
    if pf_k or pf_v:
        e("%nx = index.add %step, %c1 : index")
        e("%has_nx = index.cmp ult, %nx, %nsteps : index")
        e("%sb_nx = index.mul %nx, %c8 : index")
    knames = [f"%kcar_{i}" for i in range(16)] if pf_k else emit_k_loads(e, "%sbase", "c")
    if pf_v:
        vinfo, vnames = "%vcar_info", [f"%vcar_{i}" for i in range(16)]
    elif hoist_v:
        vinfo, vnames = emit_v_loads(e, "%sbase", "h")
    acc = emit_k_mma(e, knames)
    extra = []
    if pf_k:
        kn = [f"%knx_{i}" for i in range(16)]
        emit_guarded_loads(e, "%has_nx", kn, kt, lambda: emit_k_loads(e, "%sb_nx", "n"), [ZK] * 16)
        extra += kn
    emit_exchange_softmax(e, acc)
    if not (pf_v or hoist_v):
        vinfo, vnames = emit_v_loads(e, "%sbase", "h")
    emit_v_mma(e, vinfo, vnames)
    if pf_v:
        vn = [f"%vnx_{i}" for i in range(16)] + ["%vnx_info"]
        emit_guarded_loads(e, "%has_nx", vn, vt, lambda: emit_v_loads(e, "%sb_nx", "n")[1] + ["%vinfon"],
                           ["%z4h"] * 16 + ["%i0"])
        extra += vn
    e("kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    outs = ["%on_0", "%on_1", "%nm0", "%nm1", "%nm2", "%nm3", "%nl0", "%nl1", "%nl2", "%nl3"] + extra
    e(f"scf.yield {', '.join(outs)} : {', '.join(types)}")
    e.pop()
    e("}")


def emit_epilogue(e):
    for j in range(4):
        e(f"%ls{j}_x1, %ls{j}_u1 = kernel.subgroup.shuffle<xor> %fl_{j}, %i1, %i32 : f32, i32, i32")
        e(f"%ls{j}_a = scalar.addf %fl_{j}, %ls{j}_x1 : f32")
        e(f"%ls{j}_x8, %ls{j}_u8 = kernel.subgroup.shuffle<xor> %ls{j}_a, %i8, %i32 : f32, i32, i32")
        e(f"%ls{j} = scalar.addf %ls{j}_a, %ls{j}_x8 : f32")
        e(f"%nz{j} = scalar.cmpf ogt, %ls{j}, %f0 : f32")
        e(f"%den{j} = scf.select %nz{j}, %ls{j}, %f1 : f32")
        e(f"%den4_{j} = vector.splat %den{j} : vector<4xf32>")
    e("scf.if %my_live {")
    e.push()
    for cc in range(2):
        e(f"%ec_{cc}_raw = index.add %sg2, %c{cc} : index")
        e(f"%ec_{cc} = index.mul %ec_{cc}_raw, %c32 : index")
        e(f"%ed_{cc} = index.add %ec_{cc}, %lc0 : index")
        for k in range(8):
            j, bcol = row_of(k)
            n = f"ep_{cc}_{k}"
            e(f"%{n}_o = vector.slice %fo_{cc}[{4 * k}] : vector<32xf32> -> vector<4xf32>")
            e(f"%{n}_n = vector.divf %{n}_o, %den4_{j} : vector<4xf32>")
            e(f"%{n}_d0 = index.add %ed_{cc}, %c{16 * bcol} : index")
            e(f"%{n}_d = index.assume %{n}_d0 [range(%{n}_d0, 0, 252)] : index")
            e(f"%{n}_g0 = index.add %{n}_d, %c256 : index")
            e(f"%{n}_g = index.assume %{n}_g0 [range(%{n}_g0, 256, 508)] : index")
            e(f"%{n}_gp = vector.load %gate_v[%my_tok, %qh_{j}, %{n}_g] : view<[%tokens]x[%cfg_heads]x512xbf16> -> vector<4xbf16>")
            e(f"%{n}_gf = vector.extf %{n}_gp : vector<4xbf16> to vector<4xf32>")
            e(f"%{n}_ng = vector.negf %{n}_gf : vector<4xf32>")
            e(f"%{n}_eg = vector.expf<afn> %{n}_ng : vector<4xf32>")
            e(f"%{n}_dv = vector.addf %one4, %{n}_eg : vector<4xf32>")
            e(f"%{n}_rb = vector.fptrunc %{n}_n : vector<4xf32> to vector<4xbf16>")
            e(f"%{n}_at = vector.extf %{n}_rb : vector<4xbf16> to vector<4xf32>")
            e(f"%{n}_gt = vector.divf %{n}_at, %{n}_dv : vector<4xf32>")
            e(f"%{n}_pk = vector.fptrunc %{n}_gt : vector<4xf32> to vector<4xbf16>")
            e(f"scf.if %hv_{j} {{")
            e(f"  vector.store %{n}_pk, %out_v[%my_tok, %qh_{j}, %{n}_d] : vector<4xbf16>, view<[%tokens]x[%cfg_heads]x256xbf16>")
            e("}")
    e.pop()
    e("}")


if __name__ == "__main__":
    variant = sys.argv[2] if len(sys.argv) > 2 else "base"
    emit(sys.argv[1], variant)
    if variant == "base":
        # The base output must be the current provider, byte for byte.
        here = pathlib.Path(__file__).resolve().parent
        ref = here / "kernel" / "qsa_attention_prefill_tensor_ops.loom"
        if ref.exists():
            assert pathlib.Path(sys.argv[1]).read_text() == ref.read_text(), \
                "base output differs from kernel/qsa_attention_prefill_tensor_ops.loom"
