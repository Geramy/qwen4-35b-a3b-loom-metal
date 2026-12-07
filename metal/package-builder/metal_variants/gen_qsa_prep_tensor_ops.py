#!/usr/bin/env python3
"""Generates the Metal tensor-op providers of the QSA attention-preparation
kernels (make_pkg_metal.py --metal-qnr-1x1 / --metal-index-tensor-ops /
--metal-kv-tensor-ops):

  kernel/qsa_fused_qkv_tensor_ops_1x1.loom   @qsa_fused_attn_q_norm_rope, 1x1
      SIMD-group tiling of the default-on 4x1 provider
      (qsa_fused_qkv_tensor_ops.loom); same family, priority, grid, stage
      size and epilogue text.
  kernel/qsa_index_matrix_tensor_ops.loom    @qsa_index_matrix (BF16 x BF16)
  kernel/qsa_kv_append_tensor_ops.loom       @qsa_fused_attn_k_append and
      @qsa_fused_attn_v_append (Q8_0 x BF16)

Every contraction is the register-form 1x1 pass of q8_matrix_tensor_ops.loom
(one 32x32 F32 accumulator per SIMD group, operands loaded straight from
device memory; operand layout and K permutation documented there).

usage: gen_qsa_prep_tensor_ops.py QWEN4_DIR
"""
import pathlib
import sys

Q = pathlib.Path(sys.argv[1])
K = Q / "metal_variants" / "kernel"
SHIPPED = Q / "pkg" / "program" / "kernel"
qnr4 = (K / "qsa_fused_qkv_tensor_ops.loom").read_text()
q8 = (K / "q8_matrix_tensor_ops.loom").read_text().split("\n")
fqkv = (SHIPPED / "qsa_fused_qkv.loom").read_text()

MMA_REQ = ("requires [#target.matrix.mma<m = 32, n = 32, k = 32, lhs = bf16, rhs = bf16, "
           "accumulator = f32>] priority(40)")


def block(lines, start_pat):
    i = next(n for n, l in enumerate(lines) if l.startswith(start_pat))
    j = next(n for n in range(i, len(lines)) if lines[n] == "}")
    return lines[i:j + 1]


def between(text, start, end, start_at=0):
    i = text.index(start, start_at)
    j = text.index(end, i + len(start))
    return text[i + len(start):j]


def q8_pass(name, addrs):
    t = "\n".join(block(q8, "func.def inline @tensor_ops_q8_pass("))
    t = t.replace("@tensor_ops_q8_pass(", f"@{name}(").replace("@tensor_ops_q8_addrs(", f"@{addrs}(")
    assert "@tensor_ops_" not in t
    return t


def q8_addrs(name):
    t = "\n".join(block(q8, "func.def inline @tensor_ops_q8_addrs("))
    return t.replace("@tensor_ops_q8_addrs(", f"@{name}(")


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
  %lc0 = index.madd %col_half, %c8, %c0_lo : index"""


def consts(names):
    return "\n".join(f"  %{n} = index.constant {int(n.lstrip('ck'))} : index" for n in names)


def stage_fn(name, elem, via_bf16):
    """Rounds one 32x32 tile (vector<4x8xf32>, element 8b+e at row
    r0 + 8(e/4) + 16(b/2), column lc0 + e%4 + 16(b%2)) into the 32x264 slab at
    columns w_chan..w_chan+31. BF16 slab: one BF16 rounding. F16 slab: the
    shipped V path, F32 -> BF16 -> F32 -> F16."""
    out = [f"func.def inline @{name}(%res: vector<4x8xf32>, %w_chan: index, %stage: buffer) {{",
           "  %origin = index.constant 0 : offset",
           consts(["c2", "c4", "c8", "c16", "k0", "k1", "k2", "k3", "k8", "k16", "k24"]),
           LANE,
           f"  %q_lds = buffer.view %stage[%origin] : buffer -> view<32x264x{elem}>",
           "  %w_lc = index.add %w_chan, %lc0 : index"]
    for b in range(4):
        out.append(f"  %r_{b} = vector.extract %res[%k{b}] : vector<4x8xf32> -> vector<8xf32>")
        for h in range(2):
            s = f"{b}_{h}"
            out.append(f"  %v_{s} = vector.slice %r_{b}[{4 * h}] : vector<8xf32> -> vector<4xf32>")
            if via_bf16:
                out.append(f"  %b_{s} = vector.fptrunc %v_{s} : vector<4xf32> to vector<4xbf16>")
                out.append(f"  %f_{s} = vector.extf %b_{s} : vector<4xbf16> to vector<4xf32>")
                out.append(f"  %o_{s} = vector.fptrunc %f_{s} : vector<4xf32> to vector<4xf16>")
            else:
                out.append(f"  %o_{s} = vector.fptrunc %v_{s} : vector<4xf32> to vector<4xbf16>")
            out.append(f"  %row_{s} = index.add %r0, %k{16 * (b // 2) + 8 * h} : index")
            out.append(f"  %col_{s} = index.add %w_lc, %k{16 * (b % 2)} : index")
            out.append(f"  vector.store %o_{s}, %q_lds[%row_{s}, %col_{s}] : vector<4x{elem}>, view<32x264x{elem}>")
    out += ["  func.return", "}"]
    return "\n".join(out)


def tile_store_fn(name, width_decl, view_cols, last_group, col_guard):
    """Stores one 32x32 tile as BF16 at rows row0.., columns col0.. of a
    row-major [end x cols] output; rows at or beyond end (and, with
    col_guard, four-column groups past the width) are not written."""
    out = [f"func.def inline @{name}(%res: vector<4x8xf32>, %row0: index, %col0: index, %end: index{width_decl}, %output: buffer) {{",
           "  %origin = index.constant 0 : offset",
           consts(["c1", "c2", "c4", "c8", "c16", "k0", "k1", "k2", "k3", "k8", "k16", "k24"]),
           LANE,
           f"  %o_view = buffer.view %output[%origin] : buffer -> view<[%end]x{view_cols}xbf16>",
           "  %last_row = index.sub %end, %c1 : index",
           f"  %last_group = {last_group}",
           "  %t_lc = index.add %row0, %r0 : index",
           "  %n_lc = index.add %col0, %lc0 : index"]
    for b in range(4):
        out.append(f"  %r_{b} = vector.extract %res[%k{b}] : vector<4x8xf32> -> vector<8xf32>")
        for h in range(2):
            s = f"{b}_{h}"
            out.append(f"  %t_{s} = index.add %t_lc, %k{16 * (b // 2) + 8 * h} : index")
            out.append(f"  %n_{s} = index.add %n_lc, %k{16 * (b % 2)} : index")
            out.append(f"  %tl_{s} = index.cmp ult, %t_{s}, %end : index")
            if col_guard:
                out.append(f"  %ne_{s} = index.add %n_{s}, %c4 : index")
                out.append(f"  %nl_{s} = index.cmp ule, %ne_{s}, %outputs : index")
                out.append(f"  %live_{s} = scalar.andi %tl_{s}, %nl_{s} : i1")
                out.append(f"  scf.if %live_{s} {{")
            else:
                out.append(f"  scf.if %tl_{s} {{")
            out.append(f"    %v_{s} = vector.slice %r_{b}[{4 * h}] : vector<8xf32> -> vector<4xf32>")
            out.append(f"    %o_{s} = vector.fptrunc %v_{s} : vector<4xf32> to vector<4xbf16>")
            out.append(f"    %ckt_{s} = index.assume %t_{s} [ge(%t_{s}, 0), le(%t_{s}, %last_row)] : index")
            out.append(f"    %ckn_{s} = index.assume %n_{s} [ge(%n_{s}, 0), le(%n_{s}, %last_group)] : index")
            out.append(f"    vector.store %o_{s}, %o_view[%ckt_{s}, %ckn_{s}] : vector<4xbf16>, view<[%end]x{view_cols}xbf16>")
            out.append("  }")
    out += ["  func.return", "}"]
    return "\n".join(out)


# ---------------------------------------------------------------------------
# 1. @qsa_fused_attn_q_norm_rope, 1x1.
def gen_qnr():
    lines = qnr4.split("\n")
    decl_start = next(n for n, l in enumerate(lines) if l.startswith("config.decl"))
    first_def = next(n for n, l in enumerate(lines) if l.startswith("// Q8_0 scale and code offsets"))
    head = """// Metal neural-accelerator body of the fused N=8192 Q8_0 prefill projection
// @qsa_fused_attn_q_norm_rope (qsa_fused_qkv.loom), 1x1 SIMD-group tiling.
// Same family, requirement, priority, grid, 256 threads, arguments, 16,896 B
// workgroup slab, barriers and RMSNorm-256 + RoPE-64 epilogue text as
// qsa_fused_qkv_tensor_ops.loom (the 4x1 provider); only the contraction
// tiling differs. Per 32-token slab of a 128x256 panel, SIMD group w owns the
// one 32x32 tile at channels 32w..32w+31 (the 1x1 pass of
// q8_matrix_tensor_ops.loom: per K block one 32x32x32 BF16 tensor operation
// from zero, F16 scale applied outside in F32 by fmaf, blocks ascending), the
// same per-element operation chain as the 4x1 pass, so every output is
// bitwise the 4x1 provider's. Slabs wholly at or beyond the live count are
// skipped; they publish nothing in either provider."""
    out = head.split("\n") + [""] + lines[decl_start:first_def]
    out += lines[first_def:first_def + 2]
    out += block(lines, "func.def inline @qsa_tops_q8_addrs(")
    out.append("")
    out.append("// One 32x32 tile of C = X * W^T: the 1x1 pass of q8_matrix_tensor_ops.loom.")
    out += q8_pass("qsa_tops1_q8_pass", "qsa_tops_q8_addrs").split("\n")
    out.append("")
    out += stage_fn("qsa_tops1_stage", "bf16", False).split("\n")
    out.append("")
    out += tile_store_fn("qsa_tops1_gate", "", "8192", "index.constant 8188 : index", False).split("\n")
    out.append("")
    prov = "\n".join(block(lines, "template.def<@flash_next.qsa_q_norm_rope_body>"))
    prov = prov.replace("@qsa_q_norm_rope_tensor_ops(", "@qsa_q_norm_rope_tensor_ops_1x1(")
    cut = prov.index("  scf.for %panel = [%worker to %panels step %workers] {")
    pro = prov[:cut]
    epi = between(prov, "      %slab_base_0 = index.add %first, %slab_0 : index\n",
                  "      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
                  "      func.call @qsa_tops_qsa_stage_1(")
    assert "%slab_base_0" in epi and "stage_" not in epi
    epi = epi.replace("%slab_base_0", "%row0")
    epi = "\n".join("    " + l if l else l for l in epi.split("\n"))
    body = f"""  scf.for %panel = [%worker to %panels step %workers] {{
    %batch, %group = func.call @qsa_fqkv_swizzle_panel(%panel, %row_tiles, %c32, %c4) : (index, index, index, index) -> (index, index)
    %first = index.mul %batch, %c128 : index
    %cbase = index.mul %group, %c256 : index
    %col0 = index.add %cbase, %w_chan : index
    %grp_rem = index.rem %group, %c2 : index
    %is_q = index.cmp eq, %grp_rem, %c0 : index
    scf.for %slab = [%c0 to %c4 step %c1] {{
      %row0 = index.madd %slab, %c32, %first : index
      %slab_live = index.cmp ult, %row0, %end : index
      scf.if %slab_live {{
        %res = func.call @qsa_tops1_q8_pass(%inputs, %outputs, %end, %row0, %col0, %split_scales, %row_bytes, %input, %weight) : (index, index, index, index, index, i1, offset, buffer, buffer) -> (vector<4x8xf32>)
        scf.if %is_q {{
          %head_raw = index.div %group, %c2 : index
          %head = index.assume %head_raw [range(%head_raw, 0, 15)] : index
          func.call @qsa_tops1_stage(%res, %w_chan, %stage) : (vector<4x8xf32>, index, buffer) -> ()
          kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
{epi}          kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
        }} else {{
          func.call @qsa_tops1_gate(%res, %row0, %col0, %end, %gate_out) : (vector<4x8xf32>, index, index, index, buffer) -> ()
        }}
      }}
    }}
  }}
  template.return
}}"""
    out += (pro + body).split("\n")
    out.append("")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# 2. @qsa_index_matrix (BF16 weights).
def bf16_pass():
    """1x1 pass for BF16 weights [outputs x 2048]; the shipped split-K=8
    structure: eight 256-wide K slices, each a chain of eight 32x32x32
    tensor operations from zero, summed into the result in ascending order."""
    o = ["func.def inline @qsa_imx_pass(%end: index, %outputs: index, %row0: index, %col0: index, %input: buffer, %weight: buffer) -> (vector<4x8xf32>) {",
         "  %origin = index.constant 0 : offset",
         consts(["c0", "c1", "c2", "c3", "c4", "c8", "c12", "c16", "c17", "c18", "c19", "c24", "c32"]),
         LANE,
         "  %ka_lo = index.mul %col_half, %c2 : index",
         "  %ka = index.madd %col_pair, %c16, %ka_lo : index",
         "  %r0x4 = index.mul %r0, %c4 : index",
         "  %last_out = index.sub %outputs, %c1 : index",
         "  %last_row = index.sub %end, %c1 : index",
         "  %x_view = buffer.view %input[%origin] : buffer -> view<[%end]x2048xbf16>",
         "  %w_view = buffer.view %weight[%origin] : buffer -> view<[%outputs]x2048xbf16>",
         "  %z32 = vector.splatf 0.0 : vector<32xf32>",
         "  %zero_frag = vector.fragment<init> %z32 shape [%c32, %c32] : vector<32xf32>"]
    for j in range(4):
        o.append(f"  %tok_{j}_b = index.add %row0, %c{8 * j} : index")
        o.append(f"  %tok_{j}_r = index.add %tok_{j}_b, %r0 : index")
        o.append(f"  %tok_{j}_m = index.min %tok_{j}_r, %last_row : index")
        o.append(f"  %tok_{j} = index.assume %tok_{j}_m [ge(%tok_{j}_m, 0), lt(%tok_{j}_m, %end)] : index")
    for b2 in range(2):
        for e in range(4):
            off = 16 * b2 + e
            o.append(f"  %ch_{b2}_{e}_b = index.add %col0, %c{off} : index")
            o.append(f"  %ch_{b2}_{e}_r = index.add %ch_{b2}_{e}_b, %lc0 : index")
            o.append(f"  %ch_{b2}_{e}_m = index.min %ch_{b2}_{e}_r, %last_out : index")
            o.append(f"  %ch_{b2}_{e} = index.assume %ch_{b2}_{e}_m [ge(%ch_{b2}_{e}_m, 0), lt(%ch_{b2}_{e}_m, %outputs)] : index")
    o.append("  %total = scf.for %slice = [%c0 to %c8 step %c1](%outer = %z32 : vector<32xf32>) -> (vector<32xf32>) {")
    o.append("    %sbase = index.mul %slice, %c8 : index")
    o.append("    %ssum = scf.for %bi = [%c0 to %c8 step %c1](%acc = %zero_frag : vector<32xf32>) -> (vector<32xf32>) {")
    o.append("      %blk = index.add %sbase, %bi : index")
    o.append("      %kblk = index.mul %blk, %c32 : index")
    o.append("      %ka_blk = index.add %kblk, %ka : index")
    o.append("      %kw = index.add %kblk, %r0x4 : index")
    for b2 in range(2):
        for e in range(4):
            s = f"{b2}_{e}"
            o.append(f"      %wl_{s} = vector.load %w_view[%ch_{s}, %kw] : view<[%outputs]x2048xbf16> -> vector<4xbf16>")
            for q in range(4):
                o.append(f"      %cb_{s}_{q} = vector.extract %wl_{s}[%c{q}] : vector<4xbf16> -> bf16")
    # rhs element 8b+e: channel lc0 + e%4 + 16(b%2), K run index (b/2) + 2(e/4)
    groups = [(0, 0), (0, 2), (1, 0), (1, 2), (0, 1), (0, 3), (1, 1), (1, 3)]
    for g, (b2, q) in enumerate(groups):
        o.append(f"      %wg_{g} = vector.from_elements %cb_{b2}_0_{q}, %cb_{b2}_1_{q}, %cb_{b2}_2_{q}, %cb_{b2}_3_{q} : vector<4xbf16>")
    for i in range(4):
        o.append(f"      %w_c8_{i} = vector.concat<0> %wg_{2 * i}, %wg_{2 * i + 1} : vector<4xbf16>, vector<4xbf16> -> vector<8xbf16>")
    o.append("      %w_c16_0 = vector.concat<0> %w_c8_0, %w_c8_1 : vector<8xbf16>, vector<8xbf16> -> vector<16xbf16>")
    o.append("      %w_c16_1 = vector.concat<0> %w_c8_2, %w_c8_3 : vector<8xbf16>, vector<8xbf16> -> vector<16xbf16>")
    o.append("      %w_c32 = vector.concat<0> %w_c16_0, %w_c16_1 : vector<16xbf16>, vector<16xbf16> -> vector<32xbf16>")
    o.append("      %rhs = vector.fragment<rhs> %w_c32 shape [%c32, %c32] : vector<32xbf16>")
    # lhs: exactly the q8 pass's operand assembly
    for j in range(4):
        for m in range(4):
            s = f"{j}_{m}"
            o.append(f"      %xk_{s} = index.add %ka_blk, %c{4 * m} : index")
            o.append(f"      %xp_{s} = vector.load %x_view[%tok_{j}, %xk_{s}] : view<[%end]x2048xbf16> -> vector<2xbf16>")
            o.append(f"      %xe_{s}_0 = vector.extract %xp_{s}[%c0] : vector<2xbf16> -> bf16")
            o.append(f"      %xe_{s}_1 = vector.extract %xp_{s}[%c1] : vector<2xbf16> -> bf16")
    agroups = [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (3, 0), (2, 1), (3, 1)]
    for g, (j, p) in enumerate(agroups):
        o.append(f"      %ag_{g} = vector.from_elements %xe_{j}_0_{p}, %xe_{j}_1_{p}, %xe_{j}_2_{p}, %xe_{j}_3_{p} : vector<4xbf16>")
    for i in range(4):
        o.append(f"      %a_c8_{i} = vector.concat<0> %ag_{2 * i}, %ag_{2 * i + 1} : vector<4xbf16>, vector<4xbf16> -> vector<8xbf16>")
    o.append("      %a_c16_0 = vector.concat<0> %a_c8_0, %a_c8_1 : vector<8xbf16>, vector<8xbf16> -> vector<16xbf16>")
    o.append("      %a_c16_1 = vector.concat<0> %a_c8_2, %a_c8_3 : vector<8xbf16>, vector<8xbf16> -> vector<16xbf16>")
    o.append("      %a_c32 = vector.concat<0> %a_c16_0, %a_c16_1 : vector<16xbf16>, vector<16xbf16> -> vector<32xbf16>")
    o.append("      %lhs = vector.fragment<lhs> %a_c32 shape [%c32, %c32] : vector<32xbf16>")
    o.append("      %next = vector.mma %lhs, %rhs, %acc : vector<32xbf16>, vector<32xbf16>, vector<32xf32>")
    o.append("      scf.yield %next : vector<32xf32>")
    o.append("    }")
    o.append("    %sum = vector.addf %outer, %ssum : vector<32xf32>")
    o.append("    scf.yield %sum : vector<32xf32>")
    o.append("  }")
    o.append("  %init4 = vector.splatf 0.0 : vector<4x8xf32>")
    prev = "%init4"
    for b in range(4):
        o.append(f"  %ps_{b} = vector.slice %total[{8 * b}] : vector<32xf32> -> vector<8xf32>")
        o.append(f"  %pr_{b} = vector.insert %ps_{b} into {prev}[%c{b}] : vector<8xf32>, vector<4x8xf32>")
        prev = f"%pr_{b}"
    o.append(f"  func.return {prev} : vector<4x8xf32>")
    o.append("}")
    return "\n".join(o)


IMX_PARAMS = ("%capacity: index, %end: index, %outputs: index, %input_arg: buffer, "
              "%weight_arg: buffer, %output_arg: buffer")


def gen_index():
    sw = between((SHIPPED / "qsa_indexer.loom").read_text(),
                 "  %c4096_sw = index.constant 4096 : index\n", "  %first = index.mul %batch, %tile : index\n")
    assert "%group, %batch = scf.if %use_sw" in sw
    head = f"""// Metal neural-accelerator body of the BF16 indexer / PLE projection
// @qsa_index_matrix (qsa_indexer.loom): out[t, c] = bf16(sum_k x[t, k] * w[c, k]),
// K = 2048, widths 128..8192 (128 / 512 indexer keys / queries, 2048 / 8192
// PLE value / key). The kernel's launch region applies
// @flash_next.qsa_index_matrix_body; the default provider is the shipped body
// (@qsa_bf16_matrix, 16x16x16 products on simdgroup_matrix). This provider is
// chosen where the target lowers the 32x32x32 BF16 tensor operation.
//
// Same grid (ceil(width/128) x ceil(count/128) workgroups of 256 threads),
// same strip swizzle for widths >= 4096, same 128x128 workgroup tile, no
// workgroup memory. The 8 SIMD groups are 4 (rows) x 2 (columns); each runs
// two 1x1 passes (columns +0 and +64), operands loaded straight from device
// memory (operand layout and K permutation of q8_matrix_tensor_ops.loom).
// Summation keeps the shipped split-K=8 structure: eight 256-wide K slices,
// each a chain of eight 32x32x32 operations from zero, added to the result in
// ascending slice order (qsa_indexer.loom:121-124); only the summation inside
// one slice (hardware tensor-op accumulation instead of sixteen 16x16x16
// steps) differs. Rows at or beyond the live count and columns at or beyond
// the width are never written."""
    o = head.split("\n") + ["",
         f"template.decl @flash_next.qsa_index_matrix_body({IMX_PARAMS})", ""]
    o += bf16_pass().split("\n") + [""]
    o += tile_store_fn("qsa_imx_store", ", %outputs: index", "[%outputs]",
                       "index.sub %outputs, %c4 : index", True).split("\n") + [""]
    o.append(f"template.def<@flash_next.qsa_index_matrix_body> device {MMA_REQ} @qsa_index_matrix_tensor_ops({IMX_PARAMS}) {{")
    o += ["  %input, %weight, %output = buffer.assume.noalias %input_arg, %weight_arg, %output_arg : buffer, buffer, buffer",
          "  %width = index.assume %outputs [range(%outputs, 128, 8192), multiple_of(%outputs, 4)] : index",
          consts(["c0", "c1", "c2", "c4", "c32", "c64"]),
          "  %tile = index.constant 128 : index",
          "  %wg_x = kernel.workgroup.id<x> : index",
          "  %wg_y = kernel.workgroup.id<y> : index",
          "  %c4096_sw = index.constant 4096 : index"]
    o += sw.replace("%outputs", "%width").rstrip("\n").split("\n")
    o += ["  %first = index.mul %batch, %tile : index",
          "  %active = index.cmp ult, %first, %end : index",
          "  scf.if %active {",
          "    %wave0 = kernel.subgroup.id : index",
          "    %wave = index.assume %wave0 [range(%wave0, 0, 7)] : index",
          "    %sg_row = index.rem %wave, %c4 : index",
          "    %sg_col = index.div %wave, %c4 : index",
          "    %row0 = index.madd %sg_row, %c32, %first : index",
          "    %row_live = index.cmp ult, %row0, %end : index",
          "    scf.if %row_live {",
          "      %channel_base = index.mul %group, %tile : index",
          "      %sg_col_off = index.mul %sg_col, %c32 : index",
          "      %col_base = index.add %channel_base, %sg_col_off : index",
          "      scf.for %pass = [%c0 to %c2 step %c1] {",
          "        %col0 = index.madd %pass, %c64, %col_base : index",
          "        %col_live = index.cmp ult, %col0, %width : index",
          "        scf.if %col_live {",
          "          %res = func.call @qsa_imx_pass(%end, %width, %row0, %col0, %input, %weight) : (index, index, index, index, buffer, buffer) -> (vector<4x8xf32>)",
          "          func.call @qsa_imx_store(%res, %row0, %col0, %end, %width, %output) : (vector<4x8xf32>, index, index, index, index, buffer) -> ()",
          "        }",
          "      }",
          "    }",
          "  }",
          "  template.return",
          "}", ""]
    return "\n".join(o)


# ---------------------------------------------------------------------------
# 3. @qsa_fused_attn_k_append / @qsa_fused_attn_v_append.
K_PARAMS = ("%key_origin: offset, %span_arg: buffer, %mapping_arg: buffer, %rows_arg: buffer, "
            "%input_arg: buffer, %k_weight_arg: buffer, %k_norm_arg: buffer, %arena_arg: buffer")
V_PARAMS = ("%value_origin: offset, %span_arg: buffer, %mapping_arg: buffer, %rows_arg: buffer, "
            "%input_arg: buffer, %v_weight_arg: buffer, %arena_arg: buffer")


def kv_provider(kind):
    name = "k_append" if kind == "k" else "v_append"
    start = fqkv.index(f"@qsa_fused_attn_{name}(")
    launch = fqkv.index("} launch(", start)
    body_start = fqkv.index("{\n", launch) + 2
    panel = fqkv.index("  scf.for %panel = [%worker to %panels step %workers] {", body_start)
    pro = fqkv[body_start:panel]
    elem = "bf16" if kind == "k" else "f16"
    assert pro.count(f"view<16x264x{elem}>") == 1 and pro.count("%stage_b = index.constant 10240 : offset") == 1
    pro = pro.replace(f"view<16x264x{elem}>", f"view<32x264x{elem}>")
    pro = pro.replace("%stage_b = index.constant 10240 : offset", "%stage_b = index.constant 16896 : offset")
    seg_start = "      %rf_tok_base = index.madd %rf, %c16, %first : index\n"
    seg_end = "      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n    }\n  }\n  kernel.return\n}"
    epi = between(fqkv, seg_start, seg_end, panel)
    epi = epi.replace("%rf_tok_base", "%row0").replace(f"view<16x264x{elem}>", f"view<32x264x{elem}>")
    if kind == "k":
        old = "      scf.for %ph = [%c0 to %c2 step %c1] unroll {\n        %tl = index.madd %wave, %c2, %ph : index\n"
        assert epi.count(old) == 1
        epi = epi.replace(old, old.replace("%c2 step", "%c4 step").replace("%wave, %c2,", "%wave, %c4,"))
    else:
        for old, new, n in (
                ("      // 8 waves handle 4 4-token groups (2 waves per 4-token group -> each wave handles 128 channels = 4 iters x 32 lanes!)\n",
                 "      // 8 waves handle the slab's 8 four-token groups: one wave per group, 256 channels = 8 iters x 32 lanes.\n", 1),
                ("      %grp4 = index.div %wave, %c2 : index\n", "      %grp4 = index.add %wave, %c0 : index\n", 1),
                ("      %w_half = index.rem %wave, %c2 : index\n      %ch_half = index.mul %w_half, %c128 : index\n",
                 "      %ch_half = index.add %c0, %c0 : index\n", 1),
                ("scf.for %ci = [%c0 to %c4 step %c1] unroll", "scf.for %ci = [%c0 to %c8 step %c1] unroll", 2)):
            assert epi.count(old) == n, old
            epi = epi.replace(old, new)
    epi = "\n".join("    " + l if l else l for l in epi.split("\n"))
    weight = "%k_weight" if kind == "k" else "%v_weight"
    stage = "qsa_kvt_stage_k" if kind == "k" else "qsa_kvt_stage_v"
    params = K_PARAMS if kind == "k" else V_PARAMS
    note = ("RMSNorm-256 + RoPE-64 + paged K store, one SIMD group per token" if kind == "k" else
            "F16 paged V store, one SIMD group per aligned four-token group")
    o = [f"// 1x1 tensor-op body of @qsa_fused_attn_{name}: per 32-token slab of a",
         "// 128-token x 256-channel (one KV head) panel, SIMD group w contracts the",
         "// 32x32 tile at channels 32w.., stages it, and the shipped epilogue text",
         f"// ({note}) runs on the slab.",
         f"template.def<@flash_next.qsa_{name}_body> device {MMA_REQ} @qsa_{name}_tensor_ops({params}) {{"]
    o += pro.rstrip("\n").split("\n")
    o += ["  scf.for %panel = [%worker to %panels step %workers] {",
          "    %head_raw = index.rem %panel, %c2 : index",
          "    %batch = index.div %panel, %c2 : index",
          "    %head = index.assume %head_raw [range(%head_raw, 0, 1)] : index",
          "    %first = index.mul %batch, %c128 : index",
          "    %cbase = index.mul %head, %c256 : index",
          "    %col0 = index.add %cbase, %w_chan : index",
          "    scf.for %slab = [%c0 to %c4 step %c1] {",
          "      %row0 = index.madd %slab, %c32, %first : index",
          "      %slab_live = index.cmp ult, %row0, %end : index",
          "      scf.if %slab_live {",
          f"        %res = func.call @qsa_kvt_q8_pass(%c2048, %c512, %end, %row0, %col0, %split_scales, %row_bytes, %input, {weight}) : (index, index, index, index, index, i1, offset, buffer, buffer) -> (vector<4x8xf32>)",
          f"        func.call @{stage}(%res, %w_chan, %stage) : (vector<4x8xf32>, index, buffer) -> ()",
          "        kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)"]
    o += epi.rstrip("\n").split("\n")
    o += ["        kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)",
          "      }",
          "    }",
          "  }",
          "  template.return",
          "}", ""]
    return "\n".join(o)


def gen_kv():
    head = """// Metal neural-accelerator bodies of the fused N=512 Q8_0 prefill
// projections @qsa_fused_attn_k_append and @qsa_fused_attn_v_append
// (qsa_fused_qkv.loom). Each kernel's launch region applies its body family
// (@flash_next.qsa_k_append_body / @flash_next.qsa_v_append_body); the default
// provider is the shipped body (16x16x16 products on simdgroup_matrix). These
// providers are chosen where the target lowers the 32x32x32 BF16 tensor
// operation.
//
// Same grid (workers over ceil(count/128) x 2 panels), 256 threads, arguments
// and epilogue text as the shipped bodies; the stage grows from 16 to 32
// token rows (16,896 B). The contraction is the 1x1 pass of
// q8_matrix_tensor_ops.loom: per K block one 32x32x32 BF16 tensor operation
// from zero, F16 scale applied outside in F32 by fmaf, blocks ascending. The
// shipped body sums each block as two chained 16x16x16 products; only that
// in-block summation differs. Each raw projection is rounded to BF16 once
// (K, and V before its F16 rounding), as in the shipped body."""
    o = head.split("\n") + [""]
    o += ["config.decl @flash_next.token_count : %value: index where [range(%value, 1, 32768)]",
          "config.decl @flash_next.pool_capacity : %value: index where [range(%value, 64, 2147483584), multiple_of(%value, 64)]",
          "config.decl @flash_next.kv_heads : %value: index where [range(%value, 1, 32)]",
          "",
          "func.decl pure @flash_next_token_workers(%capacity: index, %groups_per_token: index, %units: index) -> (index)",
          "func.decl @flash_next_token_rotary(%mapping: buffer, %token: index) -> (index)",
          "func.decl @flash_next_token_binding(%mapping: buffer, %token: index) -> (index, index, index, index)",
          "func.decl @flash_next_physical_token(%rows: buffer, %row: index, %position: index) -> (index)",
          "func.decl @flash_next_cache_origin(%rows: buffer, %row: index, %plane_origin: offset) -> (offset)",
          "func.decl @qsa_rotary_coefficients(%position: index, %pair: index) -> (bf16, bf16)",
          "",
          f"template.decl @flash_next.qsa_k_append_body({K_PARAMS})",
          f"template.decl @flash_next.qsa_v_append_body({V_PARAMS})",
          "",
          "// Q8_0 scale and code offsets (q8_matrix_tensor_ops.loom @tensor_ops_q8_addrs)."]
    o += q8_addrs("qsa_kvt_q8_addrs").split("\n") + [""]
    o.append("// One 32x32 tile of C = X * W^T: the 1x1 pass of q8_matrix_tensor_ops.loom.")
    o += q8_pass("qsa_kvt_q8_pass", "qsa_kvt_q8_addrs").split("\n") + [""]
    o += stage_fn("qsa_kvt_stage_k", "bf16", False).split("\n") + [""]
    o += stage_fn("qsa_kvt_stage_v", "f16", True).split("\n") + [""]
    o += kv_provider("k").split("\n") + [""]
    o += kv_provider("v").split("\n")
    return "\n".join(o)


for rel, text in (("qsa_fused_qkv_tensor_ops_1x1.loom", gen_qnr()),
                  ("qsa_index_matrix_tensor_ops.loom", gen_index()),
                  ("qsa_kv_append_tensor_ops.loom", gen_kv())):
    (K / rel).write_text(text)
    print("wrote", K / rel, text.count("\n") + 1, "lines")
