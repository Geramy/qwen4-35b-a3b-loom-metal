#!/usr/bin/env python3
"""Generates metal_variants/kernel/route_tops.loom: neural-accelerator bodies of
the prefill router and the GDN beta/alpha projection (make_pkg_metal.py
--metal-route-tops / --metal-ba-tops, metal_route_tops.py).

  @q4_route_matrix_tops, @q4_route_matrix_tops_w64
      launch contract of @q4_route_matrix_ks4: logits = X (BF16) * W^T (BF16)
      [M x 256], gate = sigmoid(X * w_shared) [M].
  @gdn_beta_alpha_q8_tops, @gdn_beta_alpha_q8_tops_w256
      launch contract of @gdn_beta_alpha_q8: beta/alpha = X (BF16) * W^T (Q8_0).

Contractions (reused): the 1x1 BF16 pass of @qsa_index_matrix
(gen_qsa_prep_tensor_ops.bf16_pass) and the Q8_0 pass of
q8_matrix_tensor_ops.loom. One 32x32 F32 tile per SIMD group, operands loaded
straight from device memory, no workgroup memory, no barrier.
  Router: eight 256-wide K slices, each eight 32x32x32 tensor operations from
  zero, slice sums added in ascending order (the split-K of the shipped router).
  Beta/alpha: one tensor operation from zero per Q8_0 block, scaled by the F16
  scale in F32 (fmaf), blocks ascending.
Inputs are exact (router weights are BF16-exact in the GGUF); sums are F32.

Shared gate (257th column): the SIMD group of expert tile 0 multiplies the X
values it already holds by the shared weight (F32 fma) and combines the four
lanes of a row with two shuffles; no extra tile, workgroup or X read.

A row's result depends on its values and its index modulo 32 only; rows past
the live count read a live row and are never stored.

Reuse (agent-driven-kernel-development.md:108-140), M = live tokens, K = 2048:
  router N = 256: workgroup 128 x 64 (4 x 2 SIMD groups; w64: 32 x 64),
  grid (4, ceil(M/128)), x = expert tile, so adjacent workgroup IDs read the
  same X panel (512 KiB; w64 128 KiB); X 16 MiB at M = 4096 is the large
  operand, W is 1 MiB (2 MiB span) and small enough to stay cached.
  beta/alpha N = 64: workgroup 32 x 64 (2 SIMD groups; w256: 128 x 64), grid
  (1, ceil(M/32)); every X row is read by one workgroup, W is 139 KiB.

usage: gen_route_tops.py QWEN4_DIR
"""
import pathlib
import re
import sys

Q = pathlib.Path(sys.argv[1])
K = Q / "metal_variants" / "kernel"
src = (Q / "metal_variants" / "gen_qsa_prep_tensor_ops.py").read_text()
src = src[:src.index("for rel, text in ((")]
g = {"__name__": "gen_qsa_prep"}
exec(compile(src, "gen_qsa_prep_tensor_ops.py", "exec"), g)
consts, LANE = g["consts"], g["LANE"]


def sub1(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old, new)


def route_pass(gate):
    t = g["bf16_pass"]()
    t = t.replace("view<[%outputs]x2048xbf16>", "view<[%outputs]x4096xbf16>")
    t = sub1(t, "@qsa_imx_pass(", "@route_tops_pass_gate(" if gate else "@route_tops_pass(")
    if not gate:
        return t
    t = sub1(t, "%weight: buffer) -> (vector<4x8xf32>) {",
             "%weight: buffer, %shared: buffer) -> (vector<4x8xf32>, vector<4xf32>) {")
    t = sub1(t, "  %z32 = vector.splatf 0.0 : vector<32xf32>",
             "  %s_view = buffer.view %shared[%origin] : buffer -> view<2048xbf16>\n"
             "  %z4 = vector.splatf 0.0 : vector<4xf32>\n"
             "  %z32 = vector.splatf 0.0 : vector<32xf32>")
    t = sub1(t, "%total = scf.for %slice = [%c0 to %c8 step %c1](%outer = %z32 : vector<32xf32>) -> (vector<32xf32>) {",
             "%total, %gsum = scf.for %slice = [%c0 to %c8 step %c1](%outer = %z32 : vector<32xf32>, %gouter = %z4 : vector<4xf32>) -> (vector<32xf32>, vector<4xf32>) {")
    t = sub1(t, "%ssum = scf.for %bi = [%c0 to %c8 step %c1](%acc = %zero_frag : vector<32xf32>) -> (vector<32xf32>) {",
             "%ssum, %gssum = scf.for %bi = [%c0 to %c8 step %c1](%acc = %zero_frag : vector<32xf32>, %gacc0 = %z4 : vector<4xf32>) -> (vector<32xf32>, vector<4xf32>) {")
    o, n = [], 0
    for m in range(4):
        o.append(f"      %sp_{m} = vector.load %s_view[%xk_0_{m}] : view<2048xbf16> -> vector<2xbf16>")
        for p in range(2):
            o.append(f"      %se_{m}_{p} = vector.extract %sp_{m}[%c{p}] : vector<2xbf16> -> bf16")
            o.append(f"      %sf_{m}_{p} = scalar.extf %se_{m}_{p} : bf16 to f32")
            o.append(f"      %sv_{m}_{p} = vector.splat %sf_{m}_{p} : vector<4xf32>")
            o.append(f"      %xr_{m}_{p} = vector.from_elements "
                     + ", ".join(f"%xe_{j}_{m}_{p}" for j in range(4)) + " : vector<4xbf16>")
            o.append(f"      %xf_{m}_{p} = vector.extf %xr_{m}_{p} : vector<4xbf16> to vector<4xf32>")
            o.append(f"      %gacc{n + 1} = vector.fmaf %xf_{m}_{p}, %sv_{m}_{p}, %gacc{n} : vector<4xf32>")
            n += 1
    t = sub1(t, "      scf.yield %next : vector<32xf32>",
             "\n".join(o) + f"\n      scf.yield %next, %gacc{n} : vector<32xf32>, vector<4xf32>")
    t = sub1(t, "    scf.yield %sum : vector<32xf32>",
             "    %gsl = vector.addf %gouter, %gssum : vector<4xf32>\n"
             "    scf.yield %sum, %gsl : vector<32xf32>, vector<4xf32>")
    t = re.sub(r"  func\.return (%pr_3) : vector<4x8xf32>",
               r"  func.return \1, %gsum : vector<4x8xf32>, vector<4xf32>", t)
    assert "%gsum : vector<4x8xf32>" in t
    return t


def store_fn(name, cols):
    """Stores one 32x32 F32 tile (vector<4x8xf32>, element 8b+e at row
    r0 + 8(e/4) + 16(b/2), column lc0 + e%4 + 16(b%2))."""
    o = [f"func.def inline @{name}(%res: vector<4x8xf32>, %row0: index, %col0: index, %end: index, %output: buffer) {{",
         "  %origin = index.constant 0 : offset",
         consts(["c1", "c2", "c4", "c8", "c16", "k0", "k1", "k2", "k3", "k8", "k16", "k24"]),
         LANE,
         f"  %o_view = buffer.view %output[%origin] : buffer -> view<[%end]x{cols}xf32>",
         "  %last_row = index.sub %end, %c1 : index",
         f"  %last_group = index.constant {cols - 4} : index",
         "  %t_lc = index.add %row0, %r0 : index",
         "  %n_lc = index.add %col0, %lc0 : index"]
    for b in range(4):
        o.append(f"  %r_{b} = vector.extract %res[%k{b}] : vector<4x8xf32> -> vector<8xf32>")
        for h in range(2):
            s = f"{b}_{h}"
            o += [f"  %t_{s} = index.add %t_lc, %k{16 * (b // 2) + 8 * h} : index",
                  f"  %n_{s} = index.add %n_lc, %k{16 * (b % 2)} : index",
                  f"  %tl_{s} = index.cmp ult, %t_{s}, %end : index",
                  f"  scf.if %tl_{s} {{",
                  f"    %v_{s} = vector.slice %r_{b}[{4 * h}] : vector<8xf32> -> vector<4xf32>",
                  f"    %ckt_{s} = index.assume %t_{s} [ge(%t_{s}, 0), le(%t_{s}, %last_row)] : index",
                  f"    %ckn_{s} = index.assume %n_{s} [ge(%n_{s}, 0), le(%n_{s}, %last_group)] : index",
                  f"    vector.store %v_{s}, %o_view[%ckt_{s}, %ckn_{s}] : vector<4xf32>, view<[%end]x{cols}xf32>",
                  "  }"]
    o += ["  func.return", "}"]
    return "\n".join(o)


def gate_fn():
    """Lanes L, L^1, L^8, L^9 hold the four K quarters of rows r0 + 8j."""
    o = ["func.def inline @route_tops_gate(%part: vector<4xf32>, %row0: index, %end: index, %gate: buffer) {",
         "  %origin = index.constant 0 : offset",
         consts(["c0", "c1", "c2", "c4", "c8", "c16", "c24", "k0", "k1", "k2", "k3"]),
         LANE,
         "  %sx1 = scalar.constant 1 : i32",
         "  %sx8 = scalar.constant 8 : i32",
         "  %sw = scalar.constant 32 : i32",
         "  %one = scalar.constant 1.0 : f32",
         "  %g_view = buffer.view %gate[%origin] : buffer -> view<[%end]xf32>",
         "  %first_pair = index.cmp eq, %col_pair, %c0 : index",
         "  %first_half = index.cmp eq, %col_half, %c0 : index",
         "  %owner = scalar.andi %first_pair, %first_half : i1"]
    for j in range(4):
        o += [f"  %p_{j} = vector.extract %part[%k{j}] : vector<4xf32> -> f32",
              f"  %a_{j}, %av_{j} = kernel.subgroup.shuffle<xor> %p_{j}, %sx8, %sw : f32, i32, i32",
              f"  %q_{j} = scalar.addf %p_{j}, %a_{j} : f32",
              f"  %b_{j}, %bv_{j} = kernel.subgroup.shuffle<xor> %q_{j}, %sx1, %sw : f32, i32, i32",
              f"  %s_{j} = scalar.addf %q_{j}, %b_{j} : f32",
              f"  %rb_{j} = index.add %row0, %c{8 * j} : index",
              f"  %r_{j} = index.add %rb_{j}, %r0 : index",
              f"  %rl_{j} = index.cmp ult, %r_{j}, %end : index",
              f"  %w_{j} = scalar.andi %owner, %rl_{j} : i1",
              f"  scf.if %w_{j} {{",
              f"    %rr_{j} = index.assume %r_{j} [ge(%r_{j}, 0), lt(%r_{j}, %end)] : index",
              f"    %neg_{j} = scalar.negf %s_{j} : f32",
              f"    %ex_{j} = scalar.expf<afn> %neg_{j} : f32",
              f"    %dn_{j} = scalar.addf %one, %ex_{j} : f32",
              f"    %sig_{j} = scalar.divf %one, %dn_{j} : f32",
              f"    view.store %sig_{j}, %g_view[%rr_{j}] : f32, view<[%end]xf32>",
              "  }"]
    o += ["  func.return", "}"]
    return "\n".join(o)


def geometry(sg_rows):
    """Launch config and lane setup shared by the kernels: a workgroup is
    sg_rows x 2 SIMD groups = 32*sg_rows rows x 64 columns."""
    rows = 32 * sg_rows
    cfg = [f"  %c_up = index.constant {rows - 1} : index",
           f"  %c_rows = index.constant {rows} : index",
           "  %row_up = index.add %rows, %c_up : index",
           "  %row_tiles = index.div %row_up, %c_rows : index",
           f"  %threads = index.constant {64 * sg_rows} : index"]
    body = ["  %wg_x = kernel.workgroup.id<x> : index",
            "  %wg_y = kernel.workgroup.id<y> : index",
            "  %wave0 = kernel.subgroup.id : index",
            f"  %wave = index.assume %wave0 [range(%wave0, 0, {2 * sg_rows - 1})] : index",
            "  %sg_row = index.div %wave, %c2 : index",
            "  %sg_col = index.rem %wave, %c2 : index",
            f"  %c_rows = index.constant {rows} : index",
            "  %first = index.mul %wg_y, %c_rows : index",
            "  %row0 = index.madd %sg_row, %c32, %first : index",
            "  %live = index.cmp ult, %row0, %end : index",
            "  %sg_c0 = index.mul %sg_col, %c32 : index"]
    return cfg, body


def route_kernel(name, sg_rows):
    cfg, body = geometry(sg_rows)
    return "\n".join([
        f"kernel.def target(@route_tops_metal) @{name}(%active_rows: index) {{",
        "  %cap = config.get @flash_next.token_count : index",
        "  %rows = index.assume %active_rows [range(%active_rows, 0, %cap)] : index",
        "  %c1 = index.constant 1 : index",
        "  %col_tiles = index.constant 4 : index"] + cfg + [
        "  kernel.launch.config workgroups(%col_tiles, %row_tiles, %c1) workgroup_size(%threads, %c1, %c1) : index",
        "} launch(%epoch: buffer, %input_arg: buffer, %weight_arg: buffer, %shared_arg: buffer, %logits_arg: buffer, %gate_arg: buffer) {",
        "  %input, %weight, %shared, %logits, %gate = buffer.assume.noalias %input_arg, %weight_arg, %shared_arg, %logits_arg, %gate_arg : buffer, buffer, buffer, buffer, buffer",
        "  %cap = config.get @flash_next.token_count : index",
        "  %end = func.call @flash_next_token_count(%epoch, %cap) : (buffer, index) -> (index)",
        consts(["c0", "c2", "c32", "c64", "c256"])] + body + [
        "  scf.if %live {",
        "    %wx = index.assume %wg_x [range(%wg_x, 0, 3)] : index",
        "    %col0 = index.madd %wx, %c64, %sg_c0 : index",
        "    %is_gate = index.cmp eq, %col0, %c0 : index",
        "    scf.if %is_gate {",
        "      %res, %part = func.call @route_tops_pass_gate(%end, %c256, %row0, %col0, %input, %weight, %shared) : (index, index, index, index, buffer, buffer, buffer) -> (vector<4x8xf32>, vector<4xf32>)",
        "      func.call @route_tops_store(%res, %row0, %col0, %end, %logits) : (vector<4x8xf32>, index, index, index, buffer) -> ()",
        "      func.call @route_tops_gate(%part, %row0, %end, %gate) : (vector<4xf32>, index, index, buffer) -> ()",
        "    } else {",
        "      %res = func.call @route_tops_pass(%end, %c256, %row0, %col0, %input, %weight) : (index, index, index, index, buffer, buffer) -> (vector<4x8xf32>)",
        "      func.call @route_tops_store(%res, %row0, %col0, %end, %logits) : (vector<4x8xf32>, index, index, index, buffer) -> ()",
        "    }",
        "  }",
        "  kernel.return",
        "}"])


def ba_kernel(name, sg_rows):
    cfg, body = geometry(sg_rows)
    return "\n".join([
        f"kernel.def target(@route_tops_metal) @{name}(%active_rows: index, %v_heads: index) {{",
        "  %cap = config.get @flash_next.token_count : index",
        "  %rows = index.assume %active_rows [range(%active_rows, 0, %cap)] : index",
        "  %c1 = index.constant 1 : index"] + cfg + [
        "  kernel.launch.config workgroups(%c1, %row_tiles, %c1) workgroup_size(%threads, %c1, %c1) : index",
        "} launch(%split_scales: i1, %inputs_arg: index, %v_heads_arg: index, %span: buffer, %input_arg: buffer, %weight_arg: buffer, %beta_arg: buffer, %alpha_arg: buffer) {",
        "  %input, %weight, %beta, %alpha = buffer.assume.noalias %input_arg, %weight_arg, %beta_arg, %alpha_arg : buffer, buffer, buffer, buffer",
        "  %inputs = index.assume %inputs_arg [range(%inputs_arg, 256, 16384), multiple_of(%inputs_arg, 256)] : index",
        "  %cap = config.get @flash_next.token_count : index",
        "  %end = func.call @flash_next_token_count(%span, %cap) : (buffer, index) -> (index)",
        consts(["c0", "c2", "c32", "c64"]),
        "  %b34 = index.constant 34 : offset",
        "  %blocks = index.div %inputs, %c32 : index",
        "  %row_bytes = index.scale %blocks, %b34 : index, offset -> offset"] + body + [
        "  scf.if %live {",
        "    %res = func.call @ba_tops_q8_pass(%inputs, %c64, %end, %row0, %sg_c0, %split_scales, %row_bytes, %input, %weight) : (index, index, index, index, index, i1, offset, buffer, buffer) -> (vector<4x8xf32>)",
        "    %is_beta = index.cmp eq, %sg_col, %c0 : index",
        "    scf.if %is_beta {",
        "      func.call @ba_tops_store(%res, %row0, %c0, %end, %beta) : (vector<4x8xf32>, index, index, index, buffer) -> ()",
        "    } else {",
        "      func.call @ba_tops_store(%res, %row0, %c0, %end, %alpha) : (vector<4x8xf32>, index, index, index, buffer) -> ()",
        "    }",
        "  }",
        "  kernel.return",
        "}"])


HEAD = """// Metal neural-accelerator bodies of the prefill router and the GDN
// beta/alpha projection. Written by metal_variants/gen_route_tops.py (layout,
// arithmetic and reuse policy documented there); do not edit by hand. Opt-in
// through make_pkg_metal.py --metal-route-tops / --metal-ba-tops. The model
// geometry (H = 2048, 256 experts, 32 value heads) is fixed here.

config.decl @flash_next.token_count : %value: index where [range(%value, 1, 32768)]

func.decl @flash_next_token_count(%span: buffer, %capacity: index) -> (index)

metal.target<apple9> @route_tops_metal {subgroup_size = 32}"""

parts = [HEAD, route_pass(False), route_pass(True), store_fn("route_tops_store", 256), gate_fn(),
         route_kernel("q4_route_matrix_tops", 4), route_kernel("q4_route_matrix_tops_w64", 1),
         g["q8_addrs"]("ba_tops_q8_addrs"), g["q8_pass"]("ba_tops_q8_pass", "ba_tops_q8_addrs"),
         store_fn("ba_tops_store", 32),
         ba_kernel("gdn_beta_alpha_q8_tops", 1), ba_kernel("gdn_beta_alpha_q8_tops_w256", 4)]
out = K / "route_tops.loom"
out.write_text("\n\n".join(parts) + "\n")
print("wrote", out)
