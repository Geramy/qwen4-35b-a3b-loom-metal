"""Writes metal_variants/kernel/hc_up_kloop.loom: providers of the four-row
decode hyper-connection up projection + stream mix (@hc_up_bfly4f_le15 at
dot_packet 3), wired by metal_hc_up_kloop.py (make_pkg_metal.py
--metal-hc-up-kloop*).

usage: gen_hc_up_kloop.py [OUT_FILE]

Launch contract, grid (hidden / 16 workgroups x ceil(rows / 4), 128 threads),
lane roles, workgroup memory, barrier and epilogue are those of
@hc_up_bfly4f_le15; only the order of the two loops inside a lane changes.

@hc_up_bfly4f_le15 gives a lane one 32-element K block of four tokens and loops
over four weight rows. The 4 x 32 activations are loop invariant, so they are
widened to F32 once, ahead of the loop, and stay live across it: 512 bytes,
more than a lane's registers.
Widening inside the loop does not help: the GPU compiler hoists it again. Here the K elements are the loop and the four
rows sit inside it:

  for each group of P elements of the block:
    load P activations of 4 tokens, P codes of 4 rows
    for each element: d[row][token] = fma(x[token], w[row], d[row][token])

The live state across the loop is the 16 running sums d. Each activation is
still loaded and widened once and used for four rows, and each d is the same
ascending F32 fma chain over the 32 elements, so results are bitwise equal to
@hc_up_bfly4f_le15 (the codes are widened to F32 directly instead of through
BF16, which holds every i8 exactly). The exchange over blocks 0..7 and the
ascending fma over them are the text of @hc_bfly4f_dot4_exact.

  @hcuk_p4    P = 4, loop with read-ahead (pipeline 2)
  @hcuk_p4n   P = 4, loop
  @hcuk_p8n   P = 8, loop

P = 8 with read-ahead, P = 16 and the unrolled loop do not fit the registers
either.

Data reuse. Workgroup x owns features 16x .. 16x + 15 of the four streams, so
a weight row has one consumer for all the tokens of a batch of four; batches
are grid y. The 2 KB low-rank batch (4 tokens x 256 BF16) is read by every
workgroup, adjacent IDs included, each lane reading its 256 bytes once.
"""
import pathlib
import sys

OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else \
    pathlib.Path(__file__).resolve().parent / "kernel" / "hc_up_kloop.loom"

# name -> (P, loop policy)
CFGS = {"hcuk_p4": (4, " pipeline(%c2)"), "hcuk_p4n": (4, ""), "hcuk_p8n": (8, "")}
R = 4  # 4-row sets per lane
T = 4  # tokens per batch

ROUTE = """\
// Exchange of @hc_bfly4f_dot4_exact (kernel/hyperconnection.loom): block dots of
// four tokens over 8 lanes -> one token's ascending fma over blocks 0..7.
func.def inline @hcuk_route(%d0: f32, %d1: f32, %d2: f32, %d3: f32, %sh: f16, %is_lo4: i1, %is_hi2: i1) -> (f32) {
  %sc = scalar.extf %sh : f16 to f32
"""

PROLOGUE = """\
%span, %normalized, %lowrank, %weight, %mixed = buffer.assume.noalias %span_arg, %normalized_arg, %lowrank_arg, %weight_arg, %mixed_arg : buffer, buffer, buffer, buffer, buffer
%tokens = config.get @flash_next.token_count : index
%end = func.call @flash_next_token_count(%span, %tokens) : (buffer, index) -> (index)
%c0 = index.constant 0 : index
%c4 = index.constant 4 : index
%batch = kernel.workgroup.id<y> : index
%t_base = index.mul %batch, %c4 : index
%has_tok = index.cmp ult, %t_base, %end : index
scf.if %has_tok {
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c3 = index.constant 3 : index
  %c8 = index.constant 8 : index
  %c12 = index.constant 12 : index
  %c16 = index.constant 16 : index
  %c32 = index.constant 32 : index
  %hidden = config.get @flash_next.hidden : index
  %rank = config.get @flash_next.hc_rank : index
  %origin = index.constant 0 : offset
  %c2_b = index.constant 2 : offset
  %c34_b = index.constant 34 : offset
  %row_bytes = index.constant 272 : offset
  %z0 = scalar.constant 0.0 : f32
  %c1_f = scalar.constant 1.0 : f32
  %qtr = scalar.constant 0.25 : f32
  %wg = kernel.workgroup.id<x> : index
  %stream = kernel.subgroup.id : index
  %lane = kernel.subgroup.lane.id : index
  %row_in_w = index.div %lane, %c8 : index
  %blk = index.rem %lane, %c8 : index
  %k_off = index.mul %blk, %c32 : index
  %t1_r = index.add %t_base, %c1 : index
  %t2_r = index.add %t_base, %c2 : index
  %t3_r = index.add %t_base, %c3 : index
  %t1_live = index.cmp ult, %t1_r, %end : index
  %t2_live = index.cmp ult, %t2_r, %end : index
  %t3_live = index.cmp ult, %t3_r, %end : index
  %t1_s = scf.select %t1_live, %t1_r, %t_base : index
  %t2_s = scf.select %t2_live, %t2_r, %t_base : index
  %t3_s = scf.select %t3_live, %t3_r, %t_base : index
  %lr_v = buffer.view %lowrank[%origin] : buffer -> view<[%tokens]x[%rank]xbf16>
  %tok_own = index.div %blk, %c2 : index
  %sub2 = index.rem %blk, %c2 : index
  %is_lo4 = index.cmp ult, %blk, %c4 : index
  %tok_odd = index.rem %tok_own, %c2 : index
  %is_hi2 = index.cmp eq, %tok_odd, %c1 : index
  %is_own = index.cmp eq, %sub2, %c0 : index
  %t_out = index.add %t_base, %tok_own : index
  %own_live = index.cmp ult, %t_out, %end : index
  %do_own = scalar.andi %is_own, %own_live : i1
  %bo = index.scale %blk, %c34_b : index, offset -> offset
  %co = index.add %bo, %c2_b : offset
  %lds_b = index.constant 1024 : offset
  %lds_buf = buffer.alloca<workgroup> align(16) %lds_b : buffer
  %lds_v = buffer.view %lds_buf[%origin] : buffer -> view<4x4x4x4xf32>
  %norm_v = buffer.view %normalized[%origin] : buffer -> view<[%tokens]x4x[%hidden]xbf16>
  %mix_v = buffer.view %mixed[%origin] : buffer -> view<[%tokens]x[%hidden]xbf16>
  %f_base = index.mul %wg, %c16 : index
  %f0_u = index.add %f_base, %row_in_w : index
  %s_off = index.mul %stream, %hidden : index
  %w_row_0 = index.add %s_off, %f0_u : index
  %t_out_s = scf.select %own_live, %t_out, %t_base : index
  %f1_u = index.add %f0_u, %c4 : index
  %f2_u = index.add %f0_u, %c8 : index
  %f3_u = index.add %f0_u, %c12 : index"""

EPILOGUE = """\
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %is_s0 = index.cmp eq, %stream, %c0 : index
  %pub = scalar.andi %is_s0, %do_own : i1
  scf.if %pub {
    scf.for %gi = [%c0 to %c4 step %c1] unroll {
      %g_off = index.mul %gi, %c4 : index
      %feat = index.add %f0_u, %g_off : index
      %v0 = view.load %lds_v[%c0, %gi, %row_in_w, %tok_own] : view<4x4x4x4xf32> -> f32
      %v1 = view.load %lds_v[%c1, %gi, %row_in_w, %tok_own] : view<4x4x4x4xf32> -> f32
      %v2 = view.load %lds_v[%c2, %gi, %row_in_w, %tok_own] : view<4x4x4x4xf32> -> f32
      %v3 = view.load %lds_v[%c3, %gi, %row_in_w, %tok_own] : view<4x4x4x4xf32> -> f32
      %s01 = scalar.addf %v0, %v1 : f32
      %s012 = scalar.addf %s01, %v2 : f32
      %s0123 = scalar.addf %s012, %v3 : f32
      %avg = scalar.mulf %s0123, %qtr : f32
      %pk = scalar.fptrunc %avg : f32 to bf16
      view.store %pk, %mix_v[%t_out, %feat] : bf16, view<[%tokens]x[%hidden]xbf16>
    }
  }
}
kernel.return"""

HEAD = """\
kernel.def target(@hcuk_metal) @{name}(%active_rows: index) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c3 = index.constant 3 : index
  %c4 = index.constant 4 : index
  %c16 = index.constant 16 : index
  %hidden = config.get @flash_next.hidden : index
  %wgs = index.div %hidden, %c16 : index
  %live = index.cmp ugt, %active_rows, %c0 : index
  %groups = scf.select %live, %wgs, %c0 : index
  %r3 = index.add %active_rows, %c3 : index
  %batches_raw = index.div %r3, %c4 : index
  %batches = scf.select %live, %batches_raw, %c0 : index
  %threads = index.constant 128 : index
  kernel.launch.config workgroups(%groups, %batches, %c1) workgroup_size(%threads, %c1, %c1) : index
}} launch(%span_arg: buffer, %normalized_arg: buffer, %lowrank_arg: buffer, %weight_arg: buffer, %mixed_arg: buffer) {{"""


def route():
    src = (pathlib.Path(__file__).resolve().parents[1] / "pkg/program/kernel/hyperconnection.loom").read_text()
    a = src.index("func.def inline @hc_bfly4f_dot4_exact(")
    body = src[a:src.index("\n}\n", a) + 3]
    cut = body.index("  %c1_i = scalar.constant 1 : i32")
    assert body[:cut].count("func.call @hc_dot32_raw(") == 4 and "func.return %f7 : f32" in body[cut:]
    return ROUTE + body[cut:]


def kernel(name, p, policy):
    n = 32 // p
    B = PROLOGUE.split("\n")
    b = B.append
    ts = ["%t_base", "%t1_s", "%t2_s", "%t3_s"]
    gs = [None, "%c4", "%c8", "%c12"]
    for g in range(R):
        b(f"  %nb{g} = view.load %norm_v[%t_out_s, %stream, %f{g}_u] : view<[%tokens]x4x[%hidden]xbf16> -> bf16")
    for g in range(R):
        if g:
            b(f"  %w_row_{g} = index.add %w_row_0, {gs[g]} : index")
        b(f"  %w_off{g} = index.scale %w_row_{g}, %row_bytes : index, offset -> offset")
        b(f"  %s_ad{g} = index.add %w_off{g}, %bo : offset")
        b(f"  %sv{g} = buffer.view %weight[%s_ad{g}] : buffer -> view<1xf16>")
        b(f"  %sh{g} = view.load %sv{g}[%c0] : view<1xf16> -> f16")
        b(f"  %c_ad{g} = index.add %w_off{g}, %co : offset")
        b(f"  %cv{g} = buffer.view %weight[%c_ad{g}] : buffer -> view<32xi8>")
    b(f"  %cp = index.constant {p} : index")
    b(f"  %cn = index.constant {n} : index")
    ds = [(g, t) for g in range(R) for t in range(T)]
    res = ", ".join(f"%d{g}_{t}" for g, t in ds)
    args = ", ".join(f"%a{g}_{t} = %z0 : f32" for g, t in ds)
    tys = ", ".join(["f32"] * len(ds))
    b(f"  {res} = scf.for %i = [%c0 to %cn step %c1]({args}) -> ({tys}){policy} {{")
    b("    %ko = index.mul %i, %cp : index")
    b("    %kx = index.add %k_off, %ko : index")
    for t in range(T):
        b(f"    %x{t} = vector.load %lr_v[{ts[t]}, %kx] : view<[%tokens]x[%rank]xbf16> -> vector<{p}xbf16>")
    for g in range(R):
        b(f"    %cd{g} = vector.load %cv{g}[%ko] : view<32xi8> -> vector<{p}xi8>")
    cur = {(g, t): f"%a{g}_{t}" for g, t in ds}
    for e in range(p):
        for t in range(T):
            b(f"    %xb{t}_{e} = vector.extract %x{t}[{e}] : vector<{p}xbf16> -> bf16")
            b(f"    %xf{t}_{e} = scalar.extf %xb{t}_{e} : bf16 to f32")
        for g in range(R):
            b(f"    %wc{g}_{e} = vector.extract %cd{g}[{e}] : vector<{p}xi8> -> i8")
            b(f"    %wf{g}_{e} = scalar.sitofp %wc{g}_{e} : i8 to f32")
            for t in range(T):
                b(f"    %s{g}_{t}_{e} = scalar.fmaf %xf{t}_{e}, %wf{g}_{e}, {cur[g, t]} : f32")
                cur[g, t] = f"%s{g}_{t}_{e}"
    b(f"    scf.yield {', '.join(cur[k] for k in ds)} : {tys}")
    b("  }")
    for g in range(R):
        b(f"  %tot{g} = func.call @hcuk_route(%d{g}_0, %d{g}_1, %d{g}_2, %d{g}_3, %sh{g}, %is_lo4, %is_hi2) : "
          "(f32, f32, f32, f32, f16, i1, i1) -> (f32)")
    b("  scf.if %do_own {")
    for g in range(R):
        b(f"    %ng{g} = scalar.negf %tot{g} : f32")
        b(f"    %ex{g} = scalar.expf<afn> %ng{g} : f32")
        b(f"    %dn{g} = scalar.addf %c1_f, %ex{g} : f32")
        b(f"    %gt{g} = scalar.divf<arcp> %c1_f, %dn{g} : f32")
        b(f"    %nf{g} = scalar.extf %nb{g} : bf16 to f32")
        b(f"    %wt{g} = scalar.mulf %gt{g}, %nf{g} : f32")
        b(f"    view.store %wt{g}, %lds_v[%stream, %c{g}, %row_in_w, %tok_own] : f32, view<4x4x4x4xf32>")
    b("  }")
    B += EPILOGUE.split("\n")
    return HEAD.format(name=name).split("\n") + ["  " + l for l in B] + ["}"]


def main():
    out = ["// Generated by metal_variants/gen_hc_up_kloop.py; do not edit by hand.", "//"]
    for para in __doc__.split("\n\n")[2:]:
        out += ["// " + l if l else "//" for l in para.rstrip("\n").split("\n")] + ["//"]
    out += ["",
            "config.decl @flash_next.token_count : %value: index where [range(%value, 1, 32768)]",
            "config.decl @flash_next.hidden : %value: index where [range(%value, 256, 16384), multiple_of(%value, 256)]",
            "config.decl @flash_next.hc_rank : %value: index where [range(%value, 32, 2048), multiple_of(%value, 32)]",
            "",
            "func.decl @flash_next_token_count(%epoch: buffer, %capacity: index) -> (index)",
            "",
            "metal.target<apple9> @hcuk_metal {subgroup_size = 32}",
            "",
            route()]
    for name, (p, policy) in CFGS.items():
        out += kernel(name, p, policy) + [""]
    OUT.write_text("\n".join(out))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
