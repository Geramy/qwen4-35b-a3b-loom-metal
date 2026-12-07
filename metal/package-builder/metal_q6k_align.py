"""Q6_K align(2) kernel contract fix, applied by make_pkg_metal.py to program/ and program_wa/."""

# KERNEL CONTRACT FIX (not a compiler workaround; for upstream, listed in
# Q6K_ALIGN_EDITS.txt; bd-28z.8.21.21). Q6_K super-blocks are 210 bytes, so
# the ql/qh/scale words of every other super-block start at an offset that is
# only 2-byte aligned, but these helpers load them through plain i32 views,
# which promise natural 4-byte alignment (loom/docs/src/guide/
# buffers-views-memory.md:136-163: a misaligned active access is outside the
# contract). Metal honours the promise and reads the wrong words; AMD happens
# to tolerate it. Each view and its loads become align(2). Sites are the
# compiler survey's (instrumented pkg_metal_v2 sweep, apple9 = apple10); each
# line occurs only in the listed helpers, hence the counts.
Q6K_ALIGN_LINES = {
    # @q4_dn0_q6k_sblk_1d and @q4_dn0_q6k_sblk_2d (m1 / le15 down)
    "kernel/qwen4_moe_down_0ulp.loom": [
        ("%sc_vw = buffer.view %w[%sc_o] : buffer -> view<4xi32> %sc_w4 = vector.load %sc_vw[0] : view<4xi32> -> vector<4xi32>", 2),
        ("%vql0 = buffer.view %w[%ql_h] : buffer -> view<4xi32> %vql1 = buffer.view %w[%ql1_o] : buffer -> view<4xi32>", 2),
        ("%vql2 = buffer.view %w[%ql2_o] : buffer -> view<4xi32> %vql3 = buffer.view %w[%ql3_o] : buffer -> view<4xi32>", 2),
        ("%vqh0 = buffer.view %w[%qh_h] : buffer -> view<4xi32> %vqh1 = buffer.view %w[%qh1_o] : buffer -> view<4xi32>", 2),
        ("%ql0 = vector.load %vql0[0] : view<4xi32> -> vector<4xi32> %ql1 = vector.load %vql1[0] : view<4xi32> -> vector<4xi32>", 2),
        ("%ql2 = vector.load %vql2[0] : view<4xi32> -> vector<4xi32> %ql3 = vector.load %vql3[0] : view<4xi32> -> vector<4xi32>", 2),
        ("%qh0 = vector.load %vqh0[0] : view<4xi32> -> vector<4xi32> %qh1 = vector.load %vqh1[0] : view<4xi32> -> vector<4xi32>", 2),
    ],
    # @s4d_q4_dn0_q6k_sblk_1d, @s4d_q4_dn0_q6k_sblk_2d and @s4d_q6k_sblk_16 (s4 down)
    "kernel/qwen4_moe_s4_0ulp.loom": [
        ("%sc_vw = buffer.view %w[%sc_o] : buffer -> view<4xi32> %sc_w4 = vector.load %sc_vw[0] : view<4xi32> -> vector<4xi32>", 2),
        ("%vql0 = buffer.view %w[%ql_h] : buffer -> view<4xi32> %vql1 = buffer.view %w[%ql1_o] : buffer -> view<4xi32>", 2),
        ("%vql2 = buffer.view %w[%ql2_o] : buffer -> view<4xi32> %vql3 = buffer.view %w[%ql3_o] : buffer -> view<4xi32>", 2),
        ("%vqh0 = buffer.view %w[%qh_h] : buffer -> view<4xi32> %vqh1 = buffer.view %w[%qh1_o] : buffer -> view<4xi32>", 2),
        ("%ql0 = vector.load %vql0[0] : view<4xi32> -> vector<4xi32> %ql1 = vector.load %vql1[0] : view<4xi32> -> vector<4xi32>", 2),
        ("%ql2 = vector.load %vql2[0] : view<4xi32> -> vector<4xi32> %ql3 = vector.load %vql3[0] : view<4xi32> -> vector<4xi32>", 2),
        ("%qh0 = vector.load %vqh0[0] : view<4xi32> -> vector<4xi32> %qh1 = vector.load %vqh1[0] : view<4xi32> -> vector<4xi32>", 2),
        ("%qlv = buffer.view %w[%ql_o] : buffer -> view<4x4xi32> %qhv = buffer.view %w[%qh_p] : buffer -> view<2x4xi32>", 1),
        ("%ql0 = vector.load %qlv[0, 0] : view<4x4xi32> -> vector<4xi32> %ql1 = vector.load %qlv[1, 0] : view<4x4xi32> -> vector<4xi32>", 1),
        ("%ql2 = vector.load %qlv[2, 0] : view<4x4xi32> -> vector<4xi32> %ql3 = vector.load %qlv[3, 0] : view<4x4xi32> -> vector<4xi32>", 1),
        ("%qh0 = vector.load %qhv[0, 0] : view<2x4xi32> -> vector<4xi32> %qh1 = vector.load %qhv[1, 0] : view<2x4xi32> -> vector<4xi32>", 1),
    ],
    # @q4_load_q6k_half128 (prefill and coalesced decode down, @q4_moe_down_q6k_w32)
    "kernel/qwen4_moe_prefill.loom": [
        ("%ql0_v = buffer.view %weight[%ql_base] : buffer -> view<4xi32>\n", 1),
        ("%ql1_v = buffer.view %weight[%ql1_o] : buffer -> view<4xi32>\n", 1),
        ("%q0 = vector.load %ql0_v[0] : view<4xi32> -> vector<4xi32>\n", 1),
        ("%q1 = vector.load %ql1_v[0] : view<4xi32> -> vector<4xi32>\n", 1),
        ("%qh_v = buffer.view %weight[%qh_o] : buffer -> view<4xi32>\n", 1),
        ("%qh = vector.load %qh_v[0] : view<4xi32> -> vector<4xi32>\n", 1),
    ],
}


def q6k_aligned(line):
    for t in ("view<4xi32>", "view<4x4xi32>", "view<2x4xi32>"):
        line = line.replace(t, t[:-1] + ", align(2)>")
    return line


