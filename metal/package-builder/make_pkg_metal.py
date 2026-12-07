"""Builds a Metal-retargeted Qwen4-35B-A3B package from the downloaded one.

usage: make_pkg_metal.py [--no-metal-m1-dot] [--no-metal-fused-tensor-ops] [--no-metal-hc-tensor-ops] [--metal-moe-rowdot] SOURCE_PKG OUT_PKG

--metal-moe-rowdot (off by default) swaps the decode (dot_packet 2/3) routed
and shared expert kernels for the providers of metal_moe_rowdot.py.

--metal-rows4, --metal-rows4-b (opt-in, at most one, not device-validated
yet) swap the dot_packet 2/3 row-dot kernels (dense Q8_0 and GDN QKV+Z
projections, hyper-connection down, le4 hyper-connection up, vocabulary
head) for the providers of metal_rows4.py: rows4 takes the live rows on
grid x, rows4-b shares each weight block across the rows of a 4-row
chunk; every row keeps the replaced kernel's operation chain.

--metal-dec-tops (opt-in, exclusive with --metal-rows4*, apple10 only, not
device-validated yet) swaps the dot_packet 2/3 dense Q8_0, GDN QKV+Z and
hyper-connection down row dots for the BF16 tensor-op providers of
metal_dec_tops.py (metal_variants/kernel/dec_tops.loom): one kernel for the
one-row decode and the four-row verify, rows padded to 16 token columns.

--metal-head-q6k-fast (opt-in, exclusive with --metal-rows4*, not
device-validated yet) swaps the vocabulary head row dot (@head_q6_k_dot_m1,
packets of up to four live rows) for the provider of metal_head_q6k_fast.py
(metal_variants/kernel/head_q6k_fast.loom): each wave shares activation loads
across several vocabulary rows and the Q6_K decode across the live rows;
every result keeps @head_q6k_dot_row_m1's operation chain.
--metal-head-q6k-fast-{r1w8,r2w8,r4w8,r2w4,r4w4}[n] (at most one, instead of
it) pick another rows-per-wave x waves-per-workgroup configuration; suffix n
= loop-free kernel (the default, r2w8n).

--metal-m1-dot (default) adds the one-live-row decode routing of
metal_m1_dot.py to both programs; --no-metal-m1-dot leaves it out, which
keeps the bitwise-parity package.

--metal-fused-tensor-ops (default) adds the body seams and Apple family 10
tensor-op providers of metal_fused_tensor_ops.py for @gdn_fused_projection
and @qsa_fused_attn_q_norm_rope; --no-metal-fused-tensor-ops leaves them out.

--metal-hc-tensor-ops (default) adds the body seams and Apple family 10
tensor-op providers of metal_hc_tensor_ops.py for @hc_matrix_up_scaled_q4 and
@hc_down_sk8_regw_9w_fused; --no-metal-hc-tensor-ops leaves them out.

--metal-gemm-1x1 (opt-in, not device-validated yet) replaces the 4x1
SIMD-group tiling of the @gdn_fused_projection tensor-op provider with the 1x1
tiling of metal_variants/kernel/gdn_fusion_tensor_ops_1x1.loom.

--metal-moe-1x1, --metal-moe-1x1h, --metal-moe-1x1s (opt-in, at most one, not
device-validated yet) replace the 1x2 SIMD-group tiling of the routed MoE
prefill tensor-op providers with a 1x1 tiling:
metal_variants/kernel/qwen4_moe_tensor_ops_{1x1,1x1h,1x1s}.loom (1x1h also
loads each Q4_K/Q5_K block header once per super-block; 1x1s parks the gate
sum in the workgroup arena during the up loop).

--metal-moe-stg, --metal-moe-stga (opt-in, exclusive with --metal-moe-1x1*,
not device-validated yet) use metal_variants/kernel/qwen4_moe_tensor_ops_{stg,stga}.loom
(tmp/matrix/gemm/moe/gen_moe_stg.py): 1x1h plus, where several SIMD groups share
a weight tile, one workgroup-wide dequantization per tile into a double-buffered
F16 workgroup stage; stga also stages down records with <= 32 live rows.

--metal-gdn-recur-r1w2, --metal-gdn-recur-r1w4, --metal-gdn-recur-r1w8 (opt-in,
at most one, not device-validated yet) launch @gdn_recur_window_r1w<W> of
metal_variants/kernel/gdn_window_rows.loom at every @gdn_recur_window site:
one state row per lane, W SIMD groups per workgroup, bit-identical by
construction (metal_gdn_prefill.py).

--metal-gdn-chunked (opt-in, not device-validated yet) launches the 16-token
chunked gated-delta recurrence @gdn_recur_window_ck16 of
metal_variants/kernel/gdn_chunk.loom (metal_gdn_chunk.py) at the two wide
lone-prompt prefill sites; every other GDN site keeps its kernel. Close to,
not bitwise equal to, the serial recurrence.

--metal-gdn-chunked-tf32 (opt-in, exclusive with --metal-gdn-chunked, apple10
only, not device-validated yet) launches @gdn_recur_window_ck16t of
metal_variants/kernel/gdn_chunk_tf32.loom (metal_gdn_chunk_tf32.py) at the same
two sites: the chunked recurrence with its state products on the neural
accelerators as two TF32 pieces. Needs a loom with the Metal TF32 tensor
operation.

--metal-gdn-chunked-2b, --metal-gdn-chunked-2b-{b2,p3} (opt-in, at most one, need
--metal-gdn-chunked-tf32, not device-validated yet) swap that kernel for one with
two workgroup barriers per chunk in place of six and every matrix product on the
neural accelerators (metal_gdn_chunk_2b.py, metal_variants/gen_gdn_chunk_2b.py).
--metal-gdn-chunked-2b-all, on top, also launches it at the non-wide window site.

--metal-qnr-1x1, --metal-index-tensor-ops, --metal-kv-tensor-ops (opt-in, not
device-validated yet) add the QSA attention-preparation tensor-op providers of
metal_prep_tensor_ops.py: 1x1 tiling of the @qsa_fused_attn_q_norm_rope
provider, and body seams plus Apple family 10 providers for @qsa_index_matrix
and @qsa_fused_attn_k_append / @qsa_fused_attn_v_append.

--metal-shared-tensor-ops (opt-in, not device-validated yet) adds the body seam
and the Apple family 10 tensor-op provider of metal_gdn_prefill.py for
@q4_shared_bf16_64x128 (metal_variants/kernel/qwen4_shared_tensor_ops.loom).

--metal-q8-int8 (opt-in, not device-validated yet, apple10 only) sends the
128x256 dense Q8_0 prefill projection (@flash_next_q8_matrix_256) to the int8
route of metal_q8_int8.py: per-token K32 activation quantization, then an
i8 x i8 -> i32 tensor-op GEMM (metal_variants/kernel/q8_matrix_int8.loom).
Not bitwise with the BF16 route; needs loom-mac >= 3fa61aa3b5.

--metal-q8-stg (aw1), --metal-q8-stg-w2, --metal-q8-stg-p1 (opt-in, at most
one, exclusive with --metal-q8-int8, not device-validated yet, apple10 only)
send the 128-row dense Q8_0 prefill projection launch
(@flash_next_q8_matrix_256) to a workgroup-staged tensor-op kernel of
metal_q8_stg.py (metal_variants/kernel/q8_matrix_stg.loom, generated by
metal_variants/gen_q8_matrix_stg.py): 128x64 panels, weights (w2) or weights
and activations (aw1) converted once per workgroup into a double-buffered
threadgroup stage. Same operand vectors and per-output operation chain as
the current provider (bitwise by construction).

--metal-hc-up-1x1, --metal-hc-down-1x1 (opt-in, not device-validated yet,
need the default --metal-hc-tensor-ops) replace the 2x1 SIMD-group tiling of
the @hc_matrix_up_scaled_q4 / @hc_down_sk8_regw_9w_fused tensor-op providers
with a 1x1 tiling (metal_variants/kernel/hc_tensor_ops_{up1,dn1,1x1}.loom,
generated by tmp/matrix/hc/gen_hc_1x1.py): up applies each stream's epilogue
term in registers and keeps the stream sum order through a workgroup exchange;
down stages each 128-wide K chunk once per workgroup, double-buffered. Same
families, priority, grid and per-output operation chain as the current
providers (bitwise by construction).

--metal-route-split / --metal-route-split-ks2 and --metal-gdn-ba-fast /
--metal-gdn-ba-fast-c2 (opt-in, not device-validated yet; at most one of each
pair) swap the prefill launches of @q4_route_matrix and @gdn_beta_alpha_q8
for the kernels of metal_route_ba.py (metal_variants/kernel/route_ba.loom,
generated by metal_variants/gen_route_ba.py): one K-slice per SIMD group with
an in-order slice merge for the router, all column tiles of a row tile in one
workgroup for beta/alpha. Bitwise by construction.

--metal-hc-moe-combine (opt-in, not device-validated yet) folds
@experts_combine into the decode (dot_packet 2/3) hyper-connection combine +
normalize of every non-boundary MoE layer (metal_hc_moe_combine.py,
metal_variants/kernel/hc_combine_moe_dec.loom): one launch and one barrier
fewer per layer, same per-element operation chain (bitwise by construction).

--metal-qsa-partial-split (opt-in, not device-validated yet, apple10 only)
launches @qsa_attention_partial_tops (metal_qsa_partial_split.py,
metal_variants/kernel/qsa_attention_partial_tops.loom, generated by
metal_variants/gen_qsa_attention_partial_tops.py) at the three
@qsa_attention_partial sites of @qsa_split_attention: same grid, partial
format and merge, 32-key 16x32x32 tensor-op steps with one barrier each. Not
bitwise with the shipped partial (summation order); the same kernel serves
the one-row decode and the four-row verify.

--metal-no-verify-timestamps (opt-in, not device-validated yet) removes the
three runner @timestamp calls of @epoch_once
(shared/program/text/qwen3_8/epoch.loom: proposal start, target start,
target end, written to bytes 0..23 of the verification feedback bank). No
package or runtime code reads those bytes; each call is a host-executed queue
op between two GPU command buffers, and it is what separates the proposal
from the PLE request execute and the verify from the catch-up execute. The
draft-less completion becomes the target completion. No kernel changes.

--metal-stage-seq (opt-in, needs --metal-no-verify-timestamps, not
device-validated yet) declares stage sequences (metal_stage_seq.py) for
proposal_m1/proposal_le4 + ordinary PLE requests and verify_le4 + warm_le4:
each pair records into one command buffer with a full barrier between the two
programs and executes as one runner call (execute_12 / execute_13), so a
decode step has two fewer event-ordered command-buffer boundaries. The verify
feedback transfer follows the merged catch-up. Needs a runtime with the
prepare sequence import and runner binding capacity >= 13. No kernel changes.

--metal-ple-device (opt-in, not device-validated yet) makes the PLE table
(per_layer_token_embd.weight, 11.5 GB) a checkpoint parameter root of the PLE
requests stage and fills the PLE cache on the device
(metal_ple_device.py, metal_variants/kernel/ple_cache_gather.loom): the same
bytes to the same payload offsets as the host read_indirect it replaces,
which is dropped with its join, so no decode step waits on host file I/O.
Costs 11.5 GB of device memory and an 11.5 GB parameter load at preparation.
--metal-ple-device-unsplit (needs --metal-ple-device) also drops the separate
layer-0 verify prefix of the verify_le4 / verify_m16 buckets.

--metal-dec-tops2 (opt-in, needs --metal-dec-tops, apple10 only, not
device-validated yet) picks a configuration of the dec_tops providers per
dense shape (attn_q; ssm_out/attn_output; attn_k/v; shared down) and for GDN
QKV+Z (metal_dec_tops2.py, metal_variants/kernel/dec_tops2.loom from
gen_dec_tops.py --set2): the narrow dense site branches on its own K and N,
one kernel per shape for one-row decode and four-row verify alike. Default
configurations keep the dec_tops summation class (S16 dense, S8 qkvz).
--metal-dec-tops2-<shape>-<cfg> (shape q, o, kv, sd, qkvz) overrides one.

--metal-hc-down-splitk (r4s8), --metal-hc-down-splitk-{r2s8,r1s8,r8s4}
(opt-in, at most one, exclusive with --metal-rows4* and
--metal-dec-tops-hcd, not device-validated yet) swap the dot_packet 2/3
hyper-connection down row dot (@hc_down_m1_rowdot) for a split-K provider of
metal_hc_down_splitk.py (metal_variants/kernel/hc_down_splitk.loom, generated
by metal_variants/gen_hc_down_splitk.py): R output rows per workgroup, each
split over S SIMD groups whose sums are added in workgroup memory in the
fixed order 0..S-1; one kernel for one-row decode and four-row verify alike.
Not bitwise with the shipped row dot (summation order); every S8 configuration
has the same summation order.

--metal-hc-up-splitk (g2), --metal-hc-up-splitk-{g1,g4} (opt-in, at most one,
exclusive with --metal-rows4*, not device-validated yet) swap the dot_packet 2
(@hc_up_bfly4f_m1_exact) and dot_packet 3 (@hc_up_bfly4f_le15)
hyper-connection up + mix kernels for one provider of metal_hc_up_splitk.py
(metal_variants/kernel/hc_up_splitk.loom, generated by
metal_variants/gen_hc_up_splitk.py): 4 x G SIMD groups per workgroup, one
4-row set each, weights loaded once for every token. Same arithmetic as the
shipped pair (bitwise by construction); makes @hc_dot32_raw and
@hc_bfly4f_dot4_exact public.

--metal-hc-up-kloop (p4), --metal-hc-up-kloop-{p4n,p8n} (opt-in, at most one,
exclusive with --metal-hc-up-splitk* and --metal-rows4*, not device-validated
yet) swap the dot_packet 3 hyper-connection up + mix kernel
(@hc_up_bfly4f_le15) for one provider of metal_hc_up_kloop.py
(metal_variants/kernel/hc_up_kloop.loom, generated by
metal_variants/gen_hc_up_kloop.py): K elements loop outside the four weight
rows, so the widened activations no longer overflow the registers. Same grid
and arithmetic (bitwise by construction).

--metal-hc-up-live (p4), --metal-hc-up-live-{p8,p8n} (opt-in, at most one, need
--metal-hc-up-kloop, not device-validated yet) swap that kernel for a copy that
skips the dead token columns of a batch of at most two live rows
(metal_hc_up_live.py, metal_variants/kernel/hc_up_live.loom, generated by
metal_variants/gen_hc_up_live.py). Bitwise by construction.

--metal-shared-splitk (r2), --metal-shared-splitk-{r1,r4} (opt-in, at most
one, need --metal-moe-rowdot, not device-validated yet) swap the dot_packet
2/3 shared-expert gate+up provider (@q4v_shared_gate_up_q8) for one of
metal_shared_splitk.py (metal_variants/kernel/shared_splitk.loom, generated by
metal_variants/gen_shared_splitk.py): R rows per workgroup, weights loaded
once, live tokens in rounds of four instead of one workgroup per token. Same
arithmetic as the shipped provider (bitwise by construction).

--metal-route-tail (opt-in, needs the default --metal-m1-dot, not
device-validated yet) launches @route_project_top10_tail (metal_route_tail.py,
metal_variants/kernel/route_top10_tail.loom) at the dot_packet 2/3 router site
instead of @route_project_single followed by @route_top10: the
last-arriving routed workgroup of each 16-token group runs the expert
selection, counted on the route_cnt counter that epoch.loom already zeroes
(the scheme of the AMD @q4_route_fused_top10). One launch and one barrier
fewer per MoE layer; same logits, gate, ids and weights (bitwise by
construction).

--metal-head-r4 (opt-in, needs the default --metal-m1-dot, exclusive with
--metal-rows4* and --metal-head-q6k-fast*, not device-validated in the model
yet) launches @head_q6_k_dot_r4 (metal_head_r4.py,
metal_variants/kernel/rows4_head.loom) at both vocabulary head dot sites
instead of @head_q6_k_dot_m1: same grid, live rows in rounds of four with
each super-block decoded once per round; every result keeps
@head_q6k_dot_row_m1's operation chain (bitwise by construction).

--metal-q8-2x1, --metal-q8-2x1k (opt-in, at most one, exclusive with
--metal-q8-int8 and --metal-q8-stg*, apple10 only, not device-validated yet)
link a priority-41 provider of the dense Q8_0 prefill schedule
(@flash_next_q8_matrix_256) after shared/motif/cache/cohort.loom
(metal_q8_2x1.py, metal_variants/kernel/q8_matrix_tensor_ops_{2x1,2x1k}.loom,
generated by metal_variants/gen_q8_matrix_2x1.py): 8 SIMD groups as 2x4,
each with two 32x32 accumulators sharing one converted weight fragment per
K block, 2 passes per 128x256 panel instead of 4. 2x1k takes that tile only
for input width >= 4096 (ssm_out, attn_output) and the shipped 1x1 tile
otherwise. Same per-output operation chain (bitwise by construction).

--metal-q8-grp, --metal-q8-grp-pf2, --metal-q8-acc, --metal-q8-acc-pf2 (opt-in, at most one)
replace the dense Q8_0 prefill tile where it is chosen (metal_q8_acc.py): grouped weight
addressing (bitwise), or F16 weights summed over K by the tensor operation.
--metal-q8-qx-sw1, --metal-q8-qx-sw4, --metal-q8-qx-pf2, --metal-q8-qx-pf2u2,
--metal-q8-qx-1x2 (opt-in, at most one, exclusive with --metal-q8-int8, --metal-q8-stg* and
--metal-q8-2x1*, apple10 only, not device-validated yet) link a priority-41
provider of the dense Q8_0 prefill schedule after
shared/motif/cache/cohort.loom (metal_q8_qx.py,
metal_variants/kernel/q8_matrix_tensor_ops_qx_*.loom, generated by
metal_variants/gen_q8_matrix_qx.py): the shipped 1x1 pass with panels in
row-major order (sw1) or the AMD provider's 4-column swizzle (sw4), or with
the K loop reading ahead (pf2: scf.for pipeline(2); pf2u2: also unroll(2)
schedule(recurrence)), or two column tiles per SIMD group from one activation
fragment (1x2). Same per-output operation chain (bitwise by
construction).

--metal-moe-stgh, --metal-moe-stgf (opt-in, at most one, apple10 only, not
device-validated yet) link a priority-41 provider of the routed MoE prefill
schedule (@flash_next.q4_moe_schedule) after shared/motif/cache/cohort.loom
(metal_moe_stgf.py, metal_variants/kernel/qwen4_moe_tensor_ops_{stgh,stgf}.loom,
generated by metal_variants/gen_moe_stgf.py), replacing the provider of
kernel/qwen4_moe_tensor_ops.loom (normally --metal-moe-stga). stgh: stga with
one block header load and scale/minimum decode per 16 staged values instead
of per 4. stgf: stgh plus gate and up (down blocks 0 and 1) in one K loop for
gate records with K split 1 and every down record, building the left fragment
once per K step. Same per-output operation chain (bitwise by construction).
--metal-moe-stgh-noq6 / --metal-moe-stgh-gate (need --metal-moe-stga) link the
stgh providers of the gate and Q5_K down kernels / of the gate kernels only;
the other kernels keep the stga provider.

--metal-moe-kinv (opt-in, needs --metal-moe-stga, not device-validated yet)
replaces the stga routed MoE prefill providers with copies whose gate/up sums
do not depend on the live rows of the record (metal_moe_kinv.py,
metal_variants/kernel/qwen4_moe_tensor_ops_stga_kinv.loom, generated by
metal_variants/gen_moe_kinv.py). Prefill results change in the last bits.

--metal-mtp-project-tops (opt-in, apple10 only): the predictor's prompt-stage
input projections on the neural accelerators (metal_mtp_project_tops.py).

--mtp-5-streams (opt-in): drafting with up to five streams (metal_mtp_5.py).

--metal-mtp-head-rows (opt-in): draft head of several streams one row at a time
(metal_mtp_head_rows.py).

--metal-q8-fine (opt-in, apple10 only): dense Q8_0 prefill in 128x64 panels
(metal_q8_fine.py).

--metal-ffn-overlap (opt-in): prefill runs the shared expert beside the routed
experts (metal_ffn_overlap.py).

--short-prompts (opt-in): lone prompt pieces of 17 to 127 tokens on the prefill
stage (metal_short_prompts.py).

--isolate-requests (opt-in, needs --metal-rows16 and a loom-serve with
prompt_batch_limit) keeps other requests from changing a reply
(metal_isolate.py).

--metal-rows16 (opt-in, needs --metal-dec-tops, not device-validated yet) sends
decode and verify packets of 5..16 rows to the row kernels that serve 2..4
rows (metal_rows16.py). Dispatch only.

--metal-moe-mg-{gate,down}-{db,sb} (opt-in, apple10 only, not device-validated
yet): routed MoE prefill kernels of metal_moe_mg.py.

--metal-attn-b256, --metal-attn-b256a (opt-in, at most one, apple10 only, not
device-validated yet) launch @qsa_attention_prefill_b256[a] (metal_attn_b256.py,
metal_variants/kernel/qsa_attention_prefill_b256[a].loom, generated by
metal_variants/gen_qsa_attention_prefill_b256.py) for the prefill attention.

--metal-mtp-warm-dp3, --metal-draft-route, --metal-head-up-bfly (opt-in, any
combination, need the default --metal-m1-dot, not device-validated yet) reroute
the MTP warm stage, the draft router and the output hyper-connection mix at one
to four rows to row kernels the package already links (metal_decode_port.py).

--metal-dtq8-pipe2, --metal-dtq8-pipe3, --metal-qkvz-pipe2, --metal-qkvz-pipe3
(opt-in, at most one depth per family, need --metal-dec-tops, not
device-validated yet) swap the dense Q8_0 / GDN QKV+Z decode providers for
copies whose K loop reads D - 1 blocks ahead (metal_dec_tops_pipe.py,
metal_variants/kernel/dec_tops_pipe.loom, generated by
metal_variants/gen_dec_tops_pipe.py). Same arithmetic (bitwise by construction).

--metal-attn-tensor-ops (opt-in until end-to-end validation) adds the body
seam and the Apple family 10 query-tiled tensor-op provider of
metal_attn_tensor_ops.py for @qsa_attention_prefill.

--metal-attn-hv, --metal-attn-pf, --metal-attn-pf2 (opt-in, at most one, need
--metal-attn-tensor-ops, not device-validated yet) replace that provider with
a software-pipelined copy (metal_attn_gdn_pf.py,
metal_variants/kernel/qsa_attention_prefill_tensor_ops_{hv,pf,pf2}.loom,
generated by metal_variants/gen_qsa_attention_prefill_pf.py): device loads of
K/V issued a step or a phase early, 20,624 B instead of 24,864 B of workgroup
memory; same per-row arithmetic (bitwise by construction).

--metal-gdn-tg32 (opt-in, needs --metal-gemm-1x1, not device-validated yet)
replaces the 1x1 @gdn_fused_projection provider with
metal_variants/kernel/gdn_fusion_tensor_ops_1x1_tg32.loom
(metal_variants/gen_gdn_fusion_tg32.py): a 128x128 BF16 stage (32,768 B)
instead of 128x132 (33,792 B, which puts the whole workgroup storage in
device memory); bitwise by construction.

Both provider sets were device-validated against f64 references on an M5 Max
(2026-12-05) and the combined package passed the copy oracle at 16-384 words.

The downloaded package is never modified. OUT_PKG holds symlinks to every
source file except the edited program files and model.json.

OUT_PKG/program (preset "vision-metal"): retargeting plus the Metal variants
in VARIANT_FILES and VARIANT_EDITS. Every
`amdgpu.target<gfx11-generic> @name {subgroup_size = 32}` becomes
`metal.target<apple9> @name {subgroup_size = 32}`; kernels bind to these
symbols with `kernel.def target(@name)` (Apple SIMD groups are 32 wide, like
wave32). No kernel body is changed. A variant is a Metal-bound provider of a
template family, added beside the original, which stays unchanged; it is the
platform implementation where Metal hardware lacks the original's
requirement, not a workaround for a compiler gap. This is the configuration
whose results are the compiler's.

OUT_PKG/program_wa (preset "vision-metal-workaround"): the same retargeting
and variants plus the temporary kernel edits in PATCHES and FILE_EDITS. Each
edit hides a compiler gap filed under bd-28z.8.21; timings from this preset
are "with workarounds", never the compiler's result. Edits are removed as the
compiler fixes land. A variant listed in WORKAROUND_SUPERSEDED is left out of
program_wa because a workaround there already replaces the code it provides.
"""
import json
import os
import pathlib
import re
import shutil
import sys

AMD_TARGET = re.compile(
    r"^amdgpu\.target<gfx11-generic> (@\w+) \{subgroup_size = 32\}$", re.M)

# AIR's only 64-bit atomics are device umin/umax, so the PLE cohort cache's
# i64 directory CAS (shared/motif/cache/cohort.loom) cannot lower. The plan
# dispatch is the only writer of the directory during reservation, so it runs
# as one lane: the relaxed atomic load becomes a plain load and the CAS a
# compare-and-store with the same result. The cache semantics (generation,
# pending bit, victim choice, coalesced readers) are unchanged; the cost is a
# serial plan over packet_capacity * 16 requests.
SERIAL_PLE_PLAN = [
    ("%threads = index.constant 128 : index", "%threads = index.constant 1 : index", 2),
    ("kernel.launch.config workgroups(%groups, %c1, %c1) workgroup_size(%threads, %c1, %c1) : index",
     "kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index", 1),
]

# file (relative to program/) -> {kernel symbol: [(old, new, expected_count)]}
PATCHES = {
    "kernel/ple_cache.loom": {"flash_next_ple_cache_plan": SERIAL_PLE_PLAN},
}

# file (relative to program/) -> [(old, new, expected_count)] over the whole file.
FILE_EDITS = {
    # The fused QKV contraction returns a 16x8 f32 accumulator bank (128
    # lanes). AMD keeps it in VGPRs; AIR carriers stop at 16 lanes, and the
    # epilogue's dynamic row extract (%tile[%ord] in a rolled loop) leaves the
    # bank whole, so target legalization rebuilds it as a 128-lane vector that
    # Metal rejects (TARGET/002). Unrolling the eight-iteration epilogue makes
    # every row index constant, so the bank splits into rows.
    # qsa_index_matrix does not compile on Metal: SUBRANGE/009 on its token
    # row, then SUBRANGE/024 on the expanded wave32 fragment store with a
    # dynamic output width, then TARGET/002 on its loop-carried 8x8 f32 bank.
    # Its own comment says it matches @qsa_index_dot to 0 ULP across all M, so
    # the projection sends every row to the dot kernels instead.
    "qsa_attention.loom": [
        ("    kernel.launch @qsa_index_matrix[%count, %width](%width, %span, %input, %weight, %output) : [index, index](index, buffer, buffer, buffer, buffer)",
         "    kernel.launch @qsa_index_dot[%count, %width](%width, %span, %input, %weight, %output) : [index, index](index, buffer, buffer, buffer, buffer)", 1),
        ("      %dots, %matrix = func.call pure @qsa_index_projection_rows(%count) : (index) -> (index, index)\n",
         "      %dots = index.add %count, %c0 : index\n", 1),
        ("        kernel.launch @qsa_index_matrix[%matrix, %width](%width, %span, %input, %weight, %output) : [index, index](index, buffer, buffer, buffer, buffer)\n",
         "", 1),
    ],
    "kernel/qsa_fused_qkv.loom": [
        ("scf.for %rf = [%c0 to %c8 step %c1] {",
         "scf.for %rf = [%c0 to %c8 step %c1] unroll {", 3),
    ],
    "shared/motif/cache/cohort.loom": [
        ("%tag = view.atomic.load %tags[%index] {ordering = relaxed, scope = device} : view<[%capacity]xi64> -> i64",
         "%tag = view.load %tags[%index] : view<[%capacity]xi64> -> i64", 1),
        ("%observed = view.atomic.cmpxchg %expected, %desired, %tags[%selected_index] {failure_ordering = relaxed, scope = device, success_ordering = relaxed} : i64, view<[%capacity]xi64> -> i64",
         "%observed = view.load %tags[%selected_index] : view<[%capacity]xi64> -> i64\n"
         "          %claimed = scalar.cmpi eq, %observed, %expected : i64\n"
         "          scf.if %claimed {\n"
         "            view.store %desired, %tags[%selected_index] : i64, view<[%capacity]xi64>\n"
         "          }", 1),
    ],
}

# Metal variants (OUT_PKG/program only). Metal has no 64-bit compare-exchange or
# atomic load (only device unsigned 64-bit min/max), so the PLE cohort
# directory (shared/motif/cache/cohort.loom, "requires native 64-bit device
# atomics") gets a Metal provider with 32-bit atomics, keeping the original's
# contract, entry bytes and thread counts. The template families
# @cohort_cache.reserve/@cohort_cache.begin choose it by target: the provider
# is target(@cohort_cache_metal) and the plan and begin kernels bind to that
# target (Metal target facts answer no identity query, so the kernel's binding
# is the witness). The native provider calls the unchanged 64-bit motif.
VARIANT_ROOT = pathlib.Path(__file__).resolve().parent / "metal_variants"
# relative to program/ -> library it follows in every program that lists it
VARIANT_FILES = {
    "shared/motif/cache/cohort_tag32.loom": "shared/motif/cache/cohort.loom",
    "kernel/head_q6_k_dot.loom": "kernel/head_q6_k.loom",
    "kernel/q8_matrix_tensor_ops.loom": "kernel/q8_matrix_pfmoe.loom",
    "kernel/qwen4_moe_tensor_ops.loom": "kernel/qwen4_moe_prefill.loom",
}
# Dense Q8_0 prefill on the Apple family 10 neural accelerators
# (metal_variants/kernel/q8_matrix_tensor_ops.loom): a priority(40) provider of
# @flash_next.q8_schedule for the 128x256 pfmoe geometry that requires the
# 32x32x32 BF16 tensor operation, so apple9 keeps the wave32 pfmoe provider.

# Metal head for one live row (metal_variants/kernel/head_q6_k_dot.loom). The
# WMMA head pads every launch to 16 rows; Metal's simdgroup_matrix throughput
# cannot carry that padded product at decode (>= 1.5 ms of FLOP per token
# against a 0.77 ms weight-streaming floor), so a single live row takes the
# per-row dot product instead. The edits make the row dot visible to the
# variant library and split each 16-row launch into the dot kernel for one
# live row and the WMMA kernel otherwise; inactive launches have no
# workgroups, as in the existing m16/m32 split.
HEAD_DOT_DECL = (
    "kernel.decl @head_q6_k_wmma_m16(%live_rows: index) launch(%expanded: i1, %x_rows: index, %epoch: buffer, %input_arg: buffer, %weight_arg: buffer, %output_arg: buffer)\n")
HEAD_M16_ARGS = "(%expanded, %x_rows, %epoch, %hidden, %head_q6, %logits) : [index](i1, index, buffer, buffer, view<417177600xi8>, buffer)"
# Routed MoE prefill seam (kernel/qwen4_moe_prefill.loom): the four prefill
# entry kernels launched by dispatch/experts.loom (@q4_moe_gate_f16_q4k,
# @q4_moe_gate_f16_q5k, @q4_moe_down_q5k_prefill, @q4_moe_down_q6k_prefill)
# call their wave32 bodies directly. The edits declare a template family
# @flash_next.q4_moe_schedule with buffers in and out and the existing launch
# geometry as schedule predicates, make each existing body the provider for
# its exact (contraction, format, geometry), and turn each kernel body into a
# template.apply. A Metal provider beside them (a VARIANT_FILES entry) can then
# take the same contract where the target has the tensor operation; apple9 and
# any target without it keep the wave32 bodies. Launch configuration is
# unchanged: workgroups = records * output tiles, 256 threads.

MOE_SCHEDULE_ARGS = (
    "%contraction: index, %format: index, %tile_rows: index, %tile_columns: index, "
    "%wave_rows: index, %wave_columns: index, %pipeline_depth: index, "
    "%input: buffer, %tasks: buffer, %weight: buffer, %up_weight: buffer, %output: buffer")
MOE_APPLY_TYPES = (
    "(index, index, index, index, index, index, index, buffer, buffer, buffer, buffer, buffer)")


def moe_provider(name, where, constants, call):
    return (
        f"template.def<@flash_next.q4_moe_schedule> device @{name}({MOE_SCHEDULE_ARGS}) "
        f"where [{where}] {{\n"
        f"  {constants}\n"
        f"  {call}\n"
        "  template.return\n"
        "}\n\n")


def moe_where(contraction, fmt, tile_columns):
    return (f"eq(%contraction, {contraction}), eq(%format, {fmt}), eq(%tile_rows, 128), "
            f"eq(%tile_columns, {tile_columns}), eq(%wave_rows, 1), eq(%wave_columns, 8), "
            "eq(%pipeline_depth, 1)")


MOE_PREFILL_ANCHOR = (
    "// Persistent prefill entry kernels (0 WGs when active_rows == 0; 1024 WGs when active_rows > 0!)\n")
MOE_SCHEDULE_DECL = (
    "// Routed prefill contraction over @q4_expert_routes records (tasks[0] =\n"
    "// record count; record = [expert, live 1..128, route ids]). Contraction 0:\n"
    "// input f16 [tokens x hidden] read at route/top_k; output f16 [routes x ffn]\n"
    "// = silu(gate)*up from F32 sums, written at route. Contraction 1: input f16\n"
    "// [routes x ffn]; output bf16 [routes x hidden], unweighted, written at\n"
    "// route. Format 2 = Q4_K, 3 = Q5_K, 4 = Q6_K. Predicates name the launch:\n"
    "// one 256-thread workgroup per (record, tile_columns) task, persistent over\n"
    "// records * output tiles. Routing weights are applied by the combine.\n"
    f"template.decl @flash_next.q4_moe_schedule({MOE_SCHEDULE_ARGS})\n\n")
MOE_DEFAULT_PROVIDERS = (
    moe_provider("q4_moe_gate_f16_q4k_wave32", moe_where(0, 2, 64),
                 "%f = scalar.constant false : i1 %tr = scalar.constant true : i1",
                 "func.call @q4_moe_gate_f16_qk(%f, %tr, %f, %input, %tasks, %weight, %up_weight, %output) : (i1, i1, i1, buffer, buffer, buffer, buffer, buffer)")
    + moe_provider("q4_moe_gate_f16_q5k_wave32", moe_where(0, 3, 64),
                   "%tr = scalar.constant true : i1 %fl = scalar.constant false : i1",
                   "func.call @q4_moe_gate_f16_qk(%tr, %tr, %fl, %input, %tasks, %weight, %up_weight, %output) : (i1, i1, i1, buffer, buffer, buffer, buffer, buffer)")
    + moe_provider("q4_moe_down_q5k_wave32", moe_where(1, 3, 128),
                   "%tr = scalar.constant true : i1 %fl = scalar.constant false : i1",
                   "func.call @q4_moe_down_q5k(%tr, %fl, %input, %tasks, %weight, %output) : (i1, i1, buffer, buffer, buffer, buffer)")
    + moe_provider("q4_moe_down_q6k_wave32", moe_where(1, 4, 128),
                   "%fl = scalar.constant false : i1",
                   "func.call @q4_moe_down_q6k_w32(%fl, %input, %tasks, %weight, %output) : (i1, buffer, buffer, buffer, buffer)"))


def moe_apply(contraction, fmt, tile_columns, weight, up_weight):
    return (
        f"  %s_ct = index.constant {contraction} : index %s_fm = index.constant {fmt} : index "
        f"%s_tr = index.constant 128 : index %s_tc = index.constant {tile_columns} : index\n"
        "  %s_one = index.constant 1 : index %s_eight = index.constant 8 : index\n"
        "  template.apply<@flash_next.q4_moe_schedule>(%s_ct, %s_fm, %s_tr, %s_tc, %s_one, "
        f"%s_eight, %s_one, %input, %tasks, {weight}, {up_weight}, %output) : {MOE_APPLY_TYPES}\n")


# The kernel call sites are rewritten before the providers are inserted,
# since the providers repeat the same call lines.
MOE_PREFILL_EDITS = [
    ("  func.call @q4_moe_gate_f16_qk(%f, %tr, %f, %input, %tasks, %gate, %up, %output) : (i1, i1, i1, buffer, buffer, buffer, buffer, buffer)\n",
     moe_apply(0, 2, 64, "%gate", "%up"), 1),
    ("  func.call @q4_moe_gate_f16_qk(%tr, %tr, %fl, %input, %tasks, %gate, %up, %output) : (i1, i1, i1, buffer, buffer, buffer, buffer, buffer)\n",
     moe_apply(0, 3, 64, "%gate", "%up"), 1),
    ("  func.call @q4_moe_down_q5k(%tr, %fl, %input, %tasks, %weight, %output) : (i1, i1, buffer, buffer, buffer, buffer)\n",
     moe_apply(1, 3, 128, "%weight", "%weight"), 1),
    ("  func.call @q4_moe_down_q6k_w32(%fl, %input, %tasks, %weight, %output) : (i1, buffer, buffer, buffer, buffer)\n",
     moe_apply(1, 4, 128, "%weight", "%weight"), 1),
    (MOE_PREFILL_ANCHOR,
     MOE_SCHEDULE_DECL + MOE_DEFAULT_PROVIDERS + MOE_PREFILL_ANCHOR, 1),
]

# file (relative to program/) -> [(old, new, expected_count)] over the whole file.
VARIANT_EDITS = {
    "kernel/qwen4_moe_prefill.loom": MOE_PREFILL_EDITS,
    "kernel/ple_cache.loom": [
        ("func.decl @cohort_cache_reserve(%capacity: index, %ways: index, %tags: view<[%capacity]xi64>, %generation: i64, %row_word: i32) -> (index, i1)\n",
         "metal.target<apple9> @cohort_cache_metal\n\n"
         "template.decl @cohort_cache.reserve(%capacity: index, %ways: index, %tags: view<[%capacity]xi64>, %generation: i64, %row_word: i32) -> (index, i1)\n", 1),
        ("func.decl @cohort_cache_begin(%capacity: index, %directory: view<[%capacity]xi64>, %previous: i64) -> (i64)\n",
         "template.decl @cohort_cache.begin(%capacity: index, %directory: view<[%capacity]xi64>, %previous: i64) -> (i64)\n", 1),
        ("kernel.def @flash_next_ple_cache_plan() {",
         "kernel.def target(@cohort_cache_metal) @flash_next_ple_cache_plan() {", 1),
        ("kernel.def @flash_next_ple_cache_begin() {",
         "kernel.def target(@cohort_cache_metal) @flash_next_ple_cache_begin() {", 1),
        ("%selected, %read = func.call @cohort_cache_reserve(",
         "%selected, %read = template.apply<@cohort_cache.reserve>(", 1),
        ("%generation = func.call @cohort_cache_begin(",
         "%generation = template.apply<@cohort_cache.begin>(", 1),
    ],
    "kernel/head_q6_k.loom": [
        ("func.def inline @head_q6k_dot_row_m1(",
         "func.def public inline @head_q6k_dot_row_m1(", 1),
    ],
    "head.loom": [
        (HEAD_DOT_DECL,
         HEAD_DOT_DECL + "\n" + HEAD_DOT_DECL.replace("@head_q6_k_wmma_m16(", "@head_q6_k_dot_m1("), 1),
        ("    scf.if %only_m16_h {\n"
         "      kernel.launch @head_q6_k_wmma_m16[%live_rows]" + HEAD_M16_ARGS + "\n",
         "    %c1_dot = index.constant 1 : index\n"
         "    %one_row = index.cmp ule, %live_rows, %c1_dot : index\n"
         "    scf.if %only_m16_h {\n"
         "      %dot_rows = scf.select %one_row, %live_rows, %c0_h : index\n"
         "      %wmma_rows = scf.select %one_row, %c0_h, %live_rows : index\n"
         "      command.concurrent {\n"
         "        kernel.launch @head_q6_k_dot_m1[%dot_rows]" + HEAD_M16_ARGS + "\n"
         "        kernel.launch @head_q6_k_wmma_m16[%wmma_rows]" + HEAD_M16_ARGS + "\n"
         "      }\n", 1),
        ("      %m16_rows = scf.select %is_le16, %live_rows, %c0_h : index\n",
         "      %le16_rows = scf.select %is_le16, %live_rows, %c0_h : index\n"
         "      %dot_rows = scf.select %one_row, %live_rows, %c0_h : index\n"
         "      %m16_rows = scf.select %one_row, %c0_h, %le16_rows : index\n", 1),
        ("        kernel.launch @head_q6_k_wmma_m16[%m16_rows]" + HEAD_M16_ARGS + "\n",
         "        kernel.launch @head_q6_k_dot_m1[%dot_rows]" + HEAD_M16_ARGS + "\n"
         "        kernel.launch @head_q6_k_wmma_m16[%m16_rows]" + HEAD_M16_ARGS + "\n", 1),
    ],
}

# KERNEL CONTRACT FIX (not a compiler workaround, bd-28z.8.21.21): align(2)
# on the Q6_K 210-byte super-block i32 views; see metal_q6k_align.py and
# Q6K_ALIGN_EDITS.txt.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from metal_q6k_align import Q6K_ALIGN_LINES, q6k_aligned  # noqa: E402

for _rel, _lines in Q6K_ALIGN_LINES.items():
    VARIANT_EDITS.setdefault(_rel, []).extend((old, q6k_aligned(old), n) for old, n in _lines)

# Variants whose code program_wa already replaces with a workaround: the PLE
# cohort directory runs as a serial plan there (PATCHES, FILE_EDITS).
WORKAROUND_SUPERSEDED = {
    "shared/motif/cache/cohort_tag32.loom",
    "kernel/ple_cache.loom",
}

# Presets added to model.json. Same service/variant/programs as vision-mtp.
EXTRA_PRESETS = {
    # Target-only decoding with a modest context, for bring-up. Retargeted
    # kernels only.
    "vision-metal": {
        "service": "vision-chat",
        "variant": "ud-q4-k-xl-vision-mtp",
        "programs": "vision-source",
        "options": {"sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}},
        "execution": {
            "rows": 4,
            "context_capacity": 65536,
            "prefill_capacity": 4096,
            "draft_depth": 0,
            "continuation_epochs": 1,
            "checkpoint_capacity": 4,
            "max_tokens": 8192,
        },
    },
}
# Same execution, but the program with the temporary kernel workarounds.
EXTRA_PRESETS["vision-metal-workaround"] = dict(
    EXTRA_PRESETS["vision-metal"], programs="vision-source-workaround")

TOP_LEVEL = re.compile(
    r"^(kernel\.def|func\.def|func\.decl|low\.func\.def|template\.|config\.|amdgpu\.target|metal\.target)")


def patch_kernel(text, name, edits):
    lines = text.split("\n")
    begin = next(i for i, l in enumerate(lines)
                 if l.startswith("kernel.def ") and f"@{name}(" in l)
    end = next((i for i in range(begin + 1, len(lines)) if TOP_LEVEL.match(lines[i])), len(lines))
    body = "\n".join(lines[begin:end])
    for old, new, count in edits:
        found = body.count(old)
        if found == 0 or (count is not None and found != count):
            raise SystemExit(f"{name}: expected {count} of {old!r}, found {found}")
        body = body.replace(old, new)
    lines[begin:end] = body.split("\n")
    return "\n".join(lines)


def adapt(rel, text, workaround):
    text, retargeted = AMD_TARGET.subn(r"metal.target<apple9> \1 {subgroup_size = 32}", text)
    assert "amdgpu.target" not in text, rel
    varied = rel in VARIANT_EDITS and not (workaround and rel in WORKAROUND_SUPERSEDED)
    if varied:
        for old, new, count in VARIANT_EDITS[rel]:
            found = text.count(old)
            if found != count:
                raise SystemExit(f"{rel}: expected {count} of {old!r}, found {found}")
            text = text.replace(old, new)
    if not workaround:
        return text, bool(retargeted) or varied
    for name, edits in PATCHES.get(rel, {}).items():
        text = patch_kernel(text, name, edits)
    for old, new, count in FILE_EDITS.get(rel, []):
        found = text.count(old)
        if found != count:
            raise SystemExit(f"{rel}: expected {count} of {old!r}, found {found}")
        text = text.replace(old, new)
    changed = retargeted or varied or rel in PATCHES or rel in FILE_EDITS
    return text, changed


def mirror_program(source, out, name, workaround):
    written = 0
    for path in sorted((source / "program").rglob("*")):
        rel = path.relative_to(source / "program")
        dst = out / name / rel
        if path.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".loom":
            text, changed = adapt(str(rel), path.read_text(), workaround)
            if changed:
                dst.write_text(text)
                written += 1
                continue
        os.symlink(path, dst)
    for rel in VARIANT_FILES:
        if workaround and rel in WORKAROUND_SUPERSEDED:
            continue
        shutil.copyfile(VARIANT_ROOT / VARIANT_SOURCES.get(rel, rel), out / name / rel)
        written += 1
    return written


def rewrite_program_paths(value, name):
    if isinstance(value, str):
        if value == "program":
            return name
        return name + value[len("program"):] if value.startswith("program/") else value
    if isinstance(value, list):
        return [rewrite_program_paths(v, name) for v in value]
    if isinstance(value, dict):
        return {k: rewrite_program_paths(v, name) for k, v in value.items()}
    return value


def add_m1_dot():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import metal_m1_dot
    assert not set(metal_m1_dot.M1_VARIANT_FILES) & set(VARIANT_FILES)
    VARIANT_FILES.update(metal_m1_dot.M1_VARIANT_FILES)
    for rel, edits in metal_m1_dot.M1_VARIANT_EDITS.items():
        VARIANT_EDITS.setdefault(rel, []).extend(edits)


def add_fused_tensor_ops():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import metal_fused_tensor_ops
    assert not set(metal_fused_tensor_ops.FUSED_VARIANT_FILES) & set(VARIANT_FILES)
    VARIANT_FILES.update(metal_fused_tensor_ops.FUSED_VARIANT_FILES)
    for rel, edits in metal_fused_tensor_ops.FUSED_VARIANT_EDITS.items():
        VARIANT_EDITS.setdefault(rel, []).extend(edits)


# program-relative variant path -> file under VARIANT_ROOT copied in its place.
VARIANT_SOURCES = {}


def add_gemm_1x1():
    # 1x1 SIMD-group tiling of the @gdn_fused_projection tensor-op provider
    # (metal_variants/kernel/gdn_fusion_tensor_ops_1x1.loom); same family,
    # priority, grid, stage and epilogue as the 4x1 provider it replaces.
    rel = "kernel/gdn_fusion_tensor_ops.loom"
    assert rel in VARIANT_FILES, "--metal-gemm-1x1 needs the fused tensor-op providers"
    VARIANT_SOURCES[rel] = "kernel/gdn_fusion_tensor_ops_1x1.loom"


def add_moe_1x1(mode):
    # 1x1 SIMD-group tiling of the routed MoE prefill tensor-op providers
    # (metal_variants/kernel/qwen4_moe_tensor_ops_<mode>.loom); same family,
    # predicates, priority, grid, arena and epilogues as the 1x2 providers.
    rel = "kernel/qwen4_moe_tensor_ops.loom"
    assert rel in VARIANT_FILES and rel not in VARIANT_SOURCES
    VARIANT_SOURCES[rel] = f"kernel/qwen4_moe_tensor_ops_{mode}.loom"


def add_hc_tensor_ops():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import metal_hc_tensor_ops
    assert not set(metal_hc_tensor_ops.HC_VARIANT_FILES) & set(VARIANT_FILES)
    VARIANT_FILES.update(metal_hc_tensor_ops.HC_VARIANT_FILES)
    for rel, edits in metal_hc_tensor_ops.HC_VARIANT_EDITS.items():
        VARIANT_EDITS.setdefault(rel, []).extend(edits)


def add_hc_1x1(up, down):
    # 1x1 SIMD-group tiling of the HC prefill tensor-op providers; the file
    # replaces kernel/hc_tensor_ops.loom (same families, priority and grid).
    rel = "kernel/hc_tensor_ops.loom"
    assert rel in VARIANT_FILES and rel not in VARIANT_SOURCES, \
        "--metal-hc-*-1x1 needs the HC tensor-op providers"
    VARIANT_SOURCES[rel] = {(True, False): "kernel/hc_tensor_ops_up1.loom",
                            (False, True): "kernel/hc_tensor_ops_dn1.loom",
                            (True, True): "kernel/hc_tensor_ops_1x1.loom"}[(up, down)]


HC_1X1_FLAGS = {"--metal-hc-up-1x1", "--metal-hc-down-1x1"}


def add_moe_rowdot():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import metal_moe_rowdot
    assert not set(metal_moe_rowdot.ROWDOT_VARIANT_FILES) & set(VARIANT_FILES)
    VARIANT_FILES.update(metal_moe_rowdot.ROWDOT_VARIANT_FILES)
    for rel, edits in metal_moe_rowdot.ROWDOT_VARIANT_EDITS.items():
        VARIANT_EDITS.setdefault(rel, []).extend(edits)


def add_rows4(mode):
    # Row-dot providers for 1-4 row decode packets (metal_rows4.py); edits
    # run after the m1 dot edits, whose launch sites they rename.
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import metal_rows4
    files, edits = metal_rows4.rows4_variant(mode)
    assert not set(files) & set(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


def add_dec_tops(hcd=False):
    # Tensor-op providers for 1-4 row decode packets (metal_dec_tops.py); edits
    # run after the m1 dot edits, whose launch sites they rename.
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import metal_dec_tops
    files, edits = metal_dec_tops.dec_tops_variant(
        {"hc_down_m1_rowdot": "dthcd_m16s32u1"} if hcd else None)
    assert not set(files) & set(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


def add_head_q6k_fast(flag):
    # Vocabulary head provider for 1-4 row decode packets (metal_head_q6k_fast.py);
    # edits run after the m1 dot edits, whose head launch sites they rename.
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import metal_head_q6k_fast
    files, edits = metal_head_q6k_fast.head_fast_variant(metal_head_q6k_fast.FLAGS[flag])
    assert not set(files) & set(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


HEAD_FAST_FLAGS = {"--metal-head-q6k-fast"} | {
    f"--metal-head-q6k-fast-{c}" for c in ("r1w8", "r2w8", "r4w8", "r2w4", "r4w4",
                                           "r1w8n", "r2w8n", "r2w4n", "r4w8n")}


def add_attn_tensor_ops():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import metal_attn_tensor_ops
    assert not set(metal_attn_tensor_ops.ATTN_VARIANT_FILES) & set(VARIANT_FILES)
    VARIANT_FILES.update(metal_attn_tensor_ops.ATTN_VARIANT_FILES)
    for rel, edits in metal_attn_tensor_ops.ATTN_VARIANT_EDITS.items():
        VARIANT_EDITS.setdefault(rel, []).extend(edits)


def add_gdn_recur(choice):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import metal_gdn_prefill
    files, edits = metal_gdn_prefill.gdn_recur_variant(choice)
    assert not set(files) & set(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


def add_shared_tensor_ops():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import metal_gdn_prefill
    assert not set(metal_gdn_prefill.SHARED_VARIANT_FILES) & set(VARIANT_FILES)
    VARIANT_FILES.update(metal_gdn_prefill.SHARED_VARIANT_FILES)
    for rel, edits in metal_gdn_prefill.SHARED_VARIANT_EDITS.items():
        VARIANT_EDITS.setdefault(rel, []).extend(edits)


GDN_RECUR_FLAGS = {"--metal-gdn-recur-r1w2", "--metal-gdn-recur-r1w4", "--metal-gdn-recur-r1w8",
                   "--metal-shared-tensor-ops"}


def add_gdn_chunk(flags):
    # Chunked gated-delta prefill recurrence (metal_gdn_chunk.py); after
    # add_gdn_recur, whose launch-site names it edits.
    import metal_gdn_chunk
    files, edits = metal_gdn_chunk.gdn_chunk_variant(flags)
    assert not set(files) & set(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


GDN_CHUNK_FLAGS = {"--metal-gdn-chunked"}


def add_gdn_chunk_tf32(flags):
    # Chunked gated-delta prefill on the neural accelerators
    # (metal_gdn_chunk_tf32.py); after add_gdn_recur, as add_gdn_chunk.
    import metal_gdn_chunk_tf32
    assert not flags & GDN_CHUNK_FLAGS, "at most one --metal-gdn-chunked* flag"
    files, edits = metal_gdn_chunk_tf32.gdn_chunk_tf32_variant(flags)
    assert not set(files) & set(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


GDN_CHUNK_TF32_FLAGS = {"--metal-gdn-chunked-tf32"}


def add_gdn_chunk_2b(flags):
    # Two-barrier form of the --metal-gdn-chunked-tf32 kernel (metal_gdn_chunk_2b.py).
    import metal_gdn_chunk_2b
    files, edits = metal_gdn_chunk_2b.gdn_chunk_2b_variant(flags)
    assert not set(files) & set(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


from metal_gdn_chunk_2b import ALL as _GDN2B_ALL, FLAGS as _GDN2B  # noqa: E402

GDN_CHUNK_2B_FLAGS = set(_GDN2B)


def add_prep(flags):
    # QSA attention-preparation tensor-op providers (metal_prep_tensor_ops.py).
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import metal_prep_tensor_ops
    files, edits, sources = metal_prep_tensor_ops.prep_variants(flags)
    assert not set(files) & set(VARIANT_FILES)
    for rel in sources:
        assert rel in VARIANT_FILES and rel not in VARIANT_SOURCES, rel
    VARIANT_FILES.update(files)
    VARIANT_SOURCES.update(sources)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


PREP_FLAGS = {"--metal-qnr-1x1", "--metal-index-tensor-ops", "--metal-kv-tensor-ops"}


def add_q8_int8():
    # Int8 tensor-op route for the dense Q8_0 prefill projection (metal_q8_int8.py).
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import metal_q8_int8
    assert not set(metal_q8_int8.Q8_INT8_VARIANT_FILES) & set(VARIANT_FILES)
    VARIANT_FILES.update(metal_q8_int8.Q8_INT8_VARIANT_FILES)
    for rel, edits in metal_q8_int8.Q8_INT8_VARIANT_EDITS.items():
        VARIANT_EDITS.setdefault(rel, []).extend(edits)


def add_route_ba(flags):
    # Prefill router / GDN beta-alpha launch-site swaps (metal_route_ba.py).
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import metal_route_ba
    files, edits = metal_route_ba.route_ba_variant(*metal_route_ba.choices(flags))
    assert not set(files) & set(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


ROUTE_BA_FLAGS = {"--metal-route-split", "--metal-route-split-ks2",
                  "--metal-gdn-ba-fast", "--metal-gdn-ba-fast-c2"}


def add_q8_stg(flags):
    # Workgroup-staged dense Q8_0 prefill projection kernels (metal_q8_stg.py).
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import metal_q8_stg
    files, edits = metal_q8_stg.q8_stg_variant(metal_q8_stg.choice(flags))
    assert not set(files) & set(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


Q8_STG_FLAGS = {"--metal-q8-stg", "--metal-q8-stg-w2", "--metal-q8-stg-p1"}


def add_hc_moe_combine():
    # Decode routed-expert combine fused into the HC combine + normalize
    # (metal_hc_moe_combine.py).
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import metal_hc_moe_combine
    files, edits = metal_hc_moe_combine.hc_moe_variant()
    assert not set(files) & set(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


HC_MOE_FLAGS = {"--metal-hc-moe-combine"}


def add_qsa_partial_split():
    # Tensor-op split-decode attention partial (metal_qsa_partial_split.py).
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import metal_qsa_partial_split
    files, edits = metal_qsa_partial_split.qsa_partial_split_variant()
    assert not set(files) & set(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


QSA_SPLIT_FLAGS = {"--metal-qsa-partial-split"}


def add_no_verify_timestamps():
    # Drops the three host-executed queue timestamps of @epoch_once.
    rel = "shared/program/text/qwen3_8/epoch.loom"
    VARIANT_EDITS.setdefault(rel, []).extend([
        ("  scf.if %verify {\n"
         "    %started = func.call @timestamp(%results, %c0_2) : (ptr<@HalBuffer>, i64) -> (i64)\n"
         "  }\n", "", 1),
        ("  scf.if %verify {\n"
         "    %target_offset = scalar.constant 8 : i64\n"
         "    %target_started = func.call @timestamp(%results, %target_offset) : (ptr<@HalBuffer>, i64) -> (i64)\n"
         "  }\n", "", 1),
        ("    %end_offset = scalar.constant 16 : i64\n"
         "    %measured = func.call @timestamp(%results, %end_offset) : (ptr<@HalBuffer>, i64) -> (i64)\n",
         "", 1),
        ("    scf.yield %measured : i64\n", "    scf.yield %computed : i64\n", 1),
    ])


NO_TIMESTAMP_FLAGS = {"--metal-no-verify-timestamps"}


def add_stage_seq():
    # Proposal + PLE requests and verify + catch-up stage sequences
    # (metal_stage_seq.py); edits run after the no-timestamp edits.
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import metal_stage_seq
    for rel, rel_edits in metal_stage_seq.stage_seq_edits().items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


STAGE_SEQ_FLAGS = {"--metal-stage-seq"}


def add_ple_device(flags):
    # Device-resident PLE table and device cache fill (metal_ple_device.py);
    # edits run after the stage-sequence edits.
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import metal_ple_device
    files, edits = metal_ple_device.ple_device_variant(
        unsplit="--metal-ple-device-unsplit" in flags)
    assert not set(files) & set(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


PLE_DEVICE_FLAGS = {"--metal-ple-device", "--metal-ple-device-unsplit"}


def add_dec_tops2(flags):
    # Per-shape dec_tops configurations (metal_dec_tops2.py); edits run after
    # the dec_tops edits, whose launch sites and declarations they extend.
    import metal_dec_tops2
    files, edits = metal_dec_tops2.dec_tops2_variant(metal_dec_tops2.choice_from_flags(flags))
    assert not set(files) & set(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


from metal_dec_tops2 import DEC_TOPS2_FLAGS  # noqa: E402


def add_hc_down_splitk(flag):
    # Split-K hyper-connection down provider (metal_hc_down_splitk.py); edits
    # run after the m1 dot edits, whose launch sites they rename.
    import metal_hc_down_splitk
    files, edits = metal_hc_down_splitk.hc_down_splitk_variant(flag)
    assert not set(files) & set(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


from metal_hc_down_splitk import FLAGS as _HCDSK  # noqa: E402

HC_DOWN_SPLITK_FLAGS = set(_HCDSK)


def add_hc_up_splitk(flag):
    # Wide-grid hyper-connection up + mix provider (metal_hc_up_splitk.py);
    # edits run after the m1 dot edits, whose launch sites they rename.
    import metal_hc_up_splitk
    files, edits = metal_hc_up_splitk.hc_up_splitk_variant(flag)
    assert not set(files) & set(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


from metal_hc_up_splitk import FLAGS as _HCUSK  # noqa: E402

HC_UP_SPLITK_FLAGS = set(_HCUSK)


def add_hc_up_kloop(flag):
    # Register-light four-row hyper-connection up + mix provider
    # (metal_hc_up_kloop.py); renames the dot_packet 3 launch.
    import metal_hc_up_kloop
    files, edits = metal_hc_up_kloop.hc_up_kloop_variant(flag)
    assert not set(files) & set(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


from metal_hc_up_kloop import FLAGS as _HCUK  # noqa: E402

HC_UP_KLOOP_FLAGS = set(_HCUK)


def add_hc_up_live(flag):
    # Live-row bound of the --metal-hc-up-kloop kernel (metal_hc_up_live.py).
    import metal_hc_up_live
    files, edits = metal_hc_up_live.hc_up_live_variant(flag)
    assert not set(files) & set(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


from metal_hc_up_live import FLAGS as _HCUL  # noqa: E402

HC_UP_LIVE_FLAGS = set(_HCUL)


def add_shared_splitk(flag):
    # Token-round shared-expert gate+up provider (metal_shared_splitk.py);
    # edits run after the moe rowdot edits, whose launch site they rename.
    import metal_shared_splitk
    files, edits = metal_shared_splitk.shared_splitk_variant(flag)
    assert not set(files) & set(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


from metal_shared_splitk import FLAGS as _SHSK  # noqa: E402

SHARED_SPLITK_FLAGS = set(_SHSK)


def add_route_tail():
    # Router projection + selection in one launch (metal_route_tail.py); edits
    # run after the m1 dot edits, whose router launch pair they replace.
    import metal_route_tail
    files, edits = metal_route_tail.route_tail_variant()
    assert not set(files) & set(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


from metal_route_tail import FLAGS as _ROUTE_TAIL  # noqa: E402

ROUTE_TAIL_FLAGS = set(_ROUTE_TAIL)


def add_head_r4(flag):
    # Token-round vocabulary head provider (metal_head_r4.py); edits run after
    # the m1 dot edits, whose head launch sites they rename.
    import metal_head_r4
    files, edits = metal_head_r4.head_r4_variant(flag)
    assert not set(files) & set(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


from metal_head_r4 import FLAGS as _HEAD_R4  # noqa: E402

HEAD_R4_FLAGS = set(_HEAD_R4)


def add_q8_2x1(flags):
    # 2x1 tiling of the dense Q8_0 prefill tensor-op provider (metal_q8_2x1.py):
    # a new priority-41 provider file linked late; no launch-site edits.
    import metal_q8_2x1
    files, sources = metal_q8_2x1.q8_2x1_variant(flags, VARIANT_FILES, VARIANT_SOURCES)
    VARIANT_FILES.update(files)
    VARIANT_SOURCES.update(sources)


from metal_q8_2x1 import FLAGS as _Q8_2X1  # noqa: E402

Q8_2X1_FLAGS = set(_Q8_2X1)


def add_q8_qx(flags):
    # Traversal / read-ahead variants of the dense Q8_0 prefill tensor-op
    # provider (metal_q8_qx.py): a new priority-41 provider file linked late.
    import metal_q8_qx
    files, sources = metal_q8_qx.q8_qx_variant(flags, VARIANT_FILES, VARIANT_SOURCES)
    VARIANT_FILES.update(files)
    VARIANT_SOURCES.update(sources)


from metal_q8_qx import FLAGS as _Q8_QX  # noqa: E402

Q8_QX_FLAGS = set(_Q8_QX)


def add_q8_acc(flags):
    # Grouped-address and accelerator-accumulated dense Q8_0 prefill tiles
    # (metal_q8_acc.py): a new priority-42 provider file linked late.
    import metal_q8_acc
    files, sources = metal_q8_acc.q8_acc_variant(flags, VARIANT_FILES, VARIANT_SOURCES)
    VARIANT_FILES.update(files)
    VARIANT_SOURCES.update(sources)


from metal_q8_acc import FLAGS as _Q8_ACC  # noqa: E402

Q8_ACC_FLAGS = set(_Q8_ACC)


def add_moe_stgf(flags):
    # Header-amortized / fused-operand staged MoE prefill providers
    # (metal_moe_stgf.py): a new priority-41 provider file linked late.
    import metal_moe_stgf
    VARIANT_FILES.update(metal_moe_stgf.moe_stgf_variant(flags, VARIANT_FILES, VARIANT_SOURCES))


from metal_moe_stgf import FLAGS as _MOE_STGF  # noqa: E402

MOE_STGF_FLAGS = set(_MOE_STGF)


def add_moe_kinv():
    # Record-independent MoE gate/up sums (metal_moe_kinv.py): another source
    # of the --metal-moe-stga provider file.
    import metal_moe_kinv
    VARIANT_SOURCES.update(metal_moe_kinv.moe_kinv_sources(VARIANT_FILES, VARIANT_SOURCES))


from metal_moe_kinv import FLAGS as _MOE_KINV  # noqa: E402

MOE_KINV_FLAGS = set(_MOE_KINV)


def add_moe_mg(flags):
    # Routed MoE prefill kernels (metal_moe_mg.py); runs after add_route_tops.
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import metal_moe_mg
    metal_moe_mg.apply(flags, VARIANT_FILES)


from metal_moe_mg import FLAGS as _MOE_MG  # noqa: E402

MOE_MG_FLAGS = set(_MOE_MG)


def add_attn_b256(flag):
    # 256-key batched tensor-op prefill attention (metal_attn_b256.py).
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import metal_attn_b256
    files, edits = metal_attn_b256.variant(flag)
    assert not set(files) & set(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


ATTN_B256_FLAGS = {"--metal-attn-b256", "--metal-attn-b256a"}


def add_rows16():
    # Row-dot packets of up to 16 rows (metal_rows16.py); runs after every
    # other hook, so each edit sees the final launch site.
    import metal_rows16
    for rel, rel_edits in metal_rows16.ROWS16_EDITS.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


from metal_rows16 import FLAGS as _ROWS16  # noqa: E402

ROWS16_FLAGS = set(_ROWS16)


def add_attn_gdn_pf(flags):
    # Software-pipelined attention provider / threadgroup-resident GDN stage
    # (metal_attn_gdn_pf.py): in-place replacements of existing variant files.
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import metal_attn_gdn_pf
    VARIANT_SOURCES.update(metal_attn_gdn_pf.sources(flags, VARIANT_FILES, VARIANT_SOURCES))


ATTN_GDN_PF_FLAGS = {"--metal-attn-hv", "--metal-attn-pf", "--metal-attn-pf2", "--metal-gdn-tg32"}


def add_rx1(flags):
    # Prefill router / GDN beta-alpha / HC down variants (metal_rx1.py); runs
    # after every other hook, so the router edit sees --metal-route-split.
    import metal_rx1
    files, edits, sources = metal_rx1.rx1_variant(flags, VARIANT_FILES, VARIANT_SOURCES)
    assert not set(files) & set(VARIANT_FILES)
    VARIANT_FILES.update(files)
    VARIANT_SOURCES.update(sources)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


from metal_rx1 import FLAGS as _RX1  # noqa: E402

RX1_FLAGS = set(_RX1)


def add_decode_port(flags):
    # Small-row launch reroutes (metal_decode_port.py); runs after every other
    # hook, so each edit sees the final launch site.
    import metal_decode_port
    for rel, rel_edits in metal_decode_port.decode_port_variant(flags).items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


from metal_decode_port import FLAGS as _DECODE_PORT  # noqa: E402

DECODE_PORT_FLAGS = set(_DECODE_PORT)


def add_dec_tops_pipe(flags):
    # Read-ahead dense decode providers (metal_dec_tops_pipe.py); edits run
    # after the dec tops edits, whose launch sites they rename.
    import metal_dec_tops_pipe
    files, edits = metal_dec_tops_pipe.dec_tops_pipe_variant(flags)
    assert not set(files) & set(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


from metal_dec_tops_pipe import FLAGS as _DEC_TOPS_PIPE  # noqa: E402

DEC_TOPS_PIPE_FLAGS = set(_DEC_TOPS_PIPE)


def add_route_tops(flags):
    # Neural-accelerator prefill router / GDN beta-alpha / MoE gate on BF16
    # activations (metal_route_tops.py); runs after every other hook.
    import metal_route_tops
    files, edits = metal_route_tops.route_tops_variant(flags, VARIANT_FILES)
    assert not set(files) & set(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


from metal_route_tops import FLAGS as _ROUTE_TOPS  # noqa: E402

ROUTE_TOPS_FLAGS = set(_ROUTE_TOPS)


def add_prefill_pf2(flags):
    # K-loop read-ahead copies of linked prefill tensor-op providers
    # (metal_prefill_pf2.py); runs after every other hook.
    import metal_prefill_pf2
    VARIANT_SOURCES.update(metal_prefill_pf2.prefill_pf2_sources(flags, VARIANT_FILES, VARIANT_SOURCES))


from metal_prefill_pf2 import FLAGS as _PREFILL_PF2  # noqa: E402

PREFILL_PF2_FLAGS = set(_PREFILL_PF2)


def add_hc_prefill(flags):
    # Prefill hyper-connection kernels (metal_hc_prefill.py); runs after every
    # other hook.
    import metal_hc_prefill
    files, edits = metal_hc_prefill.hc_prefill_variant(flags, VARIANT_FILES)
    assert not set(files) & set(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


from metal_hc_prefill import FLAGS as _HC_PREFILL  # noqa: E402

HC_PREFILL_FLAGS = set(_HC_PREFILL)


def add_prefill_stage(flags):
    # Prefill kernels with another workgroup-memory layout
    # (metal_prefill_stage.py); runs after every other hook.
    import metal_prefill_stage
    metal_prefill_stage.apply(flags, VARIANT_FILES, VARIANT_SOURCES, VARIANT_EDITS)


from metal_prefill_stage import FLAGS as _PREFILL_STAGE  # noqa: E402

PREFILL_STAGE_FLAGS = set(_PREFILL_STAGE)


def add_vision_tops():
    # Vision encoder matrix products on the neural accelerators
    # (metal_vision_tops.py); runs after every other hook.
    import metal_vision_tops
    files, edits = metal_vision_tops.vision_tops_variant(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


from metal_vision_tops import FLAGS as _VISION_TOPS  # noqa: E402

VISION_TOPS_FLAGS = set(_VISION_TOPS)


def add_qsa_score_tops():
    # Prefill block scorer on the neural accelerators (metal_qsa_score_tops.py);
    # runs after every other hook.
    import metal_qsa_score_tops
    files, edits = metal_qsa_score_tops.qsa_score_tops_variant(VARIANT_FILES)
    VARIANT_FILES.update(files)
    for rel, rel_edits in edits.items():
        VARIANT_EDITS.setdefault(rel, []).extend(rel_edits)


from metal_qsa_score_tops import FLAGS as _QSA_SCORE_TOPS  # noqa: E402

QSA_SCORE_TOPS_FLAGS = set(_QSA_SCORE_TOPS)


def main():
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    assert flags <= {"--metal-m1-dot", "--no-metal-m1-dot",
                     "--metal-fused-tensor-ops", "--no-metal-fused-tensor-ops",
                     "--metal-hc-tensor-ops", "--no-metal-hc-tensor-ops",
                     "--metal-moe-rowdot", "--metal-gemm-1x1",
                     "--metal-rows4", "--metal-rows4-b",
                     "--metal-attn-tensor-ops", "--metal-moe-1x1",
                     "--metal-moe-1x1h", "--metal-moe-1x1s",
                     "--metal-moe-stg", "--metal-moe-stga",
                     "--metal-q8-int8", "--metal-dec-tops", "--metal-dec-tops-hcd"} | GDN_RECUR_FLAGS | PREP_FLAGS | HC_1X1_FLAGS \
        | ROUTE_BA_FLAGS | Q8_STG_FLAGS | HEAD_FAST_FLAGS | HC_MOE_FLAGS | ATTN_GDN_PF_FLAGS \
        | QSA_SPLIT_FLAGS | NO_TIMESTAMP_FLAGS | DEC_TOPS2_FLAGS | STAGE_SEQ_FLAGS \
        | PLE_DEVICE_FLAGS | HC_DOWN_SPLITK_FLAGS | HC_UP_SPLITK_FLAGS | HC_UP_KLOOP_FLAGS | HC_UP_LIVE_FLAGS | SHARED_SPLITK_FLAGS \
        | ROUTE_TAIL_FLAGS | HEAD_R4_FLAGS | Q8_2X1_FLAGS | Q8_QX_FLAGS | Q8_ACC_FLAGS | MOE_STGF_FLAGS | RX1_FLAGS | GDN_CHUNK_FLAGS | GDN_CHUNK_TF32_FLAGS | GDN_CHUNK_2B_FLAGS \
        | DECODE_PORT_FLAGS | DEC_TOPS_PIPE_FLAGS | MOE_KINV_FLAGS | ROWS16_FLAGS | ROUTE_TOPS_FLAGS | VISION_TOPS_FLAGS | QSA_SCORE_TOPS_FLAGS | MOE_MG_FLAGS | PREFILL_PF2_FLAGS | HC_PREFILL_FLAGS | PREFILL_STAGE_FLAGS \
        | ATTN_B256_FLAGS | {"--mtp-3-streams", "--prefill-8192", "--prefill-8192-alone", "--isolate-requests", "--metal-mtp-project-tops", "--short-prompts", "--metal-q8-fine", "--metal-mtp-head-rows", "--mtp-5-streams", "--metal-ffn-overlap"} \
        and len(args) == 2, __doc__
    if "--no-metal-m1-dot" not in flags:
        add_m1_dot()
    if "--no-metal-fused-tensor-ops" not in flags:
        add_fused_tensor_ops()
    if "--no-metal-hc-tensor-ops" not in flags:
        add_hc_tensor_ops()
    if flags & HC_1X1_FLAGS:
        add_hc_1x1("--metal-hc-up-1x1" in flags, "--metal-hc-down-1x1" in flags)
    if "--metal-moe-rowdot" in flags:
        assert "--no-metal-m1-dot" not in flags, "--metal-moe-rowdot edits the m1 dot launch sites"
        add_moe_rowdot()
    rows4 = [m for m, f in (("a", "--metal-rows4"), ("b", "--metal-rows4-b")) if f in flags]
    assert len(rows4) <= 1, "at most one --metal-rows4* flag"
    for mode in rows4:
        assert "--no-metal-m1-dot" not in flags, "--metal-rows4 edits the m1 dot launch sites"
        add_rows4(mode)
    if "--metal-dec-tops" in flags:
        assert not rows4, "--metal-dec-tops and --metal-rows4* swap the same launch sites"
        assert "--no-metal-m1-dot" not in flags, "--metal-dec-tops edits the m1 dot launch sites"
        add_dec_tops("--metal-dec-tops-hcd" in flags)
    assert "--metal-dec-tops-hcd" not in flags or "--metal-dec-tops" in flags, \
        "--metal-dec-tops-hcd extends --metal-dec-tops"
    if flags & DEC_TOPS2_FLAGS:
        assert "--metal-dec-tops" in flags, "--metal-dec-tops2 extends the --metal-dec-tops launch sites"
        add_dec_tops2(flags)
    hcdsk = sorted(flags & HC_DOWN_SPLITK_FLAGS)
    assert len(hcdsk) <= 1, "at most one --metal-hc-down-splitk* flag"
    for flag in hcdsk:
        assert not rows4, "--metal-hc-down-splitk and --metal-rows4* swap the same hc_down launch sites"
        assert "--metal-dec-tops-hcd" not in flags, "--metal-hc-down-splitk and --metal-dec-tops-hcd swap the same sites"
        assert "--no-metal-m1-dot" not in flags, "--metal-hc-down-splitk edits the m1 dot launch sites"
        add_hc_down_splitk(flag)
    hcusk = sorted(flags & HC_UP_SPLITK_FLAGS)
    assert len(hcusk) <= 1, "at most one --metal-hc-up-splitk* flag"
    for flag in hcusk:
        assert not rows4, "--metal-hc-up-splitk and --metal-rows4* swap the same hc_up launch site"
        assert "--no-metal-m1-dot" not in flags, "--metal-hc-up-splitk edits the m1 dot launch sites"
        add_hc_up_splitk(flag)
    hcuk = sorted(flags & HC_UP_KLOOP_FLAGS)
    assert len(hcuk) <= 1, "at most one --metal-hc-up-kloop* flag"
    for flag in hcuk:
        assert not rows4 and not hcusk, \
            "--metal-hc-up-kloop, --metal-hc-up-splitk* and --metal-rows4* swap the same hc_up launch site"
        assert "--no-metal-m1-dot" not in flags, "--metal-hc-up-kloop edits the m1 dot launch sites"
        add_hc_up_kloop(flag)
    hcul = sorted(flags & HC_UP_LIVE_FLAGS)
    assert len(hcul) <= 1, "at most one --metal-hc-up-live* flag"
    for flag in hcul:
        assert hcuk == ["--metal-hc-up-kloop"], "--metal-hc-up-live renames the --metal-hc-up-kloop launch"
        add_hc_up_live(flag)
    shsk = sorted(flags & SHARED_SPLITK_FLAGS)
    assert len(shsk) <= 1, "at most one --metal-shared-splitk* flag"
    for flag in shsk:
        assert "--metal-moe-rowdot" in flags, "--metal-shared-splitk renames the --metal-moe-rowdot shared launch"
        add_shared_splitk(flag)
    if "--metal-route-tail" in flags:
        assert "--no-metal-m1-dot" not in flags, "--metal-route-tail replaces the m1 dot router launch pair"
        add_route_tail()
    head_fast = sorted(flags & HEAD_FAST_FLAGS)
    assert len(head_fast) <= 1, "at most one --metal-head-q6k-fast* flag"
    for flag in head_fast:
        assert not rows4, "--metal-head-q6k-fast and --metal-rows4* swap the same head launch sites"
        assert "--no-metal-m1-dot" not in flags, "--metal-head-q6k-fast edits the m1 dot head launch sites"
        add_head_q6k_fast(flag)
    for flag in sorted(flags & HEAD_R4_FLAGS):
        assert not rows4, "--metal-head-r4 and --metal-rows4* link and launch the same head provider"
        assert not head_fast, "--metal-head-r4 and --metal-head-q6k-fast* swap the same head launch sites"
        assert "--no-metal-m1-dot" not in flags, "--metal-head-r4 edits the m1 dot head launch sites"
        add_head_r4(flag)
    if "--metal-gemm-1x1" in flags:
        add_gemm_1x1()
    if "--metal-attn-tensor-ops" in flags:
        add_attn_tensor_ops()
    moe_modes = [m for m in ("1x1", "1x1h", "1x1s", "stg", "stga") if f"--metal-moe-{m}" in flags]
    assert len(moe_modes) <= 1, "at most one --metal-moe-1x1*/--metal-moe-stg* flag"
    for mode in moe_modes:
        add_moe_1x1(mode)
    recur = [c for c in ("r1w2", "r1w4", "r1w8") if f"--metal-gdn-recur-{c}" in flags]
    assert len(recur) <= 1, "at most one --metal-gdn-recur-* flag"
    for choice in recur:
        add_gdn_recur(choice)
    if flags & GDN_CHUNK_FLAGS:
        add_gdn_chunk(flags)
    if flags & GDN_CHUNK_TF32_FLAGS:
        add_gdn_chunk_tf32(flags)
    if flags & GDN_CHUNK_2B_FLAGS:
        assert flags & GDN_CHUNK_TF32_FLAGS, "--metal-gdn-chunked-2b* renames the --metal-gdn-chunked-tf32 launches"
        assert len(flags & GDN_CHUNK_2B_FLAGS - {_GDN2B_ALL}) == 1, "one --metal-gdn-chunked-2b[-b2|-p3] flag"
        assert _GDN2B_ALL not in flags or "--metal-gdn-recur-r1w8" in flags, "--metal-gdn-chunked-2b-all edits the r1w8 site"
        add_gdn_chunk_2b(flags)
    if "--metal-shared-tensor-ops" in flags:
        add_shared_tensor_ops()
    if flags & PREP_FLAGS:
        add_prep(flags)
    if "--metal-q8-int8" in flags:
        add_q8_int8()
    if flags & ROUTE_BA_FLAGS:
        add_route_ba(flags)
    if flags & Q8_STG_FLAGS:
        assert "--metal-q8-int8" not in flags, "--metal-q8-stg* and --metal-q8-int8 edit the same launch"
        add_q8_stg(flags)
    if "--metal-hc-moe-combine" in flags:
        add_hc_moe_combine()
    if "--metal-qsa-partial-split" in flags:
        add_qsa_partial_split()
    if "--metal-no-verify-timestamps" in flags:
        add_no_verify_timestamps()
    if "--metal-stage-seq" in flags:
        assert "--metal-no-verify-timestamps" in flags, \
            "--metal-stage-seq needs --metal-no-verify-timestamps (timestamps separate the pairs)"
        add_stage_seq()
    if flags & PLE_DEVICE_FLAGS:
        assert "--metal-ple-device" in flags, "--metal-ple-device-unsplit needs --metal-ple-device"
        add_ple_device(flags)
    if flags & ATTN_GDN_PF_FLAGS:
        add_attn_gdn_pf(flags)
    if flags & Q8_2X1_FLAGS:
        assert not flags & ({"--metal-q8-int8"} | Q8_STG_FLAGS), \
            "--metal-q8-2x1* and --metal-q8-int8/--metal-q8-stg* serve the same launch"
        add_q8_2x1(flags)
    if flags & MOE_KINV_FLAGS:
        assert not flags & MOE_STGF_FLAGS, \
            "--metal-moe-stgh*/--metal-moe-stgf outrank the --metal-moe-kinv providers"
        add_moe_kinv()
    if flags & MOE_STGF_FLAGS:
        add_moe_stgf(flags)
    if flags & Q8_QX_FLAGS:
        assert not flags & ({"--metal-q8-int8"} | Q8_STG_FLAGS | Q8_2X1_FLAGS), \
            "--metal-q8-qx-* and --metal-q8-int8/--metal-q8-stg*/--metal-q8-2x1* serve the same launch"
        add_q8_qx(flags)
    if flags & Q8_ACC_FLAGS:
        assert not flags & ({"--metal-q8-int8"} | Q8_STG_FLAGS | Q8_2X1_FLAGS), \
            "--metal-q8-grp*/--metal-q8-acc* and --metal-q8-int8/--metal-q8-stg*/--metal-q8-2x1* serve the same launch"
        add_q8_acc(flags)
    if flags & RX1_FLAGS:
        add_rx1(flags)
    if flags & DECODE_PORT_FLAGS:
        assert "--no-metal-m1-dot" not in flags, "the small-row reroutes need the m1 dot stages"
        add_decode_port(flags)
    if flags & ROWS16_FLAGS:
        assert "--metal-dec-tops" in flags, "--metal-rows16 widens the --metal-dec-tops launches"
        add_rows16()
    if flags & DEC_TOPS_PIPE_FLAGS:
        assert "--metal-dec-tops" in flags and not flags & DEC_TOPS2_FLAGS, \
            "--metal-dtq8-pipe*/--metal-qkvz-pipe* rename the --metal-dec-tops launch sites"
        add_dec_tops_pipe(flags)
    if flags & ROUTE_TOPS_FLAGS:
        add_route_tops(flags)
    if flags & MOE_MG_FLAGS:
        add_moe_mg(flags)
    b256 = sorted(flags & ATTN_B256_FLAGS)
    assert len(b256) <= 1, "at most one --metal-attn-b256* flag"
    for flag in b256:
        add_attn_b256(flag)
    if flags & PREFILL_PF2_FLAGS:
        add_prefill_pf2(flags)
    if flags & HC_PREFILL_FLAGS:
        add_hc_prefill(flags)
    if flags & PREFILL_STAGE_FLAGS:
        add_prefill_stage(flags)
    if flags & QSA_SCORE_TOPS_FLAGS:
        add_qsa_score_tops()
    if flags & VISION_TOPS_FLAGS:
        add_vision_tops()
    if "--metal-mtp-project-tops" in flags:
        import metal_mtp_project_tops
        VARIANT_FILES.update(metal_mtp_project_tops.mtp_project_tops_files(VARIANT_FILES))
    if "--mtp-5-streams" in flags:
        assert {"--metal-rows16", "--metal-mtp-propose-dp3"} <= flags
        import metal_mtp_5
        metal_mtp_5.add(VARIANT_EDITS)
    if "--metal-mtp-head-rows" in flags:
        import metal_mtp_head_rows
        metal_mtp_head_rows.add(VARIANT_EDITS, pathlib.Path(args[0]).resolve())
    if "--metal-q8-fine" in flags:
        import metal_q8_fine
        metal_q8_fine.add(VARIANT_EDITS, VARIANT_SOURCES)
    if "--metal-ffn-overlap" in flags:
        import metal_ffn_overlap
        metal_ffn_overlap.add(VARIANT_EDITS)
    if "--short-prompts" in flags:
        import metal_short_prompts
        metal_short_prompts.add(VARIANT_EDITS)
    if "--isolate-requests" in flags:
        assert "--metal-rows16" in flags, "--isolate-requests pairs a prefix with the 2..16-row stage"
        import metal_isolate
        metal_isolate.add(VARIANT_EDITS)
    source = pathlib.Path(args[0]).resolve()
    out = pathlib.Path(args[1])
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for entry in source.iterdir():
        if entry.name in ("program", "model.json"):
            continue
        os.symlink(entry, out / entry.name)
    clean = mirror_program(source, out, "program", workaround=False)
    patched = mirror_program(source, out, "program_wa", workaround=True)
    sources = {str(p.relative_to(source / "program")) for p in (source / "program").rglob("*.loom")}
    unused = (set(PATCHES) | set(FILE_EDITS) | set(VARIANT_EDITS) | set(VARIANT_FILES.values())) - sources
    assert not unused, unused
    assert not set(VARIANT_FILES) & sources, set(VARIANT_FILES) & sources
    model = json.loads((source / "model.json").read_text())
    model["programs"]["vision-source-workaround"] = rewrite_program_paths(
        model["programs"]["vision-source"], "program_wa")
    for program in model["programs"].values():
        libraries = program.get("libraries", [])
        directory = program.get("directory")
        if directory not in ("program", "program_wa"):
            continue
        for rel, after in VARIANT_FILES.items():
            if directory == "program_wa" and rel in WORKAROUND_SUPERSEDED:
                continue
            if f"{directory}/{after}" in libraries:
                libraries.insert(libraries.index(f"{directory}/{after}") + 1, f"{directory}/{rel}")
    for variant in model["variants"].values():
        for service in variant.get("services", {}).values():
            if "vision-source" in service.get("programs", []):
                service["programs"].append("vision-source-workaround")
    model["presets"].update(EXTRA_PRESETS)
    if "--mtp-3-streams" in flags:
        # Draft with up to three streams, decode plainly above that.
        for preset in model["presets"].values():
            if preset.get("execution", {}).get("draft_depth", 0) > 0:
                preset["execution"]["draft_stream_limit"] = 3
    if "--mtp-5-streams" in flags:
        for preset in model["presets"].values():
            if preset.get("execution", {}).get("draft_depth", 0) > 0:
                preset["execution"]["draft_stream_limit"] = 5
    if "--prefill-8192" in flags:
        # Prompts run up to 8192 tokens at a time instead of 4096.
        for preset in model["presets"].values():
            if preset.get("execution", {}).get("prefill_capacity") == 4096:
                preset["execution"]["prefill_capacity"] = 8192
                if "--prefill-8192-alone" in flags:
                    # 4096 at a time beside other requests; a long prompt's last 4
                    # tokens run apart so that the rest is saved for a follow-up.
                    # Needs a loom-serve with these fields (branch lone-prefill).
                    preset["execution"]["shared_prefill_capacity"] = 4096
                    preset["execution"]["prefix_tail"] = 4
    if "--isolate-requests" in flags:
        metal_isolate.presets(model)
    (out / "model.json").write_text(json.dumps(model, indent=2) + "\n")
    print(f"wrote {out}: program {clean} retargeted files, program_wa {patched} files, presets {sorted(EXTRA_PRESETS)}")


main()
