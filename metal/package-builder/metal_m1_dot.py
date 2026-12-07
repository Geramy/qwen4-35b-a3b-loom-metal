"""Metal one-live-row (dot_packet 2) decode routing: MMA-free row dots.

The shipped M=1 decode kernels contract each K block as a 16x16x16 product
with the single live row padded to 16 (1/16 useful for dense Q8_0). On Metal
that product runs on simdgroup_matrix and those kernels stream weights at about
a tenth of the DRAM rate. For one-token packets only, these edits send the
projections to row-dot providers: existing MMA-free kernels where the package
has them, metal_variants otherwise. The row dots sum in a different order from
the matrix kernels, as @head_q6_k_dot_m1 already does; packets with more than
one row keep the shipped kernels. make_pkg_metal.py applies M1_VARIANT_FILES
and M1_VARIANT_EDITS unless --no-metal-m1-dot is given, which leaves the
bitwise-parity package.
"""

QKVZ_DECL = (
    "kernel.decl @q8_dec_qkvz_le4_8w(%active_rows: index, %qkv_width: index, %z_width: index) "
    "launch(%qkv_cap: index, %inputs_arg: index, %qkv_w_arg: index, %z_w_arg: index, %counter_words: index, "
    "%span_arg: buffer, %input_arg: buffer, %qkv_w_buf: buffer, %z_w_buf: buffer, %qkv_arg: buffer, "
    "%z_arg: buffer, %counter_arg: buffer)\n")
QKVZ_LAUNCH_ARGS = (
    "[%workload_count, %c8192, %value_width](%tokens, %hidden, %c8192, %value_width, %counter_words_f, "
    "%span, %input, %qkv_weight, %z_weight, %qkv_f, %z, %counters_f) : [index, index, index](index, index, "
    "index, index, index, buffer, buffer, view<8192x64x34xi8>, view<4096x64x34xi8>, buffer, buffer, buffer)\n")

DENSE_DECL = (
    "kernel.decl @q8_dec_g4_le4_8w(%active_rows: index, %outputs_arg: index) launch(%inputs_arg: index, "
    "%outputs_arg: index, %span_arg: buffer, %input_arg: buffer, %weight_arg: buffer, %output_arg: buffer)\n")
DENSE_ARGS = (
    "[%r_le5, %outputs](%inputs, %outputs, %span, %input, %weight, %output) : [index, index](index, index, "
    "buffer, buffer, view<[%outputs]x[%blocks]x34xi8>, buffer)\n")
DP2_WIDE = (
    "        %is_wide_m1 = index.cmp ugt, %outputs, %c2048 : index\n"
    "        scf.if %is_wide_m1 {\n"
    "          kernel.launch @q8_dec_g4_le4_8w" + DENSE_ARGS)

# Steps, in order of the estimated decode saving; make_pkg_metal.py applies all
# of them. Each step: (variant files {file: library it follows}, edits {file:
# [(old, new, expected_count)]}).
STEP_DENSE_WIDE = (
    {"kernel/q8_m1_rowdot.loom": "kernel/q8_decode_sk8.loom"},
    {
        # GDN QKV+Z (30 launches/token): the fused branch serves dot_packet 2 and 3.
        "dispatch/projection.loom": [
            (QKVZ_DECL, QKVZ_DECL + QKVZ_DECL.replace("@q8_dec_qkvz_le4_8w(", "@q8_m1_rowdot_qkvz("), 1),
            ("        kernel.launch @q8_dec_qkvz_le4_8w" + QKVZ_LAUNCH_ARGS,
             "        scf.if %is_dp2_p {\n"
             "          kernel.launch @q8_m1_rowdot_qkvz" + QKVZ_LAUNCH_ARGS +
             "        } else {\n"
             "          kernel.launch @q8_dec_qkvz_le4_8w" + QKVZ_LAUNCH_ARGS +
             "        }\n", 1),
        ],
        # Dense split-layout projections at dot_packet 2, N > 2048 (QSA attn_q).
        "kernel/q8_projection.loom": [
            (DENSE_DECL, DENSE_DECL + DENSE_DECL.replace("@q8_dec_g4_le4_8w(", "@q8_m1_rowdot("), 1),
            (DP2_WIDE, DP2_WIDE.replace("kernel.launch @q8_dec_g4_le4_8w", "kernel.launch @q8_m1_rowdot"), 1),
        ],
    },
)

# Routed experts at dot_packet 2: the package's MMA-free routed kernels (one
# wave per (row, slot), kernel/experts.loom), which the MTP path already uses.
# They keep the routed hidden state as bf16 [tokens, 8, 512] (the scratch the
# dispatch allocates) instead of the 0-ULP kernels' f16 rows, so gate and down
# switch together. The weight views are the ones the dispatch already binds.
STEP_MOE = (
    {},
    {
        "dispatch/experts.loom": [
            ("kernel.launch @q4_gate_0ulp_m1_q4k[%workload_count]", "kernel.launch @q4_expert_gate_up_q4k[%workload_count]", 1),
            ("kernel.launch @q4_gate_0ulp_m1_q5k[%workload_count]", "kernel.launch @q4_expert_gate_up_q5k[%workload_count]", 1),
            ("kernel.launch @q4_down_0ulp_m1_q5k[%workload_count]", "kernel.launch @q4_expert_down_q5k[%workload_count]", 1),
            ("kernel.launch @q4_down_0ulp_m1_q6k[%workload_count]", "kernel.launch @q4_expert_down_q6k[%workload_count]", 1),
        ],
    },
)

# Dense split-layout projections at dot_packet 2, N <= 2048 (GDN ssm_out, QSA
# attn_output, attn_k/v and the shared-expert down: 100 launches/token), the
# same row dot as the wide case (needs STEP_DENSE_WIDE's declaration).
STEP_DENSE_NARROW = (
    {},
    {
        "kernel/q8_projection.loom": [
            ("          kernel.launch @q8_dec_g2_m1_8w" + DENSE_ARGS,
             "          kernel.launch @q8_m1_rowdot" + DENSE_ARGS, 1),
        ],
    },
)

# Hyper-connection down at dot_packet 2 (80 launches/token): the package has no
# MMA-free kernel with the low-rank plus injection contract (@hc_down publishes
# only the low-rank rows; @hc_down_inject_q8 pads to 16 rows on the matrix
# path), so a variant row dot with @hc_down_le15_mma_fast's contract.
HC_DOWN_DECL = (
    "kernel.decl @hc_down_le15_mma_fast(%active_rows: index) launch(%span_arg: buffer, %normalized_arg: buffer, "
    "%down_weight_arg: buffer, %injection_weight_arg: buffer, %lowrank_arg: buffer, %injection_arg: buffer)\n")
HC_DOWN_ARGS = (
    "[%eff_rows](%span, %normalized, %down_weight, %injection_weight, %lowrank, %injection) : [index](buffer, "
    "buffer, view<2228224xi8>, view<34816xi8>, buffer, buffer)\n")
STEP_HC_DOWN = (
    {"kernel/hc_down_m1_rowdot.loom": "kernel/hyperconnection.loom"},
    {
        "dispatch/hyperconnection.loom": [
            (HC_DOWN_DECL, HC_DOWN_DECL + HC_DOWN_DECL.replace("@hc_down_le15_mma_fast(", "@hc_down_m1_rowdot("), 1),
            ("  scf.if %is_single {\n    kernel.launch @hc_down_le15_mma_fast" + HC_DOWN_ARGS,
             "  scf.if %is_single {\n    kernel.launch @hc_down_m1_rowdot" + HC_DOWN_ARGS, 1),
        ],
    },
)

# Shared-expert gate+up for one live row (40 launches/token): the package's
# MMA-free @q4_shared_gate_up_q8 (kernel/experts.loom), same launch contract and
# bf16 [tokens, 512] SwiGLU output as @q4_shared_bf16_g1_m1_2w.
SHARED_GU_DECL = (
    "kernel.decl @q4_shared_bf16_g1_m1_2w(%active_rows: index) launch(%span_arg: buffer, %input_arg: buffer, "
    "%gate_arg: buffer, %up_arg: buffer, %output_arg: buffer)\n")
STEP_SHARED_GU = (
    {},
    {
        "dispatch/experts.loom": [
            (SHARED_GU_DECL, SHARED_GU_DECL + "kernel.decl @q4_shared_gate_up_q8(%workload_count: index) launch("
             "%span_arg: buffer, %input_arg: buffer, %gate_arg: buffer, %up_arg: buffer, %output_arg: buffer)\n", 1),
            ("kernel.launch @q4_shared_bf16_g1_m1_2w[%workload_count]", "kernel.launch @q4_shared_gate_up_q8[%workload_count]", 1),
        ],
    },
)

# MoE router for one live row (39 launches/token): the package's MMA-free
# @route_project_single (kernel/routing.loom, one wave per expert row over the
# BF16 rows that parameter preparation packs into each F32 row pitch) and the
# unfused path's @route_top10, instead of the padded-matrix
# @q4_route_fused_top10. Same launch contract as @q4_route_c8_le4.
ROUTE_DECL = (
    "kernel.decl @q4_route_c8_le4(%active_rows: index) launch(%span_arg: buffer, %input_arg: buffer, "
    "%route_weight_arg: buffer, %shared_weight_arg: buffer, %logits_arg: buffer, %gate_arg: buffer)\n")
ROUTE_FUSED = (
    "    command.concurrent {\n"
    "      kernel.launch @q4_route_fused_top10[%workload_count](%span, %input, %route_weight, %shared_weight, "
    "%logits, %shared_gate, %ids, %weights, %cnt_buf) : [index](buffer, buffer, view<256x2048xf32>, "
    "view<2048xf32>, buffer, buffer, buffer, buffer, buffer)\n"
    "      command.launch @flash_next_shared_expert_gate_up[%workload_count, %layer](%parameters, %span, %input, "
    "%shared_hidden) : [index, index](buffer, buffer, buffer, buffer)\n"
    "    }\n")
ROUTE_M1 = (
    "    scf.if %is_dp2 {\n"
    "      command.concurrent {\n"
    "        command.serial {\n"
    "          kernel.launch @route_project_single[%workload_count](%span, %input, %route_weight, %shared_weight, "
    "%logits, %shared_gate) : [index](buffer, buffer, view<256x2048xf32>, view<2048xf32>, buffer, buffer)\n"
    "          kernel.launch @route_top10[%workload_count](%span, %logits, %ids, %weights) : [index](buffer, "
    "buffer, buffer, buffer)\n"
    "        }\n"
    "        command.launch @flash_next_shared_expert_gate_up[%workload_count, %layer](%parameters, %span, "
    "%input, %shared_hidden) : [index, index](buffer, buffer, buffer, buffer)\n"
    "      }\n"
    "    } else {\n"
    + "".join("  " + line + "\n" for line in ROUTE_FUSED.rstrip("\n").split("\n")) +
    "    }\n")
STEP_ROUTER = (
    {},
    {
        "dispatch/routing.loom": [
            (ROUTE_DECL, ROUTE_DECL + ROUTE_DECL.replace("@q4_route_c8_le4(", "@route_project_single("), 1),
            (ROUTE_FUSED, ROUTE_M1, 1),
        ],
    },
)

# Packets of up to four rows (dot_packet 3: the MTP verify pass) take the same
# row-dot providers as one-row packets. Every provider above loops or strides
# over the live tokens and sums each row in an order independent of the row
# count, so a verify row is computed exactly as the one-token Metal decode
# computes it, and none pads to 16 rows on simdgroup_matrix. Measured on the
# 4-row verify command buffer before this step: the padded le4/le15 kernels
# cost 8-17x their one-row providers. @hc_up_bfly4f_m1_exact reads token 0
# only, so the le4 hyper-connection up projection keeps @hc_up_bfly4f_le15.
def _le4_moe(old, new):
    return ("kernel.launch @" + old + "[%workload_count]", "kernel.launch @" + new + "[%workload_count]", 1)


STEP_LE4 = (
    {},
    {
        "dispatch/experts.loom": [
            _le4_moe("q4_gate_0ulp_le15_q4k", "q4_expert_gate_up_q4k"),
            _le4_moe("q4_gate_0ulp_le15_q5k", "q4_expert_gate_up_q5k"),
            _le4_moe("q4_down_0ulp_le15_q5k", "q4_expert_down_q5k"),
            _le4_moe("q4_down_0ulp_le15_q6k", "q4_expert_down_q6k"),
            ("      %use_g1_m1 = scalar.ori %dp_is2, %dp1_m1 : i1\n",
             "      %use_g1_m1_dp2 = scalar.ori %dp_is2, %dp1_m1 : i1\n"
             "      %use_g1_m1 = scalar.ori %use_g1_m1_dp2, %dp_is3 : i1\n", 1),
        ],
        "dispatch/projection.loom": [
            ("        scf.if %is_dp2_p {\n          kernel.launch @q8_m1_rowdot_qkvz",
             "        scf.if %is_dp_le4_p {\n          kernel.launch @q8_m1_rowdot_qkvz", 1),
        ],
        "kernel/q8_projection.loom": [
            ("      scf.if %is_dp2_q {\n",
             "      %is_rowdot_q = scalar.ori %is_dp2_q, %is_dp3_q : i1\n      scf.if %is_rowdot_q {\n", 1),
        ],
        "dispatch/hyperconnection.loom": [
            ("    scf.if %is_le4_stage {\n      kernel.launch @hc_down_le15_mma_fast[",
             "    scf.if %is_le4_stage {\n      kernel.launch @hc_down_m1_rowdot[", 1),
        ],
        "dispatch/routing.loom": [
            ("    scf.if %is_dp2 {\n      command.concurrent {\n        command.serial {\n"
             "          kernel.launch @route_project_single",
             "    scf.if %is_le4_dp {\n      command.concurrent {\n        command.serial {\n"
             "          kernel.launch @route_project_single", 1),
        ],
        # Vocabulary head: up to four live rows take the row dot.
        "head.loom": [
            ("    %c1_dot = index.constant 1 : index\n    %one_row = index.cmp ule, %live_rows, %c1_dot : index\n",
             "    %c4_dot = index.constant 4 : index\n    %dot_rows_ok = index.cmp ule, %live_rows, %c4_dot : index\n", 1),
            ("%one_row", "%dot_rows_ok", 4),
        ],
    },
)

# BF16 indexer and PLE projections (QSA idx_k/idx_q, PLE key/value: 22
# launches/token) for packets of up to four rows: a row-dot variant with
# @qsa_index_dot_coal_dyn's launch contract. Packets of 5..16 rows keep it.
QSA_DOT_DECL = (
    "kernel.decl @qsa_index_dot_coal_dyn(%count: index, %width: index) launch(%width_arg: index, %span: buffer, "
    "%input: buffer, %weight: buffer, %output: buffer)\n")
QSA_DOT_LAUNCH = (
    "      kernel.launch @qsa_index_dot_coal_dyn[%count, %width](%width, %span, %input, %weight, %output) : "
    "[index, index](index, buffer, buffer, buffer, buffer)\n")
STEP_QSA_INDEX = (
    {"kernel/qsa_index_rowdot.loom": "kernel/qsa_indexer.loom"},
    {
        "qsa_attention.loom": [
            (QSA_DOT_DECL, QSA_DOT_DECL + QSA_DOT_DECL.replace("@qsa_index_dot_coal_dyn(", "@qsa_index_rowdot("), 1),
            ("    scf.if %is_dot_stage {\n" + QSA_DOT_LAUNCH,
             "    scf.if %is_dot_stage {\n"
             "      %c2_rd = index.constant 2 : index\n"
             "      %c3_rd = index.constant 3 : index\n"
             "      %is_dp2_rd = index.cmp eq, %dot_packet, %c2_rd : index\n"
             "      %is_dp3_rd = index.cmp eq, %dot_packet, %c3_rd : index\n"
             "      %is_rowdot_rd = scalar.ori %is_dp2_rd, %is_dp3_rd : i1\n"
             "      scf.if %is_rowdot_rd {\n"
             "  " + QSA_DOT_LAUNCH.replace("@qsa_index_dot_coal_dyn[", "@qsa_index_rowdot[") +
             "      } else {\n"
             "  " + QSA_DOT_LAUNCH +
             "      }\n", 1),
        ],
    },
)

# GDN beta/alpha projection in the fused decode branch (dot_packet 2|3 only,
# 30 launches/token): @gdn_beta_alpha_rowdot (kernel/q8_m1_rowdot.loom), the
# shipped kernel's launch contract with one wave per output channel.
BA_DECL = (
    "kernel.decl @gdn_beta_alpha_q8(%active_rows: index, %v_heads: index) launch(%split_scales: i1, "
    "%inputs_arg: index, %v_heads_arg: index, %span_arg: buffer, %input_arg: buffer, %weight_arg: buffer, "
    "%beta_arg: buffer, %alpha_arg: buffer)\n")
STEP_GDN_BA = (
    {},
    {
        "dispatch/projection.loom": [
            (BA_DECL, BA_DECL + BA_DECL.replace("@gdn_beta_alpha_q8(", "@gdn_beta_alpha_rowdot("), 1),
            ("kernel.launch @gdn_beta_alpha_q8[%workload_count, %v_heads_ba_f]",
             "kernel.launch @gdn_beta_alpha_rowdot[%workload_count, %v_heads_ba_f]", 1),
        ],
    },
)

# The one-token MTP proposal stage (proposal_m1, token capacity 1) is declared
# with dot_packet 1, which selects the padded-matrix short-verify kernels
# (measured: 134 dispatches, 1.33 ms per draft step). With capacity 1 it is a
# single-row packet, so it takes dot_packet 2 and the row-dot providers above.
STEP_DRAFT_M1 = (
    {},
    {
        "prepare.loom": [
            ("        func.call @config_i64(%pm1_stage, %sv_key, %c1_i64) : (i32, buffer, i64)\n",
             "        %pm1_dot = scalar.constant 2 : i64\n"
             "        func.call @config_i64(%pm1_stage, %sv_key, %pm1_dot) : (i32, buffer, i64)\n", 1),
        ],
    },
)

# Ordinary (non-speculative) packets of 2..4 tokens: without drafting, the
# only recording below a matrix tile is the dot_packet 1 short stage, whose
# padded le15/le5/m16 kernels cost 71.8 ms per 2-row step on an M5 Max
# (measured 2026-12-05, q4streams/sw1), while drafting deployments send the
# same plain rows through the dot_packet 3 row-dot recording at 13.4 ms. A
# non-speculative deployment now also records a dot_packet 3 plain stage of at
# most four spans, kept in the speculative-bucket slot that only drafting
# deployments otherwise fill, and selects it for ordinary 2..4-token packets
# when the short stage exists (that is, when drafting is off).
PLAIN_LE4_SINGLE_END = (
    "      view.store %single, %single_words[0] : i32, view<1xi32>\n"
    "    }\n")
PLAIN_LE4_RECORD = (
    "    scf.if %ordinary_layout {\n"
    "      %c4_plain4 = scalar.constant 4 : i64\n"
    "      %plain4_spans = scalar.minui %spans, %c4_plain4 : i64\n"
    "      %plain4 = func.call @declare_stage(%root, %tokens, %plain4_spans, %context, %pool, %model_source, %draft_source, "
    "%c0_i32, %one_root, %c0_i64, %packet_capacity, %mixed) : (buffer, i64, i64, i64, i64, i32, i32, i32, i32, i64, "
    "i64, i64) -> (i32)\n"
    "      %plain4_key = buffer.constant utf8(\"flash_next.dot_packet\") : buffer\n"
    "      %c3_plain4 = scalar.constant 3 : i64\n"
    "      func.call @config_i64(%plain4, %plain4_key, %c3_plain4) : (i32, buffer, i64)\n"
    "      %plain4_origin = func.call @spec_bucket_handles_origin(%state) : (buffer) -> (offset)\n"
    "      %plain4_words = buffer.view %state[%plain4_origin] : buffer -> view<1xi32>\n"
    "      view.store %plain4, %plain4_words[0] : i32, view<1xi32>\n"
    "    }\n")
PLAIN_LE4_BOUNDED = "  %bounded = scf.select %use_short, %short, %general : i32\n"
PLAIN_LE4_SELECT = (
    "  %bounded_short = scf.select %use_short, %short, %general : i32\n"
    "  %plain4_origin = func.call @spec_bucket_handles_origin(%state) : (buffer) -> (offset)\n"
    "  %plain4_words = buffer.view %state[%plain4_origin] : buffer -> view<1xi32>\n"
    "  %plain4 = view.load %plain4_words[0] : view<1xi32> -> i32\n"
    "  %c0_plain4 = scalar.constant 0 : i32\n"
    "  %c2_plain4 = scalar.constant 2 : i32\n"
    "  %c4_plain4 = scalar.constant 4 : i32\n"
    "  %plain4_rec = scalar.cmpi ne, %plain4, %c0_plain4 : i32\n"
    "  %plain4_ge2 = scalar.cmpi uge, %token_count, %c2_plain4 : i32\n"
    "  %plain4_le4 = scalar.cmpi ule, %token_count, %c4_plain4 : i32\n"
    "  %plain4_range = scalar.andi %plain4_ge2, %plain4_le4 : i1\n"
    "  %plain4_plain = scalar.andi %plain4_range, %has_short : i1\n"
    "  %plain4_unmixed = scalar.xori %mixed, %true_bit : i1\n"
    "  %plain4_ordinary = scalar.andi %plain4_plain, %plain4_unmixed : i1\n"
    "  %use_pl4 = scalar.andi %plain4_ordinary, %plain4_rec : i1\n"
    "  %bounded = scf.select %use_pl4, %plain4, %bounded_short : i32\n")
STEP_PLAIN_LE4 = (
    {},
    {
        "prepare.loom": [
            (PLAIN_LE4_SINGLE_END, PLAIN_LE4_SINGLE_END + PLAIN_LE4_RECORD, 1),
            (PLAIN_LE4_BOUNDED, PLAIN_LE4_SELECT, 1),
        ],
    },
)

M1_STEPS = [STEP_DENSE_WIDE, STEP_MOE, STEP_DENSE_NARROW, STEP_HC_DOWN, STEP_SHARED_GU, STEP_ROUTER, STEP_LE4,
            STEP_QSA_INDEX, STEP_GDN_BA, STEP_DRAFT_M1, STEP_PLAIN_LE4]


def merged(steps):
    files, edits = {}, {}
    for f, e in steps:
        files.update(f)
        for rel, lst in e.items():
            edits.setdefault(rel, []).extend(lst)
    return files, edits


M1_VARIANT_FILES, M1_VARIANT_EDITS = merged(M1_STEPS)
