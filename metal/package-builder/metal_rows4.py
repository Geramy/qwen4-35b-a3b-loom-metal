"""Metal row-dot providers for decode packets of one to four rows (MTP verify).

metal_variants/kernel/rows4_{q8,hc,head}.loom (written by
metal_variants/gen_rows4_rowdot.py) hold providers with the launch contracts
of the row-dot kernels that metal_m1_dot.py routes dot_packet 2 and 3 to.
These edits run after the m1 dot edits and swap only kernel symbols, at the
dp2 and the dp3 sites alike, so a one-row decode and a four-row verify run
the same provider; each provider computes every row with the operation chain
of the kernel it replaces (the bitwise contract between packets of one and
four rows). make_pkg_metal.py applies this with --metal-rows4 (token-grid
providers) or --metal-rows4-b (shared-weight providers); both off by default.

Provider names: _a = live rows on grid x, the fast axis (one row per wave); _b = one wave
applies each weight block to all rows of a 4-row chunk.
"""

DENSE_DECL = (
    "kernel.decl @q8_m1_rowdot(%active_rows: index, %outputs_arg: index) launch(%inputs_arg: index, "
    "%outputs_arg: index, %span_arg: buffer, %input_arg: buffer, %weight_arg: buffer, %output_arg: buffer)\n")
QKVZ_DECL = (
    "kernel.decl @q8_m1_rowdot_qkvz(%active_rows: index, %qkv_width: index, %z_width: index) "
    "launch(%qkv_cap: index, %inputs_arg: index, %qkv_w_arg: index, %z_w_arg: index, %counter_words: index, "
    "%span_arg: buffer, %input_arg: buffer, %qkv_w_buf: buffer, %z_w_buf: buffer, %qkv_arg: buffer, "
    "%z_arg: buffer, %counter_arg: buffer)\n")
HC_DOWN_DECL = (
    "kernel.decl @hc_down_m1_rowdot(%active_rows: index) launch(%span_arg: buffer, %normalized_arg: buffer, "
    "%down_weight_arg: buffer, %injection_weight_arg: buffer, %lowrank_arg: buffer, %injection_arg: buffer)\n")
HC_UP_DECL = (
    "kernel.decl @hc_up_bfly4f_le15(%active_rows: index) launch(%span_arg: buffer, %normalized_arg: buffer, "
    "%lowrank_arg: buffer, %weight_arg: buffer, %mixed_arg: buffer)\n")
HEAD_DECL = (
    "kernel.decl @head_q6_k_dot_m1(%live_rows: index) launch(%expanded: i1, %x_rows: index, %epoch: buffer, "
    "%input_arg: buffer, %weight_arg: buffer, %output_arg: buffer)\n")

# --metal-rows4 / --metal-rows4-b: replaced kernel -> provider.
CHOICES = {
    "a": {"q8_m1_rowdot": "q8r4_rowdot_a", "q8_m1_rowdot_qkvz": "q8r4_rowdot_qkvz_a",
          "hc_down_m1_rowdot": "hcr4_down_a", "hc_up_bfly4f_le15": "hcr4_up_m1x",
          "head_q6_k_dot_m1": "head_q6_k_dot_r4"},
    "b": {"q8_m1_rowdot": "q8r4_rowdot_b", "q8_m1_rowdot_qkvz": "q8r4_rowdot_qkvz_b",
          "hc_down_m1_rowdot": "hcr4_down_b", "hc_up_bfly4f_le15": "hcr4_up_m1x",
          "head_q6_k_dot_m1": "head_q6_k_dot_r4"},
}

# Launch sites after metal_m1_dot (dp2 and dp3 branches). hc_up keeps
# @hc_up_bfly4f_m1_exact at dp2; only the dp3 (%eff_rows) le15 site moves.
SITES = {
    "q8_m1_rowdot": ("kernel/q8_projection.loom", DENSE_DECL, "kernel.launch @q8_m1_rowdot[", 2),
    "q8_m1_rowdot_qkvz": ("dispatch/projection.loom", QKVZ_DECL, "kernel.launch @q8_m1_rowdot_qkvz[", 1),
    "hc_down_m1_rowdot": ("dispatch/hyperconnection.loom", HC_DOWN_DECL, "kernel.launch @hc_down_m1_rowdot[", 2),
    "hc_up_bfly4f_le15": ("dispatch/hyperconnection.loom", HC_UP_DECL,
                          "kernel.launch @hc_up_bfly4f_le15[%eff_rows]", 1),
    "head_q6_k_dot_m1": ("head.loom", HEAD_DECL, "kernel.launch @head_q6_k_dot_m1[", 2),
}

ROWS4_VARIANT_FILES = {
    "kernel/rows4_q8.loom": "kernel/q8_decode_sk8.loom",
    "kernel/rows4_hc.loom": "kernel/hyperconnection.loom",
    "kernel/rows4_head.loom": "kernel/head_q6_k.loom",
}

# Helpers the providers call, made visible to the variant libraries (as
# make_pkg_metal.py already does for @head_q6k_dot_row_m1).
VISIBILITY = {
    "kernel/head_q6_k.loom": ["head_q6k_ld8", "head_q6k_decode8_f32"],
    "kernel/hyperconnection.loom": ["hc_dot32_raw"],
}


def rows4_variant(mode):
    choice = CHOICES[mode]
    edits = {}
    for rel, names in VISIBILITY.items():
        edits.setdefault(rel, []).extend(
            (f"func.def inline @{n}(", f"func.def public inline @{n}(", 1) for n in names)
    for old, new in choice.items():
        rel, decl, launch, count = SITES[old]
        new_decl = decl.replace(f"@{old}(", f"@{new}(")
        edits.setdefault(rel, []).append((decl, decl + new_decl, 1))
        edits[rel].append((launch, launch.replace(f"@{old}[", f"@{new}["), count))
    return dict(ROWS4_VARIANT_FILES), edits
