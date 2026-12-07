"""Metal routed/shared expert providers for decode packets of 1-4 rows.

metal_variants/kernel/qwen4_moe_decode_rowdot.loom holds the providers; they
take the launch contracts of the experts.loom kernels that STEP_MOE,
STEP_LE4 and STEP_SHARED_GU (metal_m1_dot.py) route dot_packet 2 and 3 to,
so these edits run after those and swap only the kernel symbols. Every
provider is declared, so a different choice in MOE_ROWDOT_CHOICE needs no
other edit. make_pkg_metal.py applies this with --metal-moe-rowdot (off by
default; requires the m1 dot steps).

Provider names: _rN = N output rows per wave; trailing x = one wave serves
every (token, slot) pair of the packet routed to the same expert.
"""

ROUTED_DOWN = ["q4v_down_q6k_r4", "q4v_down_q6k_r4x", "q4v_down_q6k_r8", "q4v_down_q6k_r8x",
               "q4v_down_q5k_r4", "q4v_down_q5k_r4x"]
ROUTED_GATE_UP = ["q4v_gate_up_q4k_r1", "q4v_gate_up_q4k_r2", "q4v_gate_up_q4k_r2x",
                  "q4v_gate_up_q5k_r2", "q4v_gate_up_q5k_r2x"]
SHARED_GATE_UP = ["q4v_shared_gate_up_q8"]

# shipped experts.loom kernel -> provider. Edit after the GPU A/B.
MOE_ROWDOT_CHOICE = {
    "q4_expert_down_q6k": "q4v_down_q6k_r4x",
    # down_q5k r4x and both gate_up r2x measured slower than the shipped
    # kernels in the 4-row verify profile (bd-28z.8.24.3); kept shipped.
    "q4_shared_gate_up_q8": "q4v_shared_gate_up_q8",
}

GATE_UP_SIG = ("(%workload_count: index) launch(%span_arg: buffer, %input_arg: buffer, %ids_arg: buffer, "
               "%gate_arg: buffer, %up_arg: buffer, %output_arg: buffer)\n")
DOWN_SIG = ("(%workload_count: index) launch(%span_arg: buffer, %input_arg: buffer, %ids_arg: buffer, "
            "%weight_arg: buffer, %output_arg: buffer)\n")
SHARED_SIG = ("(%workload_count: index) launch(%span_arg: buffer, %input_arg: buffer, %gate_arg: buffer, "
              "%up_arg: buffer, %output_arg: buffer)\n")
ANCHOR = "kernel.decl @q4_expert_down_q8" + DOWN_SIG
DECLS = ("".join("kernel.decl @" + k + DOWN_SIG for k in ROUTED_DOWN)
         + "".join("kernel.decl @" + k + GATE_UP_SIG for k in ROUTED_GATE_UP)
         + "".join("kernel.decl @" + k + SHARED_SIG for k in SHARED_GATE_UP))

# Sites after metal_m1_dot: routed kernels at the dp2 and dp3 branches (two
# each), the shared gate+up at the one-row/le4 branch (one).
SITE_COUNTS = {"q4_expert_down_q6k": 2, "q4_expert_down_q5k": 2, "q4_expert_gate_up_q4k": 2,
               "q4_expert_gate_up_q5k": 2, "q4_shared_gate_up_q8": 1}

ROWDOT_VARIANT_FILES = {"kernel/qwen4_moe_decode_rowdot.loom": "kernel/experts.loom"}
ROWDOT_VARIANT_EDITS = {
    "dispatch/experts.loom": [(ANCHOR, ANCHOR + DECLS, 1)] + [
        ("kernel.launch @" + old + "[%workload_count]", "kernel.launch @" + new + "[%workload_count]",
         SITE_COUNTS[old])
        for old, new in MOE_ROWDOT_CHOICE.items()
    ],
}
