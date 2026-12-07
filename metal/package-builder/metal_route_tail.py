"""Decode MoE router projection with the expert selection in the
last-arriving workgroup (make_pkg_metal.py --metal-route-tail, opt-in, not
device-validated yet).

For dot_packet 2 and 3 (one-row decode and the four-row MTP verify; the
router dispatch takes this branch only for workload_count <= 64),
@flash_next_route_cnt launches @route_project_top10_tail
(metal_variants/kernel/route_top10_tail.loom) beside the shared gate+up
instead of the serial pair @route_project_single ; @route_top10. The new
kernel takes the AMD @q4_route_fused_top10 arguments, including the route_cnt
counter that epoch.loom already allocates and zeroes every pass, and computes
the pair's logits, shared gate, ids and weights bit for bit (see the kernel
file's header). The selection no longer needs its own wave of the command
buffer: one launch and one barrier fewer per MoE layer (39 per pass), and the
selection runs in the stage of the shared gate+up.

Only the dispatch launch site and a declaration change; the shipped kernels
stay in the package.
"""

FLAGS = {"--metal-route-tail"}

# Linked late, as hc_down_splitk.loom (16-bit SSA encoding limit of loom-link).
ROUTE_TAIL_VARIANT_FILES = {
    "kernel/route_top10_tail.loom": "shared/motif/cache/cohort.loom",
}

FUSED_DECL = (
    "kernel.decl @q4_route_fused_top10(%active_rows: index) launch(%span_arg: buffer, %input_arg: buffer, "
    "%route_weight_arg: buffer, %shared_weight_arg: buffer, %logits_arg: buffer, %gate_arg: buffer, "
    "%ids_arg: buffer, %weights_arg: buffer, %counter_arg: buffer)\n")
TAIL_DECL = FUSED_DECL.replace("@q4_route_fused_top10(", "@route_project_top10_tail(")

# The dot_packet 2|3 branch of @flash_next_route_cnt after metal_m1_dot.py.
PAIR = (
    "        command.serial {\n"
    "          kernel.launch @route_project_single[%workload_count](%span, %input, %route_weight, %shared_weight, "
    "%logits, %shared_gate) : [index](buffer, buffer, view<256x2048xf32>, view<2048xf32>, buffer, buffer)\n"
    "          kernel.launch @route_top10[%workload_count](%span, %logits, %ids, %weights) : [index](buffer, "
    "buffer, buffer, buffer)\n"
    "        }\n")
TAIL = (
    "        kernel.launch @route_project_top10_tail[%workload_count](%span, %input, %route_weight, "
    "%shared_weight, %logits, %shared_gate, %ids, %weights, %cnt_buf) : [index](buffer, buffer, "
    "view<256x2048xf32>, view<2048xf32>, buffer, buffer, buffer, buffer, buffer)\n")


def route_tail_variant():
    edits = {"dispatch/routing.loom": [
        (FUSED_DECL, FUSED_DECL + TAIL_DECL, 1),
        (PAIR, TAIL, 1),
    ]}
    return dict(ROUTE_TAIL_VARIANT_FILES), edits
