"""Decode routed-expert combine fused into the hyper-connection combine +
normalize (make_pkg_metal.py --metal-hc-moe-combine, opt-in, not
device-validated yet).

For dot_packet 2 and 3 (one-row decode and four-row MTP verify, so a row's
result does not depend on the live row count) and every layer that is not a
boundary layer (layer 0 and the last layer keep @hc_combine), epoch.loom
launches @flash_next_experts_routed, which is @flash_next_experts without its
final @experts_combine and with %routed_down supplied by the caller, then
@flash_next_hc_combine_moe_dec: @hc_combine_normalize_moe_wide
(metal_variants/kernel/hc_combine_moe_dec.loom) followed by the unchanged
@flash_next_hc_q8_small_from_normalized. That is the dot_packet != 0 branch
of @flash_next_hc_combine_mix with the branch computed in the combine kernel,
the decode counterpart of the shipped prefill fusion
(@flash_next_experts_routed_wide + @flash_next_hc_combine_moe_mix).

@flash_next_experts keeps its name, contract and launches for every other
caller: it becomes a wrapper that allocates %routed_down, launches
@flash_next_experts_routed and then @experts_combine. The routed body is the
original body after every earlier edit (metal_m1_dot.py, metal_moe_rowdot.py),
since these edits touch only its header, its %routed_down allocation and its
tail.

One launch and one barrier fewer per non-boundary MoE layer (38 per pass in
the measured 878-dispatch verify and 798-dispatch decode buffers).
"""

# Linked after the last library common to every program (metal_dec_tops.py,
# metal_route_ba.py): earlier positions trip the loom-link --mode=merge 16-bit
# SSA reference limit.
HC_MOE_VARIANT_FILES = {
    "kernel/hc_combine_moe_dec.loom": "shared/motif/cache/cohort.loom",
}

EXPERTS_ARGS = ("(%workload_count: index, %layer: index) launch(%parameters: buffer, %span: buffer, "
                "%input: buffer, %ids: buffer, %weights: buffer, %shared_gate: buffer, "
                "%shared_hidden: buffer, %shared: buffer, %output: buffer)")
ROUTED_ARGS = EXPERTS_ARGS.replace("%output: buffer)", "%routed_down: buffer)")
BUF9 = "(" + ", ".join(["buffer"] * 9) + ")"
BUF10 = "(" + ", ".join(["buffer"] * 10) + ")"

EXPERTS_HEADER = "command.def public @flash_next_experts" + EXPERTS_ARGS + " {\n"
ROUTED_HEADER = "command.def public @flash_next_experts_routed" + ROUTED_ARGS + " {\n"
ROUTED_ALLOCA = "  %routed_down = buffer.alloca<global> align(256) %down_bytes : buffer\n"
COMBINE_LAUNCH = (
    "  kernel.launch @experts_combine[%workload_count](%span, %routed_down, %weights, %shared, "
    "%shared_gate, %output) : [index](buffer, buffer, buffer, buffer, buffer, buffer)\n")
EXPERTS_TAIL = COMBINE_LAUNCH + "  command.return\n}\n"
EXPERTS_WRAPPER = (
    "\n"
    "// @flash_next_experts_routed followed by @experts_combine (--metal-hc-moe-combine).\n"
    + EXPERTS_HEADER +
    "  %tokens = config.get @flash_next.token_count : index\n"
    "  %down_row_bytes = index.constant 32768 : offset\n"
    "  %down_bytes = index.scale %tokens, %down_row_bytes : index, offset -> offset\n"
    + ROUTED_ALLOCA +
    "  command.launch @flash_next_experts_routed[%workload_count, %layer](%parameters, %span, %input, %ids, "
    "%weights, %shared_gate, %shared_hidden, %shared, %routed_down) : [index, index]" + BUF9 + "\n"
    + EXPERTS_TAIL)

HC_GEOM = "(%workload_count: index, %gamma: view<4x2048xf32>, %down_inject: view<2263040xi8>, %up_weight: view<2228224xi8>)"
HC_LAUNCH_ARGS = ("launch(%span: buffer, %experts: buffer, %weights: buffer, %shared: buffer, %gate: buffer, "
                  "%residual: buffer, %previous_injection: buffer, %output: buffer, %injection: buffer, "
                  "%mixed: buffer)")
HC_DEC_DECL = "command.decl @flash_next_hc_combine_moe_dec" + HC_GEOM + " " + HC_LAUNCH_ARGS + "\n"
ROUTED_DECL = "command.decl @flash_next_experts_routed" + ROUTED_ARGS + "\n"

COMBINE_WIDE_DECL = (
    "kernel.decl @hc_combine_normalize_wide(%live_rows: index) launch(%span_arg: buffer, %residual_arg: buffer, "
    "%projected_arg: buffer, %injection_arg: buffer, %gamma_arg: buffer, %output_arg: buffer, "
    "%normalized_arg: buffer)\n")
COMBINE_MOE_DECL = (
    "kernel.decl @hc_combine_normalize_moe_wide(%live_rows: index) launch(%span_arg: buffer, %experts_arg: buffer, "
    "%weights_arg: buffer, %shared_arg: buffer, %moe_gate_arg: buffer, %residual_arg: buffer, "
    "%injection_arg: buffer, %gamma_arg: buffer, %output_arg: buffer, %normalized_arg: buffer)\n")
HC_PREFILL_MOE_ANCHOR = (
    "// Wide-prefill (wide_stage == 1) MoE-Fused HC Combine + InvRMS + Down + Up (Gufo PR #1614 Item #3).\n")
HC_DEC_COMMAND = (
    "// Decode (dot_packet 2/3) MoE-fused HC combine + normalize + down + up\n"
    "// (--metal-hc-moe-combine): the dot_packet != 0 branch of\n"
    "// @flash_next_hc_combine_mix with @experts_combine folded into the combine.\n"
    "command.def public @flash_next_hc_combine_moe_dec" + HC_GEOM + " " + HC_LAUNCH_ARGS + " {\n"
    "  %tokens = config.get @flash_next.token_count : index\n"
    "  %eff_rows = index.min %workload_count, %tokens : index\n"
    "  %residual_row_bytes = index.constant 16384 : offset\n"
    "  %residual_bytes = index.scale %tokens, %residual_row_bytes : index, offset -> offset\n"
    "  %normalized = buffer.alloca<global> align(256) %residual_bytes : buffer\n"
    "  kernel.launch @hc_combine_normalize_moe_wide[%eff_rows](%span, %experts, %weights, %shared, %gate, "
    "%residual, %previous_injection, %gamma, %output, %normalized) : [index](buffer, buffer, buffer, buffer, "
    "buffer, buffer, buffer, view<4x2048xf32>, buffer, buffer)\n"
    "  command.launch @flash_next_hc_q8_small_from_normalized[%eff_rows, %down_inject, %up_weight](%span, "
    "%normalized, %injection, %mixed) : [index, view<2263040xi8>, view<2228224xi8>](buffer, buffer, buffer, "
    "buffer)\n"
    "  command.return\n"
    "}\n\n")

EPOCH_EXPERTS_DECL = "command.decl @flash_next_experts" + EXPERTS_ARGS + "\n"
EPOCH_BRANCH = "        %branch = buffer.alloca<global> align(256) %hidden_bytes : buffer\n"
EPOCH_FUSED = (
    "        %dp_fz = config.get @flash_next.dot_packet : index\n"
    "        %c2_fz = index.constant 2 : index\n"
    "        %c3_fz = index.constant 3 : index\n"
    "        %dp2_fz = index.cmp eq, %dp_fz, %c2_fz : index\n"
    "        %dp3_fz = index.cmp eq, %dp_fz, %c3_fz : index\n"
    "        %dec_fz = scalar.ori %dp2_fz, %dp3_fz : i1\n"
    "        %true_fz = scalar.constant true : i1\n"
    "        %inner_fz = scalar.xori %separate, %true_fz : i1\n"
    "        %on_fz = scalar.andi %dec_fz, %inner_fz : i1\n"
    "        %fzm, %fzi = scf.if %on_fz -> (buffer, buffer) {\n"
    "          %rd_row_fz = index.constant 32768 : offset\n"
    "          %rd_bytes_fz = index.scale %tokens, %rd_row_fz : index, offset -> offset\n"
    "          %routed_down_fz = buffer.alloca<global> align(256) %rd_bytes_fz : buffer\n"
    "          command.launch @flash_next_experts_routed[%workload_count, %layer](%parameters, %epoch, %ffn_mixed, "
    "%ids, %weights, %shared_gate, %shared_hidden, %shared, %routed_down_fz) : [index, index]" + BUF9 + "\n"
    "          %next_layer_fz = index.add %layer, %c1 : index\n"
    "          %next_gamma_fz = command.parameter %parameters, \"blk.{}.hc_attn_norm.weight\"[%next_layer_fz] : view<4x2048xf32>\n"
    "          %mixed_fz = buffer.alloca<global> align(256) %hidden_bytes : buffer\n"
    "          %injection_fz = buffer.alloca<global> align(256) %injection_bytes : buffer\n"
    "          %next_di_fz = command.parameter %parameters, \"blk.{}.hc_attn_down_inject.weight\"[%next_layer_fz] : view<2263040xi8>\n"
    "          %up_weight_fz = command.parameter %parameters, \"blk.{}.hc_attn_up.weight\"[%next_layer_fz] : view<2228224xi8>\n"
    "          command.launch @flash_next_hc_combine_moe_dec[%workload_count, %next_gamma_fz, %next_di_fz, %up_weight_fz]"
    "(%epoch, %routed_down_fz, %weights, %shared, %shared_gate, %attention, %ffn_injection, %output, %injection_fz, "
    "%mixed_fz) : [index, view<4x2048xf32>, view<2263040xi8>, view<2228224xi8>]" + BUF10 + "\n"
    "          scf.yield %mixed_fz, %injection_fz : buffer, buffer\n"
    "        } else {\n")
EPOCH_TAIL = "        scf.yield %sm, %si : buffer, buffer\n"
EPOCH_TAIL_NEW = (EPOCH_TAIL
                  + "        }\n"
                  "        scf.yield %fzm, %fzi : buffer, buffer\n")

HC_MOE_VARIANT_EDITS = {
    "dispatch/experts.loom": [
        (EXPERTS_HEADER, ROUTED_HEADER, 1),
        (ROUTED_ALLOCA, "", 1),
        (EXPERTS_TAIL, "  command.return\n}\n" + EXPERTS_WRAPPER, 1),
    ],
    "dispatch/hyperconnection.loom": [
        (COMBINE_WIDE_DECL, COMBINE_WIDE_DECL + "\n" + COMBINE_MOE_DECL, 1),
        (HC_PREFILL_MOE_ANCHOR, HC_DEC_COMMAND + HC_PREFILL_MOE_ANCHOR, 1),
    ],
    "epoch.loom": [
        (EPOCH_EXPERTS_DECL, EPOCH_EXPERTS_DECL + ROUTED_DECL + HC_DEC_DECL, 1),
        (EPOCH_BRANCH, EPOCH_FUSED + EPOCH_BRANCH, 1),
        (EPOCH_TAIL, EPOCH_TAIL_NEW, 1),
    ],
}


def hc_moe_variant():
    return dict(HC_MOE_VARIANT_FILES), {k: list(v) for k, v in HC_MOE_VARIANT_EDITS.items()}
