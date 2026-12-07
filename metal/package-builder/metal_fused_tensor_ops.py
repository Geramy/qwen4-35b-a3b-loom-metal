"""Metal tensor-op bodies for the two fused N=8192 Q8_0 prefill projections,
@gdn_fused_projection (kernel/gdn_fusion.loom) and
@qsa_fused_attn_q_norm_rope (kernel/qsa_fused_qkv.loom).

Neither kernel has a template seam, and both epilogues index the wave32
16x16 accumulator bank by lane, so the seam is over the whole launch region:
each kernel's launch region becomes one template.apply of a body family, and
the original launch region, verbatim, becomes that family's default provider
(@gdn_fused_projection_wave32, @qsa_q_norm_rope_wave32). The variant
libraries add a priority(40) provider that requires the 32x32x32 BF16 tensor
operation, so apple9 (and any target without it) keeps the shipped body.

The variant libraries reuse two private helpers of the shipped files, which
the edits make public: @gdn_fused_convolve_head and @qsa_fqkv_swizzle_panel.

Used by make_pkg_metal.py --metal-fused-tensor-ops (off by default until the
providers pass device validation).
"""

GDN_LAUNCH = (
    "} launch(%epoch_arg: buffer, %input_arg: buffer, %weight_arg: buffer, "
    "%conv_arg: buffer, %halo_arg: buffer, %output_arg: buffer, %norm_arg: buffer, "
    "%capture_arg: buffer, %capture_origin: offset) {\n")
GDN_PARAMS = (
    "%epoch_arg: buffer, %input_arg: buffer, %weight_arg: buffer, %conv_arg: buffer, "
    "%halo_arg: buffer, %output_arg: buffer, %norm_arg: buffer, %capture_arg: buffer, "
    "%capture_origin: offset")
GDN_ARGS = ("%epoch_arg, %input_arg, %weight_arg, %conv_arg, %halo_arg, %output_arg, "
            "%norm_arg, %capture_arg, %capture_origin")
GDN_TYPES = "(buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, offset)"
GDN_TAIL = (
    "    func.call @gdn_fused_convolve_head(%capacity, %span_capacity, %verification, "
    "%first, %tile_index, %head1, %shared_buf, %epoch, %conv, %halo, %output, %norm, "
    "%capture, %capture_origin) : (index, index, index, index, index, index, buffer, "
    "buffer, buffer, buffer, buffer, buffer, buffer, offset) -> ()\n"
    "    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
    "  }\n"
    "  kernel.return\n"
    "}\n")

QSA_LAUNCH = (
    "} launch(%span_arg: buffer, %mapping_arg: buffer, %input_arg: buffer, "
    "%weight_arg: buffer, %norm_arg: buffer, %query_arg: buffer, %gate_arg: buffer) {\n")
QSA_PARAMS = (
    "%span_arg: buffer, %mapping_arg: buffer, %input_arg: buffer, %weight_arg: buffer, "
    "%norm_arg: buffer, %query_arg: buffer, %gate_arg: buffer")
QSA_ARGS = "%span_arg, %mapping_arg, %input_arg, %weight_arg, %norm_arg, %query_arg, %gate_arg"
QSA_TYPES = "(buffer, buffer, buffer, buffer, buffer, buffer, buffer)"
QSA_TAIL_NEXT = "kernel.def target(@qsa_fqkv_wave32) @qsa_fused_attn_k_append("
QSA_TAIL = "  }\n  kernel.return\n}\n\n" + QSA_TAIL_NEXT


def body_seam(launch, family, default, params, args, types):
    return (
        launch
        + f"  template.apply<@{family}>({args}) : {types}\n"
        + "  kernel.return\n"
        + "}\n\n"
        + f"template.decl @{family}({params})\n\n"
        + f"template.def<@{family}> device @{default}({params}) {{\n")


# relative to program/ -> library it follows in every program that lists it
FUSED_VARIANT_FILES = {
    "kernel/gdn_fusion_tensor_ops.loom": "kernel/gdn_fusion.loom",
    "kernel/qsa_fused_qkv_tensor_ops.loom": "kernel/qsa_fused_qkv.loom",
}

# file (relative to program/) -> [(old, new, expected_count)] over the whole file.
# The tail edit comes first: it is anchored on text the launch edit leaves alone.
FUSED_VARIANT_EDITS = {
    "kernel/gdn_fusion.loom": [
        (GDN_TAIL, GDN_TAIL.replace("  kernel.return\n", "  template.return\n"), 1),
        (GDN_LAUNCH,
         body_seam(GDN_LAUNCH, "flash_next.gdn_fused_projection_body",
                   "gdn_fused_projection_wave32", GDN_PARAMS, GDN_ARGS, GDN_TYPES), 1),
        ("func.def inline @gdn_fused_convolve_head(",
         "func.def public inline @gdn_fused_convolve_head(", 1),
    ],
    "kernel/qsa_fused_qkv.loom": [
        (QSA_TAIL, QSA_TAIL.replace("  kernel.return\n", "  template.return\n"), 1),
        (QSA_LAUNCH,
         body_seam(QSA_LAUNCH, "flash_next.qsa_q_norm_rope_body",
                   "qsa_q_norm_rope_wave32", QSA_PARAMS, QSA_ARGS, QSA_TYPES), 1),
        ("func.def inline @qsa_fqkv_swizzle_panel(",
         "func.def public inline @qsa_fqkv_swizzle_panel(", 1),
    ],
}
