"""Metal tensor-op bodies for the two prefill hyperconnection contractions,
@hc_matrix_up_scaled_q4 and @hc_down_sk8_regw_9w_fused
(kernel/hyperconnection_matrix.loom).

Same seam as metal_fused_tensor_ops.py: each kernel's launch region becomes
one template.apply of a body family, and the original launch region, verbatim,
becomes that family's default provider (@hc_matrix_up_scaled_q4_wave32,
@hc_down_sk8_regw_9w_fused_wave32). The variant library
kernel/hc_tensor_ops.loom adds a priority(40) provider of each family that
requires the 32x32x32 BF16 tensor operation, so apple9 (and any target
without it) keeps the shipped body.

Used by make_pkg_metal.py --metal-hc-tensor-ops (off by default until the
providers pass device validation).
"""

UP_LAUNCH = (
    "} launch(%span_arg: buffer, %streams_arg: buffer, %inv_rms_arg: buffer, "
    "%gamma_arg: buffer, %input_arg: buffer, %weight_arg: buffer, %output_arg: buffer) {\n")
UP_PARAMS = UP_LAUNCH[len("} launch("):-len(") {\n")]
UP_ARGS = "%span_arg, %streams_arg, %inv_rms_arg, %gamma_arg, %input_arg, %weight_arg, %output_arg"
UP_TAIL = ("      }\n    }\n  }\n  kernel.return\n}\n\n"
           "// Dev Push #10 Zero-%normalized Prefill HC Down+Inject")

DN_LAUNCH = (
    "} launch(%epoch_arg: buffer, %streams_arg: buffer, %inv_rms_arg: buffer, "
    "%gamma_arg: buffer, %fused_weight_arg: buffer, %partial_arg: buffer, "
    "%inj_partial_arg: buffer) {\n")
DN_PARAMS = DN_LAUNCH[len("} launch("):-len(") {\n")]
DN_ARGS = ("%epoch_arg, %streams_arg, %inv_rms_arg, %gamma_arg, %fused_weight_arg, "
           "%partial_arg, %inj_partial_arg")
DN_TAIL = ("            view.store %val, %ip_view[%rr, %icol] : f32, view<[%partial_rows]x32xf32>\n"
           "          }\n        }\n      }\n    }\n  }\n  kernel.return\n}\n")

TYPES7 = "(buffer, buffer, buffer, buffer, buffer, buffer, buffer)"


def body_seam(launch, family, default, params, args, types):
    return (
        launch
        + f"  template.apply<@{family}>({args}) : {types}\n"
        + "  kernel.return\n"
        + "}\n\n"
        + f"template.decl @{family}({params})\n\n"
        + f"template.def<@{family}> device @{default}({params}) {{\n")


# relative to program/ -> library it follows in every program that lists it
HC_VARIANT_FILES = {
    "kernel/hc_tensor_ops.loom": "kernel/hyperconnection_matrix.loom",
}

# file (relative to program/) -> [(old, new, expected_count)] over the whole file.
# The tail edits come first: they are anchored on text the launch edits leave alone.
HC_VARIANT_EDITS = {
    "kernel/hyperconnection_matrix.loom": [
        (UP_TAIL, UP_TAIL.replace("  kernel.return\n", "  template.return\n"), 1),
        (DN_TAIL, DN_TAIL.replace("  kernel.return\n", "  template.return\n"), 1),
        (UP_LAUNCH,
         body_seam(UP_LAUNCH, "flash_next.hc_matrix_up_scaled_body",
                   "hc_matrix_up_scaled_q4_wave32", UP_PARAMS, UP_ARGS, TYPES7), 1),
        (DN_LAUNCH,
         body_seam(DN_LAUNCH, "flash_next.hc_down_inject_body",
                   "hc_down_sk8_regw_9w_fused_wave32", DN_PARAMS, DN_ARGS, TYPES7), 1),
    ],
}
