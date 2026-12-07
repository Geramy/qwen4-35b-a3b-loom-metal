"""Metal prefill variants for the gated-delta recurrence and the shared-expert
gate+up GEMM (bd-28z.8.21.19). Used by make_pkg_metal.py:

--metal-gdn-recur-r1w2 / -r1w4 / -r1w8 (at most one): every launch of
@gdn_recur_window (dispatch/gdn.loom x2, dispatch/projection.loom x1) launches
@gdn_recur_window_r1w<W> of metal_variants/kernel/gdn_window_rows.loom
instead. Same launch contract and arguments; one 32-key state row per lane
(the shipped kernel keeps two) and W SIMD groups per workgroup, 512 SIMD groups
per launch instead of 256. Every per-row operation is the shipped one, so the
outputs and the published state are bit-identical (generator and argument:
tmp/matrix/gdnrec/gen_gdn_rows.py). The shipped kernel stays in the package.

--metal-shared-tensor-ops: the launch region of @q4_shared_bf16_64x128
(kernel/qwen4_shared_bf16_exact.loom) becomes one template.apply of the body
family @flash_next.q4_shared_64x128_body; the region, verbatim, is that
family's default provider @q4_shared_64x128_wave32, and
metal_variants/kernel/qwen4_shared_tensor_ops.loom adds a priority(40)
provider that requires the 32x32x32 BF16 tensor operation (apple9 keeps the
shipped body). Same pattern as metal_fused_tensor_ops.py.
"""
from metal_fused_tensor_ops import body_seam

GDN_RECUR_CHOICES = ("r1w2", "r1w4", "r1w8")

GDN_RECUR_DECL = (
    "kernel.decl @gdn_recur_window(%active_spans: index) launch(%span_arg: buffer, "
    "%origins_arg: buffer, %layer_origin: offset, %qkv_arg: buffer, %norm_arg: buffer, "
    "%alpha_arg: buffer, %beta_arg: buffer, %a_arg: buffer, %bias_arg: buffer, "
    "%state_arg: buffer, %output_arg: buffer)\n")
GDN_RECUR_SITE = "kernel.launch @gdn_recur_window["
GDN_RECUR_SITE_COUNTS = {"dispatch/gdn.loom": 2, "dispatch/projection.loom": 1}


def gdn_recur_variant(choice):
    assert choice in GDN_RECUR_CHOICES, choice
    name = f"gdn_recur_window_{choice}"
    files = {"kernel/gdn_window_rows.loom": "kernel/gdn_window.loom"}
    edits = {
        rel: [(GDN_RECUR_DECL, GDN_RECUR_DECL + GDN_RECUR_DECL.replace("@gdn_recur_window(", f"@{name}("), 1),
              (GDN_RECUR_SITE, f"kernel.launch @{name}[", count)]
        for rel, count in GDN_RECUR_SITE_COUNTS.items()
    }
    return files, edits


SHARED_LAUNCH = (
    "  kernel.launch.config workgroups(%nt, %mt, %c1) workgroup_size(%c256, %c1, %c1) : index\n"
    "} launch(%span_arg: buffer, %input_arg: buffer, %gate_arg: buffer, %up_arg: buffer, "
    "%output_arg: buffer) {\n")
SHARED_PARAMS = "%span_arg: buffer, %input_arg: buffer, %gate_arg: buffer, %up_arg: buffer, %output_arg: buffer"
SHARED_ARGS = "%span_arg, %input_arg, %gate_arg, %up_arg, %output_arg"
SHARED_TYPES = "(buffer, buffer, buffer, buffer, buffer)"
SHARED_TAIL = ("  kernel.return\n}\n\n"
               "// Dedicated 0.000-ULP low-VGPR decode Shared-Expert Gate+Up kernels")

SHARED_VARIANT_FILES = {
    "kernel/qwen4_shared_tensor_ops.loom": "kernel/qwen4_shared_bf16_exact.loom",
}
# The tail edit comes first: it is anchored on text the launch edit leaves alone.
SHARED_VARIANT_EDITS = {
    "kernel/qwen4_shared_bf16_exact.loom": [
        (SHARED_TAIL, SHARED_TAIL.replace("  kernel.return\n", "  template.return\n"), 1),
        (SHARED_LAUNCH,
         body_seam(SHARED_LAUNCH, "flash_next.q4_shared_64x128_body", "q4_shared_64x128_wave32",
                   SHARED_PARAMS, SHARED_ARGS, SHARED_TYPES), 1),
    ],
}
