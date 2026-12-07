"""Record-independent gate/up sums for the staged routed MoE prefill tensor-op
providers (make_pkg_metal.py --metal-moe-kinv, opt-in, needs --metal-moe-stga,
apple10 only, not device-validated yet).

Replaces the source of kernel/qwen4_moe_tensor_ops.loom with
metal_variants/kernel/qwen4_moe_tensor_ops_stga_kinv.loom, written by
metal_variants/gen_moe_kinv.py: stga, except that every gate/up sum adds the
four K quarters in one fixed order. stga picks 1, 2 or 4 K ranges from the
record's live rows, so a row's rounding follows from the other rows of the
packet and, for experts with more than 128 routes, from the arrival order of
the route scatter. No launch site or kernel declaration changes.

The --metal-moe-stgh* / --metal-moe-stgf providers outrank this file and keep
the stga sums, so they are excluded.
"""

FLAGS = {"--metal-moe-kinv"}

SEAM = "kernel/qwen4_moe_tensor_ops.loom"
BASE = "kernel/qwen4_moe_tensor_ops_stga.loom"
KINV = "kernel/qwen4_moe_tensor_ops_stga_kinv.loom"


def moe_kinv_sources(variant_files, variant_sources):
    assert SEAM in variant_files and variant_sources.get(SEAM) == BASE, \
        "--metal-moe-kinv replaces the --metal-moe-stga providers"
    return {SEAM: KINV}
