"""Traversal and read-ahead variants of the dense Q8_0 prefill tensor-op
provider (make_pkg_metal.py --metal-q8-qx-{sw1,sw4,pf2,pf2u2,1x2}, opt-in, at
most one, apple10 only, not device-validated yet).

Each flag links one generated file (metal_variants/gen_q8_matrix_qx.py,
metal_variants/kernel/q8_matrix_tensor_ops_qx_<choice>.loom) holding a
priority-41 provider of @flash_next.q8_schedule with the shipped provider's
requirement and predicates (kernel/q8_matrix_tensor_ops.loom, priority 40,
which stays linked), so it replaces it wherever it would be chosen:
  sw1    panel order row-major
  sw4    the AMD provider's 4-column panel swizzle
  pf2    the pass's K loop as scf.for pipeline(2) (one-block read-ahead)
  pf2u2  pf2 with unroll(2) schedule(recurrence)
  1x2    two adjacent 32-channel tiles per SIMD group from one activation
         fragment (2 passes per panel, half the activation reads)
Same 1x1 pass and per-output operation chain (bitwise by construction); no
launch site or kernel declaration changes.
"""

FLAGS = {"--metal-q8-qx-sw1": "sw1", "--metal-q8-qx-sw4": "sw4",
         "--metal-q8-qx-pf2": "pf2", "--metal-q8-qx-pf2u2": "pf2u2",
         "--metal-q8-qx-1x2": "1x2"}

REL = "kernel/q8_matrix_tensor_ops_qx.loom"

# Linked after the last library common to every program, as rows4_head.loom
# and hc_down_splitk.loom (loom-link 16-bit SSA encoding limit).
AFTER = "shared/motif/cache/cohort.loom"

SHIPPED = "kernel/q8_matrix_tensor_ops.loom"


def q8_qx_variant(flags, variant_files, variant_sources):
    modes = sorted(FLAGS[f] for f in flags & set(FLAGS))
    assert len(modes) == 1, "at most one --metal-q8-qx-* flag"
    assert SHIPPED in variant_files and SHIPPED not in variant_sources, \
        "--metal-q8-qx-* needs the shipped Q8 tensor-op provider file"
    assert REL not in variant_files
    return {REL: AFTER}, {REL: f"kernel/q8_matrix_tensor_ops_qx_{modes[0]}.loom"}
