"""2x1 SIMD-group tiling of the dense Q8_0 prefill tensor-op provider
(make_pkg_metal.py --metal-q8-2x1 | --metal-q8-2x1k, opt-in, at most one,
apple10 only, not device-validated yet).

The providers are written by metal_variants/gen_q8_matrix_2x1.py:
  --metal-q8-2x1   metal_variants/kernel/q8_matrix_tensor_ops_2x1.loom
                   every @flash_next_q8_matrix_256 launch takes the 2x1 tile;
  --metal-q8-2x1k  metal_variants/kernel/q8_matrix_tensor_ops_2x1k.loom
                   input width >= 4096 (ssm_out, attn_output) takes the 2x1
                   tile, narrower inputs the shipped 1x1 tile.
Both are priority-41 providers of @flash_next.q8_schedule with the shipped
provider's requirement and predicates, so they replace it wherever it would
be chosen; the shipped file stays linked (the 2x1k provider applies its
tile). Bitwise equal to the shipped provider by construction (see the
generator docstring). No launch site or kernel declaration changes.
"""

FLAGS = {"--metal-q8-2x1": "2x1", "--metal-q8-2x1k": "2x1k"}

REL = "kernel/q8_matrix_tensor_ops_2x1.loom"

# Linked after the last library common to every program, as rows4_head.loom
# and hc_down_splitk.loom (loom-link 16-bit SSA encoding limit).
AFTER = "shared/motif/cache/cohort.loom"

SHIPPED = "kernel/q8_matrix_tensor_ops.loom"


def q8_2x1_variant(flags, variant_files, variant_sources):
    modes = sorted(FLAGS[f] for f in flags & set(FLAGS))
    assert len(modes) == 1, "at most one --metal-q8-2x1* flag"
    assert SHIPPED in variant_files and SHIPPED not in variant_sources, \
        "--metal-q8-2x1* needs the shipped Q8 tensor-op provider file"
    assert REL not in variant_files
    return {REL: AFTER}, {REL: f"kernel/q8_matrix_tensor_ops_{modes[0]}.loom"}
