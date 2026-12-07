"""Header-amortized fill and fused operand loop for the staged routed MoE
prefill tensor-op providers (make_pkg_metal.py --metal-moe-stgh |
--metal-moe-stgf, opt-in, at most one, apple10 only, not device-validated
yet).

The providers are written by metal_variants/gen_moe_stgf.py:
  --metal-moe-stgh  metal_variants/kernel/qwen4_moe_tensor_ops_stgh.loom
                    the stga provider with each stage fill thread loading one
                    block header and decoding one scale/minimum per 16 values
                    (stga: per 4 values);
  --metal-moe-stgf  metal_variants/kernel/qwen4_moe_tensor_ops_stgf.loom
                    stgh plus gate and up (down blocks 0 and 1) in one K loop
                    for gate records with K split 1 and every down record, so
                    the left fragment is built once per K step.
  --metal-moe-stgh-noq6  metal_variants/kernel/qwen4_moe_tensor_ops_stgh_noq6.loom
                    stgh for the Q4_K/Q5_K gate and Q5_K down kernels only;
                    the Q6_K down kernel keeps the stga provider (stgh down_q6k
                    measured 0.76-0.83x of stga, run_20261206-083209);
  --metal-moe-stgh-gate  metal_variants/kernel/qwen4_moe_tensor_ops_stgh_gate.loom
                    stgh for the two gate kernels only.
All are priority-41 providers of @flash_next.q4_moe_schedule with the stga
provider's requirement and predicates, so they replace whichever provider
kernel/qwen4_moe_tensor_ops.loom holds (shipped, --metal-moe-1x1* or
--metal-moe-stg*); that file stays linked. Bitwise equal to the shipped
provider by construction (see the generator docstring). No launch site or
kernel declaration changes.
"""

FLAGS = {"--metal-moe-stgh": "stgh", "--metal-moe-stgf": "stgf",
         "--metal-moe-stgh-noq6": "stgh_noq6", "--metal-moe-stgh-gate": "stgh_gate"}

# Linked after the last library common to every program, as
# q8_matrix_tensor_ops_2x1.loom (loom-link 16-bit SSA encoding limit).
AFTER = "shared/motif/cache/cohort.loom"

SEAM = "kernel/qwen4_moe_tensor_ops.loom"


def moe_stgf_variant(flags, variant_files, variant_sources):
    modes = sorted(FLAGS[f] for f in flags & set(FLAGS))
    assert len(modes) == 1, "at most one --metal-moe-stgh*/--metal-moe-stgf flag"
    assert SEAM in variant_files, "--metal-moe-stg[hf] needs the routed MoE tensor-op seam"
    if modes[0] in ("stgh_noq6", "stgh_gate"):
        assert variant_sources.get(SEAM) == "kernel/qwen4_moe_tensor_ops_stga.loom", \
            "--metal-moe-stgh-noq6/-gate keep stga for the omitted kernels: needs --metal-moe-stga"
    rel = f"kernel/qwen4_moe_tensor_ops_{modes[0]}.loom"
    assert rel not in variant_files and rel not in variant_sources
    return {rel: AFTER}
