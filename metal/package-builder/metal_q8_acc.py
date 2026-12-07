"""Dense Q8_0 prefill tensor-op tiles with grouped weight addressing
(make_pkg_metal.py --metal-q8-grp, --metal-q8-grp-pf2, --metal-q8-acc,
--metal-q8-acc-pf2; opt-in, at most one, apple10 only, not device-validated).

Each flag links one generated file (metal_variants/gen_q8_matrix_acc.py,
metal_variants/kernel/q8_matrix_tensor_ops_<choice>.loom) holding a
priority-42 provider of @flash_next.q8_schedule, over the shipped one
(priority 40) and --metal-q8-qx-* (priority 41), which may stay linked:
  grp   four channels addressed as one stored group; bitwise equal to shipped
  acc   grp with F16 weights and the sum over K in the F32 accumulator of the
        BF16 x F16 tensor operation; not bitwise
  -pf2  the K loop as scf.for pipeline(2)
No launch site or kernel declaration changes.
"""

FLAGS = {"--metal-q8-grp": "grp", "--metal-q8-grp-pf2": "grpp",
         "--metal-q8-acc": "acc", "--metal-q8-acc-pf2": "accp"}

REL = "kernel/q8_matrix_tensor_ops_acc.loom"
AFTER = "shared/motif/cache/cohort.loom"
SHIPPED = "kernel/q8_matrix_tensor_ops.loom"


def q8_acc_variant(flags, variant_files, variant_sources):
    modes = sorted(FLAGS[f] for f in flags & set(FLAGS))
    assert len(modes) == 1, "at most one --metal-q8-grp*/--metal-q8-acc* flag"
    assert SHIPPED in variant_files and SHIPPED not in variant_sources, \
        "--metal-q8-grp*/--metal-q8-acc* need the shipped Q8 tensor-op provider file"
    assert REL not in variant_files
    return {REL: AFTER}, {REL: f"kernel/q8_matrix_tensor_ops_{modes[0]}.loom"}
