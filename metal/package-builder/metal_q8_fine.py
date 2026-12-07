"""Dense Q8_0 prefill in 128x64 panels (bd-28z.8.23.8), make_pkg_metal.py flag
(opt-in, apple10 only, needs --metal-q8-grp-pf2):

--metal-q8-fine: a workgroup of @flash_next_q8_matrix_256 takes 64 channels
  instead of 256, so a prompt of at most 128 tokens spreads over every core:
  4,096 channels are 64 workgroups, not 16 (metal_variants/gen_q8_fine.py).
  Results are bitwise equal.
"""

FLAG = "--metal-q8-fine"
REL = "kernel/q8_matrix_tensor_ops_acc.loom"
OLD = "    scf.yield %r_pf, %c256, %c1, %c8 : index, index, index, index\n"
NEW = ("    %n_pf = scf.select %big_m, %c64, %c256 : index\n"
       "    scf.yield %r_pf, %n_pf, %c1, %c8 : index, index, index, index\n")


def add(variant_edits, variant_sources):
    assert variant_sources.get(REL) == "kernel/q8_matrix_tensor_ops_grpp.loom", "--metal-q8-fine needs --metal-q8-grp-pf2"
    variant_sources[REL] = "kernel/q8_matrix_tensor_ops_grpp64.loom"
    variant_edits.setdefault("kernel/q8_projection.loom", []).append((OLD, NEW, 1))
