"""Predictor input projections on the neural accelerators (bd-28z.8.23.8),
make_pkg_metal.py flag (opt-in, apple10 only):

--metal-mtp-project-tops: @flash_next_mtp_embedding_matrix and
  @flash_next_mtp_hidden_matrix, which take 16 rows or more, get the provider of
  metal_variants/kernel/mtp_project_tops.loom (gen_mtp_project_tops.py).

Same launch contract. Not bitwise equal to the shipped body: only drafts change.
"""

FLAG = "--metal-mtp-project-tops"
FLAGS = {FLAG}


def mtp_project_tops_files(variant_files):
    rel = "kernel/mtp_project_tops.loom"
    assert rel not in variant_files
    return {rel: "kernel/mtp_matrix.loom"}
