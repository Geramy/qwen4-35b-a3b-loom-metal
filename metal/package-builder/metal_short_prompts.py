"""Lone prompt pieces of 17 to 127 tokens on the prefill stage (bd-28z.8.23.8),
make_pkg_metal.py flag (opt-in):

--short-prompts: a text piece of at least 17 tokens, alone in its packet, runs
  the recording that pieces of at least 128 run (wide_stage 1), whose kernels
  are on the neural accelerators. Its launches are chosen when it is recorded,
  so only the bound and the row range it was recorded for change. 17 is where
  the prefill expert kernels start (dispatch/experts.loom).

Results of such pieces differ from the general recording's in the last bits.
"""

EDITS = {
    "prepare.loom": [("  %c128_i32 = scalar.constant 128 : i32\n", "  %c128_i32 = scalar.constant 17 : i32\n", 1)],
    "epoch.loom": [("[range(%live_workload_count, 128, %tokens)]", "[range(%live_workload_count, 17, %tokens)]", 1)],
}


def add(variant_edits):
    for rel, edits in EDITS.items():
        variant_edits.setdefault(rel, []).extend(edits)
