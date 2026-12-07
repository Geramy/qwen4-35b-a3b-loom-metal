"""Token-round provider of the vocabulary head for decode packets of one to
four rows (make_pkg_metal.py --metal-head-r4, opt-in, not device-validated
in the model yet).

The provider is @head_q6_k_dot_r4 of metal_variants/kernel/rows4_head.loom
(written by metal_variants/gen_rows4_rowdot.py, and until now reachable only
through --metal-rows4*, which swaps every row-dot site together). It has the
launch contract and the grid of @head_q6_k_dot_m1: one wave per vocabulary
row, 8 waves per workgroup, 31040 workgroups. Live rows are taken in rounds
of four; each super-block's Q6_K codes are loaded and decoded once per round
and applied to every row of the round, a round of one row calls
@head_q6k_dot_row_m1 itself. Every (vocabulary row, live row) result keeps
@head_q6k_dot_row_m1's operation chain, so it is bitwise equal to
@head_q6_k_dot_m1 and does not depend on the live row count.

These edits run after the m1 dot edits and swap only the kernel symbol at
both head.loom launch sites, so the one-row decode and the four-row MTP
verify run the same provider.
"""

from metal_rows4 import HEAD_DECL, SITES, VISIBILITY as ROWS4_VISIBILITY

FLAGS = {"--metal-head-r4": "head_q6_k_dot_r4"}

# Linked after the last library common to every program, as hc_down_splitk.loom
# (loom-link 16-bit SSA encoding limit; metal_hc_down_splitk.py). --metal-rows4*
# links the same file earlier, after kernel/head_q6_k.loom.
HEAD_R4_VARIANT_FILES = {
    "kernel/rows4_head.loom": "shared/motif/cache/cohort.loom",
}

# Helpers @headr4_dot4 calls (the same visibility edit as metal_rows4.py).
VISIBILITY = {"kernel/head_q6_k.loom": ROWS4_VISIBILITY["kernel/head_q6_k.loom"]}

assert SITES["head_q6_k_dot_m1"][1] == HEAD_DECL


def head_r4_variant(flag):
    new = FLAGS[flag]
    edits = {}
    for rel, names in VISIBILITY.items():
        edits.setdefault(rel, []).extend(
            (f"func.def inline @{n}(", f"func.def public inline @{n}(", 1) for n in names)
    rel, decl, launch, count = SITES["head_q6_k_dot_m1"]
    edits.setdefault(rel, []).extend([
        (decl, decl + decl.replace("@head_q6_k_dot_m1(", f"@{new}("), 1),
        (launch, launch.replace("@head_q6_k_dot_m1[", f"@{new}["), count)])
    return dict(HEAD_R4_VARIANT_FILES), edits
