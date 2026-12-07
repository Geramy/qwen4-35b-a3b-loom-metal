"""Read-ahead providers of the dense Q8_0 and GDN QKV+Z decode projections
(make_pkg_metal.py --metal-dtq8-pipe{2,3} / --metal-qkvz-pipe{2,3}, opt-in,
need --metal-dec-tops, apple10 only, not device-validated yet).

metal_variants/kernel/dec_tops_pipe.loom (written by
metal_variants/gen_dec_tops_pipe.py) holds copies of the --metal-dec-tops
providers whose K loop carries scf.for pipeline(D). These edits run after the
dec tops edits and swap only kernel symbols.
"""

from metal_dec_tops import CHOICE
from metal_rows4 import SITES

# flag -> (row-dot family of metal_dec_tops.CHOICE, provider)
FLAGS = {}
for _d in (2, 3):
    FLAGS[f"--metal-dtq8-pipe{_d}"] = ("q8_m1_rowdot", f"dtq8p{_d}_m32s16u1")
    FLAGS[f"--metal-qkvz-pipe{_d}"] = ("q8_m1_rowdot_qkvz", f"dtq8p{_d}_qkvz_m32s8u2")

# Linked late, as dec_tops.loom (16-bit SSA encoding limit of loom-link).
PIPE_VARIANT_FILES = {
    "kernel/dec_tops_pipe.loom": "shared/motif/cache/cohort.loom",
}


def dec_tops_pipe_variant(flags):
    chosen = [FLAGS[f] for f in sorted(flags & set(FLAGS))]
    assert len({old for old, _ in chosen}) == len(chosen), "at most one depth per --metal-{dtq8,qkvz}-pipe* family"
    edits = {}
    for old, new in chosen:
        rel, decl, launch, count = SITES[old]
        cur = CHOICE[old]
        decl = decl.replace(f"@{old}(", f"@{cur}(")
        launch = launch.replace(f"@{old}[", f"@{cur}[")
        edits.setdefault(rel, []).append((decl, decl + decl.replace(f"@{cur}(", f"@{new}("), 1))
        edits[rel].append((launch, launch.replace(f"@{cur}[", f"@{new}["), count))
    return dict(PIPE_VARIANT_FILES), edits
