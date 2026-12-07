"""Chunked gated-delta prefill recurrence on the neural accelerators
(make_pkg_metal.py --metal-gdn-chunked-tf32, opt-in, apple10 only, not
device-validated yet; bd-28z.8.23.8).

metal_variants/kernel/gdn_chunk_tf32.loom (written by
metal_variants/gen_gdn_chunk_tf32.py, which documents the arithmetic and the
two-piece TF32 split) holds @gdn_recur_window_ck16t with the launch contract of
@gdn_recur_window. It replaces the kernel at the two wide prefill sites of
metal_gdn_chunk.py and nowhere else. The published state stays F32 in the shipped
layout, so decode, verification and session handoff continue from it unchanged.
Needs a loom with the TF32 tensor operation (element_format=tf32 on Metal).
"""

from metal_gdn_chunk import WIDE_SITES
from metal_gdn_prefill import GDN_RECUR_DECL

FLAGS = {"--metal-gdn-chunked-tf32": "gdn_recur_window_ck16t"}

# Linked late (16-bit SSA encoding limit of loom-link), as gdn_chunk.loom.
FILES = {"kernel/gdn_chunk_tf32.loom": "shared/motif/cache/cohort.loom"}


def gdn_chunk_tf32_variant(flags):
    (name,) = [FLAGS[f] for f in flags if f in FLAGS]
    recur = [c for c in ("r1w2", "r1w4", "r1w8") if f"--metal-gdn-recur-{c}" in flags]
    current = f"gdn_recur_window_{recur[0]}" if recur else "gdn_recur_window"
    edits = {
        rel: [(GDN_RECUR_DECL, GDN_RECUR_DECL + GDN_RECUR_DECL.replace("@gdn_recur_window(", f"@{name}(", 1), 1),
              (f"kernel.launch @{current}{args}", f"kernel.launch @{name}{args}", 1)]
        for rel, args in WIDE_SITES.items()
    }
    return dict(FILES), edits
