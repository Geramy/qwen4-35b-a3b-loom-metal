"""Prefill block scorer on the neural accelerators (bd-28z.8.23.8),
make_pkg_metal.py flag (opt-in, apple10 only, not device-validated yet):

--metal-qsa-score-tops: packets of 32 tokens or more launch @qsa_score_tiled_tops
  and @qsa_score_tiled_short_tops of metal_variants/kernel/qsa_score_tops.loom
  (gen_qsa_score_tops.py) in place of @qsa_score_tiled and @qsa_score_tiled_short.

Same launch contract, cells and work split. Not bitwise equal to the shipped
scorer, hence nor to @qsa_score_regq of smaller packets and the @qsa_score_fused
kernels past 64k visible tokens: the order of the F32 sums differs.
"""

FLAG = "--metal-qsa-score-tops"
FLAGS = {FLAG}
REL = "kernel/qsa_score_tops.loom"
ATTENTION = "qsa_attention.loom"

ARGS = ("%query_begin_arg: index, %index_origin: offset, %span: buffer, %mapping: buffer, %rows: buffer, "
        "%queries: buffer, %arena: buffer, %scores: buffer)\n")
DECL = "kernel.decl @{}(%tile_rows: index) launch({}" + ARGS
EDITS = []
for _name, _first in (("qsa_score_tiled", ""), ("qsa_score_tiled_short", "%tile_rows_in: index, ")):
    _old = DECL.format(_name, _first)
    EDITS += [(_old, _old + "\n" + DECL.format(_name + "_tops", _first), 1),
              (f"kernel.launch @{_name}[", f"kernel.launch @{_name}_tops[", 1)]


def qsa_score_tops_variant(variant_files):
    """Returns (files, edits) for make_pkg_metal.py; runs after the other hooks."""
    import metal_rx1
    assert REL not in variant_files
    return {REL: metal_rx1.AFTER}, {ATTENTION: EDITS}
