"""Tensor-op (neural accelerator) providers of the decode row-dot projections
for packets of one to four rows (make_pkg_metal.py --metal-dec-tops, opt-in,
apple10 only, not device-validated yet).

metal_variants/kernel/dec_tops.loom (written by metal_variants/gen_dec_tops.py)
holds providers with the launch contracts of the row-dot kernels that
metal_m1_dot.py routes dot_packet 2 and 3 to. These edits run after the m1 dot
edits and swap only kernel symbols, at the dp2 and the dp3 sites alike (the
launch sites of metal_rows4.py), so the one-row decode and the four-row MTP
verify run the same provider and a row's result does not depend on the live
row count. Each provider contracts every Q8_0 block as one BF16 tensor
operation with the weights as the left operand (32 or 16 channels x K32) and
the live rows padded to 16 token columns, applies the F16 block scale in F32,
and sums the per-SIMD-group K partials in a fixed order (see the generator's
docstring). Results differ from the row dots in summation order only.

The providers need the BF16 tensor operation, so a package built with this
flag compiles only for metal:apple10.
"""

from metal_rows4 import DENSE_DECL, HC_DOWN_DECL, QKVZ_DECL, SITES

# Replaced kernel -> provider (one configuration of dec_tops.loom per family;
# the rows4_ab harness benchmarks every configuration).
CHOICE = {
    "q8_m1_rowdot": "dtq8_m32s16u1",
    "q8_m1_rowdot_qkvz": "dtq8_qkvz_m32s8u2",
}

# Linked after the last library common to every program. Placed earlier (before
# shared/motif/linear/ggml/q8_0_bf16_matrix.loom), loom-link --mode=merge fails:
# "cannot store target value %66304 in a 16-bit SSA encoding reference"
# (loom/src/loom/rewrite/remap_payload.c:87-92).
DEC_TOPS_VARIANT_FILES = {
    "kernel/dec_tops.loom": "shared/motif/cache/cohort.loom",
}

_EXPECTED_DECLS = {
    "q8_m1_rowdot": DENSE_DECL, "q8_m1_rowdot_qkvz": QKVZ_DECL, "hc_down_m1_rowdot": HC_DOWN_DECL}
assert {k: SITES[k][1] for k in CHOICE} == {k: _EXPECTED_DECLS[k] for k in CHOICE}


def dec_tops_variant(choice=None):
    choice = dict(CHOICE, **(choice or {}))
    edits = {}
    for old, new in choice.items():
        rel, decl, launch, count = SITES[old]
        edits.setdefault(rel, []).append((decl, decl + decl.replace(f"@{old}(", f"@{new}("), 1))
        edits[rel].append((launch, launch.replace(f"@{old}[", f"@{new}["), count))
    return dict(DEC_TOPS_VARIANT_FILES), edits
