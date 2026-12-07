"""Wide-grid providers of the decode hyper-connection up projection + stream
mix (make_pkg_metal.py --metal-hc-up-splitk*, opt-in, not device-validated
yet).

metal_variants/kernel/hc_up_splitk.loom (written by
metal_variants/gen_hc_up_splitk.py) holds @hcusk_g<G> providers with the
launch contract of @hc_up_bfly4f_le15. These edits run after the m1 dot edits
and swap the kernel symbol at the dot_packet 2 site (@hc_up_bfly4f_m1_exact)
and the dot_packet 3 site (@hc_up_bfly4f_le15) alike, so the one-row decode
and the four-row MTP verify run the same provider. The arithmetic is that of
the two shipped kernels (see the generator's docstring), so results are
bitwise equal to them.
"""

from metal_rows4 import HC_UP_DECL, SITES

# flag -> provider
FLAGS = {
    "--metal-hc-up-splitk": "hcusk_g2",
    "--metal-hc-up-splitk-g1": "hcusk_g1",
    "--metal-hc-up-splitk-g4": "hcusk_g4",
}

# Linked after the last library common to every program, as dec_tops.loom and
# hc_down_splitk.loom: earlier insertion points overflow loom-link's 16-bit SSA
# encoding (metal_dec_tops.py DEC_TOPS_VARIANT_FILES).
HCUSK_VARIANT_FILES = {
    "kernel/hc_up_splitk.loom": "shared/motif/cache/cohort.loom",
}

# The providers call the shipped helpers; make them visible to the variant
# library (as metal_rows4.VISIBILITY does for @hc_dot32_raw).
VISIBILITY = ["hc_dot32_raw", "hc_bfly4f_dot4_exact"]

M1_LAUNCH = "kernel.launch @hc_up_bfly4f_m1_exact[%eff_rows]"

_rel, _decl, LE15_LAUNCH, _count = SITES["hc_up_bfly4f_le15"]
assert _decl == HC_UP_DECL and _rel == "dispatch/hyperconnection.loom" and _count == 1


def hc_up_splitk_variant(flag):
    new = FLAGS[flag]
    edits = {
        "kernel/hyperconnection.loom": [
            (f"func.def inline @{n}(", f"func.def public inline @{n}(", 1) for n in VISIBILITY],
        _rel: [(HC_UP_DECL, HC_UP_DECL + HC_UP_DECL.replace("@hc_up_bfly4f_le15(", f"@{new}("), 1),
               (M1_LAUNCH, M1_LAUNCH.replace("@hc_up_bfly4f_m1_exact[", f"@{new}["), 1),
               (LE15_LAUNCH, LE15_LAUNCH.replace("@hc_up_bfly4f_le15[", f"@{new}["), 1)],
    }
    return dict(HCUSK_VARIANT_FILES), edits
