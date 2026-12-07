"""Split-K row-dot providers of the decode hyper-connection down projection
(make_pkg_metal.py --metal-hc-down-splitk*, opt-in, not device-validated yet).

metal_variants/kernel/hc_down_splitk.loom (written by
metal_variants/gen_hc_down_splitk.py) holds @hcdsk_r<R>s<S> providers with
the launch contract of @hc_down_m1_rowdot. These edits run after the m1 dot
edits and swap only the kernel symbol, at the dp2 and the dp3 launch sites
alike (metal_rows4.SITES), so the one-row decode and the four-row MTP verify
run the same provider and a row's result does not depend on the live row
count. Each output row is split over S SIMD groups of one workgroup, whose
partial sums are added in the fixed order 0..S-1; results differ from
@hc_down_m1_rowdot in summation order only (see the generator's docstring).
"""

from metal_rows4 import HC_DOWN_DECL, SITES

# flag -> provider
FLAGS = {
    "--metal-hc-down-splitk": "hcdsk_r4s8",
    "--metal-hc-down-splitk-r2s8": "hcdsk_r2s8",
    "--metal-hc-down-splitk-r1s8": "hcdsk_r1s8",
    "--metal-hc-down-splitk-r8s4": "hcdsk_r8s4",
}

# Linked after the last library common to every program, as dec_tops.loom:
# earlier insertion points overflow loom-link's 16-bit SSA encoding
# (metal_dec_tops.py DEC_TOPS_VARIANT_FILES).
HCDSK_VARIANT_FILES = {
    "kernel/hc_down_splitk.loom": "shared/motif/cache/cohort.loom",
}

assert SITES["hc_down_m1_rowdot"][1] == HC_DOWN_DECL


def hc_down_splitk_variant(flag):
    new = FLAGS[flag]
    rel, decl, launch, count = SITES["hc_down_m1_rowdot"]
    edits = {rel: [(decl, decl + decl.replace("@hc_down_m1_rowdot(", f"@{new}("), 1),
                   (launch, launch.replace("@hc_down_m1_rowdot[", f"@{new}["), count)]}
    return dict(HCDSK_VARIANT_FILES), edits
