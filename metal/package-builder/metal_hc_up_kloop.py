"""Register-light provider of the four-row hyper-connection up projection +
stream mix (make_pkg_metal.py --metal-hc-up-kloop*, opt-in, not
device-validated yet).

metal_variants/kernel/hc_up_kloop.loom (written by
metal_variants/gen_hc_up_kloop.py) holds @hcuk_* providers with the launch
contract and the results, bit for bit, of @hc_up_bfly4f_le15. The edit renames
the dot_packet 3 launch (MTP verify and plain packets of 2..16 rows). One-row
decode keeps @hc_up_bfly4f_m1_exact, which gives the same bits.
"""

from metal_rows4 import HC_UP_DECL, SITES

# flag -> provider
FLAGS = {
    "--metal-hc-up-kloop": "hcuk_p4",
    "--metal-hc-up-kloop-p4n": "hcuk_p4n",
    "--metal-hc-up-kloop-p8n": "hcuk_p8n",
}

# After the last library common to every program, as hc_up_splitk.loom.
HCUK_VARIANT_FILES = {"kernel/hc_up_kloop.loom": "shared/motif/cache/cohort.loom"}

_rel, _decl, LAUNCH, _count = SITES["hc_up_bfly4f_le15"]
assert _decl == HC_UP_DECL and _count == 1


def hc_up_kloop_variant(flag):
    new = FLAGS[flag]
    return dict(HCUK_VARIANT_FILES), {
        _rel: [(HC_UP_DECL, HC_UP_DECL + HC_UP_DECL.replace("@hc_up_bfly4f_le15(", f"@{new}("), 1),
               (LAUNCH, LAUNCH.replace("@hc_up_bfly4f_le15[", f"@{new}["), 1)],
    }
