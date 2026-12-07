"""Live-row bound of the four-row hyper-connection up projection + stream mix
(make_pkg_metal.py --metal-hc-up-live*, opt-in, not device-validated yet).

metal_variants/kernel/hc_up_live.loom (written by
metal_variants/gen_hc_up_live.py) holds @hcul_* copies of @hcuk_p4 that skip
the two dead token columns when a batch holds at most two live rows. Results
are @hcuk_p4's bit for bit, at every live count. The edit renames the launch
that --metal-hc-up-kloop placed (dot_packet 3: MTP verify and plain packets of
2..16 rows).
"""

from metal_rows4 import HC_UP_DECL, SITES

# flag -> provider
FLAGS = {
    "--metal-hc-up-live": "hcul_p4",
    "--metal-hc-up-live-p8": "hcul_p8",
    "--metal-hc-up-live-p8n": "hcul_p8n",
}

# After the last library common to every program, as hc_up_kloop.loom.
HCUL_VARIANT_FILES = {"kernel/hc_up_live.loom": "shared/motif/cache/cohort.loom"}

_rel, _decl, _launch, _count = SITES["hc_up_bfly4f_le15"]
assert _decl == HC_UP_DECL and _count == 1


def hc_up_live_variant(flag):
    new = FLAGS[flag]
    decl = HC_UP_DECL.replace("@hc_up_bfly4f_le15(", "@hcuk_p4(")
    launch = _launch.replace("@hc_up_bfly4f_le15[", "@hcuk_p4[")
    return dict(HCUL_VARIANT_FILES), {
        _rel: [(decl, decl + decl.replace("@hcuk_p4(", f"@{new}("), 1),
               (launch, launch.replace("@hcuk_p4[", f"@{new}["), 1)],
    }
