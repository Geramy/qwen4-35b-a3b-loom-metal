"""Token-round providers of the decode shared-expert gate+up projection
(make_pkg_metal.py --metal-shared-splitk*, opt-in, needs --metal-moe-rowdot,
not device-validated yet).

metal_variants/kernel/shared_splitk.loom (written by
metal_variants/gen_shared_splitk.py) holds @shsk_r<R> providers with the
launch contract of @q4v_shared_gate_up_q8 (metal_moe_rowdot.py), which serves
dot_packet 2 and 3 from one launch site. These edits run after the moe rowdot
edits and swap only that kernel symbol. The arithmetic is that of
@q4v_shared_gate_up_q8 (see the generator's docstring), so results are
bitwise equal to it.
"""

from metal_moe_rowdot import SHARED_SIG

# flag -> provider
FLAGS = {
    "--metal-shared-splitk": "shsk_r2",
    "--metal-shared-splitk-r1": "shsk_r1",
    "--metal-shared-splitk-r4": "shsk_r4",
}

# Linked late, as hc_down_splitk.loom (16-bit SSA encoding limit of loom-link).
SHSK_VARIANT_FILES = {
    "kernel/shared_splitk.loom": "shared/motif/cache/cohort.loom",
}

DECL = "kernel.decl @q4v_shared_gate_up_q8" + SHARED_SIG
LAUNCH = "kernel.launch @q4v_shared_gate_up_q8[%workload_count]"


def shared_splitk_variant(flag):
    new = FLAGS[flag]
    edits = {"dispatch/experts.loom": [
        (DECL, DECL + DECL.replace("@q4v_shared_gate_up_q8(", f"@{new}("), 1),
        (LAUNCH, LAUNCH.replace("@q4v_shared_gate_up_q8[", f"@{new}["), 1)]}
    return dict(SHSK_VARIANT_FILES), edits
