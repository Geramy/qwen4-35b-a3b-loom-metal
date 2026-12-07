"""Metal prefill providers for the MoE router and the GDN beta/alpha
projection (bd-28z.8.21.19). Used by make_pkg_metal.py:

--metal-route-split (ks4) or --metal-route-split-ks2 (at most one): the prefill router launch of
@route_project (dispatch/routing.loom, M > 64) launches @q4_route_matrix_<c>
of metal_variants/kernel/route_ba.loom instead of @q4_route_matrix. Same
launch contract and arguments. One K-slice per SIMD group (the shipped kernel
runs all eight slices in every SIMD group behind a barrier per K64 stage),
X and W read straight from device memory, slice sums merged in slice order
through LDS, shared gate in an extra workgroup column with the shipped code.
Bit-identical to @q4_route_matrix by construction (generator docstring:
metal_variants/gen_route_ba.py).

--metal-gdn-ba-fast (c4) or --metal-gdn-ba-fast-c2 (at most one): the two prefill launches of
@gdn_beta_alpha_q8 in dispatch/projection.loom (wide-stage site and the
non-fused site; the fused-decode site keeps its kernel) launch
@gdn_beta_alpha_q8_<c> instead: c4 = all four 16-channel tiles in one
workgroup sharing each Q8_0 block's X fragments (c2 = two tiles). Same launch
contract; per-tile chain and slice-order merge of the shipped kernel, so the
outputs are bit-identical.

Both use vector.mma only (no tensor operations), so they compile for apple9
and apple10 alike. The shipped kernels stay in the package.
"""

ROUTE_CHOICES = ("ks4", "ks2")
BA_CHOICES = ("c4", "c2")
ROUTE_FLAGS = {"--metal-route-split": "ks4", "--metal-route-split-ks2": "ks2"}
BA_FLAGS = {"--metal-gdn-ba-fast": "c4", "--metal-gdn-ba-fast-c2": "c2"}
FLAGS = set(ROUTE_FLAGS) | set(BA_FLAGS)


def choices(flags):
    """(route, ba) choice from the make_pkg_metal.py flags; at most one of each."""
    route = [c for f, c in ROUTE_FLAGS.items() if f in flags]
    ba = [c for f, c in BA_FLAGS.items() if f in flags]
    assert len(route) <= 1 and len(ba) <= 1, "at most one --metal-route-split* and one --metal-gdn-ba-fast*"
    return (route or [None])[0], (ba or [None])[0]


# Linked after the last library common to every program, like
# metal_dec_tops.py: an earlier position trips the loom-link --mode=merge
# 16-bit SSA reference limit (loom/src/loom/rewrite/remap_payload.c:87-92).
ROUTE_BA_VARIANT_FILES = {
    "kernel/route_ba.loom": "shared/motif/cache/cohort.loom",
}

ROUTE_DECL = (
    "kernel.decl @q4_route_matrix(%active_rows: index) launch(%span_arg: buffer, %input_arg: buffer, "
    "%route_weight_arg: buffer, %shared_weight_arg: buffer, %logits_arg: buffer, %gate_arg: buffer)\n")
ROUTE_SITE = "kernel.launch @q4_route_matrix[%matrix_rows]("

BA_DECL = (
    "kernel.decl @gdn_beta_alpha_q8(%active_rows: index, %v_heads: index) launch(%split_scales: i1, "
    "%inputs_arg: index, %v_heads_arg: index, %span_arg: buffer, %input_arg: buffer, %weight_arg: buffer, "
    "%beta_arg: buffer, %alpha_arg: buffer)\n")
# Prefill sites only (wide stage, non-fused); the fused-decode site
# ([%workload_count, %v_heads_ba_f]) is left alone.
BA_SITES = (
    "kernel.launch @gdn_beta_alpha_q8[%workload_count, %v_heads_ba_w](",
    "kernel.launch @gdn_beta_alpha_q8[%workload_count, %v_heads_ba](",
)


def route_ba_variant(route=None, ba=None):
    """Returns (files, edits) for the chosen router / beta-alpha kernels."""
    assert route in (None,) + ROUTE_CHOICES, route
    assert ba in (None,) + BA_CHOICES, ba
    assert route or ba
    edits = {}
    if route:
        name = f"q4_route_matrix_{route}"
        edits["dispatch/routing.loom"] = [
            (ROUTE_DECL, ROUTE_DECL + ROUTE_DECL.replace("@q4_route_matrix(", f"@{name}("), 1),
            (ROUTE_SITE, ROUTE_SITE.replace("@q4_route_matrix[", f"@{name}["), 1),
        ]
    if ba:
        name = f"gdn_beta_alpha_q8_{ba}"
        edits["dispatch/projection.loom"] = [
            (BA_DECL, BA_DECL + BA_DECL.replace("@gdn_beta_alpha_q8(", f"@{name}("), 1),
        ] + [(site, site.replace("@gdn_beta_alpha_q8[", f"@{name}["), 1) for site in BA_SITES]
    return dict(ROUTE_BA_VARIANT_FILES), edits
