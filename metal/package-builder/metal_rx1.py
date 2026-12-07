"""Prefill router, GDN beta/alpha and HC down variants (bd-28z.8.23.8),
make_pkg_metal.py flags (opt-in, not device-validated yet):

--metal-route-e64 | --metal-route-m64 (at most one, need --metal-route-split):
  the prefill router launch that --metal-route-split points at
  @q4_route_matrix_ks4 launches @q4_route_matrix_e64 (each SIMD group: its
  K-slice for 32 rows x 64 experts, two expert groups sharing every X
  fragment) or @q4_route_matrix_m64 (64 rows x 32 experts, each W fragment
  shared by 8 row groups) of metal_variants/kernel/route_rx1.loom.
--metal-gdn-ba-r4 | --metal-gdn-ba-r2 (at most one, exclusive with
  --metal-gdn-ba-fast*): the two prefill launches of @gdn_beta_alpha_q8 launch
  @gdn_beta_alpha_q8_r4 / _r2: one 16-channel tile x 4 (2) row tiles per
  workgroup; each Q8_0 block's weight fragments are converted once and used
  by every row tile.
--metal-hc-down-db (needs the HC tensor-op providers): a priority-41
  provider of @flash_next.hc_down_inject_body
  (metal_variants/kernel/hc_down_db.loom) that double-buffers the input stage
  of the 2x1 tensor-op down provider (one barrier per stage instead of two).

Every variant keeps the per-element arithmetic chain of the kernel it
replaces (same operands in the same matrix positions, same K order, same
merge order), so outputs are bit-identical by construction; the generators
(metal_variants/gen_route_rx1.py, gen_hc_down_db.py) state the argument.
Kernel files are linked after shared/motif/cache/cohort.loom (loom-link
16-bit SSA limit, as metal_route_ba.py).
"""

ROUTE_FLAGS = {"--metal-route-e64": "e64", "--metal-route-m64": "m64"}
BA_FLAGS = {"--metal-gdn-ba-r4": "r4", "--metal-gdn-ba-r2": "r2"}
HC_FLAGS = {"--metal-hc-down-db": "db"}
FLAGS = set(ROUTE_FLAGS) | set(BA_FLAGS) | set(HC_FLAGS)

AFTER = "shared/motif/cache/cohort.loom"
ROUTE_REL = "kernel/route_rx1.loom"
HC_REL = "kernel/hc_down_db.loom"
HC_PROVIDERS = "kernel/hc_tensor_ops.loom"

ROUTE_DECL_KS4 = (
    "kernel.decl @q4_route_matrix_ks4(%active_rows: index) launch(%span_arg: buffer, %input_arg: buffer, "
    "%route_weight_arg: buffer, %shared_weight_arg: buffer, %logits_arg: buffer, %gate_arg: buffer)\n")
ROUTE_SITE_KS4 = "kernel.launch @q4_route_matrix_ks4[%matrix_rows]("

BA_DECL = (
    "kernel.decl @gdn_beta_alpha_q8(%active_rows: index, %v_heads: index) launch(%split_scales: i1, "
    "%inputs_arg: index, %v_heads_arg: index, %span_arg: buffer, %input_arg: buffer, %weight_arg: buffer, "
    "%beta_arg: buffer, %alpha_arg: buffer)\n")
# Prefill sites only (wide stage, non-fused), as metal_route_ba.BA_SITES.
BA_SITES = (
    "kernel.launch @gdn_beta_alpha_q8[%workload_count, %v_heads_ba_w](",
    "kernel.launch @gdn_beta_alpha_q8[%workload_count, %v_heads_ba](",
)


def _one(flags, table, what):
    hits = [c for f, c in table.items() if f in flags]
    assert len(hits) <= 1, f"at most one {what} flag"
    return hits[0] if hits else None


def rx1_variant(flags, variant_files, variant_sources):
    """Returns (files, edits, sources) for make_pkg_metal.py; runs after every
    other variant hook, so the router edit sees --metal-route-split's rename."""
    route = _one(flags, ROUTE_FLAGS, "--metal-route-e64/-m64")
    ba = _one(flags, BA_FLAGS, "--metal-gdn-ba-r*")
    hc = _one(flags, HC_FLAGS, "--metal-hc-down-db")
    files, edits = {}, {}
    if route or ba:
        assert ROUTE_REL not in variant_files
        files[ROUTE_REL] = AFTER
    if route:
        assert "--metal-route-split" in flags, "--metal-route-e64/-m64 replace the --metal-route-split launch"
        name = f"q4_route_matrix_{route}"
        edits["dispatch/routing.loom"] = [
            (ROUTE_DECL_KS4, ROUTE_DECL_KS4 + ROUTE_DECL_KS4.replace("@q4_route_matrix_ks4(", f"@{name}("), 1),
            (ROUTE_SITE_KS4, ROUTE_SITE_KS4.replace("@q4_route_matrix_ks4[", f"@{name}["), 1),
        ]
    if ba:
        assert not flags & {"--metal-gdn-ba-fast", "--metal-gdn-ba-fast-c2"}, \
            "--metal-gdn-ba-r* and --metal-gdn-ba-fast* swap the same launches"
        name = f"gdn_beta_alpha_q8_{ba}"
        edits["dispatch/projection.loom"] = [
            (BA_DECL, BA_DECL + BA_DECL.replace("@gdn_beta_alpha_q8(", f"@{name}("), 1),
        ] + [(site, site.replace("@gdn_beta_alpha_q8[", f"@{name}["), 1) for site in BA_SITES]
    if hc:
        assert HC_PROVIDERS in variant_files, "--metal-hc-down-db needs the HC tensor-op providers"
        assert HC_REL not in variant_files
        files[HC_REL] = AFTER
    return files, edits, {}
