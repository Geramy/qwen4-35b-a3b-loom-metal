"""Neural-accelerator prefill router, GDN beta/alpha and MoE gate without the
F16 activation copy (bd-28z.8.23.8), make_pkg_metal.py flags (opt-in, apple10
only, not device-validated yet):

--metal-route-tops | --metal-route-tops-w64 (at most one, need
  --metal-route-split): in the dot_packet == 0 branch of @route_project every
  row goes to @q4_route_matrix_tops (_w64: 64-thread workgroups) of
  metal_variants/kernel/route_tops.loom. The @q4_route_wmma_small launch of that
  branch is removed so that a row's logits do not depend on the packet's row
  count (it took packets of up to 64 rows).
--metal-ba-tops | --metal-ba-tops-w256 (at most one, exclusive with the other
  beta/alpha flags): the two prefill launches of @gdn_beta_alpha_q8 launch
  @gdn_beta_alpha_q8_tops (_w256: 256-thread workgroups) of the same file.
--metal-moe-nocvt (needs --metal-moe-stgh-noq6): the two prefill MoE schedules
  (@flash_next_experts and the wide one in dispatch/experts.loom) launch
  @q4_moe_gate_bf16_{q4k,q5k} of metal_variants/kernel/qwen4_moe_nocvt.loom on
  the BF16 hidden rows, and the @q4_cvt_bf16_to_f16 launch is removed. The
  stage it shared with the expert routes, and that stage's barrier, stay.

None is bitwise equal to the kernel it replaces in general (tensor-op summation
order for the first two; activations outside the F16 range for the last).
The shipped kernels stay in the package. Kernel files are linked after
shared/motif/cache/cohort.loom (loom-link 16-bit SSA limit, as metal_rx1.py).
"""

ROUTE_FLAGS = {"--metal-route-tops": "q4_route_matrix_tops", "--metal-route-tops-w64": "q4_route_matrix_tops_w64"}
BA_FLAGS = {"--metal-ba-tops": "gdn_beta_alpha_q8_tops", "--metal-ba-tops-w256": "gdn_beta_alpha_q8_tops_w256"}
NOCVT_FLAG = "--metal-moe-nocvt"
FLAGS = set(ROUTE_FLAGS) | set(BA_FLAGS) | {NOCVT_FLAG}

TOPS_REL = "kernel/route_tops.loom"
NOCVT_REL = "kernel/qwen4_moe_nocvt.loom"

ROUTE_ARGS = ("(%span_arg, %input_arg, %route_weight_arg, %shared_weight_arg, %logits_arg, %gate_arg) : "
              "[index](buffer, buffer, buffer, buffer, buffer, buffer)\n")
ROUTE_SITE = (
    "    %small_rows, %matrix_rows = func.call pure @q4_route_rows(%workload_count) : (index) -> (index, index)\n"
    "    command.concurrent {\n"
    "      kernel.launch @q4_route_wmma_small[%small_rows]" + ROUTE_ARGS +
    "      kernel.launch @q4_route_matrix_ks4[%matrix_rows]" + ROUTE_ARGS +
    "    }\n")

CVT = "kernel.launch @q4_cvt_bf16_to_f16[{rows}](%span, %input, %routed_down) : [index](buffer, buffer, buffer)\n"
GATE = "kernel.launch @q4_moe_gate_f16_{f}[{rows}](%routed_down, "
GATE_DECL = ("kernel.decl @q4_moe_gate_f16_{f}(%active_rows: index) launch(%input_arg: buffer, %tasks_arg: buffer, "
             "%gate_arg: buffer, %up_arg: buffer, %output_arg: buffer)\n")


def _one(flags, table):
    hits = [c for f, c in table.items() if f in flags]
    assert len(hits) <= 1, f"at most one of {sorted(table)}"
    return hits[0] if hits else None


def route_tops_variant(flags, variant_files):
    """Returns (files, edits) for make_pkg_metal.py; runs after the other hooks."""
    import metal_rx1
    after = metal_rx1.AFTER
    route, ba, nocvt = _one(flags, ROUTE_FLAGS), _one(flags, BA_FLAGS), NOCVT_FLAG in flags
    files, edits = {}, {}
    if route or ba:
        files[TOPS_REL] = after
    if route:
        assert "--metal-route-split" in flags and not flags & set(metal_rx1.ROUTE_FLAGS), \
            "--metal-route-tops replaces the --metal-route-split launch"
        decl = metal_rx1.ROUTE_DECL_KS4
        edits["dispatch/routing.loom"] = [
            (decl, decl + decl.replace("@q4_route_matrix_ks4(", f"@{route}("), 1),
            (ROUTE_SITE, f"    kernel.launch @{route}[%workload_count]" + ROUTE_ARGS, 1),
        ]
    if ba:
        assert not flags & ({"--metal-gdn-ba-fast", "--metal-gdn-ba-fast-c2"} | set(metal_rx1.BA_FLAGS)), \
            "--metal-ba-tops and --metal-gdn-ba-* swap the same launches"
        decl = metal_rx1.BA_DECL
        edits["dispatch/projection.loom"] = [
            (decl, decl + decl.replace("@gdn_beta_alpha_q8(", f"@{ba}("), 1),
        ] + [(s, s.replace("@gdn_beta_alpha_q8[", f"@{ba}["), 1) for s in metal_rx1.BA_SITES]
    if nocvt:
        assert "--metal-moe-stgh-noq6" in flags, "--metal-moe-nocvt is the stgh gate text"
        assert NOCVT_REL not in variant_files
        files[NOCVT_REL] = after
        e = []
        for f in ("q4k", "q5k"):
            decl = GATE_DECL.format(f=f)
            e.append((decl, decl + decl.replace("_f16_", "_bf16_"), 1))
        for rows, pad in (("%pf_rows", " " * 16), ("%eff_rows", " " * 4)):
            e.append((pad + CVT.format(rows=rows), "", 1))
            for f in ("q4k", "q5k"):
                old = GATE.format(f=f, rows=rows)
                e.append((old, old.replace("_f16_", "_bf16_").replace("%routed_down", "%input"), 1))
        edits["dispatch/experts.loom"] = e
    return files, edits
