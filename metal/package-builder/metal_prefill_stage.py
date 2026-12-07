"""Prefill kernels with another workgroup-memory layout (make_pkg_metal.py flags,
opt-in, apple10 only, not device-validated yet). Every output is bitwise that of
the kernel replaced, by construction.

--metal-gdn-slab (needs --metal-gemm-pf2; follows --metal-gemm-grp): replaces the
  @gdn_fused_projection provider by kernel/gdn_fusion_slab[_grp]_pf2.loom
  (metal_variants/gen_gdn_slab.py): 32 tokens and both heads at a time, 19,008
  bytes of threadgroup memory in place of 33,792 bytes that live in device memory.
--metal-hc-up-stage | --metal-hc-up-stage-reg (at most one, not with
  --metal-hc-up-reg*): every launch of @hc_matrix_up_scaled_q4 launches
  @hc_up_stage or @hc_up_stage_reg of kernel/hc_up_stage.loom
  (metal_variants/gen_hc_up_stage.py): the low-rank activations of 32 tokens are
  staged once per workgroup.
The next flags' kernels are written by metal_variants/gen_prefill_stage2.py.
--metal-hc-up-stage-sc (in place of the two above): @hc_up_stage_sc of
  kernel/hc_up_stage_sc.loom, @hc_up_stage_reg with staged block scales.
--metal-hc-down-w2 | --metal-hc-down-w2-sc (at most one, need
  --metal-hc-down-one-pf): kernel/hc_down_w2[_sc].loom in place of
  kernel/hc_down_one_pf.loom: two K windows in a stage (sc: and block scales).
--metal-shared-stage | --metal-shared-stage-sc (at most one): the shared expert's
  gate and up launch @q4_shared_stage[_sc] of kernel/qwen4_shared_stage.loom in
  place of @q4_shared_bf16_64x128.
--metal-q8-stage-down | --metal-q8-stage (at most one): the dense Q8 prefill
  launches of K x N = 512x2048 (--metal-q8-stage: also 2048x4096 and 4096x2048)
  launch @q8_stage_KxN of kernel/q8_stage.loom in place of @flash_next_q8_matrix_256.
"""

from metal_hc_prefill import AFTER, DISPATCH, SITES, UP_DECL, UP_FLAGS

GDN = "--metal-gdn-slab"
GDN_REL = "kernel/gdn_fusion_tensor_ops.loom"
UP = {"--metal-hc-up-stage": "hc_up_stage", "--metal-hc-up-stage-reg": "hc_up_stage_reg", "--metal-hc-up-stage-sc": "hc_up_stage_sc"}
DOWN = {"--metal-hc-down-w2": "hc_down_w2", "--metal-hc-down-w2-sc": "hc_down_w2_sc"}
DOWN_REL = "kernel/hc_down_one_pf.loom"
SHARED = {"--metal-shared-stage": "q4_shared_stage", "--metal-shared-stage-sc": "q4_shared_stage_sc"}
Q8 = {"--metal-q8-stage-down": ((512, 2048),), "--metal-q8-stage": ((512, 2048), (2048, 4096), (4096, 2048))}
Q8_REL = "kernel/q8_projection.loom"
FLAGS = {GDN} | set(UP) | set(DOWN) | set(SHARED) | set(Q8)


def _one(flags, table):
    hits = [v for f, v in table.items() if f in flags]
    assert len(hits) <= 1, f"at most one of {sorted(table)}"
    return hits[0] if hits else None


def _q8_edits(shapes):
    """The launch of the wide matrix kernel, behind a test of the (constant) shape for each staged kernel."""
    head = "kernel.launch @flash_next_q8_matrix_256["
    mark = "    } else {\n      " + head
    lines, close = [], ""
    for k, n in shapes:
        s = f"{k}x{n}"
        lines += [f"      %st_k_{s} = index.constant {k} : index", f"      %st_n_{s} = index.constant {n} : index",
                  f"      %st_ke_{s} = index.cmp eq, %inputs, %st_k_{s} : index", f"      %st_ne_{s} = index.cmp eq, %outputs, %st_n_{s} : index",
                  f"      %st_kn_{s} = scalar.andi %st_ke_{s}, %st_ne_{s} : i1", f"      %st_ks_{s} = scalar.andi %st_kn_{s}, %split_scales : i1",
                  f"      %st_{s} = scalar.andi %st_ks_{s}, %use_overlap : i1", f"      scf.if %st_{s} {{",
                  f"        kernel.launch @q8_stage_{s}[%matrix_count](%span, %input, %weight, %output) : "
                  "[index](buffer, buffer, view<[%outputs]x[%blocks]x34xi8>, buffer)", "      } else {"]
        close += "      }\n"
    tail = ("    }\n    // Compile-time shape-routed single-launch F16 decode")
    sig = "kernel.def target(@flash_next_q8_wave32) @flash_next_q8_matrix_256("
    decl = "".join(f"kernel.decl @q8_stage_{k}x{n}(%active_rows: index) launch(%span_arg: buffer, %input_arg: buffer, %weight_arg: buffer, "
                   "%output_arg: buffer)\n" for k, n in shapes) + "\n"
    return [(mark, "    } else {\n" + "\n".join(lines) + "\n      " + head, 1), (tail, close + tail, 1), (sig, decl + sig, 1)]


def apply(flags, variant_files, variant_sources, variant_edits):
    """Edits make_pkg_metal.py's tables; runs after every other hook."""
    if GDN in flags:
        source = {f"kernel/gdn_fusion_tensor_ops_1x1_{s}.loom": f"kernel/gdn_fusion_slab_{s}.loom" for s in ("pf2", "grp_pf2")}
        have = variant_sources.get(GDN_REL)
        assert GDN_REL in variant_files and have in source, f"{GDN} needs --metal-gemm-pf2, have {have}"
        variant_sources[GDN_REL] = source[have]
    up = _one(flags, UP)
    if up:
        assert not flags & set(UP_FLAGS), "another kernel for the same launches"
        variant_files["kernel/hc_up_stage_sc.loom" if up == "hc_up_stage_sc" else "kernel/hc_up_stage.loom"] = AFTER
        old = "hc_matrix_up_scaled_q4"
        variant_edits.setdefault(DISPATCH, []).extend(
            [(UP_DECL, UP_DECL + UP_DECL.replace(f"@{old}(", f"@{up}("), 1),
             (f"kernel.launch @{old}[", f"kernel.launch @{up}[", SITES)])
    down = _one(flags, DOWN)
    if down:
        assert DOWN_REL in variant_files and DOWN_REL not in variant_sources, f"{sorted(DOWN)} need --metal-hc-down-one-pf"
        variant_sources[DOWN_REL] = f"kernel/{down}.loom"
    shared = _one(flags, SHARED)
    if shared:
        variant_files["kernel/qwen4_shared_stage.loom"] = AFTER
        old = "q4_shared_bf16_64x128"
        decl = (f"kernel.decl @{old}(%active_rows: index) launch(%span_arg: buffer, %input_arg: buffer, %gate_arg: buffer, "
                "%up_arg: buffer, %output_arg: buffer)\n")
        variant_edits.setdefault("dispatch/experts.loom", []).extend(
            [(decl, decl + decl.replace(old, shared), 1), (f"kernel.launch @{old}[", f"kernel.launch @{shared}[", 1)])
    q8 = _one(flags, Q8)
    if q8:
        variant_files["kernel/q8_stage.loom"] = AFTER
        variant_edits.setdefault(Q8_REL, []).extend(_q8_edits(q8))
