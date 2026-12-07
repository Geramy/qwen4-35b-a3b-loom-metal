"""Prefill hyper-connection kernels (make_pkg_metal.py flags, opt-in, apple10
only, not device-validated yet). Kernels by metal_variants/gen_hc_prefill.py;
every output is bitwise that of the kernel replaced, by construction.

--metal-hc-up-reg | --metal-hc-up-reg-np (at most one): every launch of
  @hc_matrix_up_scaled_q4 launches @hc_up_reg or @hc_up_reg_np of
  kernel/hc_up_reg.loom: one SIMD group sums the four streams of its 32x32 tile
  in registers (no workgroup memory, no barrier). -np: no K-loop read-ahead.
--metal-hc-down-one | --metal-hc-down-one-pf | --metal-hc-down-roll (at most
  one, exclusive with --metal-hc-down-db): a priority-41 provider of
  @flash_next.hc_down_inject_body. -one: 1x1 tiles over one 8 KiB stage (-pf:
  with read-ahead inside the stage); -roll: the current 2x1 tiles. All keep the
  K32 blocks of a stage in a loop, which the current provider unrolls.
--metal-hc-down-i16 (needs --metal-hc-down-one-pf): that kernel with products of
  half the size in the SIMD group that makes the injection outputs.
"""

UP_FLAGS = {"--metal-hc-up-reg": "hc_up_reg", "--metal-hc-up-reg-np": "hc_up_reg_np"}
DOWN_FLAGS = {"--metal-hc-down-one": "hc_down_one", "--metal-hc-down-one-pf": "hc_down_one_pf",
              "--metal-hc-down-roll": "hc_down_roll"}
I16_FLAG = "--metal-hc-down-i16"
FLAGS = set(UP_FLAGS) | set(DOWN_FLAGS) | {I16_FLAG}

# Last library common to every program (loom-link 16-bit SSA limit, as metal_rx1.py).
AFTER = "shared/motif/cache/cohort.loom"
DISPATCH = "dispatch/hyperconnection.loom"
PROVIDERS = "kernel/hc_tensor_ops.loom"
UP_DECL = ("kernel.decl @hc_matrix_up_scaled_q4(%active_rows: index) launch(%span_arg: buffer, %streams_arg: buffer, "
           "%inv_rms_arg: buffer, %gamma_arg: buffer, %input_arg: buffer, %weight_arg: buffer, %output_arg: buffer)\n")
SITES = 5


def _one(flags, table):
    hits = [c for f, c in table.items() if f in flags]
    assert len(hits) <= 1, f"at most one of {sorted(table)}"
    return hits[0] if hits else None


def hc_prefill_variant(flags, variant_files):
    """Returns (files, edits) for make_pkg_metal.py; runs after the other hooks."""
    up, down = _one(flags, UP_FLAGS), _one(flags, DOWN_FLAGS)
    if I16_FLAG in flags:
        assert down == "hc_down_one_pf", f"{I16_FLAG} needs --metal-hc-down-one-pf"
        down = "hc_down_one_pf_i16"
    files, edits = {}, {}
    if up:
        files["kernel/hc_up_reg.loom"] = AFTER
        old = "hc_matrix_up_scaled_q4"
        edits[DISPATCH] = [(UP_DECL, UP_DECL + UP_DECL.replace(f"@{old}(", f"@{up}("), 1),
                           (f"kernel.launch @{old}[", f"kernel.launch @{up}[", SITES)]
    if down:
        assert PROVIDERS in variant_files, "--metal-hc-down-* needs the HC tensor-op providers"
        assert "--metal-hc-down-db" not in flags, "--metal-hc-down-db is another provider of the same priority"
        files[f"kernel/{down}.loom"] = AFTER
    return files, edits
