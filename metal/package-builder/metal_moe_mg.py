"""Routed MoE prefill kernels with one staged path and one tensor-op tile per
SIMD group (bd-28z.8.23.8), make_pkg_metal.py flags (opt-in, apple10 only, not
device-validated yet). Kernel files are written by metal_variants/gen_moe_mg.py.

--metal-moe-mg-gate-db | --metal-moe-mg-gate-sb (at most one, need
  --metal-moe-nocvt): metal_variants/kernel/qwen4_moe_mg_gate_{db,sb}.loom in
  place of qwen4_moe_nocvt.loom. Same kernel names and launch sites.
--metal-moe-mg-down-db | --metal-moe-mg-down-sb (at most one, need
  --metal-moe-stgh-noq6): priority-43 providers of @flash_next.q4_moe_schedule
  for the Q5_K and Q6_K downs, metal_variants/kernel/qwen4_moe_mg_down_{db,sb}.loom.
--metal-moe-mg-down-sb5: the sb kernel for the Q5_K downs only.
--metal-moe-mg-down-sb6: sb5, and sb with word loads for the Q6_K downs.
  Do not use: its Q6_K results are wrong on the device. sb7..sb10: other forms of it.
--metal-moe-mg-down-sl6: sb5, and sl for the Q6_K downs.
--metal-moe-mg-gate-sl, --metal-moe-mg-down-sl: sb (sb6 for the Q6_K downs) with a
  window's device loads issued before the products of the window before it.
--metal-moe-mg-m16 (needs --metal-moe-mg-gate-sb and --metal-moe-mg-down-sb7): the same
  kernels with 16-row products where a tile has at most 16 live rows, bitwise sb and sb7:
  metal_variants/kernel/qwen4_moe_mg_{gate,down}_m16.loom.
--metal-moe-mg-pair-gate, --metal-moe-mg-pair-down (need --metal-moe-mg-m16): m16's gates, downs
  with two records of one expert to a workgroup, bitwise m16: qwen4_moe_mg_{gate,down}_pr.loom.
--metal-moe-mg-inv (needs --metal-moe-mg-m16): a row's result no longer depends on how many rows
  share its record. Every sum runs over ascending K, as all the other kernels here do only for
  records of 65 rows and more. Bitwise those kernels there, not for smaller records:
  qwen4_moe_mg_{gate,down}_{ci,cp}.loom, cp with the pair flags.

db: two 128-column weight stages, filled one window ahead. sb: one 256-column
stage. Not bitwise the kernels they replace (another summation order).
"""

NOCVT_REL = "kernel/qwen4_moe_nocvt.loom"
GATE_FLAGS = {f"--metal-moe-mg-gate-{s}": f"kernel/qwen4_moe_mg_gate_{s}.loom" for s in ("db", "sb", "sl")}
DOWN_FLAGS = {f"--metal-moe-mg-down-{s}": f"kernel/qwen4_moe_mg_down_{s}.loom" for s in ("db", "sb", "sb5", "sb6", "sb7", "sb8", "sb9", "sb10", "sl6", "sl")}
M16_FLAG = "--metal-moe-mg-m16"
M16 = {"kernel/qwen4_moe_mg_gate_sb.loom": "kernel/qwen4_moe_mg_gate_m16.loom",
       "kernel/qwen4_moe_mg_down_sb7.loom": "kernel/qwen4_moe_mg_down_m16.loom"}
PAIR_FLAGS = {f"--metal-moe-mg-pair-{c}": c for c in ("gate", "down")}
INV_FLAG = "--metal-moe-mg-inv"
FLAGS = set(GATE_FLAGS) | set(DOWN_FLAGS) | {M16_FLAG, INV_FLAG} | set(PAIR_FLAGS)


def _one(flags, table):
    hits = [rel for flag, rel in table.items() if flag in flags]
    assert len(hits) <= 1, f"at most one of {sorted(table)}"
    return hits[0] if hits else None


def apply(flags, variant_files):
    """Edits make_pkg_metal.py's VARIANT_FILES; runs after metal_route_tops."""
    import metal_rx1
    gate, down = _one(flags, GATE_FLAGS), _one(flags, DOWN_FLAGS)
    if M16_FLAG in flags:
        assert gate in M16 and down in M16, f"{M16_FLAG} needs --metal-moe-mg-gate-sb and --metal-moe-mg-down-sb7"
        gate, down = M16[gate], M16[down]
    pairs = {c for flag, c in PAIR_FLAGS.items() if flag in flags}
    assert not pairs or M16_FLAG in flags, f"{sorted(PAIR_FLAGS)} need {M16_FLAG}"
    if "gate" in pairs:
        gate = "kernel/qwen4_moe_mg_gate_pr.loom"
    if "down" in pairs:
        down = "kernel/qwen4_moe_mg_down_pr.loom"
    if INV_FLAG in flags:
        assert M16_FLAG in flags, f"{INV_FLAG} needs {M16_FLAG}"
        gate, down = (rel.replace("_m16.", "_ci.").replace("_pr.", "_cp.") for rel in (gate, down))
    if gate:
        assert NOCVT_REL in variant_files, "--metal-moe-mg-gate-* replaces the --metal-moe-nocvt kernels"
        variant_files[gate] = variant_files.pop(NOCVT_REL)
    if down:
        assert "--metal-moe-stgh-noq6" in flags
        variant_files[down] = metal_rx1.AFTER
