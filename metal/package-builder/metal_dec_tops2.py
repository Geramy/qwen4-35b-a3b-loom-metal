"""Per-shape tensor-op decode row-dot configurations (make_pkg_metal.py
--metal-dec-tops2, opt-in, needs --metal-dec-tops, apple10 only, not
device-validated yet).

metal_variants/kernel/dec_tops2.loom (gen_dec_tops.py --set2) holds more
configurations of the @dtq8_<cfg> / @dtq8_qkvz_<cfg> providers of
metal_dec_tops.py. These edits run after the dec_tops edits and choose one
configuration per dense shape and one for GDN QKV+Z:

  q    N > 2048            (attn_q 2048 -> 8192)        dp2/dp3 wide site
  sd   N <= 2048, K <= 512 (shared expert down 512 -> 2048)
  kv   N <= 512, K > 512   (attn_k / attn_v 2048 -> 512)
  o    otherwise           (ssm_out / attn_output 4096 -> 2048)
  qkvz                     (attn_qkv_gate 2048 -> 8192 + 4096)

The narrow dense site becomes an scf.if on the launch's own K and N, so every
packet size still runs one kernel per shape: the one-row decode and the
four-row verify run the same provider. The defaults keep the summation class
of the dec_tops choice (S16 dense, S8 qkvz), whose configurations differ only
in tile height M and K blocks per load batch U and are meant to be bitwise
equal to it (see SET2_DOC in gen_dec_tops.py; rows4_ab gate F checks it).
--metal-dec-tops2-<shape>-<cfg> overrides one shape with any configuration of
dec_tops.loom or dec_tops2.loom.
"""

import pathlib

import metal_dec_tops
from metal_rows4 import DENSE_DECL, QKVZ_DECL

# Configurations written by gen_dec_tops.py: Q8_CFGS (dec_tops.loom) and
# Q8_CFGS2 (dec_tops2.loom). dec_tops2_variant checks the kernels exist.
CFGS1 = ["m32s8u1", "m32s8u2", "m32s16u1", "m32s4u2"]
CFGS2 = ["m32s16u2", "m32s16u4", "m16s16u1", "m16s16u2", "m16s16u4", "m16s16u8",
         "m32s8u4", "m16s8u4", "m16s8u8"]
SHAPES = ["q", "o", "kv", "sd", "qkvz"]

# Default per-shape choice (placeholder until the rows4_ab bench and the e2e
# A/B rank them; reasoning in bd-28z.8.23.7): one K iteration per wave where
# registers allow (q K2048: 4 blocks per S16 wave; kv K2048 at M16 doubles its
# 16 workgroups; o K4096: 8 blocks -> 2 iterations), M16 for the 64-workgroup
# N2048 shapes; qkvz K2048 at S8: 8 blocks -> 2 iterations.
CHOICE2 = {"q": "m32s16u4", "o": "m16s16u4", "kv": "m16s16u4", "sd": "m16s16u1", "qkvz": "m32s8u4"}

DEC_TOPS2_VARIANT_FILES = {
    "kernel/dec_tops2.loom": "shared/motif/cache/cohort.loom",
}
DEC_TOPS2_FLAGS = {"--metal-dec-tops2"} | {
    f"--metal-dec-tops2-{s}-{c}" for s in SHAPES for c in CFGS1 + CFGS2}

DENSE_ARGS = ("[%r_le5, %outputs](%inputs, %outputs, %span, %input, %weight, %output) : [index, index]"
              "(index, index, buffer, buffer, view<[%outputs]x[%blocks]x34xi8>, buffer)")
VARIANT_ROOT = pathlib.Path(__file__).resolve().parent / "metal_variants"


def choice_from_flags(flags):
    choice = dict(CHOICE2)
    for s in SHAPES:
        picked = [c for c in CFGS1 + CFGS2 if f"--metal-dec-tops2-{s}-{c}" in flags]
        assert len(picked) <= 1, f"at most one --metal-dec-tops2-{s}-* flag"
        if picked:
            choice[s] = picked[0]
    return choice


def _dense(cfg):
    return f"dtq8_{cfg}"


def _qkvz(cfg):
    return f"dtq8_qkvz_{cfg}"


def dec_tops2_variant(choice=None):
    choice = dict(CHOICE2, **(choice or {}))
    old_dense = metal_dec_tops.CHOICE["q8_m1_rowdot"]
    old_qkvz = metal_dec_tops.CHOICE["q8_m1_rowdot_qkvz"]
    text2 = (VARIANT_ROOT / "kernel" / "dec_tops2.loom").read_text()
    text1 = (VARIANT_ROOT / "kernel" / "dec_tops.loom").read_text()
    for s, cfg in choice.items():
        name = _qkvz(cfg) if s == "qkvz" else _dense(cfg)
        assert f" @{name}(" in (text2 if cfg in CFGS2 else text1), (s, name)

    old_decl = DENSE_DECL.replace("@q8_m1_rowdot(", f"@{old_dense}(")
    new_decls = "".join(DENSE_DECL.replace("@q8_m1_rowdot(", f"@{k}(") for k in sorted(
        {_dense(choice[s]) for s in ("q", "o", "kv", "sd")} - {old_dense}))
    ind = " " * 10
    wide_old = (f"        scf.if %is_wide_m1 {{\n{ind}kernel.launch @{old_dense}{DENSE_ARGS}\n"
                f"        }} else {{\n{ind}kernel.launch @{old_dense}{DENSE_ARGS}\n        }}\n")
    wide_new = (
        f"        scf.if %is_wide_m1 {{\n{ind}kernel.launch @{_dense(choice['q'])}{DENSE_ARGS}\n"
        f"        }} else {{\n"
        f"{ind}%dt2_sd = index.cmp ule, %inputs, %c512 : index\n"
        f"{ind}scf.if %dt2_sd {{\n"
        f"{ind}  kernel.launch @{_dense(choice['sd'])}{DENSE_ARGS}\n"
        f"{ind}}} else {{\n"
        f"{ind}  %dt2_kv = index.cmp ule, %outputs, %c512 : index\n"
        f"{ind}  scf.if %dt2_kv {{\n"
        f"{ind}    kernel.launch @{_dense(choice['kv'])}{DENSE_ARGS}\n"
        f"{ind}  }} else {{\n"
        f"{ind}    kernel.launch @{_dense(choice['o'])}{DENSE_ARGS}\n"
        f"{ind}  }}\n"
        f"{ind}}}\n"
        f"        }}\n")
    edits = {"kernel/q8_projection.loom": [(old_decl, old_decl + new_decls, 1), (wide_old, wide_new, 1)]}
    if choice["qkvz"] != old_qkvz.removeprefix("dtq8_qkvz_"):
        q_old = QKVZ_DECL.replace("@q8_m1_rowdot_qkvz(", f"@{old_qkvz}(")
        q_new = QKVZ_DECL.replace("@q8_m1_rowdot_qkvz(", f"@{_qkvz(choice['qkvz'])}(")
        edits["dispatch/projection.loom"] = [
            (q_old, q_old + q_new, 1),
            (f"kernel.launch @{old_qkvz}[", f"kernel.launch @{_qkvz(choice['qkvz'])}[", 1)]
    return dict(DEC_TOPS2_VARIANT_FILES), edits
