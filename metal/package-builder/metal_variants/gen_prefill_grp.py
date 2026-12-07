#!/usr/bin/env python3
"""Generates copies of the prefill tensor-op providers that read split-scale
Q8_0 weights with the grouped weight addressing of gen_q8_matrix_acc.py "grp":
four channels addressed as the one scale and code group they are stored in
(make_pkg_metal.py --metal-gemm-grp, --metal-qsa-grp; metal_prefill_pf2.py).

  kernel/gdn_fusion_tensor_ops_1x1_grp.loom     @gdn_fused_projection
  kernel/qsa_fused_qkv_tensor_ops_1x1_grp.loom  @qsa_fused_attn_q_norm_rope
  kernel/qsa_kv_append_tensor_ops_grp.loom      @qsa_fused_attn_{k,v}_append

each also as _grp_pf2, with the K loop as scf.for pipeline(2).

These providers hold a verbatim copy of the dense tile's pass, which is checked
here, so its grp pass (kernel/q8_matrix_tensor_ops_grp.loom) is taken as is:
same operands, tensor operation and F32 fmaf chain, bitwise equal. That pass
needs the split scale/code layout, which every call here passes as a constant,
and tiles starting at a channel that is a multiple of four; these start at
multiples of 32.

usage: gen_prefill_grp.py QWEN4_DIR
"""
import pathlib
import re
import sys

K = pathlib.Path(sys.argv[1]) / "metal_variants" / "kernel"
FILES = {"gdn_fusion_tensor_ops_1x1": "gdn_tops1_q8_pass",
         "qsa_fused_qkv_tensor_ops_1x1": "qsa_tops1_q8_pass",
         "qsa_kv_append_tensor_ops": "qsa_kvt_q8_pass"}


def func(text, name):
    i = text.index(f"func.def inline @{name}(")
    return text[i:text.index("\n}\n", i) + 3]


def plain(body, name):
    return re.sub(r"@\w+_q8_addrs\(|@q8acc_addrs\(", "@ADDRS(", body.replace(f"@{name}(", "@PASS("))


dense = (K / "q8_matrix_tensor_ops_grp.loom").read_text()
shipped = plain(func(dense, "q8acc_shipped_pass"), "q8acc_shipped_pass")
for name, pass_name in FILES.items():
    text = (K / f"{name}.loom").read_text()
    old = func(text, pass_name)
    assert plain(old, pass_name) == shipped, f"{name}: not the dense tile's pass"
    assert "%split_scales = scalar.constant false" not in text and "%split = " not in text
    kernels = re.findall(r"(?ms)^template\.def.*?^}", text)
    callers = [k for k in kernels if f"@{pass_name}(" in k]
    assert callers and all("%split_scales = scalar.constant true : i1" in k for k in callers)
    assert text.count(f"@{pass_name}(") == 1 + sum(k.count(f"@{pass_name}(") for k in callers)
    for suffix, source in (("grp", "q8acc_pass_grp"), ("grp_pf2", "q8acc_pass_grpp")):
        new = func(dense, source).replace(f"@{source}(", f"@{pass_name}(")
        assert new.count("pipeline(%c2)") == (suffix == "grp_pf2") and "_addrs(" not in new
        head = (f"// Copy of {name}.loom with grouped Q8_0 weight addressing"
                + (" and read-ahead" if suffix == "grp_pf2" else "") + ".\n"
                "// Written by metal_variants/gen_prefill_grp.py; do not edit by hand.\n")
        out = K / f"{name}_{suffix}.loom"
        out.write_text(head + text.replace(old, new))
        print("wrote", out)
