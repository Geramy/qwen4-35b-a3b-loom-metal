#!/usr/bin/env python3
"""Generates metal_variants/kernel/qwen4_moe_nocvt.loom: the routed MoE prefill
gate kernels of qwen4_moe_tensor_ops_stgh_noq6.loom reading BF16 activations
(make_pkg_metal.py --metal-moe-nocvt, metal_route_tops.py).

  @q4_moe_gate_bf16_q4k, @q4_moe_gate_bf16_q5k
      launch contract of @q4_moe_gate_f16_{q4k,q5k} (qwen4_moe_prefill.loom)
      with %input = the BF16 hidden [tokens x 2048] instead of the F16 copy
      @q4_cvt_bf16_to_f16 writes.

The text is the stgh gate functions with the left operand BF16 (view, loads,
fragments, the left type of every vector.mma: BF16 x F16 -> F32 32x32x32 tensor
operation); the weight stage stays F16. BF16 activations are exact; the F16
copy is exact for 2^-17 <= |x| < 65536, so the inputs differ only where an
activation falls outside that range.

usage: gen_moe_nocvt.py QWEN4_DIR
"""
import pathlib
import re
import sys

Q = pathlib.Path(sys.argv[1])
K = Q / "metal_variants" / "kernel"
src = (K / "qwen4_moe_tensor_ops_stgh_noq6.loom").read_text()
pre = (Q / "pkg_metal_hq1" / "program" / "kernel" / "qwen4_moe_prefill.loom").read_text()


def func(name):
    return re.search(rf"^func\.def [^@\n]*@{name}\(.*?^}}\n", src, re.M | re.S).group(0)


LEFT = [re.compile(p) for p in (r"^\s*%in_v = ", r"^\s*%xp_\w+ = ", r"^\s*%x_\w+ = vector\.extract %xp_",
                                r"^\s*%ag_\w+ = ", r"^\s*%a_c(8|16|32)\w* = ", r"^\s*%lhs\w* = ")]


def bf16_left(text):
    out, mma = [], 0
    for l in text.split("\n"):
        if any(p.match(l) for p in LEFT):
            assert "f16" in l, l
            l = re.sub(r"(?<!b)f16", "bf16", l)
        elif "vector.mma %lhs" in l:
            assert l.count("vector<32xf16>, vector<32xf16>, vector<32xf32>") == 1, l
            l = l.replace("vector<32xf16>, vector<32xf16>", "vector<32xbf16>, vector<32xf16>")
            mma += 1
        else:
            assert "vector.mma" not in l and "%in_v" not in l and "%xp_" not in l, l
        out.append(l)
    assert mma
    return "\n".join(out)


GATES = {"q4k": ("qwen4_moe_tensor_ops_gate_q4k_stgh", "false"), "q5k": ("qwen4_moe_tensor_ops_gate_stgh", "true")}
bodies = {f: bf16_left(func(n)) for f, (n, _) in GATES.items()}
names = set(re.findall(r"^func\.def [^@\n]*@([A-Za-z0-9_]+)\(", src, re.M))
need, todo = [], list(bodies.values())
while todo:
    for n in re.findall(r"func\.call [a-z ]*@([A-Za-z0-9_]+)\(", todo.pop()):
        if n in names and n not in need:
            need.append(n)
            todo.append(func(n))

head = """// Routed MoE prefill gate kernels with BF16 activations. Written by
// metal_variants/gen_moe_nocvt.py from qwen4_moe_tensor_ops_stgh_noq6.loom; do
// not edit by hand. Opt-in through make_pkg_metal.py --metal-moe-nocvt.

config.decl @flash_next.token_count : %value: index where [range(%value, 1, 32768)]
config.decl @flash_next.moe.top_k : %value: index where [range(%value, 1, 32)]
config.decl @flash_next.moe.hidden_size : %value: index where [range(%value, 256, 8192), multiple_of(%value, 256)]
config.decl @flash_next.moe.ffn_size : %value: index where [range(%value, 128, 4096), multiple_of(%value, 128)]
config.decl @flash_next.moe.expert_count : %value: index where [range(%value, 128, 1024), multiple_of(%value, 128)]
"""
decls = re.findall(r"^func\.decl .*$", src, re.M)
text = head + "\n" + "\n".join(decls) + "\n\nmetal.target<apple9> @moe_nocvt_metal {subgroup_size = 32}\n"
for n in need:
    text += "\n" + func(n)
for f, (n, q5) in GATES.items():
    text += "\n" + bodies[f].replace("func.def public inline", "func.def inline")
    m = re.search(rf"^kernel\.def target\(@q4_moe_w32\) @q4_moe_gate_f16_{f}\(.*?^\}} launch\(.*?\{{\n", pre, re.M | re.S)
    k = m.group(0).replace("@q4_moe_w32", "@moe_nocvt_metal").replace(f"@q4_moe_gate_f16_{f}", f"@q4_moe_gate_bf16_{f}")
    text += "\n" + k + (f"  %q5 = scalar.constant {q5} : i1\n"
                        f"  func.call @{n}(%q5, %input, %tasks, %gate, %up, %output) : (i1, buffer, buffer, buffer, buffer, buffer)\n"
                        "  kernel.return\n}\n")
for n in names:
    text = re.sub(rf"@{n}\b", f"@{n}_nc", text)
out = K / "qwen4_moe_nocvt.loom"
out.write_text(text)
print("wrote", out, text.count("\n"), "lines; helpers", need)
