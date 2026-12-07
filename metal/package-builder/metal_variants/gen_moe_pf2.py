#!/usr/bin/env python3
"""Generates the read-ahead copies of the staged routed MoE prefill providers
(make_pkg_metal.py --metal-moe-{pf2,late,pf2l}, metal_prefill_pf2.py):

  kernel/qwen4_moe_tensor_ops_stgh_noq6_<mode>.loom  gate Q4_K/Q5_K, down Q5_K
  kernel/qwen4_moe_tensor_ops_stga_<mode>.loom       down Q6_K

Their staged K loop already fills stage i+1 while it computes stage i. Modes:
  x   activation read-ahead: the left operand of a SIMD group's next K step is
      loaded before the tensor operation of the current one and carried
      through both loops. The first step is loaded before the prologue
      barrier; the load after the last step repeats an in-range step.
  l   fill split: the device loads and dequantization of stage i+1 stay before
      the tensor operations of stage i, its workgroup store moves after them,
      ahead of the same barrier.
  p   the unstaged (at most 32 live rows) gate inner loops as scf.for
      pipeline(2).
Every workgroup barrier stays where it is, the stage slot a group reads is
still not the one being filled, and activations are read-only here, so each
tensor operation has the same operands in the same order (bitwise equal).
scf.for pipeline(2) cannot express x and l: the outer loop mixes global loads
with workgroup stores under scf.if and has ordered barriers.

usage: gen_moe_pf2.py QWEN4_DIR MODE ...   (MODE: letters of "xlp")
"""
import pathlib
import re
import sys

K = pathlib.Path(sys.argv[1]) / "metal_variants" / "kernel"
ACC = "vector<4x8xf32>"
HALF = "vector<16xf16>"  # vector<32xf16> is not a loop-carried type on Metal (TARGET/031)
LHS = f"{HALF}, {HALF}"
BAR = "      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"


def sub1(text, old, new):
    assert text.count(old) == 1, (text.count(old), old)
    return text.replace(old, new)


def read_ahead(t, p):
    a = t.index(f"      %k_s_q{p} = index.mul %s_q{p}, %c32 : index\n")
    b = t.index(f"      %a_c32_q{p} = ")
    load = t[a:b]
    assert load.count("vector.load %in_v[") == 16 and "%zq_v" not in load
    assert load.rstrip().split("\n")[-1].startswith(f"      %a_c16_1_q{p} = ")
    first = re.sub(rf"_q{p}\b", f"_x{p}", load)
    prologue = f"""      %zx_last{p} = index.sub %steps, %c1 : index
      %zxp0_{p}, %zxp1_{p} = scf.if %group_live -> ({LHS}) {{
      %zsx_x{p} = index.mul %zq_jlo, %zq_jstr : index
      %s_x{p} = index.assume %zsx_x{p} [ge(%zsx_x{p}, 0), lt(%zsx_x{p}, %steps)] : index
{first}      scf.yield %a_c16_0_x{p}, %a_c16_1_x{p} : {LHS}
      }} else {{
      %zx_zero{p} = vector.splatf 0.0 : {HALF}
      scf.yield %zx_zero{p}, %zx_zero{p} : {LHS}
      }}
"""
    nxt = f"""      %zjn_q{p} = index.add %zjc_q{p}, %c1 : index
      %zjl_q{p} = index.cmp ult, %zjn_q{p}, %zq_jhi : index
      %zja_q{p} = scf.select %zjl_q{p}, %zjn_q{p}, %zq_jlo : index
      %zia_q{p} = scf.select %zjl_q{p}, %zi{p}, %znx{p} : index
      %znsj_q{p} = index.mul %zja_q{p}, %zq_jstr : index
      %znsi_q{p} = index.mul %zia_q{p}, %zq_istr : index
      %zns_q{p} = index.add %znsj_q{p}, %znsi_q{p} : index
      %znm_q{p} = index.min %zns_q{p}, %zx_last{p} : index
      %sn_q{p} = index.assume %znm_q{p} [ge(%znm_q{p}, 0), lt(%znm_q{p}, %steps)] : index
"""
    t = t[:a] + nxt + sub1(load, f"index.mul %s_q{p}, %c32", f"index.mul %sn_q{p}, %c32") + t[b:]
    t = sub1(t, f"%a_c32_q{p} = vector.concat<0> %a_c16_0_q{p}, %a_c16_1_q{p} ",
             f"%a_c32_q{p} = vector.concat<0> %zx0_q{p}, %zx1_q{p} ")
    outer = f"      %zq_acc{p} = scf.for %zi{p} = [%c0 to %zq_n step %c1](%zc{p} = %z48 : {ACC}) -> ({ACC}) {{\n"
    t = sub1(t, BAR + outer, prologue + BAR + f"      %zq_acc{p}, %zx_end0_{p}, %zx_end1_{p} = scf.for %zi{p} = [%c0 to %zq_n step %c1]"
             f"(%zc{p} = %z48 : {ACC}, %zxc0_{p} = %zxp0_{p} : {HALF}, %zxc1_{p} = %zxp1_{p} : {HALF}) -> ({ACC}, {LHS}) {{\n")
    t = sub1(t, f"      %zcn{p} = scf.if %group_live -> ({ACC}) {{\n",
             f"      %zcn{p}, %zxn0_{p}, %zxn1_{p} = scf.if %group_live -> ({ACC}, {LHS}) {{\n")
    t = sub1(t, f"      %zaj_q{p} = scf.for %zj_q{p} = [%zq_jlo to %zq_jhi step %c1](%a{p}_q{p} = %zc{p} : {ACC}) -> ({ACC}) {{\n",
             f"      %zaj_q{p}, %zxj0_q{p}, %zxj1_q{p} = scf.for %zj_q{p} = [%zq_jlo to %zq_jhi step %c1]"
             f"(%a{p}_q{p} = %zc{p} : {ACC}, %zx0_q{p} = %zxc0_{p} : {HALF}, %zx1_q{p} = %zxc1_{p} : {HALF}) -> ({ACC}, {LHS}) {{\n")
    for old, new in ((f"%n{p}_3_q{p}", f"%a_c16_0_q{p}, %a_c16_1_q{p}"), (f"%zaj_q{p}", f"%zxj0_q{p}, %zxj1_q{p}"),
                     (f"%zc{p}", f"%zxc0_{p}, %zxc1_{p}"), (f"%zcn{p}", f"%zxn0_{p}, %zxn1_{p}")):
        t = sub1(t, f"      scf.yield {old} : {ACC}\n", f"      scf.yield {old}, {new} : {ACC}, {LHS}\n")
    return t


def late_store(t, p):
    a = t.index(f"      scf.if %zmore{p} {{\n")
    b = t.index(f"      %zcn{p}", a)
    lines = t[a:b].splitlines(keepends=True)
    assert lines[-1] == "      }\n"
    stores = [l for l in lines if "vector.store" in l]
    slot = [l for l in lines if l.startswith(f"      %znb{p} = ")]
    assert len(stores) in (1, 4) and len(slot) == 1
    vals = [re.match(r"      vector.store (%\w+), %zq_v\[%znb\d, .* : (vector<\d+xf16>), view<2x2x64x40xf16>\n", l).groups()
            for l in stores]
    ty = vals[0][1]
    assert all(v[1] == ty for v in vals)
    types = ", ".join([ty] * len(vals))
    names = [f"%zlv{i}_{p}" for i in range(len(vals))]
    body = [l for l in lines[1:-1] if l not in stores and l not in slot]
    assert not any("%zq_v" in l for l in body)
    early = (f"      {', '.join(names)} = scf.if %zmore{p} -> ({types}) {{\n" + "".join(body)
             + f"      scf.yield {', '.join(v[0] for v in vals)} : {types}\n      }} else {{\n"
             + f"      %zlz_{p} = vector.splatf 0.0 : {ty}\n"
             + f"      scf.yield {', '.join([f'%zlz_{p}'] * len(vals))} : {types}\n      }}\n")
    late = f"      scf.if %zmore{p} {{\n" + slot[0] + "".join(
        l.replace(f"vector.store {v[0]},", f"vector.store {n},") for l, v, n in zip(stores, vals, names)) + "      }\n"
    t = t[:a] + early + t[b:]
    end = t.index(f"      scf.yield %zcn{p}")
    assert t[:end].endswith(BAR)
    cut = end - len(BAR)
    return t[:cut] + late + t[cut:]


def rewrite(name, funcs, mode):
    text = (K / f"{name}.loom").read_text()
    parts = re.split(r"(?m)^(?=func\.def |template\.def)", text)
    done = 0
    for i, part in enumerate(parts):
        m = re.match(r"func\.def public inline @(\w+)", part)
        if not m or m.group(1) not in funcs:
            continue
        barriers = part.count("kernel.barrier")
        for p in (0, 1):
            if "x" in mode:
                part = read_ahead(part, p)
            if "l" in mode:
                part = late_store(part, p)
        if "p" in mode and "_gate" in m.group(1):
            for s in ("acci0 = scf.for %s_raw = [%hs_lo to %hs_hi step %c1](%a0 = %ao0",
                      "acci1_u = scf.for %s_raw_u = [%hs_lo_u to %hs_hi_u step %c1](%a1_u = %ao1_u"):
                part = sub1(part, f"      %{s} : {ACC}) -> ({ACC}) {{\n", f"      %{s} : {ACC}) -> ({ACC}) pipeline(%c2) {{\n")
        assert part.count("kernel.barrier") == barriers
        parts[i] = part
        done += 1
    assert done == len(funcs), (name, done)
    out = K / f"{name}_{mode}.loom"
    out.write_text(f"// Read-ahead copy ({mode}) of {name}.loom, written by\n"
                   "// metal_variants/gen_moe_pf2.py; do not edit by hand.\n" + "".join(parts))
    print("wrote", out)


for mode in sys.argv[2:]:
    assert mode and set(mode) <= set("xlp")
    rewrite("qwen4_moe_tensor_ops_stgh_noq6", {"qwen4_moe_tensor_ops_gate_stgh", "qwen4_moe_tensor_ops_gate_q4k_stgh",
                                              "qwen4_moe_tensor_ops_down_stgh"}, mode)
    if set(mode) & set("xl"):
        rewrite("qwen4_moe_tensor_ops_stga", {"qwen4_moe_tensor_ops_down_stga"}, mode)
