#!/usr/bin/env python3
"""Generates priority-41 variants of the workgroup-staged routed MoE prefill
tensor-op providers (the stga provider of qwen4_moe_tensor_ops_stga.loom):

  stgh  metal_variants/kernel/qwen4_moe_tensor_ops_stgh.loom
        stga with a header-amortized stage fill. stga fills each stage
        iteration with 4 units per thread (4 channels x one 4-value packet),
        each unit reloading the 16 B block header and decoding the group's
        scale/minimum again. stgh gives each thread one 16-value half row
        (slot wave / 4, stage channel (wave % 4) * 16 + lane / 2, half
        lane % 2): Q4_K/Q5_K through the shared motif's
        @ggml_q4_k_load_chunk16 / @ggml_q5_k_load_chunk16 (one header load,
        one scale/minimum decode, one 16 B code load), Q6_K through
        @qwen4_moe_tops_q6k_fill16 (one scale load for the 16 values of one
        K16 sub-block), then the same F16 affine step as
        @qwen4_moe_tops_qk_codes4 / @qwen4_moe_tops_q6k_codes4.
  stgf  stgh plus one K loop for both operands. Gate records with K split 1
        (live > 64) and every down record run gate and up (down block 0 and
        block 1) in one loop of one K32 step per iteration: stage slot j holds
        operand j of that step, both accumulators are carried, and the left
        fragment is loaded and built once per step instead of once per
        operand. Same 20480 B stage, same one barrier per iteration, the same
        number of iterations as the two stga passes together. Gate records
        with K split 2 keep the stgh two-pass path, K split 4 the 1x1h path.

Bitwise argument: every staged F16 value is computed by the same operations
on the same inputs (codes unpacked per 32-bit word by the helpers the codes4
functions call; scale/minimum from the same header decoder; the same
negf/fptrunc/fmaf affine step per element), stored at the position the stga
fill used; every output element is the same chain of 32x32x32 F16 tensor
operations on the same fragments in ascending K from +0.0 (stgf: the shipped
two-accumulator K loop statements, minus the weight loads), followed by the
unchanged K-split reduction and epilogue.

Same family @flash_next.q4_moe_schedule, requirement, predicates, grid, 256
threads, arena sizes as stga; priority(41) so it replaces the stga provider
where both are linked. Every function is renamed with the variant suffix, so
the file links beside qwen4_moe_tensor_ops_stga.loom.

The generator rebuilds stga from the same sources as tmp/matrix/gemm/moe/
gen_moe_stg.py (qwen4_moe_tensor_ops_1x1h.loom + the shipped
qwen4_moe_tensor_ops.loom; helper functions copied from it) and asserts that
the 'stga' mode reproduces kernel/qwen4_moe_tensor_ops_stga.loom byte for
byte before writing a variant.

Subsets of stgh (the stgh file minus some priority-41 providers, so those
kernels keep the stga provider of qwen4_moe_tensor_ops_stga.loom):
  stgh_noq6  qwen4_moe_tensor_ops_stgh_noq6.loom: stgh for the Q4_K/Q5_K gate
             and the Q5_K down kernels; the Q6_K down kernel keeps stga.
  stgh_gate  qwen4_moe_tensor_ops_stgh_gate.loom: stgh for the two gate
             kernels only; both down kernels keep stga.

usage: gen_moe_stgf.py QWEN4_DIR {stgh|stgf|stgh_noq6|stgh_gate|stga}
  (stga only checks the reproduction and writes nothing)
"""
import pathlib
import re
import sys

Q = pathlib.Path(sys.argv[1])
VARIANT = sys.argv[2]
assert VARIANT in ("stga", "stgh", "stgf", "stgh_noq6", "stgh_gate"), VARIANT
SUBSET = {"stgh_noq6": ("q4_moe_down_q6k",),
          "stgh_gate": ("q4_moe_down_q5k", "q4_moe_down_q6k")}.get(VARIANT, ())
HDR16 = VARIANT != "stga"
FUSED = VARIANT == "stgf"
K = Q / "metal_variants" / "kernel"
SHIPPED = (K / "qwen4_moe_tensor_ops.loom").read_text().split("\n")
BASE = (K / "qwen4_moe_tensor_ops_1x1h.loom").read_text().split("\n")

ACC = "vector<4x8xf32>"
STG = "view<2x2x64x40xf16>"
DEF = re.compile(r"^\s*(%[\w.]+(?:, %[\w.]+)*) = ")
CHOFS = (0, 1, 2, 3, 16, 17, 18, 19)


# --- helpers copied from gen_moe_stg.py --------------------------------------
def block(lines, start_pat):
    i = next(n for n, l in enumerate(lines) if l.startswith(start_pat))
    j = next(n for n in range(i, len(lines)) if lines[n] == "}")
    return i, j


def statements(lines):
    out, cur, depth = [], [], 0
    for l in lines:
        cur.append(l)
        s = l.strip()
        if s.startswith("}"):
            depth -= 1
        if s.endswith("{"):
            depth += 1
        if depth == 0:
            out.append(cur)
            cur = []
    assert depth == 0 and not cur
    return out


def defs_of(lines):
    names = []
    for l in lines:
        m = DEF.match(l)
        if m:
            names += m.group(1).split(", ")
        names += re.findall(r"scf\.for (%[\w.]+) = \[", l)
        names += re.findall(r"[(,] ?(%[\w.]+) = %", l)
    return names


def uses(text, name):
    return re.search(re.escape(name) + r"(?![\w.])", text) is not None


def rename(lines, suffix):
    names = sorted(set(defs_of(lines)), key=len, reverse=True)
    text = "\n".join(lines)
    for n in names:
        text = re.sub(re.escape(n) + r"(?![\w.])", n + suffix, text)
    return text.split("\n")


def first_name(stmt):
    m = DEF.match(stmt[0])
    return m.group(1).split(", ")[0] if m else ""


def shipped_loop(fname):
    """Statements of the shipped two-accumulator K loop body of one body."""
    i, j = block(SHIPPED, "func.def public inline " + fname)
    body = SHIPPED[i:j + 1]
    a = next(n for n, l in enumerate(body) if l.startswith("      %accl0, %accl1 = scf.for %s_raw = ["))
    y = body.index("      scf.yield %n0_3, %n1_3 : vector<4x8xf32>, vector<4x8xf32>", a)
    return statements(body[a + 1:y])


DROP_SHARED = {"%s", "%sb", "%group", "%sb_off"}


def consumer_stmts(stmts, p):
    """Shipped statements for operand p minus the weight loads/dequant."""
    keep = []
    for s in stmts:
        n = first_name(s)
        m = re.match(r"^%(bo|v|e|wg|w|rhs|ar|ac|i|d|ds|n)([01])(_|$)", n)
        if m and int(m.group(2)) != p:
            continue
        if n in DROP_SHARED or re.match(rf"^%(bo|v){p}_\d$", n):
            continue
        keep.append(s)
    text = "\n".join(l for s in keep for l in s)
    for s in stmts:
        n = first_name(s)
        if n in DROP_SHARED or re.match(rf"^%bo{p}_\d$", n):
            for d in defs_of(s):
                if d != "%s":
                    assert not uses(text, d), (d, "still used")
    return keep


def consumer_both(stmts):
    """Shipped statements of both operands minus the weight loads/dequant, in
    the shipped order: the left fragment is built once and feeds both tensor
    operations (the shipped 1x2 K loop body)."""
    k0 = {id(s) for s in consumer_stmts(stmts, 0)}
    k1 = {id(s) for s in consumer_stmts(stmts, 1)}
    keep = [s for s in stmts if id(s) in k0 or id(s) in k1]
    text = "\n".join(l for s in keep for l in s)
    for s in stmts:
        if id(s) in k0 or id(s) in k1:
            continue
        n = first_name(s)
        assert n in DROP_SHARED or re.match(r"^%(bo|v)[01]_\d$", n), n
        if n in DROP_SHARED or n.startswith("%bo"):
            for d in defs_of(s):
                if d != "%s":
                    assert not uses(text, d), (d, "still used")
    for p in (0, 1):
        assert uses(text, f"%a{p}") and uses(text, f"%n{p}_3") and uses(text, f"%v{p}_7")
    assert sum(1 for l in text.split("\n") if " = vector.mma " in l) == 2
    assert sum(1 for l in text.split("\n") if " = vector.fragment<lhs> " in l) == 1
    return keep


# --- generated staged text ----------------------------------------------------
def thread_constants(kind):
    """Per-thread constants, emitted once after the body's z48/arena lines."""
    out = []
    if kind == "down":
        out += ["  %zq_bytes = index.constant 20480 : offset",
                "  %smem = buffer.alloca<workgroup> align(16) %zq_bytes : buffer"]
    out += [f"  %zq_v = buffer.view %smem[%origin] : buffer -> {STG}",
            "  %zq_pk = index.rem %lane, %c8 : index",
            "  %zq_q = index.div %lane, %c8 : index",
            "  %zq_pk4 = index.mul %zq_pk, %c4 : index",
            "  %zq_j = index.div %wave, %c4 : index",
            "  %zq_a = index.rem %wave, %c4 : index",
            "  %zq_q4 = index.mul %zq_q, %c4 : index",
            "  %zq_aq = index.add %zq_a, %zq_q4 : index"]
    for u in range(4):
        out += [f"  %zq_co{u} = index.constant {16 * u} : index",
                f"  %zq_cl{u} = index.add %zq_aq, %zq_co{u} : index"]
    out += ["  %zq_r04 = index.mul %r0, %c4 : index",
            "  %zq_cgb = index.mul %cg, %c32 : index",
            "  %zq_lb = index.add %zq_cgb, %lc0 : index"]
    for c, o in enumerate(CHOFS):
        out.append(f"  %zq_lo_{c} = index.constant {o} : index")
        out.append(f"  %zq_lb_{c} = index.add %zq_lb, %zq_lo_{c} : index")
    if HDR16:
        # Header-amortized fill: thread = (slot wave/4, stage channel
        # (wave%4)*16 + lane/2, 16-value half lane%2). Down stage channel c
        # holds weight channel c + 32*(c/32) + 32*operand (as in stga).
        out += ["  %zh_c2 = index.constant 2 : index",
                "  %zh_c16 = index.constant 16 : index",
                "  %zh_c32 = index.constant 32 : index",
                "  %zh_l2 = index.div %lane, %zh_c2 : index",
                "  %zh_ch = index.madd %zq_a, %zh_c16, %zh_l2 : index",
                "  %zh_hf = index.rem %lane, %zh_c2 : index",
                "  %zh_k = index.mul %zh_hf, %zh_c16 : index",
                "  %zh_hi = index.div %zq_a, %zh_c2 : index",
                "  %zh_x = index.mul %zh_hi, %zh_c32 : index",
                "  %zh_one = index.constant 1 : index",
                "  %zh_up = index.cmp eq, %zq_j, %zh_one : index",
                "  %zh_jx = index.mul %zq_j, %zh_c32 : index"]
    return out


def fill(kind, p, it, buf, tag):
    """Dequantize the thread's units of iteration `it` into buffer `buf`.

    p is the operand of a two-pass fill (0 or 1) or 'f' for the fused fill,
    where slot j holds operand j of step `it`."""
    if p == "f":
        out = [f"      %zf_s{tag} = index.add {it}, %c0 : index"]
    else:
        out = [f"      %zf_a{tag} = index.mul {it}, %zq_istr : index",
               f"      %zf_b{tag} = index.mul %zq_j, %zq_jstr : index",
               f"      %zf_s{tag} = index.add %zf_a{tag}, %zf_b{tag} : index"]
    out += [f"      %zf_sb{tag} = index.div %zf_s{tag}, %c8 : index",
            f"      %zf_gr{tag} = index.rem %zf_s{tag}, %c8 : index",
            f"      %zf_so{tag} = index.scale %zf_sb{tag}, %sb_bytes : index, offset -> offset"]
    if HDR16:
        ro = f"%zh_ro_p{p}"
        v = f"%zf_v{tag}"
        call = ("func.call @qwen4_moe_tops_qk_fill16({q}, {w}, {ro}, %zf_sb{tag}, %zf_gr{tag}, %zh_hf) : "
                "(i1, buffer, offset, index, index, index) -> (vector<16xf16>)")
        if kind == "gate" and p == "f":
            out += [f"      {v} = scf.if %zh_up -> (vector<16xf16>) {{",
                    f"        {v}u = " + call.format(q="%q5", w="%w_b", ro=ro, tag=tag),
                    f"        scf.yield {v}u : vector<16xf16>",
                    "      } else {",
                    f"        {v}g = " + call.format(q="%q5", w="%w_a", ro=ro, tag=tag),
                    f"        scf.yield {v}g : vector<16xf16>",
                    "      }"]
        elif kind == "gate":
            w = ("%w_a", "%w_b")[p]
            out.append(f"      {v} = " + call.format(q="%q5", w=w, ro=ro, tag=tag))
        else:
            out += [f"      %zf_bo{tag} = index.add {ro}, %zf_so{tag} : offset",
                    f"      {v} = scf.if %q6 -> (vector<16xf16>) {{",
                    f"        {v}a = func.call @qwen4_moe_tops_q6k_fill16(%w_a, %zf_bo{tag}, %zf_gr{tag}, %zh_hf) : "
                    "(buffer, offset, index, index) -> (vector<16xf16>)",
                    f"        scf.yield {v}a : vector<16xf16>",
                    "      } else {",
                    f"        {v}b = " + call.format(q="%true", w="%w_a", ro=ro, tag=tag),
                    f"        scf.yield {v}b : vector<16xf16>",
                    "      }"]
        out.append(f"      vector.store {v}, %zq_v[{buf}, %zq_j, %zh_ch, %zh_k] : vector<16xf16>, {STG}")
        return out
    w = ("%w_a", "%w_b")[p] if kind == "gate" else "%w_a"
    for u in range(4):
        bo = f"%zf_bo{u}{tag}"
        v = f"%zf_v{u}{tag}"
        out.append(f"      {bo} = index.add %zq_ro{u}_p{p}, %zf_so{tag} : offset")
        if kind == "gate":
            out.append(f"      {v} = func.call @qwen4_moe_tops_qk_codes4(%q5, {w}, {bo}, %zf_gr{tag}, %zq_pk) : "
                       "(i1, buffer, offset, index, index) -> (vector<4xf16>)")
        else:
            out += [f"      {v} = scf.if %q6 -> (vector<4xf16>) {{",
                    f"        {v}a = func.call @qwen4_moe_tops_q6k_codes4({w}, {bo}, %zf_gr{tag}, %zq_pk) : "
                    "(buffer, offset, index, index) -> (vector<4xf16>)",
                    f"        scf.yield {v}a : vector<4xf16>",
                    "      } else {",
                    f"        {v}b = func.call @qwen4_moe_tops_qk_codes4(%true, {w}, {bo}, %zf_gr{tag}, %zq_pk) : "
                    "(i1, buffer, offset, index, index) -> (vector<4xf16>)",
                    f"        scf.yield {v}b : vector<4xf16>",
                    "      }"]
        out.append(f"      vector.store {v}, %zq_v[{buf}, %zq_j, %zq_cl{u}, %zq_pk4] : vector<4xf16>, {STG}")
    return out


def row_origins(kind, p):
    """Weight row origins of the thread's staged channels for pass p ('f':
    the fused fill, operand = slot)."""
    if HDR16:
        out = [f"      %zh_cc_p{p} = index.add %tile_base, %zh_ch : index"]
        if kind == "down":
            add = "%zh_jx" if p == "f" else ("%c0", "%zh_c32")[p]
            out += [f"      %zh_cx_p{p} = index.add %zh_cc_p{p}, %zh_x : index",
                    f"      %zh_cd_p{p} = index.add %zh_cx_p{p}, {add} : index"]
            ch = f"%zh_cd_p{p}"
        else:
            ch = f"%zh_cc_p{p}"
        return out + [f"      %zh_wr_p{p} = index.add %e_rows, {ch} : index",
                      f"      %zh_ro_p{p} = index.scale %zh_wr_p{p}, %row_bytes : index, offset -> offset"]
    out = []
    for u in range(4):
        add = 16 * u if kind == "gate" else 16 * u + 32 * (u // 2) + 32 * p
        out += [f"      %zq_ca{u}_p{p} = index.constant {add} : index",
                f"      %zq_cc{u}_p{p} = index.add %zq_aq, %zq_ca{u}_p{p} : index",
                f"      %zq_ch{u}_p{p} = index.add %tile_base, %zq_cc{u}_p{p} : index",
                f"      %zq_wr{u}_p{p} = index.add %e_rows, %zq_ch{u}_p{p} : index",
                f"      %zq_ro{u}_p{p} = index.scale %zq_wr{u}_p{p}, %row_bytes : index, offset -> offset"]
    return out


def staged_pass(kind, p, cons):
    """One staged K pass for operand p; result %zq_acc{p}."""
    out = row_origins(kind, p)
    out += fill(kind, p, "%c0", "%c0", f"_pro{p}")
    out.append("      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    out.append(f"      %zq_acc{p} = scf.for %zi{p} = [%c0 to %zq_n step %c1](%zc{p} = %z48 : {ACC}) -> ({ACC}) {{")
    out += [f"      %zcb{p} = index.rem %zi{p}, %c2 : index",
            f"      %znx{p} = index.add %zi{p}, %c1 : index",
            f"      %zmore{p} = index.cmp ult, %znx{p}, %zq_n : index",
            f"      scf.if %zmore{p} {{",
            f"      %znb{p} = index.rem %znx{p}, %c2 : index"]
    out += fill(kind, p, f"%znx{p}", f"%znb{p}", f"_n{p}")
    out.append("      }")
    # consumer
    body = ["      %zjc = index.assume %zj [range(%zj, 0, 1)] : index",
            f"      %zsj = index.mul %zjc, %zq_jstr : index",
            f"      %zsi = index.mul %zi{p}, %zq_istr : index",
            "      %zs_raw = index.add %zsj, %zsi : index",
            "      %s = index.assume %zs_raw [ge(%zs_raw, 0), lt(%zs_raw, %steps)] : index"]
    for c in range(8):
        body.append(f"      %v{p}_{c} = vector.load %zq_v[%zcb{p}, %zjc, %zq_lb_{c}, %zq_r04] : {STG} -> vector<4xf16>")
    body += [l for s in cons for l in s]
    loop = [f"      %zaj = scf.for %zj = [%zq_jlo to %zq_jhi step %c1](%a{p} = %zc{p} : {ACC}) -> ({ACC}) {{"]
    loop += body + [f"      scf.yield %n{p}_3 : {ACC}", "      }"]
    loop = rename(loop, f"_q{p}")
    out.append(f"      %zcn{p} = scf.if %group_live -> ({ACC}) {{")
    out += loop
    out += [f"      scf.yield %zaj_q{p} : {ACC}", "      } else {", f"      scf.yield %zc{p} : {ACC}", "      }"]
    out.append("      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    out += [f"      scf.yield %zcn{p} : {ACC}", "      }"]
    return out


def fused_pass(kind, cons):
    """Both operands in one staged K loop of one K32 step per iteration; stage
    slot j holds operand j. Results %zq_facc0, %zq_facc1."""
    out = row_origins(kind, "f")
    out += fill(kind, "f", "%c0", "%c0", "_fpro")
    out.append("      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    out.append(f"      %zq_facc0, %zq_facc1 = scf.for %zfi = [%c0 to %steps step %c1](%zfc0 = %z48 : {ACC}, "
               f"%zfc1 = %z48 : {ACC}) -> ({ACC}, {ACC}) {{")
    out += ["      %zfcb = index.rem %zfi, %c2 : index",
            "      %zfnx = index.add %zfi, %c1 : index",
            "      %zfmore = index.cmp ult, %zfnx, %steps : index",
            "      scf.if %zfmore {",
            "      %zfnb = index.rem %zfnx, %c2 : index"]
    out += fill(kind, "f", "%zfnx", "%zfnb", "_fn")
    out.append("      }")
    body = ["      %s = index.assume %zfi [ge(%zfi, 0), lt(%zfi, %steps)] : index"]
    for p in (0, 1):
        for c in range(8):
            body.append(f"      %v{p}_{c} = vector.load %zq_v[%zfcb, %c{p}, %zq_lb_{c}, %zq_r04] : {STG} -> vector<4xf16>")
    body += [l for s in cons for l in s]
    assert "%a0" not in defs_of(body) and "%a1" not in defs_of(body)
    body = rename(body, "_qf")
    text = "\n".join(body)
    for p in (0, 1):
        text = re.sub(rf"%a{p}(?![\w.])", f"%zfc{p}", text)
    out.append(f"      %zfr0, %zfr1 = scf.if %group_live -> ({ACC}, {ACC}) {{")
    out += text.split("\n")
    out += [f"      scf.yield %n0_3_qf, %n1_3_qf : {ACC}, {ACC}", "      } else {",
            f"      scf.yield %zfc0, %zfc1 : {ACC}, {ACC}", "      }"]
    out.append("      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    out += [f"      scf.yield %zfr0, %zfr1 : {ACC}, {ACC}", "      }"]
    return out


def gate_params():
    return ["      %zq_ks1 = index.cmp eq, %ks, %c1 : index",
            "      %zq_stg = index.cmp ule, %ks, %c2 : index",
            "      %zq_n = index.div %steps, %c2 : index",
            "      %zq_istr = scf.select %zq_ks1, %c2, %c1 : index",
            "      %zq_jstr = scf.select %zq_ks1, %c1, %kchunk : index",
            "      %zq_jlo = scf.select %zq_ks1, %c0, %kq : index",
            "      %zq_kq1 = index.add %kq, %c1 : index",
            "      %zq_jhi = scf.select %zq_ks1, %c2, %zq_kq1 : index"]


def down_params():
    # stga: down staged for every record (live > 0).
    return ["      %zq_minrows = index.constant 0 : index",
            "      %zq_stg = index.cmp ugt, %live, %zq_minrows : index",
            "      %zq_n = index.div %steps, %c2 : index",
            "      %zq_istr = index.add %c2, %c0 : index",
            "      %zq_jstr = index.add %c1, %c0 : index",
            "      %zq_jlo = index.add %c0, %c0 : index",
            "      %zq_jhi = index.add %c2, %c0 : index"]


def region_end(body, a):
    """Index just past the region starting at a."""
    depth = 0
    for n in range(a, len(body)):
        s = body[n].strip()
        if s.startswith("}"):
            depth -= 1
        if s.endswith("{"):
            depth += 1
        if depth == 0:
            return n + 1
    raise AssertionError("unterminated region")


def gate_body(body, fname):
    stmts = shipped_loop(fname)
    cons = [consumer_stmts(stmts, p) for p in (0, 1)]
    hdr = f"      %accg0, %accg1 = scf.if %group_live -> ({ACC}, {ACC}) {{"
    a = body.index(hdr)
    b = region_end(body, a)
    fallback = [f"      %accf0, %accf1 = scf.if %group_live -> ({ACC}, {ACC}) {{"] + body[a + 1:b]
    two = [f"      {{res}} = scf.if %zq_stg -> ({ACC}, {ACC}) {{"]
    two += staged_pass("gate", 0, cons[0])
    two += staged_pass("gate", 1, cons[1])
    two += [f"      scf.yield %zq_acc0, %zq_acc1 : {ACC}, {ACC}", "      } else {"]
    two += fallback
    two += [f"      scf.yield %accf0, %accf1 : {ACC}, {ACC}", "      }"]
    region = gate_params()
    if FUSED:
        region.append(f"      %accg0, %accg1 = scf.if %zq_ks1 -> ({ACC}, {ACC}) {{")
        region += fused_pass("gate", consumer_both(stmts))
        region += [f"      scf.yield %zq_facc0, %zq_facc1 : {ACC}, {ACC}", "      } else {"]
        region += [l.replace("{res}", "%zt0, %zt1") for l in two]
        region += [f"      scf.yield %zt0, %zt1 : {ACC}, {ACC}", "      }"]
    else:
        region += [l.replace("{res}", "%accg0, %accg1") for l in two]
    out = body[:a] + region + body[b:]
    anchor = out.index("  %sm_v = buffer.view %smem[%origin] : buffer -> view<8192xf32>")
    return out[:anchor + 1] + thread_constants("gate") + out[anchor + 1:]


def down_body(body, fname):
    stmts = shipped_loop(fname)
    out = list(body)
    if FUSED:
        # Both down blocks in one loop at the block-0 region; the block-1
        # region (after the block-0 store) is removed and %accg1 is the fused
        # loop's second result.
        a1 = out.index(f"      %accg1 = scf.if %group_live -> ({ACC}) {{")
        b1 = region_end(out, a1)
        out = out[:a1] + out[b1:]
        a = out.index(f"      %accg0 = scf.if %group_live -> ({ACC}) {{")
        b = region_end(out, a)
        region = down_params()
        region += fused_pass("down", consumer_both(stmts))
        out = out[:a] + region + out[b:]
        assert sum(1 for l in out if re.search(r"^\s*%accg[01](, %accg[01])? = ", l)) == 0
        out = [re.sub(r"%accg([01])(?![\w.])", r"%zq_facc\1", l) for l in out]
    else:
        for p in (0, 1):
            cons = consumer_stmts(stmts, p)
            res = ("%accg0", "%accg1")[p]
            hdr = f"      {res} = scf.if %group_live -> ({ACC}) {{"
            a = out.index(hdr)
            b = region_end(out, a)
            fallback = [f"      %accf{p} = scf.if %group_live -> ({ACC}) {{"] + out[a + 1:b]
            region = down_params() if p == 0 else []
            region.append(f"      {res} = scf.if %zq_stg -> ({ACC}) {{")
            region += staged_pass("down", p, cons)
            region += [f"      scf.yield %zq_acc{p} : {ACC}", "      } else {"]
            region += fallback
            region += [f"      scf.yield %accf{p} : {ACC}", "      }"]
            out = out[:a] + region + out[b:]
    anchor = out.index("  %z48 = vector.splatf 0.0 : vector<4x8xf32>")
    return out[:anchor + 1] + thread_constants("down") + out[anchor + 1:]


STGA_HEADER = """// Metal neural-accelerator provider of the routed MoE prefill schedule
// @flash_next.q4_moe_schedule (qwen4_moe_prefill.loom), workgroup-staged
// weights (stga). Generated from qwen4_moe_tensor_ops_1x1h.loom and the
// shipped qwen4_moe_tensor_ops.loom: same family, requirement, priority,
// predicates, grid, 256 threads, task split, K split, reduction and
// epilogues. Where several SIMD groups of a workgroup use the same weight
// tile (gate/up records with K split 1 or 2; down records with
// any live count), each pass dequantizes the workgroup's 64-channel
// panel of two K32 steps once, with all 256 threads, into a double-buffered
// workgroup stage of F16 values (2 x 2 x 64 x 40); every SIMD group loads
// the values it would have computed and runs the same 32x32x32 F16 tensor op
// chain in ascending K. Other records keep the 1x1h path. Results are
// bitwise those of qwen4_moe_tensor_ops.loom.
"""

VARIANT_HEADER = {
    "stgh": """// Metal neural-accelerator provider of the routed MoE prefill schedule
// @flash_next.q4_moe_schedule (qwen4_moe_prefill.loom): the stga provider
// (qwen4_moe_tensor_ops_stga.loom) with a header-amortized stage fill.
// Generated by metal_variants/gen_moe_stgf.py stgh. Each thread fills one
// 16-value half row of the stage per iteration with one block header load and
// one scale/minimum decode (stga: four 4-value units, each reloading the
// header). Same family, requirement, predicates, grid, 256 threads, task
// split, K split, stage, reduction and epilogues as stga; priority(41), so it
// replaces stga where both are linked. Results are bitwise those of
// qwen4_moe_tensor_ops.loom.
""",
    "stgf": """// Metal neural-accelerator provider of the routed MoE prefill schedule
// @flash_next.q4_moe_schedule (qwen4_moe_prefill.loom): the stga provider
// (qwen4_moe_tensor_ops_stga.loom) with a header-amortized stage fill and
// one K loop for both operands. Generated by metal_variants/gen_moe_stgf.py
// stgf. Gate records with K split 1 and every down record run gate and up
// (down blocks 0 and 1) in one double-buffered loop of one K32 step per
// iteration (stage slot = operand), building the left fragment once per step;
// gate records with K split 2 keep the two-pass staged path, K split 4 the
// 1x1h path. Same family, requirement, predicates, grid, 256 threads, task
// split, stage size, reduction and epilogues as stga; priority(41), so it
// replaces stga where both are linked. Results are bitwise those of
// qwen4_moe_tensor_ops.loom.
""",
}

FILL16_DECLS = """func.decl @ggml_q4_k_load_chunk16(%weight: buffer, %row_origin: offset, %block: index, %group_value: index, %half_value: index) -> (vector<16xi8>, f32, f32)
func.decl @ggml_q5_k_load_chunk16(%weight: buffer, %row_origin: offset, %block: index, %group_value: index, %half_value: index) -> (vector<16xi8>, f32, f32)"""

FILL16_FUNCS = """
// Sixteen F16 weights (packets 4 * half .. 4 * half + 3 of group `group`) of
// one Q4_K (144 B) or Q5_K (176 B) block of the row at row_origin: one header
// load and one scale/minimum decode for the 16 values, then the F16 affine
// step of @qwen4_moe_tops_qk_codes4 per element.
func.def inline @qwen4_moe_tops_qk_fill16(%q5: i1, %weight: buffer, %row_origin: offset, %block: index, %group: index, %half: index) -> (vector<16xf16>) {
  %codes, %scale, %minimum = scf.if %q5 -> (vector<16xi8>, f32, f32) {
    %c5, %s5, %m5 = func.call @ggml_q5_k_load_chunk16(%weight, %row_origin, %block, %group, %half) : (buffer, offset, index, index, index) -> (vector<16xi8>, f32, f32)
    scf.yield %c5, %s5, %m5 : vector<16xi8>, f32, f32
  } else {
    %c4, %s4, %m4 = func.call @ggml_q4_k_load_chunk16(%weight, %row_origin, %block, %group, %half) : (buffer, offset, index, index, index) -> (vector<16xi8>, f32, f32)
    scf.yield %c4, %s4, %m4 : vector<16xi8>, f32, f32
  }
  %bias = scalar.negf %minimum : f32
  %values = vector.uitofp %codes : vector<16xi8> to vector<16xf16>
  %sh = scalar.fptrunc %scale : f32 to f16
  %bh = scalar.fptrunc %bias : f32 to f16
  %sv = vector.splat %sh : vector<16xf16>
  %bv = vector.splat %bh : vector<16xf16>
  %coeffs = vector.fmaf %values, %sv, %bv : vector<16xf16>
  func.return %coeffs : vector<16xf16>
}

// Sixteen F16 weights of one Q6_K (210 B) block: group in [0, 7], half in
// [0, 1] selects packets 4 * half .. 4 * half + 3, which share the K16
// sub-block scale `half`. Per 32-bit word the operations of
// @qwen4_moe_tops_q6k_codes4; the scale, d and affine step are computed once.
func.def inline @qwen4_moe_tops_q6k_fill16(%weight: buffer, %block_origin: offset, %group: index, %half: index) -> (vector<16xf16>) {
  %c2 = index.constant 2 : index
  %c4 = index.constant 4 : index
  %b1 = index.constant 1 : offset
  %b16 = index.constant 16 : offset
  %b32 = index.constant 32 : offset
  %b64 = index.constant 64 : offset
  %b128 = index.constant 128 : offset
  %b192 = index.constant 192 : offset
  %b208 = index.constant 208 : offset
  %b8 = index.constant 8 : offset
  %b2 = index.constant 2 : offset
  %sub = index.assume %half [range(%half, 0, 1)] : index
  %bhalf = index.div %group, %c4 : index
  %j = index.rem %group, %c4 : index
  %j_low = index.rem %j, %c2 : index
  %j_high = index.div %j, %c2 : index
  %sub_b = index.scale %sub, %b16 : index, offset -> offset
  %ql_h = index.scale %bhalf, %b64 : index, offset -> offset
  %ql_j = index.scale %j_low, %b32 : index, offset -> offset
  %ql_0 = index.add %block_origin, %ql_h : offset
  %ql_1 = index.add %ql_0, %ql_j : offset
  %ql_o = index.add %ql_1, %sub_b : offset
  %qh_h = index.scale %bhalf, %b32 : index, offset -> offset
  %qh_0 = index.add %block_origin, %b128 : offset
  %qh_1 = index.add %qh_0, %qh_h : offset
  %qh_o = index.add %qh_1, %sub_b : offset
  %sc_h = index.scale %bhalf, %b8 : index, offset -> offset
  %sc_j = index.scale %j, %b2 : index, offset -> offset
  %sc_s = index.scale %sub, %b1 : index, offset -> offset
  %sc_0 = index.add %block_origin, %b192 : offset
  %sc_1 = index.add %sc_0, %sc_h : offset
  %sc_2 = index.add %sc_1, %sc_j : offset
  %sc_o = index.add %sc_2, %sc_s : offset
  %d_o = index.add %block_origin, %b208 : offset
  // 210-byte Q6_K blocks leave these words only 2-byte aligned.
  %ql_v = buffer.view %weight[%ql_o] : buffer -> view<4xi32, align(2)>
  %qh_v = buffer.view %weight[%qh_o] : buffer -> view<4xi32, align(2)>
  %sc_v = buffer.view %weight[%sc_o] : buffer -> view<1xi8>
  %d_v = buffer.view %weight[%d_o] : buffer -> view<1xf16>
  %ql = vector.load %ql_v[0] : view<4xi32, align(2)> -> vector<4xi32>
  %qh = vector.load %qh_v[0] : view<4xi32, align(2)> -> vector<4xi32>
  %sc_i8 = view.load %sc_v[0] : view<1xi8> -> i8
  %dh = view.load %d_v[0] : view<1xf16> -> f16
  %d = scalar.extf %dh : f16 to f32
  %sh_l_i = index.mul %j_high, %c4 : index
  %sh_h_i = index.mul %j, %c2 : index
  %sh_l32 = index.cast %sh_l_i : index to i32
  %sh_h32 = index.cast %sh_h_i : index to i32
  %sh_lv = vector.splat %sh_l32 : vector<4xi32>
  %sh_hv = vector.splat %sh_h32 : vector<4xi32>
  %m15 = vector.splati 252645135 : vector<4xi32>
  %m3 = vector.splati 50529027 : vector<4xi32>
  %four = vector.splati 4 : vector<4xi32>
  %ql_sh = vector.shrui %ql, %sh_lv : vector<4xi32>
  %lo = vector.andi %ql_sh, %m15 : vector<4xi32>
  %qh_sh = vector.shrui %qh, %sh_hv : vector<4xi32>
  %hi2 = vector.andi %qh_sh, %m3 : vector<4xi32>
  %hi = vector.shli %hi2, %four : vector<4xi32>
  %comb_w = vector.ori %lo, %hi : vector<4xi32>
  %comb_b = vector.bitcast %comb_w : vector<4xi32> to vector<16xi8>
  %values = vector.uitofp %comb_b : vector<16xi8> to vector<16xf16>
  %sc_f = scalar.sitofp %sc_i8 : i8 to f32
  %scale_f = scalar.mulf %sc_f, %d : f32
  %n32 = scalar.constant -32.0 : f32
  %bias_f = scalar.mulf %scale_f, %n32 : f32
  %scale_h = scalar.fptrunc %scale_f : f32 to f16
  %bias_h = scalar.fptrunc %bias_f : f32 to f16
  %sv = vector.splat %scale_h : vector<16xf16>
  %bv = vector.splat %bias_h : vector<16xf16>
  %wh = vector.fmaf %values, %sv, %bv : vector<16xf16>
  func.return %wh : vector<16xf16>
}
"""


def generate(mode):
    lines = list(BASE)
    first = next(i for i, l in enumerate(lines) if l.startswith("config.decl"))
    note = next(i for i, l in enumerate(lines) if l.startswith("// The Q4_K gate body omits"))
    header = STGA_HEADER if mode == "stga" else VARIANT_HEADER[mode]
    out = header.split("\n") + lines[note:first]
    rest = lines[first:]
    for fname, src, kind in (("@qwen4_moe_tensor_ops_gate_1x1h(", "@qwen4_moe_tensor_ops_gate(", "gate"),
                             ("@qwen4_moe_tensor_ops_gate_q4k_1x1h(", "@qwen4_moe_tensor_ops_gate_q4k(", "gate"),
                             ("@qwen4_moe_tensor_ops_down_1x1h(", "@qwen4_moe_tensor_ops_down(", "down")):
        i, j = block(rest, "func.def public inline " + fname)
        body = rest[i:j + 1]
        new = gate_body(body, src) if kind == "gate" else down_body(body, src)
        rest[i:j + 1] = new
    text = "\n".join(rest)
    assert "%zq" not in "\n".join(BASE) and "%zh_" not in "\n".join(BASE)
    for n in ("q4_moe_gate_f16_q4k", "q4_moe_gate_f16_q5k", "q4_moe_down_q5k", "q4_moe_down_q6k"):
        assert text.count(f"@{n}_tensor_ops_1x1h(") == 1
        text = text.replace(f"@{n}_tensor_ops_1x1h(", f"@{n}_tensor_ops_{mode}(")
    for n in ("gate", "gate_q4k", "down"):
        assert text.count(f"@qwen4_moe_tensor_ops_{n}_1x1h(") == (3 if n == "down" else 2)
        text = text.replace(f"@qwen4_moe_tensor_ops_{n}_1x1h(", f"@qwen4_moe_tensor_ops_{n}_{mode}(")
    if mode != "stga":
        # New helpers after the last shipped helper, the chunk16 declarations
        # after the last func.decl; every func.def gets the variant suffix so
        # the file links beside the stga file; priority 40 -> 41.
        anchor = "// Gate/up: one task = record x 64 FFN channels;"
        assert text.count(anchor) == 1
        text = text.replace(anchor, FILL16_FUNCS.lstrip("\n") + "\n\n" + anchor)
        decl = "func.decl @ggml_q5_k_load_codes4("
        k = text.index(decl)
        e = text.index("\n", k)
        text = text[:e + 1] + FILL16_DECLS + "\n" + text[e + 1:]
        names = set(re.findall(r"^func\.def (?:public )?inline (@[\w.]+)\(", text, re.M))
        assert len(names) == 8, sorted(names)
        for n in sorted(names, key=len, reverse=True):
            if n.endswith(f"_{mode}"):
                continue
            assert text.count(f"{n}_{mode}(") == 0
            text = re.sub(re.escape(n) + r"(?=\()", f"{n}_{mode}", text)
        assert text.count("] priority(40) @") == 4
        text = text.replace("] priority(40) @", "] priority(41) @")
        text = text.replace("// Selected over the wave32 providers where the target lowers the 32x32x32",
                            "// Selected over the wave32 and stga providers where the target lowers the 32x32x32")
        if not FUSED:
            assert "qwen4_moe_tops_qk_codes4_" in text  # 1x1h fallback still uses it
    out += text.split("\n")
    return "\n".join(out)


ref = (K / "qwen4_moe_tensor_ops_stga.loom").read_text()
saved = (HDR16, FUSED)
HDR16, FUSED = False, False
assert generate("stga") == ref, "stga reproduction differs from kernel/qwen4_moe_tensor_ops_stga.loom"
HDR16, FUSED = saved
print("stga reproduction: byte-identical to kernel/qwen4_moe_tensor_ops_stga.loom")
SUBSET_NOTE = {
    "stgh_noq6": ("// This file is the stgh provider set minus the Q6_K down provider: that\n"
                  "// kernel keeps the stga provider (qwen4_moe_tensor_ops_stga.loom).\n"),
    "stgh_gate": ("// This file is the stgh provider set minus both down providers: the down\n"
                  "// kernels keep the stga provider (qwen4_moe_tensor_ops_stga.loom).\n"),
}


def subset(text):
    """stgh text without the priority-41 providers of the SUBSET kernels."""
    lines = text.split("\n")
    for n in SUBSET:
        a = next(i for i, l in enumerate(lines) if l.startswith("template.def<") and f" @{n}_tensor_ops_stgh(" in l)
        b = lines.index("}", a)
        assert lines[b + 1] == "" or b + 1 == len(lines)
        del lines[a:b + 2]
    while lines and lines[-1] == "" and text.endswith("}"):
        lines.pop()
    out = "\n".join(lines)
    assert out.count("] priority(41) @") == 4 - len(SUBSET)
    h = out.index("// replaces stga where both are linked.")
    e = out.index("\n", out.index("qwen4_moe_tensor_ops.loom.", h)) + 1
    return out[:e] + SUBSET_NOTE[VARIANT] + out[e:]


if VARIANT != "stga":
    dst = K / f"qwen4_moe_tensor_ops_{VARIANT}.loom"
    text = generate("stgh" if SUBSET else VARIANT)
    if SUBSET:
        assert text == (K / "qwen4_moe_tensor_ops_stgh.loom").read_text(), "regenerate stgh first"
        text = subset(text)
    dst.write_text(text)
    print("wrote", dst, text.count("\n") + 1, "lines")
