"""Writes metal_variants/kernel/head_q6k_fast.loom: Metal providers of the
full-vocabulary Q6_K head for packets of one to four live rows, with the
launch contract of @head_q6_k_dot_m1 (metal_variants/kernel/head_q6_k_dot.loom),
wired by metal_head_q6k_fast.py (make_pkg_metal.py --metal-head-q6k-fast).

usage: gen_head_q6k_fast.py [OUT_KERNEL_DIR]   (default: ./kernel next to this file)

@head_q6_k_dot_m1 runs one wave per vocabulary row and, per live row,
calls @head_q6k_dot_row_m1 (kernel/head_q6_k.loom:107): the wave loads the
row's 1680 bytes, decodes its Q6_K codes and loads the 2048-element
activation row again for every live row. Every lane reads 128 bytes of
activations per row and live row, against 52.5 bytes of weights.

@head_q6k_fast_r<R>w<S> keeps @head_q6k_dot_row_m1's operation chain for
every (vocabulary row, live row) pair: the same lane -> K map, the same
@head_q6k_decode8_f32 calls, the same x0*w0 + x1*w1 + x2*w2 + x3*w3 vector
chain, vector reduction, add to the 0.0-started accumulator in super-block
order, subgroup reduction and store. What changes is the sharing:
  - each wave takes R consecutive vocabulary rows; one activation load
    serves all R of them (activation loads per row / R);
  - each super-block's codes are loaded and decoded once and applied to
    every live row (decode per row / live rows);
  - the four scale bytes a lane needs come from one 8-byte load (they are
    every other byte of scales[8*half .. 8*half+7]), not four byte loads;
  - packets of 1, 2, 3 and 4 live rows run straight-line bodies written for
    that count, so no row is computed twice; other counts take
    @head_q6k_dot_row_m1 per row, as @head_q6_k_dot_m1 does (the *n kernels
    have no such loop: see dispatch_tree).
S waves per workgroup; 248320 / (R * S) workgroups (248320 = 2^8 * 970).
A row's result therefore does not depend on R, S or the live row count.
"""
import pathlib
import sys

OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent / "kernel"
VOCAB = 248320
# (rows per wave, waves per workgroup)
CONFIGS = [(1, 8), (2, 8), (4, 8), (2, 4), (4, 4)]
# Configurations also written loop-free (suffix n, see dispatch_tree).
NOLOOP = [(1, 8), (2, 8), (2, 4), (4, 8)]


def name(r, s, loop=True):
    return f"head_q6k_fast_r{r}w{s}" + ("" if loop else "n")


def ind(text, n):
    pad = " " * n
    return "".join(pad + l + "\n" if l else "\n" for l in text.rstrip("\n").split("\n"))


PRE = """%c0 = index.constant 0 : index
%c1 = index.constant 1 : index
%c2 = index.constant 2 : index
%c4 = index.constant 4 : index
%c8 = index.constant 8 : index
%c32 = index.constant 32 : index
%c64 = index.constant 64 : index
%c96 = index.constant 96 : index
%c128 = index.constant 128 : index
%c192 = index.constant 192 : index
%c256 = index.constant 256 : index
%o0 = index.constant 0 : offset
%row_bytes = index.constant 1680 : offset
%blk_bytes = index.constant 210 : offset
%d_off_c = index.constant 208 : offset
%xv = buffer.view %input[%o0] : buffer -> view<[%x_rows]x2048xbf16>
%zf = scalar.constant 0.0 : f32
%sh0 = scalar.constant 0 : i8
%sh2 = scalar.constant 2 : i8
%sh4 = scalar.constant 4 : i8
%sh6 = scalar.constant 6 : i8
%sg = index.div %lane, %c8 : index
%t = index.rem %lane, %c8 : index
%half = index.div %t, %c4 : index
%quad = index.rem %t, %c4 : index
%quad8 = index.mul %quad, %c8 : index
%half64 = index.mul %half, %c64 : index
%half32 = index.mul %half, %c32 : index
%half128 = index.mul %half, %c128 : index
%ql0_ri = index.add %half64, %quad8 : index
%ql1_ri = index.add %ql0_ri, %c32 : index
%qh_ti = index.add %c128, %half32 : index
%qh_ri = index.add %qh_ti, %quad8 : index
%ql0_r = index.cast %ql0_ri : index to offset
%ql1_r = index.cast %ql1_ri : index to offset
%qh_r = index.cast %qh_ri : index to offset
%half8 = index.mul %half, %c8 : index
%q_hi = index.div %quad, %c2 : index
%sc_w_i = index.add %c192, %half8 : index
%sc_w_r = index.cast %sc_w_i : index to offset
%q_hi8 = index.mul %q_hi, %c8 : index
%sh_lo_i = index.cast %q_hi8 : index to i32
%c16_i32 = scalar.constant 16 : i32
%sh_hi_i = scalar.addi %sh_lo_i, %c16_i32 : i32
%k_in_sb = index.add %half128, %quad8 : index
"""

# Loads and scales of super-block i of vocabulary row r (byte offsets as in
# @head_q6k_dot_row_m1). Scale bytes 192 + 8*half + q_hi + {0, 2, 4, 6} are
# bytes q_hi, q_hi + 2 of each little-endian i32 word of the 2-aligned
# 8-byte load at 192 + 8*half.
SB_ROW = """%bo{i}_{r} = index.add %row_org{r}, %bd{i} : offset
%bo_ql0_{i}_{r} = index.add %bo{i}_{r}, %ql0_r : offset
%bo_ql1_{i}_{r} = index.add %bo{i}_{r}, %ql1_r : offset
%bo_qh_{i}_{r} = index.add %bo{i}_{r}, %qh_r : offset
%bo_sw_{i}_{r} = index.add %bo{i}_{r}, %sc_w_r : offset
%ql0_{i}_{r} = func.call @head_q6k_ld8(%weight, %bo_ql0_{i}_{r}) : (buffer, offset) -> (vector<8xi8>)
%ql1_{i}_{r} = func.call @head_q6k_ld8(%weight, %bo_ql1_{i}_{r}) : (buffer, offset) -> (vector<8xi8>)
%qhv_{i}_{r} = func.call @head_q6k_ld8(%weight, %bo_qh_{i}_{r}) : (buffer, offset) -> (vector<8xi8>)
%scb_{i}_{r} = func.call @head_q6k_ld8(%weight, %bo_sw_{i}_{r}) : (buffer, offset) -> (vector<8xi8>)
%d_off{i}_{r} = index.add %bo{i}_{r}, %d_off_c : offset
%dv{i}_{r} = buffer.view %weight[%d_off{i}_{r}] : buffer -> view<1xf16>
%dh{i}_{r} = view.load %dv{i}_{r}[0] : view<1xf16> -> f16
%df{i}_{r} = scalar.extf %dh{i}_{r} : f16 to f32
%scw_{i}_{r} = vector.bitcast %scb_{i}_{r} : vector<8xi8> to vector<2xi32>
%sw0_{i}_{r} = vector.extract %scw_{i}_{r}[%c0] : vector<2xi32> -> i32
%sw1_{i}_{r} = vector.extract %scw_{i}_{r}[%c1] : vector<2xi32> -> i32
%s0w{i}_{r} = scalar.shrui %sw0_{i}_{r}, %sh_lo_i : i32
%s2w{i}_{r} = scalar.shrui %sw0_{i}_{r}, %sh_hi_i : i32
%s4w{i}_{r} = scalar.shrui %sw1_{i}_{r}, %sh_lo_i : i32
%s6w{i}_{r} = scalar.shrui %sw1_{i}_{r}, %sh_hi_i : i32
%s0i{i}_{r} = scalar.trunci %s0w{i}_{r} : i32 to i8
%s2i{i}_{r} = scalar.trunci %s2w{i}_{r} : i32 to i8
%s4i{i}_{r} = scalar.trunci %s4w{i}_{r} : i32 to i8
%s6i{i}_{r} = scalar.trunci %s6w{i}_{r} : i32 to i8
%s0f{i}_{r} = scalar.sitofp %s0i{i}_{r} : i8 to f32
%s2f{i}_{r} = scalar.sitofp %s2i{i}_{r} : i8 to f32
%s4f{i}_{r} = scalar.sitofp %s4i{i}_{r} : i8 to f32
%s6f{i}_{r} = scalar.sitofp %s6i{i}_{r} : i8 to f32
%sc0_{i}_{r} = scalar.mulf %s0f{i}_{r}, %df{i}_{r} : f32
%sc2_{i}_{r} = scalar.mulf %s2f{i}_{r}, %df{i}_{r} : f32
%sc4_{i}_{r} = scalar.mulf %s4f{i}_{r}, %df{i}_{r} : f32
%sc6_{i}_{r} = scalar.mulf %s6f{i}_{r}, %df{i}_{r} : f32
"""

# chunk c -> (low codes, qh shift low, qh shift high, scale) of @head_q6k_dot_row_m1:192-195
DECODE = {0: ("ql0", "%sh0", "%sh0", "sc0"), 1: ("ql1", "%sh0", "%sh2", "sc2"),
          2: ("ql0", "%sh4", "%sh4", "sc4"), 3: ("ql1", "%sh4", "%sh6", "sc6")}
DEC_SIG = ": (vector<8xi8>, vector<8xi8>, i8, i8, f32) -> (vector<8xf32>)"


def body(rows, toks):
    """@head_q6k_fast_dot_r<rows>_t<toks>: sums of vocabulary rows
    %vocab_row .. +rows-1 for live rows 0 .. toks-1 (row-major results)."""
    L = [PRE]
    a = L.append
    for r in range(rows):
        if r:
            a(f"%cr{r} = index.constant {r} : index\n")
            a(f"%vr{r} = index.add %vocab_row, %cr{r} : index\n")
        else:
            a("%vr0 = index.add %vocab_row, %c0 : index\n")
        a(f"%row_org{r} = index.scale %vr{r}, %row_bytes : index, offset -> offset\n")
    for j in range(toks):
        a(f"%tk{j} = index.constant {j} : index\n")
    for i in range(2):
        a(f"%sbi{i} = index.constant {i} : index\n")
        a(f"%sb{i} = index.madd %sbi{i}, %c4, %sg : index\n")
        a(f"%bd{i} = index.scale %sb{i}, %blk_bytes : index, offset -> offset\n")
        a(f"%k_sb{i} = index.mul %sb{i}, %c256 : index\n")
        a(f"%k0_{i} = index.add %k_sb{i}, %k_in_sb : index\n")
        a(f"%k1_{i} = index.add %k0_{i}, %c32 : index\n")
        a(f"%k2_{i} = index.add %k0_{i}, %c64 : index\n")
        a(f"%k3_{i} = index.add %k0_{i}, %c96 : index\n")
        for r in range(rows):
            a(SB_ROW.format(i=i, r=r))
        for c in range(4):
            lo, shl, shh, sc = DECODE[c]
            for r in range(rows):
                a(f"%w{c}_{i}_{r} = func.call @head_q6k_decode8_f32(%{lo}_{i}_{r}, %qhv_{i}_{r}, {shl}, {shh}, "
                  f"%{sc}_{i}_{r}) {DEC_SIG}\n")
            for j in range(toks):
                a(f"%x{c}_{i}_{j} = vector.load %xv[%tk{j}, %k{c}_{i}] : view<[%x_rows]x2048xbf16> -> vector<8xbf16>\n")
                a(f"%x{c}f_{i}_{j} = vector.extf %x{c}_{i}_{j} : vector<8xbf16> to vector<8xf32>\n")
                for r in range(rows):
                    if c == 0:
                        a(f"%p0_{i}_{r}_{j} = vector.mulf %x0f_{i}_{j}, %w0_{i}_{r} : vector<8xf32>\n")
                    else:
                        a(f"%m{c}_{i}_{r}_{j} = vector.mulf %x{c}f_{i}_{j}, %w{c}_{i}_{r} : vector<8xf32>\n")
                        a(f"%p{c}_{i}_{r}_{j} = vector.addf %p{c - 1}_{i}_{r}_{j}, %m{c}_{i}_{r}_{j} : vector<8xf32>\n")
        for r in range(rows):
            for j in range(toks):
                prev = "%zf" if i == 0 else f"%a0_{r}_{j}"
                a(f"%red{i}_{r}_{j} = vector.reduce<addf> %p3_{i}_{r}_{j}, %zf : vector<8xf32>, f32\n")
                a(f"%a{i}_{r}_{j} = scalar.addf {prev}, %red{i}_{r}_{j} : f32\n")
    outs = []
    for r in range(rows):
        for j in range(toks):
            a(f"%sum_{r}_{j} = kernel.subgroup.reduce<addf> %a1_{r}_{j} : f32\n")
            outs.append(f"%sum_{r}_{j}")
    a(f"func.return {', '.join(outs)} : {', '.join(['f32'] * len(outs))}\n")
    res = ", ".join(["f32"] * (rows * toks))
    return (f"func.def inline @head_q6k_fast_dot_r{rows}_t{toks}(%x_rows: index, %vocab_row: index, %lane: index, "
            f"%input: buffer, %weight: buffer) -> ({res}) {{\n" + ind("".join(L), 2) + "}\n\n")


def count_branch(rows, toks, depth):
    """Code for a packet of exactly `toks` live rows (vocabulary rows %id0..)."""
    outs = [f"%f{toks}_{r}_{j}" for r in range(rows) for j in range(toks)]
    res = ", ".join(["f32"] * len(outs))
    L = [f"{', '.join(outs)} = func.call @head_q6k_fast_dot_r{rows}_t{toks}(%xr, %id0, %lane, %input, %weight) : "
         f"(index, index, index, buffer, buffer) -> ({res})", "scf.if %leader {"]
    for r in range(rows):
        for j in range(toks):
            L.append(f"  func.call @flash_next_store_logit(%expanded, %rows, %tk{j}, %id{r}, %f{toks}_{r}_{j}, %output) : "
                     "(i1, index, index, index, f32, buffer)")
    L.append("}")
    return "\n".join(L)


def generic_branch(rows):
    L = ["scf.for %tok = [%c0 to %count step %c1] {"]
    for r in range(rows):
        L.append(f"  %g{r} = func.call @head_q6k_dot_row_m1(%xr, %tok, %id{r}, %lane, %input, %weight) : "
                 "(index, index, index, index, buffer, buffer) -> (f32)")
    L.append("  scf.if %leader {")
    for r in range(rows):
        L.append(f"    func.call @flash_next_store_logit(%expanded, %rows, %tok, %id{r}, %g{r}, %output) : "
                 "(i1, index, index, index, f32, buffer)")
    L += ["  }", "}"]
    return "\n".join(L)


def dispatch_tree(rows, loop=True):
    """Nested scf.if on the live row count: 1, 2, 3, 4, else the generic loop.

    loop=False (the *n kernels): no generic loop; a count of 4 or more takes
    the 4-row body, i.e. live rows 0..3. head.loom launches this provider
    only when live_rows <= 4 (the dot_rows_ok split of metal_m1_dot.py), and
    the kernel's count is the same @flash_next_token_count over the same
    capacity, so that branch only ever sees 4. Reason: a program specialized
    with output capacity > 4 (token_count >= 8, the MTP verify program) keeps
    the generic loop; that build ran 7780 us per verify head in the model,
    against 2527 us for the capacity-4 build in the harness."""
    if not loop:
        text = count_branch(rows, 4, 0)
        for toks in (3, 2, 1):
            text = (f"%is{toks} = index.cmp eq, %count, %tk{toks} : index\n"
                    f"scf.if %is{toks} {{\n{ind(count_branch(rows, toks, 0), 2)}}} else {{\n{ind(text, 2)}}}")
        return text
    text = generic_branch(rows)
    for toks in (4, 3, 2, 1):
        text = (f"%is{toks} = index.cmp eq, %count, %tk{toks} : index\n"
                f"scf.if %is{toks} {{\n{ind(count_branch(rows, toks, 0), 2)}}} else {{\n{ind(text, 2)}}}")
    return text


def kernel(rows, waves, loop=True):
    groups = VOCAB // (rows * waves)
    assert groups * rows * waves == VOCAB
    ids = []
    for r in range(rows):
        ids.append(f"%cid{r} = index.constant {r} : index" if r else "")
        src = f"%cid{r}" if r else "%c0"
        ids.append(f"%idr{r} = index.add %id0r, {src} : index")
        ids.append(f"%id{r} = index.assume %idr{r} [range(%idr{r}, 0, {VOCAB - 1})] : index")
    ids = "\n".join(l for l in ids if l)
    toks = "\n".join(f"%tk{j} = index.constant {j} : index" for j in range(0, 5))
    inner = f"""%input, %weight, %output = buffer.assume.noalias %input_arg, %weight_arg, %output_arg : buffer, buffer, buffer
%xr = index.assume %x_rows [range(%x_rows, 16, 32768)] : index
%group = kernel.workgroup.id<x> : index
%wave = kernel.subgroup.id : index
%lane = kernel.subgroup.lane.id : index
%c1 = index.constant 1 : index
%cw = index.constant {waves} : index
%cr = index.constant {rows} : index
%slot = index.madd %group, %cw, %wave : index
%id0r = index.mul %slot, %cr : index
{ids}
{toks}
%leader = index.cmp eq, %lane, %c0 : index
{dispatch_tree(rows, loop)}
"""
    what = "" if loop else "\n// Loop-free: 4 or more live rows take the 4-row body (launched for <= 4)."
    return f"""// {rows} vocabulary row(s) per wave, {waves} waves per workgroup, {groups} workgroups.{what}
kernel.def target(@head_q6k_fast_metal) @{name(rows, waves, loop)}(%live_rows: index) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %cg = index.constant {groups} : index
  %active = index.cmp ugt, %live_rows, %c0 : index
  %groups = scf.select %active, %cg, %c0 : index
  %threads = index.constant {32 * waves} : index
  kernel.launch.config workgroups(%groups, %c1, %c1) workgroup_size(%threads, %c1, %c1) : index
}} launch(%expanded: i1, %x_rows: index, %epoch: buffer, %input_arg: buffer, %weight_arg: buffer, %output_arg: buffer) {{
  %rows = func.call pure @flash_next_output_capacity() : () -> (index)
  %count = func.call readonly @flash_next_token_count(%epoch, %rows) : (buffer, index) -> (index)
  %c0 = index.constant 0 : index
  %has_work = index.cmp ugt, %count, %c0 : index
  scf.if %has_work {{
{ind(inner, 4)}  }}
  kernel.return
}}

"""


HEADER = """// GENERATED by metal_variants/gen_head_q6k_fast.py; edit the generator.
//
// Metal providers of the full-vocabulary Q6_K head (Qwen4-35B-A3B
// output.weight [2048 x 248320], 1680 B/row) for packets of one to four live
// rows, with the launch contract of @head_q6_k_dot_m1. Every (vocabulary
// row, live row) result is computed with @head_q6k_dot_row_m1's operation
// chain; a wave shares activation loads across its vocabulary rows and the
// Q6_K decode across the live rows. See the generator's docstring.

func.decl pure @flash_next_output_capacity() -> (index)

func.decl readonly @flash_next_token_count(%epoch: buffer, %capacity: index) -> (index)

func.decl @flash_next_store_logit(%expanded: i1, %rows: index, %row: index, %id: index, %sum: f32, %output: buffer)

func.decl @head_q6k_dot_row_m1(%x_rows: index, %tok: index, %vocab_row: index, %lane: index, %input: buffer, %weight: buffer) -> (f32)

func.decl @head_q6k_ld8(%buf: buffer, %off: offset) -> (vector<8xi8>)

func.decl @head_q6k_decode8_f32(%ql: vector<8xi8>, %qh: vector<8xi8>, %sh_l: i8, %sh_h: i8, %sc: f32) -> (vector<8xf32>)

metal.target<apple9> @head_q6k_fast_metal {subgroup_size = 32}

"""


def main():
    rows_needed = sorted({r for r, _ in CONFIGS})
    text = HEADER
    for r in rows_needed:
        for t in (1, 2, 3, 4):
            text += body(r, t)
    for r, s in CONFIGS:
        text += kernel(r, s)
    for r, s in NOLOOP:
        text += kernel(r, s, loop=False)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "head_q6k_fast.loom").write_text(text)
    names = [name(r, s) for r, s in CONFIGS] + [name(r, s, False) for r, s in NOLOOP]
    print(f"wrote {OUT / 'head_q6k_fast.loom'}: {', '.join(names)}")


if __name__ == "__main__":
    main()
