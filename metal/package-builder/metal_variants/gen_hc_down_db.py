#!/usr/bin/env python3
"""Generates kernel/hc_down_db.loom: the 2x1 tensor-op provider of the prefill
hyperconnection down + inject contraction (@flash_next.hc_down_inject_body)
with its input stage double-buffered (make_pkg_metal.py --metal-hc-down-db).

usage: gen_hc_down_db.py QWEN4_DIR [--mode db|late|ra] [--out FILE]

The file is a text transform of @hc_down_sk8_regw_9w_fused_tensor_ops and its
@hc_tops_* helpers in kernel/hc_tensor_ops_up1.loom (helpers renamed @hcdb_*,
so both files link). Every transformed line is asserted, so a change of the
source provider fails here instead of producing a different kernel. Grid,
threads, operands, the 32x32x32 BF16 block chain in ascending K and the stores
are the source provider's text; only the stage loop changes, so the result is
bitwise equal by construction.

Source stage loop, S stages (S = hidden / 128, even because @flash_next.hidden
is a multiple of 256):

  for it: fill(X, it); barrier; compute(X, it); barrier            2 S barriers

  db    two 9216-byte stages, static A (even it) and B (odd it), loop by 2:
          fill(A, 0)
          for it step 2: barrier; fill(B, it+1); compute(A, it);
                         barrier; if it+2 < S fill(A, it+2); compute(B, it+1)
        S barriers. A stage's readers and its next writer are always separated
        by the barrier that opens the half-iteration between them.
  late  db with each fill split: its device loads stay before the compute, its
        conversion and stores follow it (it+2 >= S reloads stage it and stores
        nothing), so a thread does not wait for its own loads before its
        tensor ops.
  ra    the source loop with pipeline(%c2), the read-ahead of the wave32 body
        (kernel/hyperconnection_matrix.loom @hc_down_sk8_regw_9w_fused): one
        9216-byte stage, 2 S barriers; the next stage's activation, gamma and
        weight loads are issued before this stage's publish and tensor ops.

The package flag ships mode db; late and ra are written with --out for the
kernel harness.
"""
import argparse
import pathlib
import re

ap = argparse.ArgumentParser()
ap.add_argument("qwen4", type=pathlib.Path)
ap.add_argument("--mode", default="db", choices=("db", "late", "ra"))
ap.add_argument("--out", type=pathlib.Path)
args = ap.parse_args()
assert args.mode == "db" or args.out, "only mode db has a package file; give --out"

K = args.qwen4 / "metal_variants" / "kernel"
src = (K / "hc_tensor_ops_up1.loom").read_text().split("\n")


def line(prefix):
    hits = [l for l in src if l.startswith(prefix)]
    assert len(hits) == 1, (prefix, len(hits))
    return hits[0]


def block(prefix):
    """Lines of the top-level definition starting with prefix, through its '}'."""
    i = src.index(line(prefix))
    return src[i:src.index("}", i) + 1]


def comment_above(prefix):
    i = src.index(line(prefix))
    j = i
    while src[j - 1].startswith("//"):
        j -= 1
    return src[j:i]


HIDDEN = line("config.decl @flash_next.hidden :")
assert "multiple_of(%value, 256)" in HIDDEN, "the stage count must be even"
BODY = "template.def<@flash_next.hc_down_inject_body> device requires"
HELPERS = ("func.def inline @hc_tops_lane(", "func.def inline @hc_tops_rows(", "func.def inline @hc_tops_k32(")

prov = block(BODY)
REQ = "requires [#target.matrix.mma<m = 32, n = 32, k = 32, lhs = bf16, rhs = bf16, accumulator = f32>]"
HEAD = REQ + " priority(40) @hc_down_sk8_regw_9w_fused_tensor_ops("
assert prov[0].count(HEAD) == 1
prov[0] = prov[0].replace(HEAD, REQ + f" priority(41) @hc_down_sk8_regw_9w_fused_tensor_ops_{args.mode}(")

# ---- the source stage loop ------------------------------------------------
LOOP = ("    %tile = scf.for %it = [%c0 to %stages_per_slice step %c1]"
        "(%acc = %init_tile : vector<8x8xf32>) -> (vector<8x8xf32>) {")
BARRIER = "      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)"
L0 = prov.index(LOOP)
L1 = prov.index("    }", L0)
loop = prov[L0 + 1:L1]
assert loop.count(BARRIER) == 2 and loop[-2] == BARRIER
assert loop[-1] == "      scf.yield %nxt : vector<8x8xf32>"
B0 = loop.index(BARRIER)
fill, compute = loop[:B0], loop[B0 + 1:-2]
IF = "      scf.if %is_down {"
assert fill.count(IF) == 1 and fill[-1] == "      }"
fi = fill.index(IF)
loads, publish = fill[:fi], fill[fi:]
NSTAGE = next(n for n, l in enumerate(loads) if l.startswith("      %stage = ")) + 1
stage_of = loads[:NSTAGE]
assert [re.match(r"\s+%(\w+) = ", l).group(1) for l in stage_of] == ["slab", "sub", "st0", "stage"]
assert all(re.match(r"\s+%\w+ = (index|scf\.select|vector\.(splat|load))", l) for l in loads), loads
assert sum("vector.load %in_view" in l or "vector.load %gm_view" in l for l in loads) == 3
assert all("%acc" not in l and "%in_stage" not in l for l in fill)
assert sum("vector.store" in l for l in fill) == 2 and all("%in_sv[" in l for l in fill if "vector.store" in l)
assert compute[0].startswith("      %first_blk = ") and compute[-1] == "      }"
assert sum("func.call @hc_tops_k32(%in_stage, " in l for l in compute) == 1
assert sum("(%sacc = %acc : vector<8x8xf32>)" in l for l in compute) == 1


def defs(lines):
    return {d for l in lines for m in [re.match(r"\s+((?:%\w+(?:, )?)+) = ", l)] if m
            for d in re.findall(r"%(\w+)", m.group(1))}


def copy(lines, sfx, it, names, stage=None, acc=None, indent=0):
    """lines with the values in names renamed _sfx, %it -> it, the workgroup
    stage (buffer, view) -> in_stage_<stage>/in_sv_<stage>, %acc -> acc."""
    sub = {n: f"{n}_{sfx}" for n in names}
    sub["it"] = it
    if stage:
        sub["in_stage"], sub["in_sv"] = f"in_stage_{stage}", f"in_sv_{stage}"
    if acc:
        sub["acc"] = acc
    out = []
    for l in lines:
        l = re.sub(r"%(\w+)", lambda m: "%" + sub.get(m.group(1), m.group(1)), l)
        out.append(" " * indent + l if indent >= 0 else l.removeprefix(" " * -indent))
    return out


FILL_NAMES = defs(fill)
CALC_NAMES = defs(stage_of + compute)
assert FILL_NAMES & defs(prov[:L0]) == set() and CALC_NAMES & defs(prov[:L0]) == set()


def fill_at(it, sfx, stage, indent=0):
    return copy(fill, sfx, it, FILL_NAMES, stage=stage, indent=indent)


def compute_at(it, sfx, stage, acc):
    return copy(stage_of + compute, sfx, it, CALC_NAMES, stage=stage, acc=acc)


if args.mode == "ra":
    # The pipeline planner rejects the inner two-block loop (device loads and
    # workgroup loads in one unit), so its two iterations are written out.
    inner = compute[2:-2]
    assert compute[1].startswith("      %nxt = scf.for %w = [%c0 to %c2 step %c1]")
    assert compute[-2] == "        scf.yield %upd : vector<8x8xf32>"
    blocks = []
    for w, acc in (("c0", "acc"), ("c1", "upd_w0")):
        ls = copy(inner, "w" + w[1], "it", defs(inner), indent=-2)
        blocks += [re.sub(r"%w\b", "%" + w, re.sub(r"%sacc\b", "%" + acc, l)) for l in ls]
    new = ([LOOP[:-2] + " pipeline(%c2) {"] + fill + [BARRIER, compute[0]] + blocks + [BARRIER]
           + ["      scf.yield %upd_w1 : vector<8x8xf32>", "    }"])
else:
    new = ["    // Stage A before the loop; then one barrier per stage: fill one",
           "    // buffer while computing from the other.",
           *fill_at("c0", "p", "a", indent=-2),
           LOOP.replace("step %c1]", "step %c2]"),
           "      %it_b = index.add %it, %c1 : index",
           "      %it_c = index.add %it, %c2 : index",
           "      %more = index.cmp ult, %it_c, %stages_per_slice : index",
           BARRIER]
    if args.mode == "late":
        new += copy(loads, "b", "it_b", FILL_NAMES)
        new += compute_at("it", "ca", "a", "acc")
        new += copy(publish, "b", "it_b", FILL_NAMES, stage="b")
        new += [BARRIER, "      %it_cs = scf.select %more, %it_c, %it : index"]
        new += copy(loads, "c", "it_cs", FILL_NAMES)
        new += compute_at("it_b", "cb", "b", "nxt_ca")
        new += ["      scf.if %more {"]
        new += copy(publish, "c", "it_cs", FILL_NAMES, stage="a", indent=2)
        new += ["      }"]
    else:
        new += fill_at("it_b", "b", "b")
        new += compute_at("it", "ca", "a", "acc")
        new += [BARRIER, "      scf.if %more {"]
        new += fill_at("it_c", "c", "a", indent=2)
        new += ["      }"]
        new += compute_at("it_b", "cb", "b", "nxt_ca")
    new += ["      scf.yield %nxt_cb : vector<8x8xf32>", "    }"]

prov[L0:L1 + 1] = new

if args.mode != "ra":
    for old in ("    %in_stage = buffer.alloca<workgroup> align(16) %in_lds_b : buffer",
                "    %in_sv = buffer.view %in_stage[%origin] : buffer -> view<64x72xbf16>"):
        assert prov.count(old) == 1, old
        i = prov.index(old)
        prov[i:i + 1] = [re.sub(r"%(in_stage|in_sv)\b", rf"%\1_{b}", old) for b in "ab"]
    assert "    %in_lds_b = index.constant 9216 : offset" in prov
    text = "\n".join(prov)
    assert not re.search(r"%in_stage\b|%in_sv\b", text)
    assert text.count("kernel.barrier<workgroup>") == 2 and text.count("@hc_tops_k32(%in_stage_a, ") == 1
    assert text.count("@hc_tops_k32(%in_stage_b, ") == 1 and text.count("vector.store %sel_") == 6

WHAT = {
    "db": ["with its input stage double-buffered: one workgroup barrier per stage",
           "instead of two; a stage is filled while the previous one is computed."],
    "late": ["with its input stage double-buffered (one workgroup barrier per stage",
             "instead of two); a stage's device loads precede the previous stage's",
             "tensor ops and its conversion and stores follow them."],
    "ra": ["with pipeline read-ahead of the next stage's device loads."],
}[args.mode]
out = ["// Generated by metal_variants/gen_hc_down_db.py from hc_tensor_ops_up1.loom.",
       "// The tensor-op provider of the prefill hyperconnection down + inject",
       "// contraction (@hc_down_sk8_regw_9w_fused_tensor_ops, hc_tensor_ops.loom)",
       *("// " + w for w in WHAT),
       "// Operands, block chain, K order and stores are unchanged, so results are",
       "// bitwise equal.", "",
       HIDDEN,
       line("config.decl @flash_next.token_count :"), "",
       line("func.decl @flash_next_token_count("), "",
       line("template.decl @flash_next.hc_down_inject_body("), ""]
for h in HELPERS:
    out += comment_above(h) + block(h) + [""]
out += comment_above(BODY) + prov
text = ("\n".join(out) + "\n").replace("@hc_tops_", "@hcdb_")
assert "@hcdb_k32(" in text and "hc_tops_" not in text.replace("hc_tensor_ops", "")
path = args.out or K / "hc_down_db.loom"
path.write_text(text)
print(path, len(text))
