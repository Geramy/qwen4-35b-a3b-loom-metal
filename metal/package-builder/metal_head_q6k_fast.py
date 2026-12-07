"""Metal vocabulary-head provider for decode packets of one to four rows
(make_pkg_metal.py --metal-head-q6k-fast, opt-in, not device-validated yet).

metal_variants/kernel/head_q6k_fast.loom (written by
metal_variants/gen_head_q6k_fast.py) holds providers with the launch contract
of @head_q6_k_dot_m1 (metal_variants/kernel/head_q6_k_dot.loom), the head that
metal_m1_dot.py routes packets of up to four live rows to. These edits run
after the m1 dot edits and swap only the kernel symbol at both head.loom
launch sites, so the one-row decode and the four-row MTP verify run the same
provider; each (vocabulary row, live row) result keeps
@head_q6k_dot_row_m1's operation chain (bitwise with @head_q6_k_dot_m1 by
construction, gated on device by tmp/head_fast).
"""

# Configurations of head_q6k_fast.loom (rows per wave r, waves per workgroup
# w; metal_variants/gen_head_q6k_fast.py CONFIGS). --metal-head-q6k-fast
# takes CHOICE, --metal-head-q6k-fast-<cfg> takes that configuration; the
# rows4_ab harness (R4SET=headf) benchmarks every configuration.
# Suffix n: loop-free kernels (no per-row fallback loop for > 4 live rows).
# The looped kernels compiled for the MTP verify program (output capacity
# > 4 keeps their fallback loop) measured 7780 us per verify head in the
# model (tmp/q4prof/hd1) against 1094 us for @head_q6_k_dot_m1.
CONFIGS = ("r1w8", "r2w8", "r4w8", "r2w4", "r4w4", "r1w8n", "r2w8n", "r2w4n", "r4w8n")
CHOICE = "head_q6k_fast_r2w8n"
FLAGS = {"--metal-head-q6k-fast": CHOICE} | {
    f"--metal-head-q6k-fast-{c}": f"head_q6k_fast_{c}" for c in CONFIGS}

HEAD_DECL = (
    "kernel.decl @head_q6_k_dot_m1(%live_rows: index) launch(%expanded: i1, %x_rows: index, %epoch: buffer, "
    "%input_arg: buffer, %weight_arg: buffer, %output_arg: buffer)\n")
HEAD_LAUNCH = "kernel.launch @head_q6_k_dot_m1["

# Linked after the last library common to every program: a library inserted
# before shared/motif/linear/ggml/q8_0_bf16_matrix.loom can make loom-link
# --mode=merge fail with "cannot store target value ... in a 16-bit SSA
# encoding reference" (loom/src/loom/rewrite/remap_payload.c:87-92).
HEAD_FAST_VARIANT_FILES = {
    "kernel/head_q6k_fast.loom": "shared/motif/cache/cohort.loom",
}

# Helpers the providers call, made visible to the variant library
# (make_pkg_metal.py already makes @head_q6k_dot_row_m1 public).
VISIBILITY = {
    "kernel/head_q6_k.loom": ["head_q6k_ld8", "head_q6k_decode8_f32"],
}


def head_fast_variant(choice=None):
    new = choice or CHOICE
    edits = {}
    for rel, names in VISIBILITY.items():
        edits.setdefault(rel, []).extend(
            (f"func.def inline @{n}(", f"func.def public inline @{n}(", 1) for n in names)
    edits.setdefault("head.loom", []).extend([
        (HEAD_DECL, HEAD_DECL + HEAD_DECL.replace("@head_q6_k_dot_m1(", f"@{new}("), 1),
        (HEAD_LAUNCH, HEAD_LAUNCH.replace("@head_q6_k_dot_m1[", f"@{new}["), 2),
    ])
    return dict(HEAD_FAST_VARIANT_FILES), edits
