"""Software-pipelined QSA prefill attention and threadgroup-resident GDN stage
(bd-28z.8.21.19). Used by make_pkg_metal.py; both replace an existing Metal
variant file in place (VARIANT_SOURCES), so library order is unchanged.

--metal-attn-hv / --metal-attn-pf / --metal-attn-pf2 (at most one; need
--metal-attn-tensor-ops): kernel/qsa_attention_prefill_tensor_ops.loom becomes
metal_variants/kernel/qsa_attention_prefill_tensor_ops_<v>.loom (generator
metal_variants/gen_qsa_attention_prefill_pf.py). Same family, requirement,
priority, grid, threads and per-row arithmetic as the current provider; only
device-load issue points move (hv: V loads at the top of a step; pf: K loads of
step s+1 during step s, V as hv; pf2: K and V of step s+1 during step s) and
the window membership bytes share the partial-score area (24,864 -> 20,624 B
of workgroup memory). Bitwise to the current provider by construction.

--metal-gdn-tg32 (needs --metal-gemm-1x1): kernel/gdn_fusion_tensor_ops.loom
becomes metal_variants/kernel/gdn_fusion_tensor_ops_1x1_tg32.loom (generator
metal_variants/gen_gdn_fusion_tg32.py): the 1x1 provider with a 128x128 BF16
stage (32,768 B) instead of 128x132 (33,792 B, over the 32,768 B threadgroup
budget, so the compiler moved the whole workgroup storage to device memory and
gave every barrier device-memory ordering). Bitwise by construction.
"""

ATTN_REL = "kernel/qsa_attention_prefill_tensor_ops.loom"
ATTN_CHOICES = {"--metal-attn-hv": "hv", "--metal-attn-pf": "pf", "--metal-attn-pf2": "pf2"}
GDN_REL = "kernel/gdn_fusion_tensor_ops.loom"
GDN_1X1 = "kernel/gdn_fusion_tensor_ops_1x1.loom"
GDN_TG32 = "kernel/gdn_fusion_tensor_ops_1x1_tg32.loom"
FLAGS = set(ATTN_CHOICES) | {"--metal-gdn-tg32"}


def sources(flags, variant_files, variant_sources):
    """program-relative variant path -> replacement file under metal_variants."""
    out = {}
    attn = [v for f, v in ATTN_CHOICES.items() if f in flags]
    assert len(attn) <= 1, "at most one of --metal-attn-hv/-pf/-pf2"
    for v in attn:
        assert ATTN_REL in variant_files and ATTN_REL not in variant_sources, \
            "--metal-attn-hv/-pf/-pf2 need --metal-attn-tensor-ops"
        out[ATTN_REL] = f"kernel/qsa_attention_prefill_tensor_ops_{v}.loom"
    if "--metal-gdn-tg32" in flags:
        assert variant_sources.get(GDN_REL) == GDN_1X1, "--metal-gdn-tg32 needs --metal-gemm-1x1"
        out[GDN_REL] = GDN_TG32
    return out
