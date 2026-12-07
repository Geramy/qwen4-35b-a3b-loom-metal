"""Vision encoder matrix products on the neural accelerators (bd-28z.8.23.8),
make_pkg_metal.py flag (opt-in, apple10 only, not device-validated yet):

--metal-vision-tops: @qwen38_vision_projector launches the @vt_* kernels of
  metal_variants/kernel/vision_tops.loom (gen_vision_tops.py) in place of the
  shipped key_value, attention, attention_output, ffn_up, ffn_down,
  layernorm_apply, merger_up and merger_down. Resize, patch embedding, positions
  and row statistics stay.

Storage is unchanged. The normalized rows and Q of a block live in its output
residual bank until @vt_attn_out overwrites it, and the normalized rows of the
FFN in its input bank, which @vt_attn_out read last; the next block overwrites
that one whole. K, V and the context keep their places in the activation bank.

Not bitwise equal to the shipped encoder: activations are F16 where it has BF16.
"""

FLAG = "--metal-vision-tops"
FLAGS = {FLAG}
REL = "kernel/vision_tops.loom"
PROJECTOR = "vision_projector.loom"

F, S, Q, V = ("view<[%rows]x1152xf32>", "view<1152xf32>", "view<[%groups]x4x[%pair_rows]x288xbf16>",
              "view<[%groups]x4x288x[%pair_rows]xbf16>")
QKV_W, QKV_B, CTX = "view<3456x1152xbf16>", "view<3456xf32>", "view<[%rows]x1152xbf16>"


def _launch(kernel, args, types, pad="  "):
    return f"{pad}kernel.launch @{kernel}({', '.join(args)}) : ({', '.join(types)})\n"


def _decl(kernel, args):
    return f"kernel.decl @{kernel}() launch({', '.join(f'%{a}: buffer' for a in args)})\n"


MERGER_DOWN_DECL = _decl("qwen38_vision_merger_down", ["activation", "weight", "bias", "output"])
DECLS = "".join("\n" + _decl(k, a) for k, a in (
    ("vt_norm", ["residual", "statistics", "weight", "bias", "output"]),
    ("vt_qkv", ["bank", "weight", "bias", "key", "value"]),
    ("vt_attention", ["bank", "key", "value", "context"]),
    ("vt_attn_out", ["context", "weight", "bias", "residual", "output"]),
    ("vt_ffn_up", ["input", "weight", "bias", "activation"]),
    ("vt_ffn_down", ["activation", "weight", "bias", "residual"]),
    ("vt_merger_up", ["input", "weight", "bias", "activation"]),
    ("vt_merger_down", ["activation", "weight", "bias", "output"])))

LN1, LN2 = ["%ln1_weight", "%ln1_bias"], ["%ln2_weight", "%ln2_bias"]
QKV = ["%qkv_weight", "%qkv_bias"]
EDITS = [
    (MERGER_DOWN_DECL, MERGER_DOWN_DECL + DECLS, 1),
    (_launch("qwen38_vision_key_value", ["%input", "%statistics", *LN1, *QKV, "%key", "%value"], [F, "buffer", S, S, QKV_W, QKV_B, Q, V]),
     _launch("vt_norm", ["%input", "%statistics", *LN1, "%output"], [F, "buffer", S, S, F])
     + _launch("vt_qkv", ["%output", *QKV, "%key", "%value"], [F, QKV_W, QKV_B, Q, V]), 1),
    (_launch("qwen38_vision_attention", ["%input", "%statistics", *LN1, *QKV, "%key", "%value", "%context"],
             [F, "buffer", S, S, QKV_W, QKV_B, Q, V, CTX]),
     _launch("vt_attention", ["%output", "%key", "%value", "%context"], [F, Q, V, CTX]), 1),
    ("  kernel.launch @qwen38_vision_attention_output(", "  kernel.launch @vt_attn_out(", 1),
    (_launch("qwen38_vision_ffn_up", ["%output", "%statistics", *LN2, "%up_weight", "%up_bias", "%activation"],
             [F, "buffer", S, S, "view<4304x1152xbf16>", "view<4304xf32>", "buffer"]),
     _launch("vt_norm", ["%output", "%statistics", *LN2, "%input"], [F, "buffer", S, S, F])
     + _launch("vt_ffn_up", ["%input", "%up_weight", "%up_bias", "%activation"],
               [F, "view<4304x1152xbf16>", "view<4304xf32>", "buffer"]), 1),
    ("  kernel.launch @qwen38_vision_ffn_down(", "  kernel.launch @vt_ffn_down(", 1),
    ("  kernel.launch @qwen38_vision_layernorm_apply(", "  kernel.launch @vt_norm(", 1),
    ("  kernel.launch @qwen38_vision_merger_up(", "  kernel.launch @vt_merger_up(", 1),
    ("  kernel.launch @qwen38_vision_merger_down(", "  kernel.launch @vt_merger_down(", 1),
]


def vision_tops_variant(variant_files):
    """Returns (files, edits) for make_pkg_metal.py; runs after the other hooks."""
    import metal_rx1
    assert REL not in variant_files
    return {REL: metal_rx1.AFTER}, {PROJECTOR: EDITS}
