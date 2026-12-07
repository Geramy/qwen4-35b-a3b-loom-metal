"""256-key batched tensor-op prefill attention (make_pkg_metal.py
--metal-attn-b256 or --metal-attn-b256a, opt-in, apple10 only, not
device-validated yet).

metal_variants/kernel/qsa_attention_prefill_b256.loom (written by
metal_variants/gen_qsa_attention_prefill_b256.py) holds
@qsa_attention_prefill_b256 with the launch arguments and output contract of
@qsa_attention_prefill. One 256-thread workgroup serves four tokens x the eight
query heads of one KV head, 256 keys per batch, two barriers per batch, one
32x32 tensor-op tile per SIMD group. Not bitwise the current prefill provider
(different summation order). A token's result does not depend on how many
tokens follow it in the packet. @qsa_attention_prefill_b256a is the same kernel
with operand read-ahead.

The edits swap the kernel symbol at both @qsa_attention_prefill launch sites.
"""

FLAGS = {"--metal-attn-b256": "qsa_attention_prefill_b256", "--metal-attn-b256a": "qsa_attention_prefill_b256a"}

# Linked after the last library common to every program (as metal_qsa_partial_split.py).
AFTER = "shared/motif/cache/cohort.loom"

NAME = "qsa_attention_prefill"
DISPATCH_DECL = (
    "kernel.decl @qsa_attention_prefill(%query_count: index) launch(%key_origin: offset, "
    "%value_origin: offset, %span: buffer, %mapping: buffer, %rows: buffer, %queries: buffer, "
    "%query_gate: buffer, %arena: buffer, %selected_blocks: buffer, %output: buffer)\n")
PROGRAM_DECL = (
    "kernel.decl @qsa_attention_prefill(%query_count: index) launch(%key_origin: offset, "
    "%value_origin: offset, %epoch: buffer, %mapping: buffer, %rows: buffer, %queries: buffer, "
    "%gates: buffer, %arena: buffer, %selected: buffer, %output: buffer)\n")
LAUNCH = "kernel.launch @qsa_attention_prefill["


def variant(flag):
    kernel = FLAGS[flag]

    def edits(decl):
        return [(decl, decl + decl.replace(f"@{NAME}(", f"@{kernel}("), 1),
                (LAUNCH, f"kernel.launch @{kernel}[", 1)]
    return {f"kernel/{kernel}.loom": AFTER}, {"dispatch/qsa_split_attention.loom": edits(DISPATCH_DECL),
                         "qsa_attention.loom": edits(PROGRAM_DECL)}
