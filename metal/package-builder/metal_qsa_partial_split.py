"""Tensor-op split-decode attention partial (make_pkg_metal.py
--metal-qsa-partial-split, opt-in, apple10 only, not device-validated yet).

metal_variants/kernel/qsa_attention_partial_tops.loom (written by
metal_variants/gen_qsa_attention_partial_tops.py) holds
@qsa_attention_partial_tops: the launch contract (grid kv_heads x 16
partitions x query_count, 128 threads, arguments) and partial format of
@qsa_attention_partial, so the shipped @qsa_attention_merge combines its
partials unchanged. Per (KV head, partition, token) workgroup it runs the
partition's 32-key steps as 16x32x32 BF16/F16 tensor operations with an online
F32 softmax (operand layout of qsa_attention_prefill_tensor_ops.loom), one
workgroup barrier per step instead of two per 16-key chunk, and no wave32
fragment conversion. A token's partition boundaries depend only on its own
position, and no workgroup reads another token, so the one-row decode and the
four-row verify produce the same row result. Results are not bitwise those of
@qsa_attention_partial (32-key steps, different summation order).

The edit swaps the kernel symbol at the three @qsa_attention_partial launch
sites of @qsa_split_attention (dispatch/qsa_split_attention.loom). The
@qsa_attention_partial_pair site (>= 8 queries) and the merge are unchanged.
The provider needs the BF16 and F16 tensor operations, so a package built with
this flag compiles only for metal:apple10.
"""

# Linked after the last library common to every program (as metal_dec_tops.py,
# metal_hc_moe_combine.py): earlier positions trip the loom-link --mode=merge
# 16-bit SSA reference limit.
QSA_SPLIT_VARIANT_FILES = {
    "kernel/qsa_attention_partial_tops.loom": "shared/motif/cache/cohort.loom",
}

PARTIAL_DECL = (
    "kernel.decl @qsa_attention_partial(%query_count: index) launch(%key_origin: offset, "
    "%value_origin: offset, %span: buffer, %mapping: buffer, %rows: buffer, %queries: buffer, "
    "%query_gate: buffer, %arena: buffer, %selected_blocks: buffer, %output: buffer)\n")
PARTIAL_LAUNCH = "kernel.launch @qsa_attention_partial["


def qsa_partial_split_variant(kernel="qsa_attention_partial_tops"):
    edits = {
        "dispatch/qsa_split_attention.loom": [
            (PARTIAL_DECL, PARTIAL_DECL + PARTIAL_DECL.replace("@qsa_attention_partial(", f"@{kernel}("), 1),
            (PARTIAL_LAUNCH, f"kernel.launch @{kernel}[", 3),
        ],
    }
    return dict(QSA_SPLIT_VARIANT_FILES), edits
