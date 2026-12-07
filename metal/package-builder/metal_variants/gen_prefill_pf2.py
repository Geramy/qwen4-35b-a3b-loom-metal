#!/usr/bin/env python3
"""Generates the K-loop read-ahead copies of the prefill tensor-op providers
(make_pkg_metal.py --metal-*-pf2, metal_prefill_pf2.py): each is the current
provider file with its K loops scheduled as `scf.for pipeline(2)`, loom's
read-ahead transform (loom/docs/src/workflows/tune-loop-schedules.md), so the
loads of K block i+1 are issued before the tensor operation of block i. The
dense Q8 provider's form of this is gen_q8_matrix_qx.py pf2. Operands,
operations and their order are unchanged, so outputs are bitwise the same.

  kernel/gdn_fusion_tensor_ops_1x1_pf2.loom      @gdn_fused_projection
  kernel/qwen4_shared_tensor_ops_pf2.loom        @q4_shared_bf16_64x128
  kernel/qsa_fused_qkv_tensor_ops_1x1_pf2.loom   @qsa_fused_attn_q_norm_rope
  kernel/qsa_kv_append_tensor_ops_pf2.loom       @qsa_fused_attn_{k,v}_append
  kernel/qsa_index_matrix_tensor_ops_pf2.loom    @qsa_index_matrix
  kernel/hc_tensor_ops_up1_pf2.loom              @hc_matrix_up_scaled_q4

usage: gen_prefill_pf2.py QWEN4_DIR [NAME ...]
"""
import pathlib
import sys

K = pathlib.Path(sys.argv[1]) / "metal_variants" / "kernel"
Q8 = "  %res = scf.for %blk = [%c0 to %blocks step %c1](%acc = %init : vector<4x8xf32>) -> (vector<4x8xf32>) {\n"
IMX = "    %ssum = scf.for %bi = [%c0 to %c8 step %c1](%acc = %zero_frag : vector<32xf32>) -> (vector<32xf32>) {\n"
HCU = "  %d = scf.for %blk = [%c0 to %c8 step %c1](%acc = %init : vector<4x8xf32>) -> (vector<4x8xf32>) {\n"
FILES = {
    "gdn": ("gdn_fusion_tensor_ops_1x1", Q8, 1),
    "shared": ("qwen4_shared_tensor_ops", Q8, 1),
    "qnr": ("qsa_fused_qkv_tensor_ops_1x1", Q8, 1),
    "kv": ("qsa_kv_append_tensor_ops", Q8, 1),
    "index": ("qsa_index_matrix_tensor_ops", IMX, 1),
    "hcup": ("hc_tensor_ops_up1", HCU, 1),
}
for key in sys.argv[2:] or FILES:
    name, loop, count = FILES[key]
    text = (K / f"{name}.loom").read_text()
    assert text.count(loop) == count, (name, text.count(loop))
    text = text.replace(loop, loop.replace(" {\n", " pipeline(%c2) {\n"))
    head = (f"// Read-ahead copy of {name}.loom: its K loop is scf.for pipeline(2).\n"
            "// Written by metal_variants/gen_prefill_pf2.py; do not edit by hand.\n")
    (K / f"{name}_pf2.loom").write_text(head + text)
    print("wrote", K / f"{name}_pf2.loom")
