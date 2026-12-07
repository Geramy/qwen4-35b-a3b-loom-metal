"""K-loop read-ahead in the prefill tensor-op providers other than dense Q8_0
(make_pkg_metal.py flags, opt-in, apple10 only, not device-validated yet;
--metal-q8-qx-pf2 is the dense Q8_0 one). Each flag swaps the source of
provider files that are already linked for a generated read-ahead copy:

--metal-gemm-pf2    @gdn_fused_projection (metal_variants/gen_prefill_pf2.py)
--metal-hc-up-pf2   @hc_matrix_up_scaled_q4
--metal-shared-pf2  @q4_shared_bf16_64x128 (shared gate/up)
--metal-qsa-pf2     @qsa_fused_attn_q_norm_rope, @qsa_fused_attn_{k,v}_append,
                    @qsa_index_matrix
  K loop as scf.for pipeline(2).
--metal-moe-pf2     @q4_moe_gate_f16_{q4k,q5k}, @q4_moe_down_{q5k,q6k}_prefill
  activation read-ahead in the staged K loop (metal_variants/gen_moe_pf2.py x)
--metal-moe-late    same kernels: the stage fill's workgroup store after the
  tensor operations (gen_moe_pf2.py l); combines with --metal-moe-pf2 (xl).

--metal-gemm-grp    @gdn_fused_projection (metal_variants/gen_prefill_grp.py)
--metal-qsa-grp     @qsa_fused_attn_q_norm_rope, @qsa_fused_attn_{k,v}_append
  grouped Q8_0 weight addressing, as --metal-q8-grp; each combines with the
  -pf2 flag of its family. The other kernels above have no grouped weights.

Same operands and operation order as the copied provider, so outputs are
bitwise equal by construction. No launch site or kernel declaration changes.
"""

# flag: {linked provider file: the source it must have; NAME_pf2 replaces it}
SIMPLE = {
    "--metal-gemm-pf2": {"kernel/gdn_fusion_tensor_ops.loom": "gdn_fusion_tensor_ops_1x1"},
    "--metal-hc-up-pf2": {"kernel/hc_tensor_ops.loom": "hc_tensor_ops_up1"},
    "--metal-shared-pf2": {"kernel/qwen4_shared_tensor_ops.loom": "qwen4_shared_tensor_ops"},
    "--metal-qsa-pf2": {"kernel/qsa_fused_qkv_tensor_ops.loom": "qsa_fused_qkv_tensor_ops_1x1",
                        "kernel/qsa_kv_append_tensor_ops.loom": "qsa_kv_append_tensor_ops",
                        "kernel/qsa_index_matrix_tensor_ops.loom": "qsa_index_matrix_tensor_ops"},
}
GRP = {
    "--metal-gemm-grp": {"kernel/gdn_fusion_tensor_ops.loom": "gdn_fusion_tensor_ops_1x1"},
    "--metal-qsa-grp": {"kernel/qsa_fused_qkv_tensor_ops.loom": "qsa_fused_qkv_tensor_ops_1x1",
                        "kernel/qsa_kv_append_tensor_ops.loom": "qsa_kv_append_tensor_ops"},
}
MOE = {"--metal-moe-pf2": "x", "--metal-moe-late": "l"}
MOE_FILES = {"kernel/qwen4_moe_tensor_ops_stgh_noq6.loom": "qwen4_moe_tensor_ops_stgh_noq6",
             "kernel/qwen4_moe_tensor_ops.loom": "qwen4_moe_tensor_ops_stga"}
FLAGS = set(SIMPLE) | set(GRP) | set(MOE)


def prefill_pf2_sources(flags, variant_files, variant_sources):
    swaps = {}
    for flag in sorted(flags & set(SIMPLE)):
        swaps.update({rel: (name, f"{name}_pf2") for rel, name in SIMPLE[flag].items()})
    for flag in sorted(flags & set(GRP)):
        for rel, name in GRP[flag].items():
            swaps[rel] = (name, f"{name}_grp_pf2" if rel in swaps else f"{name}_grp")
    mode = "".join(letter for flag, letter in MOE.items() if flag in flags)
    if mode:
        swaps.update({rel: (name, f"{name}_{mode}") for rel, name in MOE_FILES.items()})
    for rel, (current, _) in swaps.items():
        have = variant_sources.get(rel, rel)
        assert rel in variant_files and have == f"kernel/{current}.loom", \
            f"read-ahead copies kernel/{current}.loom, but {rel} is " \
            f"{have if rel in variant_files else 'not linked'}"
    return {rel: f"kernel/{new}.loom" for rel, (_, new) in swaps.items()}
