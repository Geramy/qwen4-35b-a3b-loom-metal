"""Chunked gated-delta recurrence for prefill (make_pkg_metal.py
--metal-gdn-chunked, opt-in, not device-validated yet; bd-28z.8.23.8).

metal_variants/kernel/gdn_chunk.loom (written by
metal_variants/gen_gdn_chunk.py, which documents the math) holds
@gdn_recur_window_ck16 with the launch contract of @gdn_recur_window. The edits
launch it at the two wide lone-prompt prefill sites only (dispatch/gdn.loom
@flash_next_gdn_finish, dispatch/projection.loom; wide_stage, workload >= 128
tokens, verification_width 0). Every other site keeps its kernel: the
non-wide window site, @gdn_recur and the decode kernels. The state layout,
reader/writer origins and publish rule are unchanged, so decode continues from
the published state. The summation order differs from the serial recurrence,
so outputs and state are close, not bitwise equal.
"""

from metal_gdn_prefill import GDN_RECUR_DECL

FLAGS = {"--metal-gdn-chunked": "gdn_recur_window_ck16"}

# Linked late (16-bit SSA encoding limit of loom-link), as shared_splitk.loom.
FILES = {"kernel/gdn_chunk.loom": "shared/motif/cache/cohort.loom"}

# Wide prefill launch sites: file -> text after "kernel.launch @<kernel>".
WIDE_SITES = {
    "dispatch/gdn.loom": "[%span_count](%epoch, %rows, %state_origin, %convolved, %inverse_norm, %alpha, %beta, %a, %bias, %arena, %raw)",
    "dispatch/projection.loom": "[%span_count](%span, %rows, %state_origin, %convolved, %inverse_norm, %alpha, %beta, %a_p, %bias_p, %arena, %raw)",
}


def gdn_chunk_variant(flags):
    (name,) = [FLAGS[f] for f in flags if f in FLAGS]
    recur = [c for c in ("r1w2", "r1w4", "r1w8") if f"--metal-gdn-recur-{c}" in flags]
    current = f"gdn_recur_window_{recur[0]}" if recur else "gdn_recur_window"
    edits = {
        rel: [(GDN_RECUR_DECL, GDN_RECUR_DECL + GDN_RECUR_DECL.replace("@gdn_recur_window(", f"@{name}(", 1), 1),
              (f"kernel.launch @{current}{args}", f"kernel.launch @{name}{args}", 1)]
        for rel, args in WIDE_SITES.items()
    }
    return dict(FILES), edits
