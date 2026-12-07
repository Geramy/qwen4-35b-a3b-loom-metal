"""Stage sequences (make_pkg_metal.py --metal-stage-seq, opt-in, needs
--metal-no-verify-timestamps, not device-validated yet).

Preparation declares three stage sequences with the runtime's
sequence(first, second) import (LOOM_RUNTIME_PREPARATION_FLAG_STAGE_SEQUENCES,
text serve only): each records two existing command stages back to back into
one command buffer with a full barrier between them, keeping each stage's own
code, parameters and private workspace. Their handles live at provider bytes
124..135 (the provider grows from 124 to 136 bytes; the catalog follows it):

  [31] byte 124: proposal_m1  ; ordinary PLE requests
  [32] byte 128: proposal_le4 ; ordinary PLE requests
  [33] byte 132: verify_le4   ; warm_le4

@epoch_once selects a sequence only when the separate stages it replaces are
the ones it would have run: an ordinary (unmixed) proposing epoch whose
proposal is proposal_m1/proposal_le4, and a verifying epoch with verifies whose
verifier is verify_le4 and whose catch-up is warm_le4. The PLE request half
keeps the request root, read_indirect and join exactly as before; layer-zero
verify prefix (verify_le4_pre) stays a separate execute because the host file
read it overlaps starts at the request completion. The verify feedback
transfer now follows the merged verify + catch-up (it was submitted between
them); catch-up never writes the feedback bank. Each merged call binds both
stages' buffers in order (execute_12 / execute_13), so the runner binding
capacity must be at least 13. No kernel changes.

Without --metal-no-verify-timestamps a host timestamp separates the proposal
from the requests and the verify from the catch-up, so the flag requires it.
"""

STAGE_DECL = 'func.decl import("prepare") @stage(%root: buffer, %tag: i64) -> (i32)\n'

PLE_PREPARE_CALL = (
    "  func.call @flash_next_ple_prepare(%effective_prefill, %span_budget, %context, %pool, "
    "%model_source, %packet_capacity, %images, %enabled, %wide_enabled, %state) : "
    "(i64, i64, i64, i64, i32, i64, i1, i1, i1, buffer)\n")

PREPARE_SEQUENCES = """\
  // Stage sequences (provider bytes 124..135): proposal_m1 and proposal_le4
  // each followed by the ordinary PLE requests, verify_le4 followed by
  // warm_le4. Zero when either stage is absent or the draft is not native MTP.
  %seq_true = scalar.constant true : i1
  %seq_native = scalar.xori %use_dflash, %seq_true : i1
  %seq_enabled = scalar.andi %enabled, %seq_native : i1
  scf.if %seq_enabled {
    %seq_packet, %seq_provider = func.call @qwen38.control_context(%state) : (buffer) -> (i64, offset)
    %seq_words = buffer.view %state[%seq_provider] : buffer -> view<34xi32>
    %seq_requests = view.load %seq_words[0] : view<34xi32> -> i32
    %seq_vl4 = view.load %seq_words[24] : view<34xi32> -> i32
    %seq_pm1 = view.load %seq_words[25] : view<34xi32> -> i32
    %seq_pl4 = view.load %seq_words[26] : view<34xi32> -> i32
    %seq_wl4 = view.load %seq_words[27] : view<34xi32> -> i32
    %seq_zero = scalar.constant 0 : i32
    %seq_has_requests = scalar.cmpi ne, %seq_requests, %seq_zero : i32
    %seq_has_pm1 = scalar.cmpi ne, %seq_pm1, %seq_zero : i32
    %seq_has_pl4 = scalar.cmpi ne, %seq_pl4, %seq_zero : i32
    %seq_has_vl4 = scalar.cmpi ne, %seq_vl4, %seq_zero : i32
    %seq_has_wl4 = scalar.cmpi ne, %seq_wl4, %seq_zero : i32
    %seq_do_pm1 = scalar.andi %seq_has_pm1, %seq_has_requests : i1
    %seq_do_pl4 = scalar.andi %seq_has_pl4, %seq_has_requests : i1
    %seq_do_vw = scalar.andi %seq_has_vl4, %seq_has_wl4 : i1
    %seq_pm1_requests = scf.if %seq_do_pm1 -> (i32) {
      %seq_s0 = func.call @sequence(%seq_pm1, %seq_requests) : (i32, i32) -> (i32)
      scf.yield %seq_s0 : i32
    } else {
      scf.yield %seq_zero : i32
    }
    %seq_pl4_requests = scf.if %seq_do_pl4 -> (i32) {
      %seq_s1 = func.call @sequence(%seq_pl4, %seq_requests) : (i32, i32) -> (i32)
      scf.yield %seq_s1 : i32
    } else {
      scf.yield %seq_zero : i32
    }
    %seq_vl4_wl4 = scf.if %seq_do_vw -> (i32) {
      %seq_s2 = func.call @sequence(%seq_vl4, %seq_wl4) : (i32, i32) -> (i32)
      scf.yield %seq_s2 : i32
    } else {
      scf.yield %seq_zero : i32
    }
    view.store %seq_pm1_requests, %seq_words[31] : i32, view<34xi32>
    view.store %seq_pl4_requests, %seq_words[32] : i32, view<34xi32>
    view.store %seq_vl4_wl4, %seq_words[33] : i32, view<34xi32>
  }
"""

TARGET_ARGS = (
    "%committed: ptr<@HalBuffer>, %results: ptr<@HalBuffer>) -> (i64)")
TARGET_ARGS_SEQ = (
    "%committed: ptr<@HalBuffer>, %results: ptr<@HalBuffer>, %prop_seq: i32, "
    "%verify_seq: i32, %carry: ptr<@HalBuffer>, %draft_cache: ptr<@HalBuffer>, "
    "%draft_origins: ptr<@HalBuffer>) -> (i64)")
TARGET_DECL_HEAD = (
    "template.decl @qwen38.epoch.target(%control_state: buffer, %verify: i1, "
    "%has_verifies: i1, %mixed: i1, %target_stage: i32, %verify_stage: i32, "
    "%residual: ptr<@HalBuffer>, %metadata: ptr<@HalBuffer>, %origins: ptr<@HalBuffer>, "
    "%state: ptr<@HalBuffer>, %tokens: ptr<@HalBuffer>, %outputs: ptr<@HalBuffer>, ")
TARGET_DEF_HEAD = TARGET_DECL_HEAD.replace(
    "template.decl @qwen38.epoch.target(",
    "template.def<@qwen38.epoch.target> @flash_next_ple_dispatch(")
P = "ptr<@HalBuffer>"

EPOCH_PROPOSAL = (
    "  scf.if %propose {\n"
    "    %proposal = func.call @execute_6(%draft_stage, %metadata, %tokens, %draft_origins, "
    "%draft_cache, %carry, %results) : (i32, " + ", ".join([P] * 6) + ") -> (i64)\n"
    "  }\n"
    "  %has_verifies = scalar.cmpi ne, %verifies, %c0 : i32\n")

EPOCH_PROPOSAL_SEQ = (
    "  // Stage sequences (prepare.loom provider bytes 124..135) replace the\n"
    "  // proposal + PLE requests and verify + catch-up execute pairs when the\n"
    "  // separate stages would be exactly their elements.\n"
    "  %has_verifies = scalar.cmpi ne, %verifies, %c0 : i32\n"
    "  %seq_packet, %seq_provider = func.call @qwen38.control_context(%control_state) : "
    "(buffer) -> (i64, offset)\n"
    "  %seq_words = buffer.view %control_state[%seq_provider] : buffer -> view<34xi32>\n"
    "  %seq_vl4 = view.load %seq_words[24] : view<34xi32> -> i32\n"
    "  %seq_pm1 = view.load %seq_words[25] : view<34xi32> -> i32\n"
    "  %seq_pl4 = view.load %seq_words[26] : view<34xi32> -> i32\n"
    "  %seq_wl4 = view.load %seq_words[27] : view<34xi32> -> i32\n"
    "  %seq_pm1_requests = view.load %seq_words[31] : view<34xi32> -> i32\n"
    "  %seq_pl4_requests = view.load %seq_words[32] : view<34xi32> -> i32\n"
    "  %seq_vl4_wl4 = view.load %seq_words[33] : view<34xi32> -> i32\n"
    "  %seq_true = scalar.constant true : i1\n"
    "  %seq_ordinary = scalar.xori %mixed, %seq_true : i1\n"
    "  %seq_is_pm1 = scalar.cmpi eq, %draft_stage, %seq_pm1 : i32\n"
    "  %seq_is_pl4 = scalar.cmpi eq, %draft_stage, %seq_pl4 : i32\n"
    "  %seq_pl4_pick = scf.select %seq_is_pl4, %seq_pl4_requests, %c0 : i32\n"
    "  %seq_prop_pick = scf.select %seq_is_pm1, %seq_pm1_requests, %seq_pl4_pick : i32\n"
    "  %seq_prop_live = scalar.andi %propose, %seq_ordinary : i1\n"
    "  %prop_seq = scf.select %seq_prop_live, %seq_prop_pick, %c0 : i32\n"
    "  %seq_is_vl4 = scalar.cmpi eq, %verify_stage, %seq_vl4 : i32\n"
    "  %seq_is_wl4 = scalar.cmpi eq, %warm_stage, %seq_wl4 : i32\n"
    "  %seq_vw_0 = scalar.andi %verify, %has_verifies : i1\n"
    "  %seq_vw_1 = scalar.andi %seq_vw_0, %seq_is_vl4 : i1\n"
    "  %seq_vw_2 = scalar.andi %seq_vw_1, %seq_is_wl4 : i1\n"
    "  %verify_seq = scf.select %seq_vw_2, %seq_vl4_wl4, %c0 : i32\n"
    "  %seq_prop_merged = scalar.cmpi ne, %prop_seq, %c0 : i32\n"
    "  %seq_prop_separate = scalar.xori %seq_prop_merged, %seq_true : i1\n"
    "  %propose_alone = scalar.andi %propose, %seq_prop_separate : i1\n"
    "  scf.if %propose_alone {\n"
    "    %proposal = func.call @execute_6(%draft_stage, %metadata, %tokens, %draft_origins, "
    "%draft_cache, %carry, %results) : (i32, " + ", ".join([P] * 6) + ") -> (i64)\n"
    "  }\n")

EPOCH_APPLY_ARGS = (
    "%outputs, %committed, %results) : (buffer, i1, i1, i1, i32, i32, "
    + ", ".join([P] * 8) + ") -> (i64)\n")
EPOCH_APPLY_ARGS_SEQ = (
    "%outputs, %committed, %results, %prop_seq, %verify_seq, %carry, %draft_cache, "
    "%draft_origins) : (buffer, i1, i1, i1, i32, i32, " + ", ".join([P] * 8)
    + ", i32, i32, " + ", ".join([P] * 3) + ") -> (i64)\n")

EPOCH_WARM = "  %draft_enabled = scalar.cmpi ne, %warm_stage, %c0 : i32\n"
EPOCH_WARM_SEQ = (
    "  // A verify + catch-up sequence already ran the catch-up.\n"
    "  %draft_listed = scalar.cmpi ne, %warm_stage, %c0 : i32\n"
    "  %seq_warm_merged = scalar.cmpi ne, %verify_seq, %c0 : i32\n"
    "  %seq_warm_separate = scalar.xori %seq_warm_merged, %seq_true : i1\n"
    "  %draft_enabled = scalar.andi %draft_listed, %seq_warm_separate : i1\n")

FEEDBACK_BYTES_DECL = "func.decl @qwen38_feedback_tagged_bytes(%capacity: index) -> (offset)\n"
CONTROL_CONTEXT_DECL = "func.decl @qwen38.control_context(%state: buffer) -> (i64, offset)\n"

EXECUTE_7_DECL = (
    'func.decl import("runner") @execute_7(%stage: i32, '
    + ", ".join(f"%b{i}: {P}" for i in range(7)) + ") -> (i64)\n")


def execute_decl(count):
    return ('func.decl import("runner") @execute_%d(%%stage: i32, ' % count
            + ", ".join(f"%b{i}: {P}" for i in range(count)) + ") -> (i64)\n")


REQUESTS_CALL = (
    "  %produced_work = func.call @execute_6(%request_stage, %residual, %metadata, %origins, "
    "%state, %tokens, %request_pointer) : (i32, " + ", ".join([P] * 6) + ") -> (i64)\n")
REQUESTS_CALL_SEQ = (
    "  // A proposal + PLE requests sequence runs the proposal first.\n"
    "  %seq_requests_merged = scalar.cmpi ne, %prop_seq, %c0_i32_prefix : i32\n"
    "  %produced_work = scf.if %seq_requests_merged -> (i64) {\n"
    "    %seq_pr = func.call @execute_12(%prop_seq, %metadata, %tokens, %draft_origins, "
    "%draft_cache, %carry, %results, %residual, %metadata, %origins, %state, %tokens, "
    "%request_pointer) : (i32, " + ", ".join([P] * 12) + ") -> (i64)\n"
    "    scf.yield %seq_pr : i64\n"
    "  } else {\n"
    "    %seq_r = func.call @execute_6(%request_stage, %residual, %metadata, %origins, "
    "%state, %tokens, %request_pointer) : (i32, " + ", ".join([P] * 6) + ") -> (i64)\n"
    "    scf.yield %seq_r : i64\n"
    "  }\n")

VERIFY_CALL = (
    "      %done = func.call @execute_7(%verify_stage, %residual, %metadata, %origins, "
    "%state, %tokens, %committed, %results) : (i32, " + ", ".join([P] * 7) + ") -> (i64)\n")
VERIFY_CALL_SEQ = (
    "      // A verify + catch-up sequence runs the catch-up after the verify.\n"
    "      %seq_verify_merged = scalar.cmpi ne, %verify_seq, %c0_i32 : i32\n"
    "      %done = scf.if %seq_verify_merged -> (i64) {\n"
    "        %seq_vw = func.call @execute_13(%verify_seq, %residual, %metadata, %origins, "
    "%state, %tokens, %committed, %results, %residual, %committed, %draft_origins, "
    "%draft_cache, %carry, %tokens) : (i32, " + ", ".join([P] * 13) + ") -> (i64)\n"
    "        scf.yield %seq_vw : i64\n"
    "      } else {\n"
    "        %seq_v = func.call @execute_7(%verify_stage, %residual, %metadata, %origins, "
    "%state, %tokens, %committed, %results) : (i32, " + ", ".join([P] * 7) + ") -> (i64)\n"
    "        scf.yield %seq_v : i64\n"
    "      }\n")


def stage_seq_edits():
    return {
        "prepare.loom": [
            (STAGE_DECL, STAGE_DECL + "\n"
             'func.decl import("prepare") @sequence(%first: i32, %second: i32) -> (i32)\n', 1),
            ("  %provider_bytes = index.constant 124 : offset\n",
             "  // Stage sequence handles (124..135, metal_stage_seq.py).\n"
             "  %provider_bytes = index.constant 136 : offset\n", 1),
            (PLE_PREPARE_CALL, PLE_PREPARE_CALL + PREPARE_SEQUENCES, 1),
        ],
        "shared/program/text/qwen3_8/epoch.loom": [
            (FEEDBACK_BYTES_DECL, FEEDBACK_BYTES_DECL + "\n" + CONTROL_CONTEXT_DECL, 1),
            (TARGET_DECL_HEAD + TARGET_ARGS, TARGET_DECL_HEAD + TARGET_ARGS_SEQ, 1),
            (EPOCH_PROPOSAL, EPOCH_PROPOSAL_SEQ, 1),
            (EPOCH_APPLY_ARGS, EPOCH_APPLY_ARGS_SEQ, 1),
            (EPOCH_WARM, EPOCH_WARM_SEQ, 1),
        ],
        "shared/program/text/qwen3_8/epoch_target.loom": [
            (TARGET_DECL_HEAD + TARGET_ARGS, TARGET_DECL_HEAD + TARGET_ARGS_SEQ, 1),
        ],
        "ple_control.loom": [
            (EXECUTE_7_DECL, EXECUTE_7_DECL + "\n" + execute_decl(12) + "\n" + execute_decl(13), 1),
            (TARGET_DECL_HEAD + TARGET_ARGS, TARGET_DECL_HEAD + TARGET_ARGS_SEQ, 1),
            (TARGET_DEF_HEAD + TARGET_ARGS, TARGET_DEF_HEAD + TARGET_ARGS_SEQ, 1),
            (REQUESTS_CALL, REQUESTS_CALL_SEQ, 1),
            (VERIFY_CALL, VERIFY_CALL_SEQ, 1),
        ],
    }
