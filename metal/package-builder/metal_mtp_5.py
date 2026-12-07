"""Drafting with up to five streams (bd-28z.8.23.7), make_pkg_metal.py flag
(opt-in, needs --metal-rows16 and --metal-mtp-propose-dp3):

--mtp-5-streams: draft_stream_limit 5 instead of 3. With more than four streams
  a verified span holds two tokens, one of them drafted, instead of four, so
  the packet stays within the 16 rows of the fast verify stage. The draft stage
  of two to four streams serves up to eight.
"""

WIDTH_DECL = "func.decl @qwen38.speculation_register_width(%state: buffer, %level: index, %width: i32)\n"
WIDTH = "    func.call @qwen38.speculation_register_width(%state, %eight_owners, %anchor_and_one) : (buffer, index, i32)\n"
CAP = "        %pl4_cap = scalar.minui %prop_cap, %c4_cap : i64\n"
SPANS = "  %ord_sle4_0 = scalar.andi %ordinary, %span_le4 : i1\n"

STAGES_DECL = "func.decl @qwen38.speculation_configure(%state: buffer, %ceiling: i32, %capacity: i32)\n"
STAGES = ("@flash_next_phase_stages(%state: buffer, %mixed: i1, %token_count: i32, %span_count: i32) -> "
          "(i32, i32, i32, i32, i32) {\n")

EDITS = {"prepare.loom": [
    (STAGES_DECL, STAGES_DECL + "\nfunc.decl @qwen38.speculation_stages(%state: buffer) -> (i32, i32, i32)\n", 1),
    # The host counts four tokens for a drafting span; the encoded packet holds
    # the chosen width.
    (STAGES, STAGES.replace("%token_count", "%reserved_count") +
     "  %chosen_width, %by_size_proposal, %by_size_verifier = func.call @qwen38.speculation_stages(%state) : "
     "(buffer) -> (i32, i32, i32)\n"
     "  %ordinary_width = scalar.constant 0 : i32\n"
     "  %shortened = scalar.cmpi ne, %chosen_width, %ordinary_width : i32\n"
     "  %width_bound = scalar.muli %span_count, %chosen_width : i32\n"
     "  %short_count = scalar.minui %reserved_count, %width_bound : i32\n"
     "  %token_count = scf.select %shortened, %short_count, %reserved_count : i32\n", 1),
    (WIDTH_DECL, WIDTH_DECL + "\nfunc.decl @qwen38.speculation_register(%state: buffer, %level_value: index, "
     "%width: i32, %proposal: i32, %verifier: i32)\n", 1),
    # A registered pair shortens the target span too. The stages themselves are
    # chosen by packet size (@flash_next_phase_stages), so the handles are unused.
    (WIDTH, "    %by_size = scalar.constant 0 : i32\n"
     "    func.call @qwen38.speculation_register(%state, %eight_owners, %anchor_and_one, %by_size, %by_size) : "
     "(buffer, index, i32, i32, i32)\n", 1),
    (CAP, "        %c8_cap = scalar.constant 8 : i64\n" + CAP.replace("%c4_cap", "%c8_cap"), 1),
    (SPANS, "  %c8_i32 = scalar.constant 8 : i32\n  %span_le8 = scalar.cmpi ule, %span_count, %c8_i32 : i32\n"
     + SPANS.replace("%span_le4", "%span_le8"), 1)]}


def add(variant_edits):
    for rel, edits in EDITS.items():
        variant_edits.setdefault(rel, []).extend(edits)
