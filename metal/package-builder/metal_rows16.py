"""Row-dot decode packets of up to sixteen rows (make_pkg_metal.py
--metal-rows16, opt-in, needs --metal-dec-tops, not device-validated yet).

The dot_packet 3 launches already serve any live row count up to 16: the dense
Q8_0 and QKV+Z tensor operations hold 16 token columns, the GDN counters 16
spans, and the other row kernels loop over the live rows. Only the dispatch
stops at four. No kernel, barrier or launch order changes:

prepare.loom      plain packets of 2..16 rows select the dot_packet 3 recording
                  (was 2..4); verify packets of 5..16 rows select the 16-span
                  verify recording (was exactly 16), recorded with dot_packet 3
                  (was 4). One-row packets and verify packets of up to four
                  rows keep their recordings.
epoch.loom,       row and span bounds of dot_packet 3 recordings, 4 -> 16.
last_layer.loom
q8_projection     dot_packet 3 launches the dense provider for every live row.
                  Its grid was zero above four rows and no other kernel is
                  recorded there, so selection must not widen without this.
head.loom         one vocabulary kernel for every dot_packet 3 row count.
qsa_split_attention  one partial kernel for every dot_packet 3 row count.

A row therefore runs the kernels of a 2..4-row packet whatever the other rows.
"""

FLAGS = {"--metal-rows16"}

DENSE = "kernel.launch @dtq8_m32s16u1[%r_le5, %outputs]"
DOT_OK = "    %dot_rows_ok = index.cmp ule, %live_rows, %c4_dot : index\n"
SKIP0 = "  %skip0 = scalar.ori %is_gen_pkt, %is_single_pkt : i1\n"
TOK16 = "  %tok_eq16 = scalar.cmpi eq, %token_count, %c16_i32 : i32\n"
ORD16 = "  %ord_m16 = scalar.andi %ordinary, %tok_eq16 : i1\n"

ROWS16_EDITS = {
    "prepare.loom": [
        ("  %c4_plain4 = scalar.constant 4 : i32\n", "  %c4_plain4 = scalar.constant 16 : i32\n", 1),
        ("      %c4_plain4 = scalar.constant 4 : i64\n", "      %c4_plain4 = scalar.constant 16 : i64\n", 1),
        (TOK16, TOK16.replace("cmpi eq,", "cmpi ule,"), 1),
        (ORD16, ORD16.replace("%ord_m16 =", "%ord_le16 =")
         + "  %ord_m16 = scalar.andi %ord_le16, %nonzero_tokens : i1\n", 1),
        ("      %c4_dot = scalar.constant 4 : i64\n", "      %c4_dot = scalar.constant 3 : i64\n", 1),
    ],
    "epoch.loom": [
        ("range(%live_workload_count, 0, 4)", "range(%live_workload_count, 0, 16)", 1),
        ("range(%live_span_count, 0, 4)", "range(%live_span_count, 0, 16)", 1),
    ],
    "last_layer.loom": [
        ("range(%live_packet_count, 0, 4)", "range(%live_packet_count, 0, 16)", 1),
        ("range(%live_compact_count, 0, 4)", "range(%live_compact_count, 0, 16)", 1),
    ],
    "kernel/q8_projection.loom": [(DENSE, DENSE.replace("%r_le5", "%dot_count"), 2)],
    "head.loom": [
        (DOT_OK,
         "    %c3_r16 = index.constant 3 : index\n"
         "    %is_dp3_r16 = index.cmp eq, %dp_h, %c3_r16 : index\n"
         "    %dot_limit = scf.select %is_dp3_r16, %c16_h, %c4_dot : index\n"
         + DOT_OK.replace("%c4_dot", "%dot_limit"), 1),
    ],
    "dispatch/qsa_split_attention.loom": [
        (SKIP0,
         "  %c3_r16 = index.constant 3 : index\n"
         "  %is_dp3_r16 = index.cmp eq, %dot_pkt, %c3_r16 : index\n"
         "  %skip_r16 = scalar.ori %is_gen_pkt, %is_single_pkt : i1\n"
         "  %skip0 = scalar.ori %skip_r16, %is_dp3_r16 : i1\n", 1),
    ],
}
