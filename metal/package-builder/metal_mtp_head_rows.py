"""Draft head of several streams, one row at a time (bd-28z.8.23.7),
make_pkg_metal.py flag (opt-in):

--metal-mtp-head-rows: with two or more streams the draft head launches
  @flash_next_mtp_compact_head_argmax_rows, which is
  @flash_next_mtp_compact_head_argmax_m1 with a workgroup row per stream, in
  place of @flash_next_mtp_compact_head_argmax_m4. Only drafts can change.
"""

KERNEL = "kernel/mtp_compact_head.loom"
M1 = "@flash_next_mtp_compact_head_argmax_m1"
ROWS = "@flash_next_mtp_compact_head_argmax_rows"
NEXT = "// ---- 4. M>=2 multi-stream"
ARGS = "(%epoch: buffer, %input_arg: buffer, %weight_arg: buffer, %partials_arg: buffer)\n"
DECL = "kernel.decl @flash_next_mtp_compact_head_argmax_m4(%m4_batches: index) launch" + ARGS
CALL = "(%epoch, %hidden, %head, %partials) : [index](buffer, buffer, view<75815424xi8>, buffer)\n"
PAIR = ("    command.concurrent {\n"
        f"      kernel.launch {M1}[%m1_en]{CALL}"
        f"      kernel.launch @flash_next_mtp_compact_head_argmax_m4[%m4_batches]{CALL}"
        "    }\n")


def rows_kernel(text):
    begin = text.index(f"kernel.def target(@mtp_compact_head_wave32) {M1}(")
    body = text[begin:text.index(NEXT)]
    for old, new, count in ((f"{M1}(%m1_en: index)", f"{ROWS}(%live_rows: index)", 1),
                            ("workgroups(%chunks, %m1_en, %c1)", "workgroups(%chunks, %live_rows, %c1)", 1),
                            ("  %live = index.cmp ugt, %count, %c0 : index\n",
                             "  %tok = kernel.workgroup.id<y> : index\n  %live = index.cmp ult, %tok, %count : index\n", 1),
                            ("%x_view[%c0, %b", "%x_view[%tok, %b", 2),
                            ("%out_v[%c0, %chunk,", "%out_v[%tok, %chunk,", 3)):
        assert body.count(old) == count, (old, body.count(old))
        body = body.replace(old, new)
    return "// One row of workgroups per stream; otherwise the kernel above.\n" + body


def add(variant_edits, source):
    text = (source / "program" / KERNEL).read_text()
    variant_edits.setdefault(KERNEL, []).append((NEXT, rows_kernel(text) + NEXT, 1))
    variant_edits.setdefault("head.loom", []).extend([
        (DECL, DECL + f"\nkernel.decl {ROWS}(%live_rows: index) launch{ARGS}", 1),
        (PAIR, f"    kernel.launch {ROWS}[%live_rows]{CALL}", 1)])
