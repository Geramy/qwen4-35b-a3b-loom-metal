"""Metal tensor-op body for the sparse QSA prefill attention
@qsa_attention_prefill (kernel/qsa_split_attention.loom).

Same seam as metal_fused_tensor_ops.py: the kernel's launch region becomes one
template.apply of a body family, and the original launch region, verbatim,
becomes that family's default provider (@qsa_attention_prefill_wave32). The
variant library kernel/qsa_attention_prefill_tensor_ops.loom adds a
priority(40) provider that requires the 32x32x32 BF16 and F16 tensor
operations, so apple9 (and any target without them) keeps the shipped body.
The grid, 128 threads and arguments are unchanged; the provider tiles eight
query tokens x four query heads per workgroup over the union of their
selected blocks (see the variant file's header).

Used by make_pkg_metal.py --metal-attn-tensor-ops (off by default until the
provider passes end-to-end validation).
"""

LAUNCH = (
    "} launch(%key_origin: offset, %value_origin: offset, %epoch: buffer, %mapping: buffer, "
    "%rows: buffer, %queries: buffer, %gates: buffer, %arena: buffer, %selected: buffer, "
    "%output: buffer) {\n")
PARAMS = LAUNCH[len("} launch("):-len(") {\n")]
ARGS = ("%key_origin, %value_origin, %epoch, %mapping, %rows, %queries, %gates, %arena, "
        "%selected, %output")
TYPES = "(offset, offset, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)"
TAIL = ("    }\n  }\n  kernel.return\n}\n\n\n"
        "kernel.def target(@qsa_split_wave32) @qsa_attention_partial(")


def body_seam(launch, family, default, params, args, types):
    return (
        launch
        + f"  template.apply<@{family}>({args}) : {types}\n"
        + "  kernel.return\n"
        + "}\n\n"
        + f"template.decl @{family}({params})\n\n"
        + f"template.def<@{family}> device @{default}({params}) {{\n")


# relative to program/ -> library it follows in every program that lists it
ATTN_VARIANT_FILES = {
    "kernel/qsa_attention_prefill_tensor_ops.loom": "kernel/qsa_split_attention.loom",
}

# file (relative to program/) -> [(old, new, expected_count)] over the whole file.
# The tail edit comes first: it is anchored on text the launch edit leaves alone.
ATTN_VARIANT_EDITS = {
    "kernel/qsa_split_attention.loom": [
        (TAIL, TAIL.replace("  kernel.return\n", "  template.return\n"), 1),
        (LAUNCH,
         body_seam(LAUNCH, "flash_next.qsa_attention_prefill_body",
                   "qsa_attention_prefill_wave32", PARAMS, ARGS, TYPES), 1),
    ],
}
