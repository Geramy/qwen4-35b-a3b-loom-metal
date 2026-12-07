"""Chunked gated-delta prefill recurrence with two workgroup barriers per chunk and
every matrix product on the neural accelerators (make_pkg_metal.py
--metal-gdn-chunked-2b*, opt-in, apple10 only, needs --metal-gdn-chunked-tf32, not
device-validated yet; bd-28z.8.23.8).

metal_variants/gen_gdn_chunk_2b.py writes the kernels and documents phases, hazards,
data reuse and arithmetic. The launch contract is @gdn_recur_window_ck16t's.
  --metal-gdn-chunked-2b     @gdn_recur_window_ck16b at the two wide prefill sites
  --metal-gdn-chunked-2b-b2  the same with the device loads issued later
  --metal-gdn-chunked-2b-p3  the same with the device loads issued earlier
  --metal-gdn-chunked-2b-all (with one of the above) also at the non-wide window site
      of dispatch/gdn.loom, which several prompts prefilled together use, for packets
      that average at least 32 tokens a span; shorter ones keep @gdn_recur_window_r1w8,
      whose cost follows the token count and not the 16-token chunk.
"""

from metal_gdn_chunk import WIDE_SITES
from metal_gdn_prefill import GDN_RECUR_DECL

KERNELS = {
    "--metal-gdn-chunked-2b": "gdn_recur_window_ck16b",
    "--metal-gdn-chunked-2b-b2": "gdn_recur_window_ck16b_b2",
    "--metal-gdn-chunked-2b-p3": "gdn_recur_window_ck16b_p3",
}
ALL = "--metal-gdn-chunked-2b-all"
FLAGS = {*KERNELS, ALL}
TF32 = "gdn_recur_window_ck16t"

_ARGS = WIDE_SITES["dispatch/gdn.loom"]
_WINDOW = """    %window_spans = scf.select %use_windows, %span_count, %c0 : index
"""
_CHUNK_ARGS = _ARGS.replace("[%span_count]", "[%chunk_spans]")
_WINDOW_ARGS = _ARGS.replace("[%span_count]", "[%window_spans]")


def gdn_chunk_2b_variant(flags):
    (flag,) = [f for f in KERNELS if f in flags]
    name = KERNELS[flag]
    # Linked late (16-bit SSA encoding limit of loom-link), as gdn_chunk_tf32.loom.
    files = {f"kernel/{name.replace('gdn_recur_window_ck16b', 'gdn_chunk_2b')}.loom": "shared/motif/cache/cohort.loom"}
    decl = GDN_RECUR_DECL.replace("@gdn_recur_window(", f"@{TF32}(", 1)
    edits = {
        rel: [(decl, GDN_RECUR_DECL.replace("@gdn_recur_window(", f"@{name}(", 1), 1),
              (f"kernel.launch @{TF32}{args}", f"kernel.launch @{name}{args}", 1)]
        for rel, args in WIDE_SITES.items()
    }
    if ALL in flags:
        site = f"      kernel.launch @gdn_recur_window_r1w8{_WINDOW_ARGS}"
        launch_types = " : [index](buffer, buffer, offset, buffer, buffer, buffer, buffer, view<32xf32>, view<32xf32>, buffer, buffer)\n"
        edits["dispatch/gdn.loom"] += [
            (_WINDOW, """    // Packets that average at least 32 tokens a span take the chunked recurrence.
    %chunk_tokens = index.mul %span_count, %window_threshold : index
    %long_spans = index.cmp uge, %workload_count, %chunk_tokens : index
    %use_chunks = scalar.andi %use_windows, %long_spans : i1
    %chunk_spans = scf.select %use_chunks, %span_count, %c0 : index
    %serial_spans = scf.select %use_chunks, %c0, %span_count : index
    %window_spans = scf.select %use_windows, %serial_spans, %c0 : index
""", 1),
            (site + launch_types,
             f"      kernel.launch @{name}{_CHUNK_ARGS}{launch_types}{site}{launch_types}", 1),
        ]
    return files, edits
