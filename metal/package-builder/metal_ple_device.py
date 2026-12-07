"""Device-resident PLE table (make_pkg_metal.py --metal-ple-device, opt-in,
not device-validated yet).

The shipped finite-PLE path keeps per_layer_token_embd.weight (128 x
160003584 IQ4_NL, 72-byte rows, 11,520,258,048 bytes) in the checkpoint file:
each epoch the PLE requests stage publishes a u64 count and linear transfer
records (@flash_next_ple_cache_begin / @flash_next_ple_cache_plan), the host
reads the missed rows into the cache payload with read_indirect, and the
verify / target suffix joins that host read. On a unified-memory Apple GPU the
table fits in device memory, so this flag binds it as a checkpoint parameter
root of the requests stage (the same command.parameter the shipped resident
lookup dispatch/ple_lookup.loom uses) and appends
@flash_next_ple_cache_gather (metal_variants/kernel/ple_cache_gather.loom),
which copies, for every record below the count, record length bytes from
table[source] to payload[destination]: the bytes and offsets read_indirect
would have written. Cache tags, publication and every consumer are unchanged.

Edits:
- ple_epoch.loom: @flash_next_ple_requests gains a leading %parameters root
  and launches the gather after the plan. Parameter roots are fixed bindings,
  so execute_6 / the stage-sequence binding lists are unchanged.
- ple_prepare.loom: the requests stages declare one target root (model
  source, weights.loom policy). The text serve gives a root whose keys no
  earlier root places its own storage (one 11.5 GB slab, loaded once at
  preparation).
- ple_control.loom: no parameters.file, read_indirect, fence or join.

--metal-ple-device-unsplit (needs --metal-ple-device) also declares the
verify_le4 / verify_m16 buckets with flash_next_verify_stream instead of
flash_next_verify_prefix + flash_next_verify_suffix, so the layer-0 verify
prefix that overlapped the host read is no longer a separate execute.
verify.loom documents the suffix as 0-ULP identical to verify_stream.
"""

# Linked after cohort.loom like the other kernel variants; the file uses no
# encoding.layout views.
PLE_DEVICE_VARIANT_FILES = {
    "kernel/ple_cache_gather.loom": "shared/motif/cache/cohort.loom",
}

PLAN_DECL = (
    "kernel.decl @flash_next_ple_cache_plan() launch(%header: buffer, %row_ids: buffer, "
    "%directory: buffer, %mapping: buffer, %transfers: buffer)\n")
GATHER_DECL = (
    "kernel.decl @flash_next_ple_cache_gather() launch(%cache: buffer, %transfers: buffer, "
    "%table: buffer)\n")
TABLE_TYPE = "view<11520258048xi8>"

REQUESTS_HEAD = (
    "command.def public @flash_next_ple_requests() launch(%residual: buffer, %epoch: buffer, "
    "%rows: buffer, %state: buffer, %tokens: buffer, %transfers: buffer) {\n")
REQUESTS_HEAD_DEVICE = (
    "command.def public @flash_next_ple_requests() launch(%parameters: buffer, %residual: buffer, "
    "%epoch: buffer, %rows: buffer, %state: buffer, %tokens: buffer, %transfers: buffer) {\n"
    f'  %table = command.parameter %parameters, "per_layer_token_embd.weight" : {TABLE_TYPE}\n')

PLAN_LAUNCH = (
    "  kernel.launch @flash_next_ple_cache_plan(%residual, %ids, %residual, %residual, %transfers) "
    ": (buffer, buffer, buffer, buffer, buffer)\n")
GATHER_LAUNCH = (
    "  // Fill the planned cache rows from the resident table.\n"
    "  kernel.launch @flash_next_ple_cache_gather(%residual, %transfers, %table) "
    f": (buffer, buffer, {TABLE_TYPE})\n")

REQUESTS_DECLARE = (
    "  %requests = func.call @declare_stage(%requests_root, %tokens, %spans, %context, %pool, "
    "%model_source, %c0_i32, %c0_i32, %c0_i32, %c0_i64, %packet_capacity, %mixed)")
REQUESTS_DECLARE_DEVICE = REQUESTS_DECLARE.replace(
    "%c0_i32, %c0_i32, %c0_i32, %c0_i64", "%c0_i32, %c0_i32, %c1_i32, %c0_i64")

FILE_READ = """\
  %produced = func.call @fence(%produced_work) : (i64) -> (ref<@HalFence>)
  %wait = ref.borrow %produced : ref<@HalFence> -> ptr<@HalFence>
  %key = buffer.constant utf8("per_layer_token_embd.weight") : buffer
  %file, %file_offset, %file_length = func.call @file(%source, %key) : (i32, buffer) -> (ref<@HalFile>, i64, i64)
  %file_pointer = ref.borrow %file : ref<@HalFile> -> ptr<@HalFile>
  %files = view.alloca<private> : view<1xptr<@HalFile>>
  %file_windows = view.alloca<private> : view<2xi64>
  %buffers = view.alloca<private> : view<1xptr<@HalBuffer>>
  %buffer_windows = view.alloca<private> : view<2xi64>
  view.store %file_pointer, %files[0] : ptr<@HalFile>, view<1xptr<@HalFile>>
  view.store %file_offset, %file_windows[0] : i64, view<2xi64>
  view.store %file_length, %file_windows[1] : i64, view<2xi64>
  view.store %residual, %buffers[0] : ptr<@HalBuffer>, view<1xptr<@HalBuffer>>
  view.store %payload_offset, %buffer_windows[0] : i64, view<2xi64>
  view.store %payload_length, %buffer_windows[1] : i64, view<2xi64>
  %request_extent, %records_origin = func.call pure @flash_next_ple_request_layout(%packet) : (index) -> (offset, offset)
  %records_extent = index.sub %request_extent, %records_origin : offset
  %records_offset = index.cast %records_origin : offset to i64
  %records_length = index.cast %records_extent : offset to i64
  %ready = func.call @read_indirect(%files, %file_windows, %buffers, %buffer_windows, %wait, %request_pointer, %records_offset, %records_length, %request_pointer, %c0_i64) : (view<1xptr<@HalFile>>, view<2xi64>, view<1xptr<@HalBuffer>>, view<2xi64>, ptr<@HalFence>, ptr<@HalBuffer>, i64, i64, ptr<@HalBuffer>, i64) -> (ref<@HalFence>)
  ref.release %produced : ref<@HalFence>
  ref.release %file : ref<@HalFile>
  ref.release %requests : ref<@HalBuffer>
  %ready_pointer = ref.borrow %ready : ref<@HalFence> -> ptr<@HalFence>
"""
FILE_READ_DEVICE = (
    "  // The requests stage filled the cache from the resident table (no file read).\n"
    "  ref.release %requests : ref<@HalBuffer>\n")

JOIN_VERIFY = "      func.call @join(%ready_pointer) : (ptr<@HalFence>)\n"
JOIN_DIRECT = "    func.call @join(%ready_pointer) : (ptr<@HalFence>)\n"
READY_RELEASE = "  ref.release %ready : ref<@HalFence>\n"

SPLIT_VL4 = "      %can_split_vl4 = scalar.cmpi ule, %vl4_cap_lim, %c256_cap : i64\n"
SPLIT_VM16 = "      %can_split_vm16 = scalar.cmpi ule, %vm16_cap, %c256_cap : i64\n"


def ple_device_variant(unsplit=False):
    edits = {
        "ple_epoch.loom": [
            (PLAN_DECL, PLAN_DECL + "\n" + GATHER_DECL, 1),
            (REQUESTS_HEAD, REQUESTS_HEAD_DEVICE, 1),
            (PLAN_LAUNCH, PLAN_LAUNCH + GATHER_LAUNCH, 1),
        ],
        "ple_prepare.loom": [
            (REQUESTS_DECLARE, REQUESTS_DECLARE_DEVICE, 1),
        ],
        "ple_control.loom": [
            (FILE_READ, FILE_READ_DEVICE, 1),
            (JOIN_VERIFY, "", 2),
            (JOIN_DIRECT, "", 1),
            (READY_RELEASE, "", 1),
        ],
    }
    if unsplit:
        edits["prepare.loom"] = [
            (SPLIT_VL4, "      // Layer-0 prefix split off (--metal-ple-device-unsplit).\n"
                        "      %can_split_vl4 = scalar.constant false : i1\n", 1),
            (SPLIT_VM16, "      %can_split_vm16 = scalar.constant false : i1\n", 1),
        ]
    return dict(PLE_DEVICE_VARIANT_FILES), edits


PLE_DEVICE_FLAGS = {"--metal-ple-device", "--metal-ple-device-unsplit"}
