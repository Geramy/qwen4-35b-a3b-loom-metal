"""A reply that does not depend on the other requests (make_pkg_metal.py
--isolate-requests, needs a loom-serve with prompt_batch_limit).

Kernels that serve different packet sizes round differently, so a packet's size
must not depend on other requests or must not matter:

model.json        prompt_batch_limit 1: a prompt is read alone, never beside
                  another prompt or a decoding request.
ple_prepare.loom, without drafting, layer zero runs as a prefix of its own. The
ple_control.loom  one-row stage had a row-kernel (dot_packet 2) prefix, while the
                  2..16-row stage used the general, prefill one. Record a
                  dot_packet 3 prefix and pair it with the 2..16-row stage.

The new prefix's handle goes in word 5 of the speculative buckets (provider
byte 116), which only drafting deployments fill; word 0 already holds the
2..16-row stage there (metal_m1_dot.py, STEP_PLAIN_LE4).
"""

FLAG = "--isolate-requests"

STORE = "  view.store %single_prefix, %provider[7] : i32, view<8xi32>\n"
SELECT = "  %base_prefix = scf.select %one_row, %single_prefix, %layout_prefix : i32\n"

EDITS = {
    "ple_prepare.loom": [
        (STORE, STORE
         + "  // The 2..16-row suffix pairs with a layer-zero prefix of the same kernels.\n"
         "  scf.if %direct {\n"
         "    %pp_roots = scalar.constant 1 : i32\n"
         "    %pp_limit = scalar.constant 16 : i64\n"
         "    %pp_spans = scalar.minui %spans, %pp_limit : i64\n"
         "    %pp_root = buffer.constant utf8(\"flash_next_ple_prefix\") : buffer\n"
         "    %pp_stage = func.call @declare_stage(%pp_root, %tokens, %pp_spans, %context, %pool, %model_source, %c0_i32, "
         "%c0_i32, %pp_roots, %c0_i64, %packet_capacity, %c0_i64) : (buffer, i64, i64, i64, i64, i32, i32, i32, i32, i64, "
         "i64, i64) -> (i32)\n"
         "    %pp_key = buffer.constant utf8(\"flash_next.dot_packet\") : buffer\n"
         "    %pp_dot = scalar.constant 3 : i64\n"
         "    func.call @config_i64(%pp_stage, %pp_key, %pp_dot) : (i32, buffer, i64)\n"
         "    %pp_offset = index.constant 116 : offset\n"
         "    %pp_origin = index.add %provider_origin, %pp_offset : offset\n"
         "    %pp_words = buffer.view %state[%pp_origin] : buffer -> view<1xi32>\n"
         "    view.store %pp_stage, %pp_words[0] : i32, view<1xi32>\n"
         "  }\n", 1),
    ],
    "ple_control.loom": [
        (SELECT,
         SELECT.replace("%base_prefix", "%row_prefix")
         + "  // Provider bytes 96 and 116: the 2..16-row suffix and its prefix.\n"
         "  %plain_offset = index.constant 96 : offset\n"
         "  %plain_origin = index.add %provider_origin, %plain_offset : offset\n"
         "  %plain_words = buffer.view %control_state[%plain_origin] : buffer -> view<7xi32>\n"
         "  %plain_target = view.load %plain_words[0] : view<7xi32> -> i32\n"
         "  %plain_prefix = view.load %plain_words[5] : view<7xi32> -> i32\n"
         "  %plain_recorded = scalar.cmpi ne, %plain_prefix, %c0_i32_prefix : i32\n"
         "  %plain_selected = scalar.cmpi eq, %target_stage, %plain_target : i32\n"
         "  %use_plain_prefix = scalar.andi %plain_recorded, %plain_selected : i1\n"
         "  %base_prefix = scf.select %use_plain_prefix, %plain_prefix, %row_prefix : i32\n", 1),
    ],
}


def add(variant_edits):
    for rel, rel_edits in EDITS.items():
        variant_edits.setdefault(rel, []).extend(rel_edits)


def presets(model):
    for preset in model["presets"].values():
        if "prefill_capacity" in preset.get("execution", {}):
            preset["execution"]["prompt_batch_limit"] = 1
