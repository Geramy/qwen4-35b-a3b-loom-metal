"""Reroutes of the decode and MTP launch sites that still run matrix-shaped
kernels at one to four rows to the row kernels the package already links
(make_pkg_metal.py, opt-in, not device-validated yet). No new kernels.

--metal-mtp-propose-dp3 records the draft stage of 2 to 4 streams with dot_packet 3
--metal-mtp-warm-dp3   records the four-row MTP warm stage with dot_packet 3
                       instead of 1 (prepare.loom), so its hyper-connection,
                       indexer and K/V projections take the launch sites of
                       the four-row verify stage.
--metal-draft-route    @route_project at dot_packet 2/3 launches
                       @route_project_single (the target layers' router) in
                       place of @q4_route_c8_le4.
--metal-head-up-bfly   the output hyper-connection mix at dot_packet 2/3
                       launches @hc_up_bfly4f_le15 in place of @hc_up_mix, for
                       the target head and the draft head. One kernel for both
                       stages, so a row does not depend on the live row count.

--metal-mtp-warm-dp3 reaches only the MTP cache. --metal-draft-route reaches
draft proposals and also layer 39 of plain decode (@flash_next_ple_suffix takes
last_layer.loom's route), where it selects the router the MTP verify stage
already uses. --metal-head-up-bfly feeds the target logits in both modes.
"""

FLAGS = ("--metal-mtp-warm-dp3", "--metal-mtp-propose-dp3", "--metal-draft-route", "--metal-head-up-bfly")

WARM = "        func.call @config_i64(%wl4_stage, %sv_key, %c1_i64) : (i32, buffer, i64)\n"

ROUTE = "kernel.launch @q4_route_c8_le4["

UP_DECL = ("kernel.decl @hc_up_mix(%neural_enabled: i1, %row_capacity: index) launch(%capacity_argument: index, "
           "%span: buffer, %normalized: buffer, %lowrank: buffer, %weight: buffer, %mixed: buffer)\n")
BFLY_DECL = ("\nkernel.decl @hc_up_bfly4f_le15(%active_rows: index) launch(%span_arg: buffer, %normalized_arg: buffer, "
             "%lowrank_arg: buffer, %weight_arg: buffer, %mixed_arg: buffer)\n")
UP = ("  kernel.launch @hc_up_mix[%enabled, %live_rows](%rows, %epoch, %normalized, %lowrank, %up, %hidden) : "
      "[i1, index](index, buffer, buffer, buffer, view<2228224xi8>, buffer)\n")
UP_NEW = """  %dp_hm = config.get @flash_next.dot_packet : index
  %c2_hm = index.constant 2 : index
  %c3_hm = index.constant 3 : index
  %is_dp2_hm = index.cmp eq, %dp_hm, %c2_hm : index
  %is_dp3_hm = index.cmp eq, %dp_hm, %c3_hm : index
  %small_hm = scalar.ori %is_dp2_hm, %is_dp3_hm : i1
  scf.if %small_hm {
    kernel.launch @hc_up_bfly4f_le15[%live_rows](%epoch, %normalized, %lowrank, %up, %hidden) : [index](buffer, buffer, buffer, view<2228224xi8>, buffer)
  } else {
""" + "  " + UP + "  }\n"


PROPOSE = "func.call @config_i64(%pl4_s, %sv_key, %c1_i64)"


def decode_port_variant(flags):
    edits = {}
    if "--metal-mtp-warm-dp3" in flags:
        edits["prepare.loom"] = [(WARM, WARM.replace("%c1_i64", "%c3_dot"), 1)]
    if "--metal-mtp-propose-dp3" in flags:
        edits.setdefault("prepare.loom", []).append((PROPOSE, PROPOSE.replace("%c1_i64", "%c3_dot"), 1))
    if "--metal-draft-route" in flags:
        edits["dispatch/routing.loom"] = [(ROUTE, "kernel.launch @route_project_single[", 1)]
    if "--metal-head-up-bfly" in flags:
        edits["head.loom"] = [(UP_DECL, UP_DECL + BFLY_DECL, 1), (UP, UP_NEW, 1)]
    return edits
