"""Shared expert beside the routed experts in long prompts (bd-28z.8.23.8), make_pkg_metal.py flag
(opt-in):

--metal-ffn-overlap: the wide prefill stage launches the shared expert's gate and
  up in the wave of the routed gates and ups, and its down in the wave of the
  routed downs, not in the waves of the router and of its top-8. Only command
  order changes; results are bitwise equal.
"""

FLAG = "--metal-ffn-overlap"
OVERLAP = "  %overlap = func.call pure @flash_next_shared_overlap() : () -> (i1)\n"


# One arm holds both launches, so that every recording meets the weights in the same order:
# loom places each weight where the first recording did.
BEGIN = OVERLAP + """  command.concurrent {
    command.serial {
      scf.if %overlap {
        command.launch @flash_next_shared_expert_gate_up[%workload_count, %layer](%parameters, %span, %input, %shared_hidden) : [index, index](buffer, buffer, buffer, buffer)
        command.launch @flash_next_shared_expert_down[%workload_count, %layer](%parameters, %span, %shared_hidden, %shared) : [index, index](buffer, buffer, buffer, buffer)
      }
    }
    command.serial {
"""
END = "    }\n  }\n"

# @flash_next_route_cnt only (the same lines of @flash_next_route are indented by two less).
ROUTE_A = "\n      scf.if %overlap {\n        command.concurrent {\n"
ROUTE_B = "\n          scf.if %overlap {\n            command.launch @flash_next_shared_expert_down["
WIDE = ("\n      %wide_r = config.get @flash_next.wide_stage : index\n"
        "      %not_wide_r = index.cmp eq, %wide_r, %c0_r : index\n"
        "      %route_shared = scalar.andi %overlap, %not_wide_r : i1")
DECL = "func.decl pure @flash_next_shared_overlap() -> (i1)\n"


def add(variant_edits):
    variant_edits.setdefault("dispatch/routing.loom", []).extend([
        (DECL, DECL + "config.decl @flash_next.wide_stage : %value: index where [range(%value, 0, 1)]\n", 1),
        (ROUTE_A, WIDE + ROUTE_A.replace("%overlap", "%route_shared"), 1),
        (ROUTE_B, ROUTE_B.replace("%overlap", "%route_shared"), 1)])
    gate = "  scf.if %is_q4_gate {\n"
    end = OVERLAP + "  %c_true = scalar.constant true : i1\n"
    variant_edits.setdefault("dispatch/experts.loom", []).extend([
        (end, END + "  %c_true = scalar.constant true : i1\n", 1),
        (gate, BEGIN + gate, 1)])
