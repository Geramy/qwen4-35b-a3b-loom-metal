"""Writes metal_variants/kernel/gdn_chunk.loom: the prefill gated-delta
recurrence @gdn_recur_window (kernel/gdn_window.loom) evaluated in chunks of
C = 16 tokens (make_pkg_metal.py --metal-gdn-chunked).

usage: python3 gen_gdn_chunk.py [OUT]     (default kernel/gdn_chunk.loom)

Per head (d_k = d_v = 128) the token-serial recurrence
  S = d_t S;  u_t = gate_t (v_t - S k_t);  S += u_t k_t^T;  o_t = S q_t
is unrolled over a chunk with chunk-start state S0, g_t = sum of log d over the
chunk up to t, and G(i, j) = exp(g_i - g_j) (j <= i):
  A  = strict_lower(gate_i (k_i . k_j) G(i, j));   T = (I + A)^-1 diag(gate)
  U  = T (V - diag(e^g) K S0^T)                    [16 x 64 value rows]
  O  = diag(e^g) Q S0^T + lower((q_i . k_j) G(i, j)) U
  S1 = e^g_15 S0 + (diag(e^(g_15 - g)) U)^T K
Same operands, gate and decay math as the shipped body (key/query scales,
softplus, logistic, @flash_next_gdn_decay applied to the log-decay sums);
F32 everywhere, BF16 rounding of the outputs. The summation order differs from
the serial recurrence, so results are close, not bitwise equal (CPU numerics:
tmp/gc1/proto.py). Tokens past the span end in the last chunk are staged as
k = q = v = 0, log d = 0, gate = 0, which leaves U, the state update and the
live outputs unchanged.

Launch contract, arguments, grid (32 heads x 2 value tiles of 64 rows x span
workers), span and publish semantics are @gdn_recur_window's. 256 threads per
workgroup: each of the 8 SIMD groups keeps 8 value rows of the state as sixteen
8x8 F32 simdgroup_matrix fragments in registers for the whole span.

Threadgroup memory 27,968 B: K and Q (normalized F32) 32x128, V 16x64, O 16x64,
A/P (K K^T, Q K^T) 32x16, T 16x16, per-token gates 5x16. Per chunk:
  stage K/Q/V/gates | barrier | issue chunk c+1 global loads (registers);
  gates cumsum (16 threads); K K^T and Q K^T (one 8x8 block per SIMD group)
  | barrier | A and P (one entry per thread) | barrier | T by forward
  substitution (SIMD group 0); S0 K^T and S0 Q^T (all SIMD groups) | barrier |
  U, O (to the O stage), S1 | barrier | O stage -> BF16 output.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "kernel" / "gdn_chunk.loom"
C = 16
KB = 16          # 128 keys / 8
F = "vector<2xf32>"
QKV = "view<[%capacity]x8192xbf16>"
F32CAP = "view<[%capacity]x32xf32>"
FETCH_TYPES = ", ".join(["vector<4xbf16>"] * 2 + ["f32", "f32"] + ["vector<4xbf16>"] * 2 + ["f32", "f32", "vector<4xbf16>", "f32", "f32"])
FETCH_NAMES = ["qa", "ka", "qia", "kia", "qb", "kb_", "qib", "kib", "v4", "al", "be"]

L = []
e = L.append


def fetch(prefix, base, ind):
    """Global loads of the chunk starting at %base into registers."""
    p = ind
    e(f"{p}%{prefix}tA = index.add {base}, %q_tok : index")
    e(f"{p}%{prefix}lA = index.cmp ult, %{prefix}tA, %end : index")
    e(f"{p}%{prefix}sA = scf.select %{prefix}lA, %{prefix}tA, %c0 : index")
    e(f"{p}%{prefix}qa = vector.load %qkv_view[%{prefix}sA, %q_col] : {QKV} -> vector<4xbf16>")
    e(f"{p}%{prefix}ka = vector.load %qkv_view[%{prefix}sA, %k_col] : {QKV} -> vector<4xbf16>")
    e(f"{p}%{prefix}qia = view.load %norm_view[%{prefix}sA, %key_head] : {F32CAP} -> f32")
    e(f"{p}%{prefix}kia = view.load %norm_view[%{prefix}sA, %key_norm_index] : {F32CAP} -> f32")
    e(f"{p}%{prefix}tB = index.add %{prefix}tA, %c8 : index")
    e(f"{p}%{prefix}lB = index.cmp ult, %{prefix}tB, %end : index")
    e(f"{p}%{prefix}sB = scf.select %{prefix}lB, %{prefix}tB, %c0 : index")
    e(f"{p}%{prefix}qb = vector.load %qkv_view[%{prefix}sB, %q_col] : {QKV} -> vector<4xbf16>")
    e(f"{p}%{prefix}kb_ = vector.load %qkv_view[%{prefix}sB, %k_col] : {QKV} -> vector<4xbf16>")
    e(f"{p}%{prefix}qib = view.load %norm_view[%{prefix}sB, %key_head] : {F32CAP} -> f32")
    e(f"{p}%{prefix}kib = view.load %norm_view[%{prefix}sB, %key_norm_index] : {F32CAP} -> f32")
    e(f"{p}%{prefix}tV = index.add {base}, %v_tok : index")
    e(f"{p}%{prefix}lV = index.cmp ult, %{prefix}tV, %end : index")
    e(f"{p}%{prefix}sV = scf.select %{prefix}lV, %{prefix}tV, %c0 : index")
    e(f"{p}%{prefix}v4 = vector.load %qkv_view[%{prefix}sV, %v_col] : {QKV} -> vector<4xbf16>")
    e(f"{p}%{prefix}tG = index.add {base}, %g_tok : index")
    e(f"{p}%{prefix}lG = index.cmp ult, %{prefix}tG, %end : index")
    e(f"{p}%{prefix}sG = scf.select %{prefix}lG, %{prefix}tG, %c0 : index")
    e(f"{p}%{prefix}al = view.load %alpha_view[%{prefix}sG, %head] : {F32CAP} -> f32")
    e(f"{p}%{prefix}be = view.load %beta_view[%{prefix}sG, %head] : {F32CAP} -> f32")


def stage_row(ind, tag, live, qreg, kreg, qi, ki, tok):
    p = ind
    e(f"{p}%qs{tag} = scalar.mulf %{qi}, %query_factor : f32")
    e(f"{p}%qsl{tag} = scf.select {live}, %qs{tag}, %f0 : f32")
    e(f"{p}%ksl{tag} = scf.select {live}, %{ki}, %f0 : f32")
    e(f"{p}%qv{tag} = vector.extf %{qreg} : vector<4xbf16> to vector<4xf32>")
    e(f"{p}%kv{tag} = vector.extf %{kreg} : vector<4xbf16> to vector<4xf32>")
    e(f"{p}%qss{tag} = vector.splat %qsl{tag} : vector<4xf32>")
    e(f"{p}%kss{tag} = vector.splat %ksl{tag} : vector<4xf32>")
    e(f"{p}%qn{tag} = vector.mulf %qv{tag}, %qss{tag} : vector<4xf32>")
    e(f"{p}%kn{tag} = vector.mulf %kv{tag}, %kss{tag} : vector<4xf32>")
    e(f"{p}vector.store %kn{tag}, %kq_view[%{tok}, %col4] : vector<4xf32>, view<32x128xf32>")
    e(f"{p}%qrow{tag} = index.add %{tok}, %c16 : index")
    e(f"{p}vector.store %qn{tag}, %kq_view[%qrow{tag}, %col4] : vector<4xf32>, view<32x128xf32>")


def frag_load(dst, role, view, vtype, r, c):
    e(f"      %{dst} = vector.fragment.load<{role}> {view}[{r}, {c}] shape [%c8, %c8] : {vtype} -> {F}")


KQ = "view<32x128xf32>"
KQT = "view<128x32xf32, #encoding.layout.strided<strides=[1, 128]>>"
MAT = "view<32x16xf32>"
T16 = "view<16x16xf32, #encoding.layout.strided<strides=[1, 16]>>"
VT = "view<64x16xf32, #encoding.layout.strided<strides=[1, 64]>>"

e("""// Chunked (16-token block) gated-delta recurrence for prefill, Metal.
// Written by metal_variants/gen_gdn_chunk.py (math, staging and threadgroup
// layout documented there); do not edit by hand. Opt-in through
// make_pkg_metal.py --metal-gdn-chunked; the shipped @gdn_recur_window and the
// decode kernels stay in the package unchanged.

config.decl @flash_next.token_count : %value: index where [range(%value, 1, 32768)]

config.decl @flash_next.verification_width : %value: index where [range(%value, 0, 16)]

metal.target<apple9> @gdn_chunk_metal {subgroup_size = 32}

func.decl @flash_next_span_count(%epoch: buffer) -> (index)

func.decl pure @flash_next_span_workers(%capacity: index) -> (index)

func.decl @flash_next_span_state(%epoch: buffer, %rows: buffer, %span: index, %layer_origin: offset, %capacity: index) -> (index, index, i1, offset, offset)

func.decl @flash_next_span_publishes(%verification: index, %epoch: buffer, %span: index) -> (i1)

func.decl @flash_next_gdn_decay(%log_decay: f32) -> (f32)

kernel.def target(@gdn_chunk_metal) @gdn_recur_window_ck16(%active_spans: index) {
  %heads = index.constant 32 : index
  %tiles = index.constant 2 : index
  %threads = index.constant 256 : index
  %c1 = index.constant 1 : index
  %spans = func.call pure @flash_next_span_workers(%active_spans) : (index) -> (index)
  kernel.launch.config workgroups(%heads, %tiles, %spans) workgroup_size(%threads, %c1, %c1) : index
} launch(%span_arg: buffer, %origins_arg: buffer, %layer_origin: offset, %qkv_arg: buffer, %norm_arg: buffer, %alpha_arg: buffer, %beta_arg: buffer, %a_arg: buffer, %bias_arg: buffer, %state_arg: buffer, %output_arg: buffer) {
  %capacity = config.get @flash_next.token_count : index
  %verification = config.get @flash_next.verification_width : index
  %span, %origins, %qkv, %norm, %alpha, %beta, %a, %bias, %state, %output = buffer.assume.noalias %span_arg, %origins_arg, %qkv_arg, %norm_arg, %alpha_arg, %beta_arg, %a_arg, %bias_arg, %state_arg, %output_arg : buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer
  %origin = index.constant 0 : offset
  %kq_bytes = index.constant 16384 : offset
  %v_bytes = index.constant 4096 : offset
  %mat_bytes = index.constant 3072 : offset
  %gate_bytes = index.constant 320 : offset
  %kq_stage = buffer.alloca<workgroup> align(16) %kq_bytes : buffer
  %v_stage = buffer.alloca<workgroup> align(16) %v_bytes : buffer
  %o_stage = buffer.alloca<workgroup> align(16) %v_bytes : buffer
  %mat_stage = buffer.alloca<workgroup> align(16) %mat_bytes : buffer
  %gate_stage = buffer.alloca<workgroup> align(16) %gate_bytes : buffer
  %t_origin = index.constant 2048 : offset
  %p_origin = index.constant 1024 : offset
  %kq_view = buffer.view %kq_stage[%origin] : buffer -> view<32x128xf32>
  %kqt_view = buffer.view %kq_stage[%origin] : buffer -> view<128x32xf32, #encoding.layout.strided<strides=[1, 128]>>
  %v_view = buffer.view %v_stage[%origin] : buffer -> view<16x64xf32>
  %vt_view = buffer.view %v_stage[%origin] : buffer -> view<64x16xf32, #encoding.layout.strided<strides=[1, 64]>>
  %o_view = buffer.view %o_stage[%origin] : buffer -> view<16x64xf32>
  %ot_view = buffer.view %o_stage[%origin] : buffer -> view<64x16xf32, #encoding.layout.strided<strides=[1, 64]>>
  %mat_view = buffer.view %mat_stage[%origin] : buffer -> view<32x16xf32>
  %t_view = buffer.view %mat_stage[%t_origin] : buffer -> view<16x16xf32>
  %tt_view = buffer.view %mat_stage[%t_origin] : buffer -> view<16x16xf32, #encoding.layout.strided<strides=[1, 16]>>
  %pt_view = buffer.view %mat_stage[%p_origin] : buffer -> view<16x16xf32, #encoding.layout.strided<strides=[1, 16]>>
  %gate_view = buffer.view %gate_stage[%origin] : buffer -> view<5x16xf32>

  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c3 = index.constant 3 : index
  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %c15 = index.constant 15 : index
  %c16 = index.constant 16 : index
  %c32 = index.constant 32 : index
  %c64 = index.constant 64 : index
  %c128 = index.constant 128 : index
  %key_origin = index.constant 2048 : index
  %value_origin = index.constant 4096 : index
  %f0 = scalar.constant 0.0 : f32
  %f1 = scalar.constant 1.0 : f32
  %query_factor = scalar.constant 0.088388347648318447 : f32
  %head = kernel.workgroup.id<x> : index
  %tile = kernel.workgroup.id<y> : index
  %thread = kernel.workitem.id<x> : index
  %lane0 = kernel.subgroup.lane.id : index
  %lane = index.assume %lane0 [range(%lane0, 0, 31)] : index
  %sg0 = kernel.subgroup.id : index
  %sg = index.assume %sg0 [range(%sg0, 0, 7)] : index
  %key_head = index.rem %head, %c16 : index
  %key_norm_index = index.add %key_head, %c16 : index

  // Global load mapping: q/k element 4*thread of tokens 0..7 and 8..15 (32 threads
  // per token row), value column 4*(thread % 16) of token thread / 16, gates of
  // token thread % 16.
  %q_tok = index.div %thread, %c32 : index
  %t_mod32 = index.rem %thread, %c32 : index
  %col4 = index.mul %t_mod32, %c4 : index
  %q_col = index.madd %key_head, %c128, %col4 : index
  %k_col = index.add %q_col, %key_origin : index
  %q_tokB = index.add %q_tok, %c8 : index
  %v_tok = index.div %thread, %c16 : index
  %t_mod16 = index.rem %thread, %c16 : index
  %vcol4 = index.mul %t_mod16, %c4 : index
  %tile_row = index.mul %tile, %c64 : index
  %head_row = index.mul %head, %c128 : index
  %value_base = index.add %head_row, %tile_row : index
  %v_local = index.add %value_base, %vcol4 : index
  %v_col = index.add %value_origin, %v_local : index
  %g_tok = index.rem %thread, %c16 : index
  %gate_thread = index.cmp ult, %thread, %c16 : index

  // Fragment coordinates of this lane in an 8x8 simdgroup_matrix (row, two columns).
  %pair = index.div %lane, %c2 : index
  %row_low = index.rem %pair, %c4 : index
  %half = index.div %lane, %c16 : index
  %frag_row = index.madd %half, %c4, %row_low : index
  %bit0 = index.rem %lane, %c2 : index
  %octet = index.div %lane, %c8 : index
  %col_tile = index.rem %octet, %c2 : index
  %col_pair = index.madd %col_tile, %c2, %bit0 : index
  %frag_col = index.mul %col_pair, %c2 : index
  %sg_row = index.mul %sg, %c8 : index
  %state_row = index.add %tile_row, %sg_row : index
  %sg_is0 = index.cmp eq, %sg, %c0 : index
  %sg_hi = index.div %sg, %c4 : index
  %sg_lo = index.rem %sg, %c4 : index
  %blk_i = index.div %sg_lo, %c2 : index
  %blk_j = index.rem %sg_lo, %c2 : index
  %src_row0 = index.mul %sg_hi, %c16 : index
  %src_row = index.madd %blk_i, %c8, %src_row0 : index
  %dst_col = index.mul %blk_j, %c8 : index

  %qkv_view = buffer.view %qkv[%origin] : buffer -> view<[%capacity]x8192xbf16>
  %norm_view = buffer.view %norm[%origin] : buffer -> view<[%capacity]x32xf32>
  %alpha_view = buffer.view %alpha[%origin] : buffer -> view<[%capacity]x32xf32>
  %beta_view = buffer.view %beta[%origin] : buffer -> view<[%capacity]x32xf32>
  %output_view = buffer.view %output[%origin] : buffer -> view<[%capacity]x4096xbf16>
  %a_view = buffer.view %a[%origin] : buffer -> view<32xf32>
  %bias_view = buffer.view %bias[%origin] : buffer -> view<32xf32>
  %head_bytes = index.constant 65536 : offset
  %head_origin = index.scale %head, %head_bytes : index, offset -> offset

  %first_span = kernel.workgroup.id<z> : index
  %span_stride = kernel.workgroup.count<z> : index
  %span_count = func.call @flash_next_span_count(%span) : (buffer) -> (index)
  scf.for %span_index = [%first_span to %span_count step %span_stride] {
    %begin, %end, %fresh, %reader, %writer = func.call @flash_next_span_state(%span, %origins, %span_index, %layer_origin, %capacity) : (buffer, buffer, index, offset, index) -> (index, index, i1, offset, offset)
    %stored_a = view.load %a_view[%head] : view<32xf32> -> f32
    %stored_bias = view.load %bias_view[%head] : view<32xf32> -> f32
    %read_origin = index.add %reader, %head_origin : offset
    %write_origin = index.add %writer, %head_origin : offset
    %read_state = buffer.view %state[%read_origin] : buffer -> view<128x128xf32>
    %write_state = buffer.view %state[%write_origin] : buffer -> view<128x128xf32>""")

S0 = ", ".join(f"%init{k}" for k in range(KB))
e(f"    {S0} = scf.if %fresh -> ({', '.join([F] * KB)}) {{")
e(f"      %zero_state = vector.splatf 0.0 : {F}")
e(f"      scf.yield {', '.join(['%zero_state'] * KB)} : {', '.join([F] * KB)}")
e("    } else {")
for k in range(KB):
    e(f"      %kc{k} = index.constant {8 * k} : index")
    e(f"      %st{k} = vector.fragment.load<init> %read_state[%state_row, %kc{k}] shape [%c8, %c8] : view<128x128xf32> -> {F}")
e(f"      scf.yield {', '.join(f'%st{k}' for k in range(KB))} : {', '.join([F] * KB)}")
e("    }")
fetch("p", "%begin", "    ")
state_iter = ", ".join(f"%s{k} = %init{k} : {F}" for k in range(KB))
fetch_iter = ", ".join(f"%f_{n} = %p{n} : {t}" for n, t in zip(FETCH_NAMES, FETCH_TYPES.split(", ")))
ret_types = ", ".join([F] * KB) + ", " + FETCH_TYPES
finals = ", ".join(f"%fin{k}" for k in range(KB)) + ", " + ", ".join(f"%_f{i}" for i in range(len(FETCH_NAMES)))
e(f"    {finals} = scf.for %chunk = [%begin to %end step %c16]({state_iter}, {fetch_iter}) -> ({ret_types}) {{")
e("      %tA = index.add %chunk, %q_tok : index")
e("      %liveA = index.cmp ult, %tA, %end : index")
e("      %tB = index.add %chunk, %q_tokB : index")
e("      %liveB = index.cmp ult, %tB, %end : index")
stage_row("      ", "A", "%liveA", "f_qa", "f_ka", "f_qia", "f_kia", "q_tok")
stage_row("      ", "B", "%liveB", "f_qb", "f_kb_", "f_qib", "f_kib", "q_tokB")
e("""      %tV = index.add %chunk, %v_tok : index
      %liveV = index.cmp ult, %tV, %end : index
      %vmask = scf.select %liveV, %f1, %f0 : f32
      %vmasks = vector.splat %vmask : vector<4xf32>
      %vx = vector.extf %f_v4 : vector<4xbf16> to vector<4xf32>
      %vm = vector.mulf %vx, %vmasks : vector<4xf32>
      vector.store %vm, %v_view[%v_tok, %vcol4] : vector<4xf32>, view<16x64xf32>
      scf.if %gate_thread {
        %tG = index.add %chunk, %g_tok : index
        %liveG = index.cmp ult, %tG, %end : index
        %biased = scalar.addf %f_al, %stored_bias : f32
        %positive = scalar.softplusf<afn> %biased : f32
        %log_decay0 = scalar.mulf %positive, %stored_a : f32
        %log_decay = scf.select %liveG, %log_decay0, %f0 : f32
        %neg_beta = scalar.negf %f_be : f32
        %beta_exp = scalar.expf<afn> %neg_beta : f32
        %denom = scalar.addf %f1, %beta_exp : f32
        %gate0 = scalar.divf %f1, %denom : f32
        %gate = scf.select %liveG, %gate0, %f0 : f32
        view.store %log_decay, %gate_view[%c0, %g_tok] : f32, view<5x16xf32>
        view.store %gate, %gate_view[%c1, %g_tok] : f32, view<5x16xf32>
      }
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)

      // Read ahead: issue the next chunk's global loads before this chunk's matmuls.
      %next = index.add %chunk, %c16 : index""")
fetch("n", "%next", "      ")
e("""      scf.if %gate_thread {
        %g_all, %g_tok_sum = scf.for %m = [%c0 to %c16 step %c1](%run = %f0 : f32, %at = %f0 : f32) -> (f32, f32) unroll {
          %x = view.load %gate_view[%c0, %m] : view<5x16xf32> -> f32
          %run2 = scalar.addf %run, %x : f32
          %hit = index.cmp eq, %m, %g_tok : index
          %at2 = scf.select %hit, %run2, %at : f32
          scf.yield %run2, %at2 : f32, f32
        }
        %eg = func.call @flash_next_gdn_decay(%g_tok_sum) : (f32) -> (f32)
        %rest = scalar.subf %g_all, %g_tok_sum : f32
        %egl = func.call @flash_next_gdn_decay(%rest) : (f32) -> (f32)
        view.store %g_tok_sum, %gate_view[%c2, %g_tok] : f32, view<5x16xf32>
        view.store %eg, %gate_view[%c3, %g_tok] : f32, view<5x16xf32>
        view.store %egl, %gate_view[%c4, %g_tok] : f32, view<5x16xf32>
      }""")
# K K^T and Q K^T: one 8x8 block per SIMD group, K = 128 in 16 steps.
e(f"      %kkz = vector.splatf 0.0 : {F}")
e("      %kk_acc0 = vector.fragment<init> %kkz shape [%c8, %c8] : vector<2xf32>")
prev = "%kk_acc0"
for k in range(KB):
    e(f"      %kkc{k} = index.constant {8 * k} : index")
    frag_load(f"kkl{k}", "lhs", "%kq_view", KQ, "%src_row", f"%kkc{k}")
    frag_load(f"kkr{k}", "rhs", "%kqt_view", KQT, f"%kkc{k}", "%dst_col")
    e(f"      %kk_acc{k + 1} = vector.mma %kkl{k}, %kkr{k}, {prev} : {F}, {F}, {F}")
    prev = f"%kk_acc{k + 1}"
e(f"      vector.fragment.store<result> {prev}, %mat_view[%src_row, %dst_col] shape [%c8, %c8] : {F}, {MAT}")
e("""      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)

      // A (strictly lower, in place of K K^T) and P (lower, in place of Q K^T).
      %ei = index.div %thread, %c16 : index
      %ej = index.rem %thread, %c16 : index
      %qi = index.add %ei, %c16 : index
      %gi = view.load %gate_view[%c2, %ei] : view<5x16xf32> -> f32
      %gj = view.load %gate_view[%c2, %ej] : view<5x16xf32> -> f32
      %bi = view.load %gate_view[%c1, %ei] : view<5x16xf32> -> f32
      %in_lower = index.cmp ule, %ej, %ei : index
      %in_strict = index.cmp ult, %ej, %ei : index
      %gd = scalar.subf %gi, %gj : f32
      %gd_safe = scf.select %in_lower, %gd, %f0 : f32
      %gam = func.call @flash_next_gdn_decay(%gd_safe) : (f32) -> (f32)
      %kkv = view.load %mat_view[%ei, %ej] : view<32x16xf32> -> f32
      %qkv_e = view.load %mat_view[%qi, %ej] : view<32x16xf32> -> f32
      %a1 = scalar.mulf %kkv, %bi : f32
      %a2 = scalar.mulf %a1, %gam : f32
      %aij = scf.select %in_strict, %a2, %f0 : f32
      %p1 = scalar.mulf %qkv_e, %gam : f32
      %pij = scf.select %in_lower, %p1, %f0 : f32
      view.store %aij, %mat_view[%ei, %ej] : f32, view<32x16xf32>
      view.store %pij, %mat_view[%qi, %ej] : f32, view<32x16xf32>
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)

      // T = (I + A)^-1 diag(gate): lane j < 16 of SIMD group 0 holds column j.
      scf.if %sg_is0 {
        %tj = index.rem %lane, %c16 : index""")
for i in range(C):
    e(f"        %ri{i} = index.constant {i} : index")
    e(f"        %is{i} = index.cmp eq, %tj, %ri{i} : index")
    if i == 0:
        e("        %t0 = scf.select %is0, %f1, %f0 : f32")
        continue
    acc = None
    for m in range(i):
        e(f"        %a{i}_{m} = view.load %mat_view[%ri{i}, %ri{m}] : view<32x16xf32> -> f32")
        if acc is None:
            e(f"        %d{i}_{m} = scalar.mulf %a{i}_{m}, %t{m} : f32")
        else:
            e(f"        %d{i}_{m} = scalar.fmaf %a{i}_{m}, %t{m}, {acc} : f32")
        acc = f"%d{i}_{m}"
    e(f"        %nd{i} = scalar.negf {acc} : f32")
    e(f"        %t{i} = scf.select %is{i}, %f1, %nd{i} : f32")
e("        %low_lane = index.cmp ult, %lane, %c16 : index")
e("        scf.if %low_lane {")
e("          %bj = view.load %gate_view[%c1, %tj] : view<5x16xf32> -> f32")
for i in range(C):
    e(f"          %tb{i} = scalar.mulf %t{i}, %bj : f32")
    e(f"          view.store %tb{i}, %t_view[%ri{i}, %tj] : f32, view<16x16xf32>")
e("        }")
e("      }")
# S0 K^T (columns = tokens 0..15) and S0 Q^T (stage rows 16..31).
for k in range(KB):
    e(f"      %sl{k} = vector.fragment<lhs> %s{k} shape [%c8, %c8] : {F}")
RES = {}
for mat, base in (("x", 0), ("z", 16)):
    for cb in range(2):
        col = base + 8 * cb
        e(f"      %{mat}c{cb} = index.constant {col} : index")
        e(f"      %{mat}{cb}_z = vector.splatf 0.0 : {F}")
        e(f"      %{mat}{cb}_a = vector.fragment<init> %{mat}{cb}_z shape [%c8, %c8] : {F}")
        prev = f"%{mat}{cb}_a"
        for k in range(KB):
            e(f"      %{mat}{cb}k{k} = index.constant {8 * k} : index")
            frag_load(f"{mat}{cb}r{k}", "rhs", "%kqt_view", KQT, f"%{mat}{cb}k{k}", f"%{mat}c{cb}")
            e(f"      %{mat}{cb}_{k} = vector.mma %sl{k}, %{mat}{cb}r{k}, {prev} : {F}, {F}, {F}")
            prev = f"%{mat}{cb}_{k}"
        RES[mat, cb] = prev
e("      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
# Per-token scales of this lane's two columns in each token block.
for cb in range(2):
    e(f"      %gc{cb}_b = index.constant {8 * cb} : index")
    e(f"      %gc{cb} = index.add %gc{cb}_b, %frag_col : index")
    e(f"      %eg{cb} = vector.load %gate_view[%c3, %gc{cb}] : view<5x16xf32> -> {F}")
    e(f"      %egl{cb} = vector.load %gate_view[%c4, %gc{cb}] : view<5x16xf32> -> {F}")
e("      %eg_last = view.load %gate_view[%c3, %c15] : view<5x16xf32> -> f32")
e(f"      %eg_lasts = vector.splat %eg_last : {F}")
for cb in range(2):
    e(f"      %vc{cb} = index.constant {8 * cb} : index")
    frag_load(f"vt{cb}", "init", "%vt_view", VT, "%sg_row", f"%vc{cb}")
    e(f"      %xe{cb} = vector.mulf {RES['x', cb]}, %eg{cb} : {F}")
    e(f"      %y{cb} = vector.subf %vt{cb}, %xe{cb} : {F}")
    e(f"      %yl{cb} = vector.fragment<lhs> %y{cb} shape [%c8, %c8] : {F}")
# U^T = Y^T T^T (T lower triangular: block (1, 0) of T^T is zero).
U = {}
for cb in range(2):
    e(f"      %uz{cb} = vector.splatf 0.0 : {F}")
    e(f"      %ui{cb} = vector.fragment<init> %uz{cb} shape [%c8, %c8] : {F}")
    prev = f"%ui{cb}"
    for src in range(cb + 1):
        e(f"      %tr{src}{cb} = index.constant {8 * src} : index")
        e(f"      %tc{src}{cb} = index.constant {8 * cb} : index")
        frag_load(f"tt{src}{cb}", "rhs", "%tt_view", T16, f"%tr{src}{cb}", f"%tc{src}{cb}")
        e(f"      %u{cb}_{src} = vector.mma %yl{src}, %tt{src}{cb}, {prev} : {F}, {F}, {F}")
        prev = f"%u{cb}_{src}"
    U[cb] = prev
    e(f"      %ul{cb} = vector.fragment<lhs> {prev} shape [%c8, %c8] : {F}")
# O^T = (S0 Q^T) diag(e^g) + U^T P^T (P lower triangular).
for cb in range(2):
    e(f"      %oi{cb}_v = vector.mulf {RES['z', cb]}, %eg{cb} : {F}")
    e(f"      %oi{cb} = vector.fragment<init> %oi{cb}_v shape [%c8, %c8] : {F}")
    prev = f"%oi{cb}"
    for src in range(cb + 1):
        e(f"      %pr{src}{cb} = index.constant {8 * src} : index")
        e(f"      %pc{src}{cb} = index.constant {8 * cb} : index")
        frag_load(f"pt{src}{cb}", "rhs", "%pt_view", T16, f"%pr{src}{cb}", f"%pc{src}{cb}")
        e(f"      %o{cb}_{src} = vector.mma %ul{src}, %pt{src}{cb}, {prev} : {F}, {F}, {F}")
        prev = f"%o{cb}_{src}"
    e(f"      %oc{cb} = index.constant {8 * cb} : index")
    e(f"      vector.fragment.store<result> {prev}, %ot_view[%sg_row, %oc{cb}] shape [%c8, %c8] : {F}, {VT}")
# S1 = e^g_15 S0 + (U^T diag(e^(g_15 - g))) K.
for cb in range(2):
    e(f"      %w{cb}_v = vector.mulf {U[cb]}, %egl{cb} : {F}")
    e(f"      %w{cb} = vector.fragment<lhs> %w{cb}_v shape [%c8, %c8] : {F}")
    e(f"      %kr{cb} = index.constant {8 * cb} : index")
NEW = []
for k in range(KB):
    e(f"      %sk{k} = index.constant {8 * k} : index")
    e(f"      %sd{k} = vector.mulf %s{k}, %eg_lasts : {F}")
    e(f"      %si{k} = vector.fragment<init> %sd{k} shape [%c8, %c8] : {F}")
    prev = f"%si{k}"
    for cb in range(2):
        frag_load(f"kf{k}_{cb}", "rhs", "%kq_view", KQ, f"%kr{cb}", f"%sk{k}")
        e(f"      %sn{k}_{cb} = vector.mma %w{cb}, %kf{k}_{cb}, {prev} : {F}, {F}, {F}")
        prev = f"%sn{k}_{cb}"
    NEW.append(prev)
e("""      // Every stage read of this chunk is done; the next chunk may overwrite.
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      %ot_r = index.add %chunk, %v_tok : index
      %olive = index.cmp ult, %ot_r, %end : index
      scf.if %olive {
        %otok = index.assume %ot_r [lt(%ot_r, %end)] : index
        %o4 = vector.load %o_view[%v_tok, %vcol4] : view<16x64xf32> -> vector<4xf32>
        %o4b = vector.fptrunc %o4 : vector<4xf32> to vector<4xbf16>
        vector.store %o4b, %output_view[%otok, %v_local] : vector<4xbf16>, view<[%capacity]x4096xbf16>
      }""")
nexts = ", ".join(NEW) + ", " + ", ".join(f"%n{n}" for n in FETCH_NAMES)
e(f"      scf.yield {nexts} : {ret_types}")
e("    }")
e("    %publish = func.call @flash_next_span_publishes(%verification, %span, %span_index) : (index, buffer, index) -> (i1)")
e("    scf.if %publish {")
for k in range(KB):
    e(f"      %pk{k} = index.constant {8 * k} : index")
    e(f"      vector.fragment.store<result> %fin{k}, %write_state[%state_row, %pk{k}] shape [%c8, %c8] : {F}, view<128x128xf32>")
e("""    }
    %next_span = index.add %span_index, %span_stride : index
    %has_next = index.cmp ult, %next_span, %span_count : index
    scf.if %has_next {
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    }
  }
  kernel.return
}""")
text = "\n".join(L) + "\n"
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(text)
print(f"wrote {OUT} ({len(text.splitlines())} lines)")
