"""Writes the routed MoE prefill kernels of make_pkg_metal.py --metal-moe-mg*
(bd-28z.8.23.8): kernel/qwen4_moe_mg_{gate,down}_{db,sb}.loom.

usage: gen_moe_mg.py [OUTDIR]     (default: kernel/ next to this file)

Same contract as the st4 kernels (record = [expert, live 1..128, 128 routes]).
What differs from qwen4_moe_nocvt.loom / qwen4_moe_tensor_ops*.loom:
- one staged path for every record size (the K split takes columns of the
  window in the stage, so there is no unstaged path);
- gate: a workgroup makes 32 FFN channels; SIMD groups 0-3 hold the gate sums,
  4-7 the up sums, each one 32x32 tile (the old one parks the gate sum while
  the up pass runs);
- the K order inside a 32-column step is chosen so that a lane's activations of
  one row are 8 consecutive columns (4 loads of 8 in place of 16 loads of 2);
  the stage holds the weights in that order, and in each lane's load order;
- a lane dequantizes both nibbles of the code bytes it loads: one header load
  per 32 (db) or 64 (sb) values in place of 16;
- routes are read again by the epilogue in place of staying live over the loop.

db: two 128-column stages, one barrier per window, filled one window ahead.
sb: one 256-column stage (a K block), filled, then used: two barriers per window.
sl (sb only): the device loads of a window are issued before the products of the
window before it; they are decoded and staged after that window's last barrier.
sb6, sl: Q6_K blocks are 210 bytes, so every second one starts 2 bytes off a word.
Its fill loads whole words and shifts; db and sb load 16-bit and 8-bit values.
sb7, sb8, sb9: sb6 (wrong on the device) with another address (w), with 16-bit
selects in place of a branch around shifts (h), and with both.
sb10: sb6 with a fill for each of the two windows, so that every offset and shift
is a constant (u).
m16: the gates of sb and the downs of sb7, where a SIMD group whose tile has at most
16 live rows multiplies 16x32x32: half the operations, the same K order, the same bits.
pr: m16, and the second, fourth, ... record of an expert shares the workgroup and the
weight stage of the record before it. Such a pair gives SIMD groups 0-3 to the first
record and 4-7 to the second, each as a record alone uses them, so the sums are the same
bits. The stage then holds 512 columns of 32 channels, not 256 of 64: as many fills and
barriers as one record needs. In a gate pair the 32 channels are 16 of the gate and 16
of the up weights, so a tile has both sums of its rows.
ci, cp: m16 and pr with one K order for all records. The others split a record of at most
64 rows over K, so the rounding of a row's sums depends on how many rows share its record.
Here every sum is one chain over ascending K, as in records of 65 rows and more and in the
source kernels. SIMD groups that would have no rows share rows instead: at most 64 rows,
16 to a SIMD group; at most 32, and 16 channels (16x16x32 products).

32x32x32 tensor op, lane L: r0 = (L/2)%4 + 4*(L/16), cp = L%2, oct = (L/8)%2.
Column n of the operand is stored column 16*((n%8)/4) + 4*P[n/8] + n%4,
P = 0 2 1 3. A lane's left operand: rows r0+8j, stored columns 16cp+8oct..+7.
Its right operand: channels 8oct+4cp+m2+16b4, n = r0+8j."""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'kernel'
P = (0, 2, 1, 3)

CONFIG = '''config.decl @flash_next.token_count : %value: index where [range(%value, 1, 32768)]
config.decl @flash_next.moe.top_k : %value: index where [range(%value, 1, 32)]
config.decl @flash_next.moe.hidden_size : %value: index where [range(%value, 256, 8192), multiple_of(%value, 256)]
config.decl @flash_next.moe.ffn_size : %value: index where [range(%value, 128, 4096), multiple_of(%value, 128)]
config.decl @flash_next.moe.expert_count : %value: index where [range(%value, 128, 1024), multiple_of(%value, 128)]

func.decl pure @q4_record_extent(%capacity: index, %record_rows: index) -> (index, index, offset)
'''
QK = '''func.decl @ggml_q4_k_scaled_metadata(%header: vector<4xi32>, %group: index) -> (f32, f32)
func.decl @ggml_q4_k_unpack_codes16(%packed_codes: vector<4xi32>, %nibble: index) -> (vector<16xi8>)
func.decl @ggml_q5_k_unpack_codes16(%packed_codes: vector<4xi32>, %packed_high: vector<4xi32>, %group: index) -> (vector<16xi8>)
'''
AFFINE = '''
func.def inline @qwen4_moe_mg_affine{T}(%codes: vector<16xi8>, %scale: f32, %bias: f32) -> (vector<16xf16>) {
  %values = vector.uitofp %codes : vector<16xi8> to vector<16xf16>
  %sh = scalar.fptrunc %scale : f32 to f16
  %bh = scalar.fptrunc %bias : f32 to f16
  %sv = vector.splat %sh : vector<16xf16>
  %bv = vector.splat %bh : vector<16xf16>
  %coeffs = vector.fmaf %values, %sv, %bv : vector<16xf16>
  func.return %coeffs : vector<16xf16>
}
'''
Q6 = '''
func.def inline @qwen4_moe_mg_q6_group{T}(%ql: vector<4xi32>, %qh: vector<4xi32>, %low_shift: i32, %high_shift: i32, %scale_byte: i8, %d: f32) -> (vector<16xf16>) {
  %lsv = vector.splat %low_shift : vector<4xi32>
  %hsv = vector.splat %high_shift : vector<4xi32>
  %m15 = vector.splati 252645135 : vector<4xi32>
  %m3 = vector.splati 50529027 : vector<4xi32>
  %four = vector.splati 4 : vector<4xi32>
  %l0 = vector.shrui %ql, %lsv : vector<4xi32>
  %l1 = vector.andi %l0, %m15 : vector<4xi32>
  %h0 = vector.shrui %qh, %hsv : vector<4xi32>
  %h1 = vector.andi %h0, %m3 : vector<4xi32>
  %h2 = vector.shli %h1, %four : vector<4xi32>
  %w = vector.ori %l1, %h2 : vector<4xi32>
  %codes = vector.bitcast %w : vector<4xi32> to vector<16xi8>
  %sc = scalar.sitofp %scale_byte : i8 to f32
  %scale = scalar.mulf %sc, %d : f32
  %n32 = scalar.constant -32.0 : f32
  %bias = scalar.mulf %scale, %n32 : f32
  %r = func.call @qwen4_moe_mg_affine{T}(%codes, %scale, %bias) : (vector<16xi8>, f32, f32) -> (vector<16xf16>)
  func.return %r : vector<16xf16>
}
'''


class E:
    def __init__(self):
        self.L, self.n, self.d = [], 0, 1

    def __call__(self, s):
        for l in s.strip('\n').split('\n'):
            l = l.strip()
            if l.startswith('}'):
                self.d -= 1
            self.L.append('  ' * self.d + l)
            if l.endswith('{'):
                self.d += 1

    def v(self, rhs, ty=None):
        self.n += 1
        x = f'%t{self.n}'
        self(f'{x} = {rhs}')
        return x

    def add(self, a, b):
        return self.v(f'index.add {a}, {b} : index')

    def mul(self, a, b):
        return self.v(f'index.mul {a}, {b} : index')

    def div(self, a, b):
        return self.v(f'index.div {a}, {b} : index')

    def rem(self, a, b):
        return self.v(f'index.rem {a}, {b} : index')

    def concat(self, vs, n, ty):
        while len(vs) > 1:
            vs = [self.v(f'vector.concat<0> {vs[i]}, {vs[i + 1]} : vector<{n}x{ty}>, vector<{n}x{ty}> -> vector<{2 * n}x{ty}>') for i in range(0, len(vs), 2)]
            n *= 2
        return vs[0]


BAR = 'kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)'

# st10 and before: at most 32 rows, each of four SIMD groups sums a quarter of the window's columns; at most 64, half.
K_SPLIT = '''%lv31 = index.add %live, %c31 : index
%rgs = index.div %lv31, %c32 : index
%one_rg = index.cmp ule, %rgs, %c1 : index
%two_rg = index.cmp ule, %rgs, %c2 : index
%ks_a = scf.select %two_rg, %c2, %c1 : index
%ks = scf.select %one_rg, %c4, %ks_a : index
%rg = index.div %slot, %ks : index
%kq = index.rem %slot, %ks : index
%win_steps = index.constant STEPS : index
%nj = index.div %win_steps, %ks : index
%jlo = index.mul %kq, %nj : index
%jhi = index.add %jlo, %nj : index
%row_first = index.mul %rg, %c32 : index'''
# %small: 16 rows to a SIMD group. %quarter: and 16 channels, the %cb-th half of the tile's 32. The second record of a pair
# has 4 SIMD groups beside those of a full record, so there is nothing to gain by it.
INV_SPLIT = '''%win_steps = index.constant STEPS : index
%jlo = index.add %c0, %c0 : index
%jhi = index.add %win_steps, %c0 : index
%le64 = index.cmp ule, %live, %c64 : index
%le32 = index.cmp ule, %live, %c32 : index
'''
INV_ONE = '''%small = scalar.andi %le64, %le64 : i1
%quarter = scalar.andi %le32, %le32 : i1
'''
INV_PAIR = '''%inv_t = scalar.constant true : i1
%lone = scalar.xori %pair, %inv_t : i1
%small = scalar.andi %le64, %lone : i1
%quarter = scalar.andi %le32, %lone : i1
'''
INV_ROWS = '''%cb_1 = index.rem %slot, %c2 : index
%slot_2 = index.div %slot, %c2 : index
%cb = scf.select %quarter, %cb_1, %c0 : index
%rg = scf.select %quarter, %slot_2, %slot : index
%rows_each = scf.select %small, %c16, %c32 : index
%row_first = index.mul %rg, %rows_each : index'''
ONE_RECORD = '''%rec = index.assume %record [ge(%record, 0), lt(%record, %rcap)] : index
%ew = view.load %records[%rec, 0] : view<[%rcap]x130xi32> -> i32
%lw = view.load %records[%rec, 1] : view<[%rcap]x130xi32> -> i32
%expert = index.cast %ew : i32 to index
%lv = index.cast %lw : i32 to index
%live = index.assume %lv [range(%lv, 1, 128)] : index'''
# How many records before this one belong to its expert? One with an odd number runs in the workgroup of the one before it.
PAIR_RECORD = '''%rec0 = index.assume %record [ge(%record, 0), lt(%record, %rcap)] : index
%ew = view.load %records[%rec0, 0] : view<[%rcap]x130xi32> -> i32
%expert = index.cast %ew : i32 to index
%i32_0 = scalar.constant 0 : i32
%i32_1 = scalar.constant 1 : i32
%rec0_w = index.cast %rec0 : index to i32
%fst_w = scf.while(%at = %rec0_w : i32) -> (i32) {
%some = scalar.cmpi ugt, %at, %i32_0 : i32
%before = scalar.subi %at, %i32_1 : i32
%look_w = scf.select %some, %before, %i32_0 : i32
%look_v = index.cast %look_w : i32 to index
%look = index.assume %look_v [ge(%look_v, 0), lt(%look_v, %rcap)] : index
%look_e = view.load %records[%look, 0] : view<[%rcap]x130xi32> -> i32
%same_e = scalar.cmpi eq, %look_e, %ew : i32
%go_on = scalar.andi %some, %same_e : i1
scf.condition %go_on, %at : i1, i32
} do(%at: i32) {
%prev = scalar.subi %at, %i32_1 : i32
scf.yield %prev : i32
}
%nth_w = scalar.subi %rec0_w, %fst_w : i32
%odd_w = scalar.andi %nth_w, %i32_1 : i32
%is_second = scalar.cmpi eq, %odd_w, %i32_1 : i32
%nwin_odd = index.rem %nwin, %c2 : index
%whole_wins = index.cmp eq, %nwin_odd, %c0 : index
%elsewhere = scalar.andi %is_second, %whole_wins : i1
%i1_t = scalar.constant true : i1
%here = scalar.xori %elsewhere, %i1_t : i1
scf.if %here {
%nxt_rec = index.add %rec0, %c1 : index
%nxt_in = index.cmp ult, %nxt_rec, %count : index
%nxt_sel = scf.select %nxt_in, %nxt_rec, %rec0 : index
%rec1 = index.assume %nxt_sel [ge(%nxt_sel, 0), lt(%nxt_sel, %rcap)] : index
%ew1 = view.load %records[%rec1, 0] : view<[%rcap]x130xi32> -> i32
%same1 = scalar.cmpi eq, %ew1, %ew : i32
%pair0 = scalar.andi %nxt_in, %same1 : i1
%pair = scalar.andi %pair0, %whole_wins : i1
%lw0 = view.load %records[%rec0, 1] : view<[%rcap]x130xi32> -> i32
%lw1 = view.load %records[%rec1, 1] : view<[%rcap]x130xi32> -> i32
%second_half = index.cmp eq, %role, %c1 : index
%mine1 = scalar.andi %pair, %second_half : i1
%rec_sel = scf.select %mine1, %rec1, %rec0 : index
%rec = index.assume %rec_sel [ge(%rec_sel, 0), lt(%rec_sel, %rcap)] : index
%lw = scf.select %mine1, %lw1, %lw0 : i32
%i32_64 = scalar.constant 64 : i32
%split0 = scalar.cmpi ule, %lw0, %i32_64 : i32
%split1a = scalar.cmpi ule, %lw1, %i32_64 : i32
%split1 = scalar.andi %pair, %split1a : i1
%split_any = scalar.ori %split0, %split1 : i1
%lv = index.cast %lw : i32 to index
%live = index.assume %lv [range(%lv, 1, 128)] : index'''


def body(gate, fmt, db, name, al=False, ra=False, m16=False, pair=False, inv=False):
    """gate: gate and up, else down. fmt: 4, 5, 6 (bits). db: double buffered. al: word loads (fmt 6),
    a string of the forms w, h and u above, or True.
    ra: a window's loads before the products of the window before.
    m16: 16-row products for a tile of at most 16 live rows.
    pair: two records of one expert in a workgroup (needs sb).
    inv: the same K order for every record size (needs m16)."""
    assert m16 or not inv
    assert not (pair and (db or ra))
    assert not (db and (al or ra)) and not (ra and fmt == 6 and not al)
    e = E()
    f_part = '%f_part' if pair else '%role'     # half of the stage that a lane fills
    win = 128 if db else 256                    # stage columns
    steps = win // 32                           # 32-column steps per window
    nbuf = 2 if db else 1
    sb = {4: 144, 5: 176, 6: 210}[fmt]
    ity = 'bf16' if gate else 'f16'
    inview = 'view<[%capacity]x[%kwords]xi32>' if gate else 'view<[%routes]x[%kwords]xi32>'   # i32: one 16-byte load
    outview = 'view<[%routes]x[%ffn]xf16>' if gate else 'view<[%routes]x[%hidden]xbf16>'
    stage = f'view<{nbuf}x2x{steps}x4x32x8xf16>'
    arena = 'view<4x2x8x32x4xf32>'
    ws = ('%gate_arg', '%up_arg') if gate else ('%weight_arg',)
    args = ['%input_arg', '%tasks_arg', *ws, '%output_arg']
    e.L.append(f'func.def inline @{name}(' + ', '.join(f'{a}: buffer' for a in args) + ') {')
    e('%input, %tasks, ' + ('%w_a, %w_b' if gate else '%w_a') + ', %output = buffer.assume.noalias ' + ', '.join(args) + ' : ' + ', '.join(['buffer'] * len(args)))
    for c in (0, 1, 2, 3, 4, 5, 6, 7, 8, 16, 31, 32, 64, 128):
        e(f'%c{c} = index.constant {c} : index')
    e(f'''
%capacity = config.get @flash_next.token_count : index
%hidden = config.get @flash_next.moe.hidden_size : index
%ffn = config.get @flash_next.moe.ffn_size : index
%top_k = config.get @flash_next.moe.top_k : index
%origin = index.constant 0 : offset
%records_origin = index.constant 4 : offset
%routes = index.mul %capacity, %top_k : index
%rcap, %_rf, %_rb = func.call pure @q4_record_extent(%capacity, %c128) : (index, index) -> (index, index, offset)
%header = buffer.view %tasks[%origin] : buffer -> view<1xi32>
%records = buffer.view %tasks[%records_origin] : buffer -> view<[%rcap]x130xi32>
%kwords = index.div {'%hidden' if gate else '%ffn'}, %c2 : index
%in_v = buffer.view %input[%origin] : buffer -> {inview}
%out_v = buffer.view %output[%origin] : buffer -> {outview}
%smem_bytes = index.constant 32768 : offset
%smem = buffer.alloca<workgroup> align(16) %smem_bytes : buffer
%st = buffer.view %smem[%origin] : buffer -> {stage}
%ar = buffer.view %smem[%origin] : buffer -> {arena}
%count_word = view.load %header[0] : view<1xi32> -> i32
%count_val = index.cast %count_word : i32 to index
%count = index.assume %count_val [ge(%count_val, 0), le(%count_val, %rcap)] : index
%tile_div = index.constant {32 if gate else 128} : index
%tiles = index.div {'%ffn' if gate else '%hidden'}, %tile_div : index
%kwidth = index.add {'%hidden' if gate else '%ffn'}, %c0 : index
%nchan = index.add {'%ffn' if gate else '%hidden'}, %c0 : index
%win = index.constant {win} : index
%nwin = index.div %kwidth, %win : index
%c256 = index.constant 256 : index
%sbs = index.div %kwidth, %c256 : index
%sb_bytes = index.constant {sb} : offset
%row_bytes = index.scale %sbs, %sb_bytes : index, offset -> offset
%work_count = index.mul %count, %tiles : index
%workers = kernel.workgroup.count<x> : index
%worker = kernel.workgroup.id<x> : index
%wave0 = kernel.subgroup.id : index
%wave = index.assume %wave0 [range(%wave0, 0, 7)] : index
%lane0 = kernel.subgroup.lane.id : index
%lane = index.assume %lane0 [range(%lane0, 0, 31)] : index
%slot = index.rem %wave, %c4 : index
%role = index.div %wave, %c4 : index
%half_lane = index.div %lane, %c2 : index
%row_low = index.rem %half_lane, %c4 : index
%row_quad = index.div %lane, %c16 : index
%r0 = index.madd %row_quad, %c4, %row_low : index
%cp = index.rem %lane, %c2 : index
%lane8 = index.div %lane, %c8 : index
%oct = index.rem %lane8, %c2 : index
%cp4 = index.mul %cp, %c4 : index
%lc0 = index.madd %oct, %c8, %cp4 : index
%cp8 = index.mul %cp, %c8 : index
%ka = index.madd %oct, %c4, %cp8 : index
%f_m2 = index.rem %lane, %c4 : index
%f_l4 = index.div %lane, %c4 : index
%f_cp = index.rem %f_l4, %c2 : index
%f_g0 = index.div %f_m2, %c2 : index
{'' if pair else '%f_g = index.madd %row_quad, %c2, %f_g0 : index'}
%f_mm = index.rem %f_m2, %c2 : index
%f_e = index.mul %f_mm, %c4 : index
%f_cl0 = index.madd %oct, %c8, %f_cp : index
%z32f = vector.splatf 0.0 : vector<32xf32>
%zacc = vector.fragment<init> %z32f shape [%c32, %c32] : vector<32xf32>
%one = scalar.constant 1.0 : f32
%top_k_32 = index.cast %top_k : index to i32
scf.for %work = [%worker to %work_count step %workers] {{
%record = index.div %work, %tiles : index
%tile_idx = index.rem %work, %tiles : index
{PAIR_RECORD if pair else ONE_RECORD}
{(INV_SPLIT + (INV_PAIR if pair else INV_ONE) + INV_ROWS if inv else K_SPLIT).replace('STEPS', str(steps))}
%group_live = index.cmp ult, %row_first, %live : index
%row_at = index.add %row_first, %r0 : index
''')
    if m16:
        e('%row_half = index.add %row_first, %c16 : index')
        e(f'%half{"_1" if inv else ""} = index.cmp ule, %live, %row_half : index')   # the same for all lanes of a SIMD group
        if inv:
            e('%half = scalar.ori %half_1, %small : i1')
            e('%whole_tile = index.cmp eq, %rows_each, %c32 : index')
    for j in range(4):
        e(f'''
%rj_{j} = index.constant {8 * j} : index
%rr_{j} = index.add %row_at, %rj_{j} : index
{f"%rl_{j}_1 = index.cmp ult, %rr_{j}, %live : index{chr(10)}%rl_{j} = scalar.andi %rl_{j}_1, %whole_tile : i1" if inv and j > 1 else f"%rl_{j} = index.cmp ult, %rr_{j}, %live : index"}
%rs_{j} = scf.select %rl_{j}, %rr_{j}, %c0 : index
%sl_{j} = index.add %rs_{j}, %c2 : index
%rw_{j} = view.load %records[%rec, %sl_{j}] : view<[%rcap]x130xi32> -> i32''')
        if gate:
            e(f'%tw_{j} = scalar.divui %rw_{j}, %top_k_32 : i32')
            e(f'%tv_{j} = index.cast %tw_{j} : i32 to index')
            e(f'%row_{j} = index.assume %tv_{j} [ge(%tv_{j}, 0), lt(%tv_{j}, %capacity)] : index')
        else:
            e(f'%tv_{j} = index.cast %rw_{j} : i32 to index')
            e(f'%row_{j} = index.assume %tv_{j} [ge(%tv_{j}, 0), lt(%tv_{j}, %routes)] : index')
    if pair:
        e(f'%n_sub = scf.select %pair, %c{2 if gate else 4}, %c{1 if gate else 2} : index')
        e('%nwin_half = index.div %nwin, %c2 : index')
        e('%n_it = scf.select %pair, %nwin_half, %nwin : index')
        e('%it_mul = scf.select %pair, %c2, %c1 : index')
        e(f'%f_part = scf.select %pair, {"%row_quad" if gate else "%role"}, %role : index')
        e(f'%f_quad = scf.select %pair, {"%role" if gate else "%row_quad"}, %row_quad : index')
        e('%f_g = index.madd %f_quad, %c2, %f_g0 : index')
        e('%f_win = scf.select %pair, %f_part, %c0 : index')
        e('%h_lo = scf.select %pair, %c0, %role : index')
        e('%h_1 = index.add %role, %c1 : index')
        e('%h_hi = scf.select %pair, %c2, %h_1 : index')
        e('scf.for %sub = [%c0 to %n_sub step %c1] {')
        if gate:
            e('%tb0 = index.mul %tile_idx, %c32 : index')
            e('%tile_base = index.madd %sub, %c16, %tb0 : index')
            e('%lane16 = index.rem %lane, %c16 : index')
            e('%f_lane = scf.select %pair, %lane16, %lane : index')
        else:
            e('%tb0 = index.mul %tile_idx, %c128 : index')
            e('%sub_w = scf.select %pair, %c32, %c64 : index')
            e('%tb1 = index.madd %sub, %sub_w, %tb0 : index')
            e('%role_w = scf.select %pair, %c0, %c32 : index')
            e('%tile_base = index.madd %role, %role_w, %tb1 : index')
    elif not gate:
        e('scf.for %sub = [%c0 to %c2 step %c1] {')
        e('%tb0 = index.mul %tile_idx, %c128 : index')
        e('%tb1 = index.madd %sub, %c64, %tb0 : index')
        e('%tile_base = index.madd %role, %c32, %tb1 : index')
    else:
        e('%tile_base = index.mul %tile_idx, %c32 : index')
    e('''
%e_rows = index.mul %expert, %nchan : index
%fch = index.add %tile_base, LANE : index
%frow = index.add %e_rows, %fch : index
%forg = index.scale %frow, %row_bytes : index, offset -> offset
'''.replace('LANE', '%f_lane' if pair and gate else '%lane'))

    def fill(it, buf, got=None, load_only=False):
        """Every lane dequantizes its part of window `it` into stage `buf`: the device loads (returned when load_only),
        then the rest (from `got`, where they were loaded before)."""
        def put(v16, kstep, h):
            ex = [e.v(f'vector.extract {v16}[{i}] : vector<16xf16> -> f16') for i in range(16)]
            cl_h = e.v(f'index.madd {h}, %c16, %f_cl0 : index')
            for t in range(4):
                v4 = e.v('vector.from_elements ' + ', '.join(ex[t + 4 * P[j]] for j in range(4)) + ' : vector<4xf16>')
                cl = cl_h if t == 0 else e.add(cl_h, f'%c{2 * t}')
                e(f'vector.store {v4}, %st[{buf}, {f_part}, {kstep}, %f_g, {cl}, %f_e] : vector<4xf16>, {stage}')

        if fmt == 6:
            # A lane's 16 low-bit bytes (slot = which 16 of a half block's 64)
            # give columns 16*slot.. and 64+16*slot.. of the half block.
            if al:
                return fill_q6_words(it, buf, got, load_only, put)
            hb, parts = (e.div(it, '%c2'), [e.rem(it, '%c2')]) if db else (it, ['%c0', '%c1'])
            so = e.v(f'index.scale {hb}, %sb_bytes : index, offset -> offset')
            org = e.v(f'index.add %forg, {so} : offset')

            def ld(ix, n, ty):
                b = e.v(f'index.cast {ix} : index to offset')
                o = e.v(f'index.add {org}, {b} : offset')
                vw = e.v(f'buffer.view %w_a[{o}] : buffer -> view<{n}x{ty}>')
                return e.v(f'view.load {vw}[0] : view<{n}x{ty}> -> {ty}') if n == 1 else e.v(f'vector.load {vw}[0] : view<{n}x{ty}> -> vector<{n}x{ty}>')
            c_lo, c_hi = e.rem('%slot', '%c2'), e.div('%slot', '%c2')
            s16 = e.mul('%slot', '%c16')
            c192, c208 = e.v('index.constant 192 : index'), e.v('index.constant 208 : index')
            dh = ld(c208, 1, 'f16')
            d = e.v(f'scalar.extf {dh} : f16 to f32')
            sh2 = e.mul(c_hi, '%c2')
            sh_i = e.v(f'index.cast {sh2} : index to i32')
            z, four = e.v('scalar.constant 0 : i32'), e.v('scalar.constant 4 : i32')
            sh_h = e.v(f'scalar.addi {sh_i}, {four} : i32')
            for half in parts:
                ql_ix = e.v(f'index.madd {half}, %c64, {s16} : index')
                qh0 = e.v(f'index.madd {half}, %c32, %c128 : index')
                qh_ix = e.v(f'index.madd {c_lo}, %c16, {qh0} : index')
                sc0 = e.v(f'index.madd {half}, %c8, {c192} : index')
                sc_ix = e.add(sc0, '%slot')
                sc_ix4 = e.add(sc_ix, '%c4')
                # 210-byte blocks: 2-byte aligned
                q = []
                for x in (ql_ix, qh_ix):
                    h16 = ld(x, 8, 'i16')
                    q.append(e.v(f'vector.bitcast {h16} : vector<8xi16> to vector<4xi32>'))
                s0, s1 = ld(sc_ix, 1, 'i8'), ld(sc_ix4, 1, 'i8')
                k0 = c_hi if db else e.v(f'index.madd {half}, %c4, {c_hi} : index')
                for nib, (ls, hs, sc) in enumerate(((z, sh_i, s0), (four, sh_h, s1))):
                    v16 = e.v(f'func.call @qwen4_moe_mg_q6_group{{T}}({q[0]}, {q[1]}, {ls}, {hs}, {sc}, {d}) : (vector<4xi32>, vector<4xi32>, i32, i32, i8, f32) -> (vector<16xf16>)')
                    put(v16, k0 if nib == 0 else e.add(k0, '%c2'), c_lo)
            return
        # Q4_K / Q5_K: page = 64 columns = 32 code bytes; low nibbles are its
        # first 32 columns, high nibbles the other 32. db: slot = page of the
        # window x 16-byte half; sb: slot = page, both halves.
        if db:
            blk = e.div(it, '%c2')
            ih = e.rem(it, '%c2')
            lp, half = e.div('%slot', '%c2'), e.rem('%slot', '%c2')
            page = e.v(f'index.madd {ih}, %c2, {lp} : index')
            halves = [half]
        else:
            blk, lp, page = it, '%slot', '%slot'
            halves = ['%c0', '%c1']
        so = e.v(f'index.scale {blk}, %sb_bytes : index, offset -> offset')
        org = e.v(f'index.add %forg, {so} : offset')
        w8 = e.mul(page, '%c8')
        words = [e.v(f'index.madd {h}, %c4, {w8} : index') for h in halves]
        hwords = [e.mul(h, '%c4') for h in halves]
        b16 = e.v('index.constant 16 : offset')
        lo_d = e.v(f'index.constant {16 if fmt == 4 else 48} : offset')
        lo_o = e.v(f'index.add {org}, {lo_d} : offset')
        hi_o = e.v(f'index.add {org}, {b16} : offset')
        n = 1 + len(halves) * (2 if fmt == 5 else 1)
        tys = ', '.join(['vector<4xi32>'] * n)

        def loads(w):
            hv = e.v(f'buffer.view {w}[{org}] : buffer -> view<4xi32>')
            o = [e.v(f'vector.load {hv}[0] : view<4xi32> -> vector<4xi32>')]
            wv = e.v(f'buffer.view {w}[{lo_o}] : buffer -> view<32xi32>')
            o += [e.v(f'vector.load {wv}[{x}] : view<32xi32> -> vector<4xi32>') for x in words]
            if fmt == 5:
                xv = e.v(f'buffer.view {w}[{hi_o}] : buffer -> view<8xi32>')
                o += [e.v(f'vector.load {xv}[{x}] : view<8xi32> -> vector<4xi32>') for x in hwords]
            return o
        if got:
            rs = got
        elif gate:
            e.n += 1
            rs = [f'%ld{e.n}_{i}' for i in range(n)]
            up = e.v('index.cmp eq, %role, %c1 : index')
            e(f'{", ".join(rs)} = scf.if {up} -> ({tys}) {{')
            e(f'scf.yield {", ".join(loads("%w_b"))} : {tys}')
            e('} else {')
            e(f'scf.yield {", ".join(loads("%w_a"))} : {tys}')
            e('}')
        else:
            rs = loads('%w_a')
        if load_only:
            return rs
        g0 = e.mul(page, '%c2')
        k0 = e.mul(lp, '%c2')
        for nib in range(2):
            g = g0 if nib == 0 else e.add(g0, '%c1')
            kstep = k0 if nib == 0 else e.add(k0, '%c1')
            e.n += 1
            s, m = f'%sc{e.n}', f'%mn{e.n}'
            e(f'{s}, {m} = func.call @ggml_q4_k_scaled_metadata({rs[0]}, {g}) : (vector<4xi32>, index) -> (f32, f32)')
            bias = e.v(f'scalar.negf {m} : f32')
            for i, h in enumerate(halves):
                lo = rs[1 + i]
                if fmt == 4:
                    cd = e.v(f'func.call @ggml_q4_k_unpack_codes16({lo}, %c{nib}) : (vector<4xi32>, index) -> (vector<16xi8>)')
                else:
                    cd = e.v(f'func.call @ggml_q5_k_unpack_codes16({lo}, {rs[1 + len(halves) + i]}, {g}) : (vector<4xi32>, vector<4xi32>, index) -> (vector<16xi8>)')
                v16 = e.v(f'func.call @qwen4_moe_mg_affine{{T}}({cd}, {s}, {bias}) : (vector<16xi8>, f32, f32) -> (vector<16xf16>)')
                put(v16, kstep, h)

    def fill_q6_words(it, buf, got, load_only, put):
        form = al if isinstance(al, str) else ''
        c_lo, c_hi = e.rem('%slot', '%c2'), e.div('%slot', '%c2')
        if 'u' in form:                           # a row is two blocks, so the second window's block is the odd one
            assert it in ('%c0', '%c1')
            par, odd = it, it == '%c1'
        else:
            blk = e.v(f'index.madd %frow, %sbs, {it} : index')
            par = e.rem(blk, '%c2')               # 1: the block starts at 2 mod 4
            odd = e.v(f'index.cmp eq, {par}, %c1 : index')
        if not got:
            so = e.v(f'index.scale {it}, %sb_bytes : index, offset -> offset')
            org0 = e.v(f'index.add %forg, {so} : offset')
            if 'w' in form:
                hw = e.v(f'index.mul {blk}, {e.v("index.constant 105 : index")} : index')
                org = e.v(f'index.scale {e.div(hw, "%c2")}, {e.v("index.constant 4 : offset")} : index, offset -> offset')
            else:
                back = e.v(f'index.scale {par}, {e.v("index.constant 2 : offset")} : index, offset -> offset')
                org = e.v(f'index.sub {org0}, {back} : offset')
            got = []
            s16 = e.mul('%slot', '%c16')
            qh_at = e.mul(c_lo, '%c16')
            for at in (s16, e.add(s16, '%c64'), e.add(qh_at, '%c128'), e.add(qh_at, e.v('index.constant 160 : index')),
                       e.v('index.constant 192 : index')):
                b = e.v(f'index.cast {at} : index to offset')
                o = e.v(f'index.add {org}, {b} : offset')
                vw = e.v(f'buffer.view %w_a[{o}] : buffer -> view<5xi32>')
                got.append(e.v(f'vector.load {vw}[0] : view<5xi32> -> vector<4xi32>'))
                got.append(e.v(f'view.load {vw}[4] : view<5xi32> -> i32'))
        if load_only:
            return got
        words = []
        s16i = e.v('scalar.constant 16 : i32')
        for i in range(5):
            w, x = got[2 * i], got[2 * i + 1]
            if 'h' in form:
                hs = e.v(f'vector.bitcast {w} : vector<4xi32> to vector<8xi16>')
                hv = [e.v(f'vector.extract {hs}[{j}] : vector<8xi16> -> i16') for j in range(8)] + [e.v(f'scalar.trunci {x} : i32 to i16')]
                pick = [e.v(f'scf.select {odd}, {hv[j + 1]}, {hv[j]} : i16') for j in range(8)]
                hp = e.v(f'vector.from_elements {", ".join(pick)} : vector<8xi16>')
                words.append(e.v(f'vector.bitcast {hp} : vector<8xi16> to vector<4xi32>'))
                continue
            if odd is False:
                words.append(w)
                continue
            ws = [e.v(f'vector.extract {w}[{j}] : vector<4xi32> -> i32') for j in range(4)] + [x]
            if odd is True:
                lo = [e.v(f'scalar.shrui {ws[j]}, {s16i} : i32') for j in range(4)]
                hi = [e.v(f'scalar.shli {ws[j + 1]}, {s16i} : i32') for j in range(4)]
                words.append(e.v('vector.from_elements ' + ', '.join(e.v(f'scalar.ori {a}, {b} : i32') for a, b in zip(lo, hi)) + ' : vector<4xi32>'))
                continue
            e.n += 1
            q = f'%fw{e.n}'
            e(f'{q} = scf.if {odd} -> (vector<4xi32>) {{')
            lo = [e.v(f'scalar.shrui {ws[j]}, {s16i} : i32') for j in range(4)]
            hi = [e.v(f'scalar.shli {ws[j + 1]}, {s16i} : i32') for j in range(4)]
            v = e.v('vector.from_elements ' + ', '.join(e.v(f'scalar.ori {a}, {b} : i32') for a, b in zip(lo, hi)) + ' : vector<4xi32>')
            e(f'scf.yield {v} : vector<4xi32>')
            e('} else {')
            e(f'scf.yield {w} : vector<4xi32>')
            e('}')
            words.append(q)
        # the block's scale is its last 16 bits: the half of the fifth word at 192 that belongs to it
        dsh0 = e.mul(par, '%c16')
        dsh = e.v(f'index.cast {dsh0} : index to i32')
        dw = e.v(f'scalar.shrui {got[9]}, {dsh} : i32')
        d16 = e.v(f'scalar.trunci {dw} : i32 to i16')
        dh = e.v(f'scalar.bitcast {d16} : i16 to f16')
        d = e.v(f'scalar.extf {dh} : f16 to f32')
        sh2 = e.mul(c_hi, '%c2')
        sh_i = e.v(f'index.cast {sh2} : index to i32')
        z, four = e.v('scalar.constant 0 : i32'), e.v('scalar.constant 4 : i32')
        sh_h = e.v(f'scalar.addi {sh_i}, {four} : i32')
        s8 = e.mul('%slot', '%c8')
        bsh = e.v(f'index.cast {s8} : index to i32')
        for half in range(2):
            k0 = c_hi if half == 0 else e.add(c_hi, '%c4')
            for nib, (ls, hs) in enumerate(((z, sh_i), (four, sh_h))):
                sw = e.v(f'vector.extract {words[4]}[{2 * half + nib}] : vector<4xi32> -> i32')
                sb = e.v(f'scalar.shrui {sw}, {bsh} : i32')
                s8v = e.v(f'scalar.trunci {sb} : i32 to i8')
                v16 = e.v(f'func.call @qwen4_moe_mg_q6_group{{T}}({words[half]}, {words[2 + half]}, {ls}, {hs}, {s8v}, {d}) : (vector<4xi32>, vector<4xi32>, i32, i32, i8, f32) -> (vector<16xf16>)')
                put(v16, k0 if nib == 0 else e.add(k0, '%c2'), c_lo)

    def steps_of(buf, rows, x, acc, cols=32):
        """This SIMD group's 32-column steps of window %it with `rows` rows and `cols` channels to the tile (16: those of
        %cb), added to `acc`."""
        n = rows * cols // 32                                     # values of a lane's sums
        if pair:
            e(f'%ai{x} = scf.for %h0 = [%h_lo to %h_hi step %c1](%ah = {acc} : vector<{n}xf32>) -> (vector<{n}xf32>) {{')
            e('%h = index.assume %h0 [range(%h0, 0, 1)] : index')
            e('%h_win = scf.select %pair, %h, %c0 : index')
            e('%p_win = index.madd %it, %it_mul, %h_win : index')
            ty, x, acc = f'vector<{n}xf32>', x + 'j', '%ah'
        at, part = ('%p_win', '%h') if pair else ('%it', '%role')
        e(f'%ai{x} = scf.for %jj = [%jlo to %jhi step %c1](%aj = {acc} : vector<{n}xf32>) -> (vector<{n}xf32>) {{')
        e(f'%jc = index.assume %jj [range(%jj, 0, {steps - 1})] : index')
        ks0 = e.v(f'index.madd {at}, %win_steps, %jc : index')
        kb0 = e.v(f'index.madd {ks0}, %c16, %ka : index')
        e('%kwm4 = index.sub %kwords, %c4 : index')
        e(f'%kb = index.assume {kb0} [ge({kb0}, 0), le({kb0}, %kwm4)] : index')
        xs = []
        for r in range(rows // 8):
            w4 = e.v(f'vector.load %in_v[%row_{r}, %kb] : {inview} -> vector<4xi32>')
            v8 = e.v(f'vector.bitcast {w4} : vector<4xi32> to vector<8x{ity}>')
            xs.append([e.v(f'vector.slice {v8}[{4 * b}] : vector<8x{ity}> -> vector<4x{ity}>') for b in range(2)])
        a = e.concat([xs[2 * rh + rl][b] for rh in range(rows // 16) for b in range(2) for rl in range(2)], 4, ity)
        e(f'%lhs = vector.fragment<lhs> {a} shape [%c{rows}, %c32] : vector<{rows}x{ity}>')
        w = []
        for g in range(cols // 8):
            gi = f'%c{g}' if cols == 32 else e.v(f'index.madd %cb, %c2, %c{g} : index')
            v8 = e.v(f'vector.load %st[{buf}, {part}, %jc, {gi}, %lane, %c0] : {stage} -> vector<8xf16>')
            w += [e.v(f'vector.extract {v8}[{i}] : vector<8xf16> -> f16') for i in range(8)]   # w[4 * m + j]
        q = []
        for jh in range(2):
            for b4 in range(cols // 16):
                for jl in range(2):
                    q.append(e.v('vector.from_elements ' + ', '.join(w[4 * (m2 + 4 * b4) + 2 * jh + jl] for m2 in range(4)) + ' : vector<4xf16>'))
        b = e.concat(q, 4, 'f16')
        e(f'%rhs = vector.fragment<rhs> {b} shape [%c32, %c{cols}] : vector<{cols}xf16>')
        e(f'%dd = vector.mma %lhs, %rhs, %aj : vector<{rows}x{ity}>, vector<{cols}xf16>, vector<{n}xf32>')
        e(f'scf.yield %dd : vector<{n}xf32>')
        e('}')
        if pair:
            e(f'scf.yield %ai{x} : {ty}')
            e('}')

    def products(buf):
        """This SIMD group's columns of window %it, added to %ac."""
        e('%an = scf.if %group_live -> (vector<32xf32>) {')
        if m16:
            # The sums of a tile's rows 0-15 are a lane's first 16.
            e('%ai = scf.if %half -> (vector<32xf32>) {')
            e('%lo0 = vector.slice %ac[0] : vector<32xf32> -> vector<16xf32>')
            e('%hi0 = vector.slice %ac[16] : vector<32xf32> -> vector<16xf32>')
            if inv:
                # 16 channels: a lane's first 8.
                e('%aih = scf.if %quarter -> (vector<16xf32>) {')
                e('%q0 = vector.slice %ac[0] : vector<32xf32> -> vector<8xf32>')
                e('%r0q = vector.slice %ac[8] : vector<32xf32> -> vector<8xf32>')
                e('%q1 = vector.fragment<init> %q0 shape [%c16, %c16] : vector<8xf32>')
                steps_of(buf, 16, 'q', '%q1', 16)
                e('%q16 = vector.concat<0> %aiq, %r0q : vector<8xf32>, vector<8xf32> -> vector<16xf32>')
                e('%q16t = vector.fragment<init> %q16 shape [%c16, %c32] : vector<16xf32>')
                e('scf.yield %q16t : vector<16xf32>')
                e('} else {')
            e('%lo1 = vector.fragment<init> %lo0 shape [%c16, %c32] : vector<16xf32>')
            steps_of(buf, 16, 'g' if inv else 'h', '%lo1')
            if inv:
                e('scf.yield %aig : vector<16xf32>')
                e('}')
            e('%whole = vector.concat<0> %aih, %hi0 : vector<16xf32>, vector<16xf32> -> vector<32xf32>')
            e('%tile = vector.fragment<init> %whole shape [%c32, %c32] : vector<32xf32>')
            e('scf.yield %tile : vector<32xf32>')
            e('} else {')
            steps_of(buf, 32, 'f', '%ac')
            e('scf.yield %aif : vector<32xf32>')
            e('}')
        else:
            steps_of(buf, 32, '', '%ac')
        e('scf.yield %ai : vector<32xf32>')
        e('} else {')
        e('scf.yield %ac : vector<32xf32>')
        e('}')

    if db:
        fill('%c0', '%c0')
        e(BAR)
    if ra:
        # The window loads ride the loop one iteration ahead of their use.
        tys = (['vector<4xi32>', 'i32'] * 5 if fmt == 6 else ['vector<4xi32>'] * (3 if fmt == 4 else 5))
        first = fill('%c0', '%c0', load_only=True)
        names = [f'%raw{i}' for i in range(len(tys))]
        sig = ', '.join(['vector<32xf32>'] + tys)
        e('%acc, ' + ', '.join(f'%rawx{i}' for i in range(len(tys))) + ' = scf.for %it = [%c0 to %nwin step %c1](%ac = %zacc : vector<32xf32>, '
          + ', '.join(f'{n} = {f} : {y}' for n, f, y in zip(names, first, tys)) + f') -> ({sig}) {{')
        fill('%it', '%c0', got=names)
        e(BAR)
        e('%nx = index.add %it, %c1 : index')
        e('%more = index.cmp ult, %nx, %nwin : index')
        nxt = [f'%nxt{i}' for i in range(len(tys))]
        e(', '.join(nxt) + f' = scf.if %more -> ({", ".join(tys)}) {{')
        e(f'scf.yield {", ".join(fill("%nx", "%c0", load_only=True))} : {", ".join(tys)}')
        e('} else {')
        e(f'scf.yield {", ".join(names)} : {", ".join(tys)}')
        e('}')
        products('%c0')
        e(BAR)
        e(f'scf.yield %an, {", ".join(nxt)} : {sig}')
        e('}')
    else:
        e(f'%acc = scf.for %it = [%c0 to {"%n_it" if pair else "%nwin"} step %c1](%ac = %zacc : vector<32xf32>) -> (vector<32xf32>) {{')
    if ra:
        pass
    elif db:
        e('%cur = index.rem %it, %c2 : index')
        e('%nx = index.add %it, %c1 : index')
        e('%more = index.cmp ult, %nx, %nwin : index')
        e('scf.if %more {')
        e('%nb = index.rem %nx, %c2 : index')
        fill('%nx', '%nb')
        e('}')
        products('%cur')
    elif isinstance(al, str) and 'u' in al:
        e('%it0 = index.cmp eq, %it, %c0 : index')
        e('scf.if %it0 {')
        fill('%c0', '%c0')
        e('} else {')
        fill('%c1', '%c0')
        e('}')
        e(BAR)
        products('%c0')
    else:
        if pair:
            e('%f_it = index.madd %it, %it_mul, %f_win : index')
        fill('%f_it' if pair else '%it', '%c0')
        e(BAR)
        products('%c0')
    if not ra:
        e(BAR)
        e('scf.yield %an : vector<32xf32>')
        e('}')

    # epilogue. A tile is 8 fours: four v = 4 * (j / 2) + 2 * b4 + j % 2 is row
    # r0+8j, channels lc0+16*b4..+3.
    def acc4(v, x='%acc'):
        return e.v(f'vector.slice {x}[{4 * v}] : vector<32xf32> -> vector<4xf32>')

    def park():
        e('scf.if %group_live {')
        for v in range(8):
            e(f'vector.store {acc4(v)}, %ar[%slot, %role, %c{v}, %lane, %c0] : vector<4xf32>, {arena}')
        e('}')
        e(BAR)
        if inv:
            e('%slot0 = index.assume %slot [range(%slot, 0, 3)] : index')
            return
        e('%slot1 = index.mul %rg, %ks : index')
        e('%slot0 = index.assume %slot1 [range(%slot1, 0, 3)] : index')

    def total(role, v='%v'):
        e.n += 1
        i = e.n
        f = e.v(f'vector.load %ar[%slot0, {role}, {v}, %lane, %c0] : {arena} -> vector<4xf32>')
        if inv:
            return f
        e(f'%sum{i} = scf.for %q{i} = [%c1 to %ks step %c1](%sa{i} = {f} : vector<4xf32>) -> (vector<4xf32>) {{')
        s0 = e.add('%slot0', f'%q{i}')
        s = e.v(f'index.assume {s0} [range({s0}, 0, 3)] : index')
        o = e.v(f'vector.load %ar[{s}, {role}, {v}, %lane, %c0] : {arena} -> vector<4xf32>')
        n = e.v(f'vector.addf %sa{i}, {o} : vector<4xf32>')
        e(f'scf.yield {n} : vector<4xf32>')
        e('}')
        return f'%sum{i}'

    members = '''%mem0 = index.madd ROLE, %ks, %kq : index
%nv = index.div %c4, %ks : index
%vlo = index.mul %mem0, %nv : index''' if not inv else '''%nv_1 = scf.select %small, %c2, %c4 : index
%nv = scf.select %quarter, %c1, %nv_1 : index
%vlo = index.mul ROLE, %nv : index'''
    if gate:
        park()
        if pair:
            # A pair's tile has its rows' gate sums in fours 0 1 4 5 and their up sums in 2 3 6 7.
            e('%mem_r = scf.select %pair, %c0, %role : index')
            e(members.replace('ROLE', '%mem_r'))
            e('''
%vhi = index.add %vlo, %nv : index
scf.if %group_live {
scf.for %v0 = [%vlo to %vhi step %c1] {
%v = index.assume %v0 [range(%v0, 0, 7)] : index
%vj_lo = index.rem %v, %c2 : index
%vj_hi = index.div %v, %c4 : index
%vj_1 = index.madd %vj_hi, %c2, %vj_lo : index
%vj = scf.select %pair, %v, %vj_1 : index
%vb0 = index.div %v, %c2 : index
%vb_1 = index.rem %vb0, %c2 : index
%vb = scf.select %pair, %c0, %vb_1 : index
%vg_hi = index.div %v, %c2 : index
%vg_2 = index.madd %vg_hi, %c4, %vj_lo : index
%vg_s = scf.select %pair, %vg_2, %v : index
%vg = index.assume %vg_s [range(%vg_s, 0, 7)] : index
%vu_2 = index.add %vg_2, %c2 : index
%vu_s = scf.select %pair, %vu_2, %v : index
%vu = index.assume %vu_s [range(%vu_s, 0, 7)] : index
%g_role = scf.select %pair, %role, %c0 : index
%u_role = scf.select %pair, %role, %c1 : index
%vr = index.madd %vj, %c8, %row_at : index
%vl = index.cmp ult, %vr, %live : index
scf.if %vl {''')
        else:
            e(members.replace('ROLE', '%role'))
            e('''
%vhi = index.add %vlo, %nv : index
scf.if %group_live {
scf.for %v0 = [%vlo to %vhi step %c1] {
%v = index.assume %v0 [range(%v0, 0, 7)] : index
%vj_lo = index.rem %v, %c2 : index
%vj_hi = index.div %v, %c4 : index
%vj = index.madd %vj_hi, %c2, %vj_lo : index
%vb0 = index.div %v, %c2 : index
%vb = index.rem %vb0, %c2 : index
%vr = index.madd %vj, %c8, %row_at : index
%vl = index.cmp ult, %vr, %live : index
scf.if %vl {''')
        g, u = (total('%g_role', '%vg'), total('%u_role', '%vu')) if pair else (total('%c0'), total('%c1'))
        hs = []
        for i in range(4):
            gv = e.v(f'vector.extract {g}[{i}] : vector<4xf32> -> f32')
            uv = e.v(f'vector.extract {u}[{i}] : vector<4xf32> -> f32')
            ng = e.v(f'scalar.negf {gv} : f32')
            ex = e.v(f'scalar.expf<afn> {ng} : f32')
            dn = e.v(f'scalar.addf %one, {ex} : f32')
            si = e.v(f'scalar.divf {gv}, {dn} : f32')
            pr = e.v(f'scalar.mulf {si}, {uv} : f32')
            hs.append(e.v(f'scalar.fptrunc {pr} : f32 to f16'))
        o4 = e.v('vector.from_elements ' + ', '.join(hs) + ' : vector<4xf16>')
        e('''
%vs0 = index.add %vr, %c2 : index
%vs = index.assume %vs0 [range(%vs0, 2, 129)] : index
%vw = view.load %records[%rec, %vs] : view<[%rcap]x130xi32> -> i32
%vrv = index.cast %vw : i32 to index
%vroute = index.assume %vrv [ge(%vrv, 0), lt(%vrv, %routes)] : index
%vc0 = index.add %tile_base, %lc0 : index
%vc1 = index.madd VB, %c16, %vc0 : index
%cm4 = index.sub %nchan, %c4 : index
%vc = index.assume %vc1 [ge(%vc1, 0), le(%vc1, %cm4)] : index'''.replace('VB', e.add('%vb', '%cb') if inv else '%vb'))
        e(f'vector.store {o4}, %out_v[%vroute, %vc] : vector<4xf16>, {outview}')
        e('}\n}\n}')
        e(BAR)
    else:
        # A split record: the first SIMD group of each row group adds up the parts.
        if not pair and not inv:
            e('%split = index.cmp ugt, %ks, %c1 : index')
        if not inv:
            e('%root = index.cmp eq, %kq, %c0 : index')
            e(f'%fin = scf.if {"%split_any" if pair else "%split"} -> (vector<32xf32>) {{')   # the same for a whole workgroup
            park()
            e('%rs = scf.if %root -> (vector<32xf32>) {')
            e('%rt = scf.for %q = [%c1 to %ks step %c1](%ra = %acc : vector<32xf32>) -> (vector<32xf32>) {')
            e('%qs0 = index.add %slot0, %q : index')
            e('%qs = index.assume %qs0 [range(%qs0, 0, 3)] : index')
            o = e.concat([e.v(f'vector.load %ar[%qs, %role, %c{v}, %lane, %c0] : {arena} -> vector<4xf32>') for v in range(8)], 4, 'f32')
            n = e.v(f'vector.addf %ra, {o} : vector<32xf32>')
            e(f'scf.yield {n} : vector<32xf32>')
            e('}')
            e('scf.yield %rt : vector<32xf32>')
            e('} else {')
            e('scf.yield %acc : vector<32xf32>')
            e('}')
            e(BAR)
            e('scf.yield %rs : vector<32xf32>')
            e('} else {')
            e('scf.yield %acc : vector<32xf32>')
            e('}')
        if inv:
            e('''
%oc1 = index.add %tile_base, %lc0 : index
%oc0 = index.madd %cb, %c16, %oc1 : index
%cm4 = index.sub %nchan, %c4 : index
%wide_t = scalar.constant true : i1
%wide = scalar.xori %quarter, %wide_t : i1''')
        else:
            e('''
%oc0 = index.add %tile_base, %lc0 : index
%cm4 = index.sub %nchan, %c4 : index
scf.if %root {''')
        for j in range(4):
            e(f'scf.if %rl_{j} {{')
            for b in range(2):
                if inv and b:
                    e('scf.if %wide {')
                o = e.v(f'vector.fptrunc {acc4(4 * (j // 2) + 2 * b + j % 2, "%acc" if inv else "%fin")} : vector<4xf32> to vector<4xbf16>')
                c = e.add('%oc0', '%c16') if b else '%oc0'
                ca = e.v(f'index.assume {c} [ge({c}, 0), le({c}, %cm4)] : index')
                e(f'vector.store {o}, %out_v[%row_{j}, {ca}] : vector<4xbf16>, {outview}')
                if inv and b:
                    e('}')
            e('}')
        if not inv:
            e('}')
        e('}')
    if pair:
        e('}\n}' if gate else '}')
    e('}')
    e('func.return')
    e.L.append('}')
    return '\n'.join(e.L) + '\n'


GATE_DEF = '''
kernel.def target(@{target}) @{name}(%active_rows: index) {{
  %c0 = index.constant 0 : index %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index %c127 = index.constant 127 : index %c128 = index.constant 128 : index %c256 = index.constant 256 : index
  %capacity = config.get @flash_next.token_count : index
  %experts = config.get @flash_next.moe.expert_count : index
  %top_k = config.get @flash_next.moe.top_k : index
  %dim = config.get @flash_next.moe.ffn_size : index
  %tiles = index.div %dim, %c32 : index
  %routes = index.mul %capacity, %top_k : index
  %r127 = index.add %routes, %c127 : index
  %full = index.div %r127, %c128 : index
  %upper = index.add %experts, %full : index
  %lt = index.cmp ult, %routes, %upper : index
  %mrecs = scf.select %lt, %routes, %upper : index
  %mwg = index.mul %mrecs, %tiles : index
  %live = index.cmp ugt, %active_rows, %c0 : index
  %wgs = scf.select %live, %mwg, %c0 : index
  kernel.launch.config workgroups(%wgs, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%input: buffer, %tasks: buffer, %gate: buffer, %up: buffer, %output: buffer) {{
  func.call @{body}(%input, %tasks, %gate, %up, %output) : (buffer, buffer, buffer, buffer, buffer)
  kernel.return
}}
'''
DECL = '''
template.decl @flash_next.q4_moe_schedule(%contraction: index, %format: index, %tile_rows: index, %tile_columns: index, %wave_rows: index, %wave_columns: index, %pipeline_depth: index, %input: buffer, %tasks: buffer, %weight: buffer, %up_weight: buffer, %output: buffer)
'''
DOWN_DEF = '''
template.def<@flash_next.q4_moe_schedule> device requires [#target.matrix.mma<m = 32, n = 32, k = 32, lhs = f16, rhs = f16, accumulator = f32>] priority(43) @q4_moe_down_q{b}k_mg_{s}(%contraction: index, %format: index, %tile_rows: index, %tile_columns: index, %wave_rows: index, %wave_columns: index, %pipeline_depth: index, %input: buffer, %tasks: buffer, %weight: buffer, %up_weight: buffer, %output: buffer) where [eq(%contraction, 1), eq(%format, {f}), eq(%tile_rows, 128), eq(%tile_columns, 128), eq(%wave_rows, 1), eq(%wave_columns, 8), eq(%pipeline_depth, 1)] {{
  func.call @{body}(%input, %tasks, %weight, %output) : (buffer, buffer, buffer, buffer)
  template.return
}}
'''
HEAD = '''// Routed MoE prefill {what}. Written by metal_variants/gen_moe_mg.py; do not
// edit by hand. Opt-in through make_pkg_metal.py {flag}.

'''


def main():
    for db in (True, False):
        s = 'db' if db else 'sb'
        t = '_mg' + s
        txt = HEAD.format(what='gate and up kernels', flag='--metal-moe-mg-' + s) + CONFIG + QK + f'\nmetal.target<apple9> @moe_mg_{s}_metal {{subgroup_size = 32}}\n' + AFFINE
        for f in (4, 5):
            n = f'qwen4_moe_mg_gate_q{f}k_{s}'
            txt += '\n' + body(True, f, db, n) + GATE_DEF.format(target=f'moe_mg_{s}_metal', name=f'q4_moe_gate_bf16_q{f}k', body=n)
        (OUT / f'qwen4_moe_mg_gate_{s}.loom').write_text(txt.replace('{T}', t))
        txt = HEAD.format(what='down kernels', flag='--metal-moe-mg-down-' + s) + CONFIG + QK + DECL + AFFINE + Q6
        for f in (5, 6):
            n = f'qwen4_moe_mg_down_q{f}k_{s}'
            txt += '\n' + body(False, f, db, n) + DOWN_DEF.format(b=f, f={5: 3, 6: 4}[f], body=n, s=s)
        (OUT / f'qwen4_moe_mg_down_{s}.loom').write_text(txt.replace('{T}', '_mgd' + s))
    # The Q5_K down alone: on device the Q6_K one is slower than the kernel it replaces.
    n = 'qwen4_moe_mg_down_q5k_sb'
    txt = HEAD.format(what='Q5_K down kernel', flag='--metal-moe-mg-down-sb5') + CONFIG + QK + DECL + AFFINE
    txt += '\n' + body(False, 5, False, n) + DOWN_DEF.format(b=5, f=3, body=n, s='sb')
    (OUT / 'qwen4_moe_mg_down_sb5.loom').write_text(txt.replace('{T}', '_mgdsb'))
    # Q5_K as sb5, and Q6_K with word loads (sl6: and read-ahead, as sl).
    for s, al in (('sb6', True), ('sb7', 'w'), ('sb8', 'h'), ('sb9', 'wh'), ('sb10', 'u'), ('sl6', True)):
        txt = HEAD.format(what='down kernels', flag=f'--metal-moe-mg-down-{s}') + CONFIG + QK + DECL + AFFINE + Q6
        for f in (5, 6):
            n = f'qwen4_moe_mg_down_q{f}k_{s}'
            txt += '\n' + body(False, f, False, n, al=al if f == 6 else False, ra=s == 'sl6' and f == 6) + DOWN_DEF.format(b=f, f={5: 3, 6: 4}[f], body=n, s=s)
        (OUT / f'qwen4_moe_mg_down_{s}.loom').write_text(txt.replace('{T}', '_mgd' + s))
    txt = HEAD.format(what='gate and up kernels', flag='--metal-moe-mg-gate-sl') + CONFIG + QK + '\nmetal.target<apple9> @moe_mg_sl_metal {subgroup_size = 32}\n' + AFFINE
    for f in (4, 5):
        n = f'qwen4_moe_mg_gate_q{f}k_sl'
        txt += '\n' + body(True, f, False, n, ra=True) + GATE_DEF.format(target='moe_mg_sl_metal', name=f'q4_moe_gate_bf16_q{f}k', body=n)
    (OUT / 'qwen4_moe_mg_gate_sl.loom').write_text(txt.replace('{T}', '_mgsl'))
    txt = HEAD.format(what='down kernels', flag='--metal-moe-mg-down-sl') + CONFIG + QK + DECL + AFFINE + Q6
    for f in (5, 6):
        n = f'qwen4_moe_mg_down_q{f}k_sl'
        txt += '\n' + body(False, f, False, n, al=f == 6, ra=True) + DOWN_DEF.format(b=f, f={5: 3, 6: 4}[f], body=n, s='sl')
    (OUT / 'qwen4_moe_mg_down_sl.loom').write_text(txt.replace('{T}', '_mgdsl'))

    # sb gates and sb7 downs with 16-row tiles.
    txt = HEAD.format(what='gate and up kernels', flag='--metal-moe-mg-m16') + CONFIG + QK + '\nmetal.target<apple9> @moe_mg_m16_metal {subgroup_size = 32}\n' + AFFINE
    for f in (4, 5):
        n = f'qwen4_moe_mg_gate_q{f}k_m16'
        txt += '\n' + body(True, f, False, n, m16=True) + GATE_DEF.format(target='moe_mg_m16_metal', name=f'q4_moe_gate_bf16_q{f}k', body=n)
    (OUT / 'qwen4_moe_mg_gate_m16.loom').write_text(txt.replace('{T}', '_mgm16'))
    txt = HEAD.format(what='down kernels', flag='--metal-moe-mg-m16') + CONFIG + QK + DECL + AFFINE + Q6
    for f in (5, 6):
        n = f'qwen4_moe_mg_down_q{f}k_m16'
        txt += '\n' + body(False, f, False, n, al='w' if f == 6 else False, m16=True) + DOWN_DEF.format(b=f, f={5: 3, 6: 4}[f], body=n, s='m16')
    (OUT / 'qwen4_moe_mg_down_m16.loom').write_text(txt.replace('{T}', '_mgdm16'))
    # m16, two records of one expert to a workgroup.
    txt = HEAD.format(what='gate and up kernels', flag='--metal-moe-mg-pair-gate') + CONFIG + QK + '\nmetal.target<apple9> @moe_mg_pr_metal {subgroup_size = 32}\n' + AFFINE
    for f in (4, 5):
        n = f'qwen4_moe_mg_gate_q{f}k_pr'
        txt += '\n' + body(True, f, False, n, m16=True, pair=True) + GATE_DEF.format(target='moe_mg_pr_metal', name=f'q4_moe_gate_bf16_q{f}k', body=n)
    (OUT / 'qwen4_moe_mg_gate_pr.loom').write_text(txt.replace('{T}', '_mgpr'))
    txt = HEAD.format(what='down kernels', flag='--metal-moe-mg-pair-down') + CONFIG + QK + DECL + AFFINE + Q6
    for f in (5, 6):
        n = f'qwen4_moe_mg_down_q{f}k_pr'
        txt += '\n' + body(False, f, False, n, al='w' if f == 6 else False, m16=True, pair=True) + DOWN_DEF.format(b=f, f={5: 3, 6: 4}[f], body=n, s='pr')
    (OUT / 'qwen4_moe_mg_down_pr.loom').write_text(txt.replace('{T}', '_mgdpr'))

    # m16 and pr with one K order for every record size.
    for s, like, pair in (('ci', 'm16', False), ('cp', 'pr', True)):
        txt = HEAD.format(what='gate and up kernels', flag='--metal-moe-mg-inv') + CONFIG + QK + f'\nmetal.target<apple9> @moe_mg_{s}_metal {{subgroup_size = 32}}\n' + AFFINE
        for f in (4, 5):
            n = f'qwen4_moe_mg_gate_q{f}k_{s}'
            txt += '\n' + body(True, f, False, n, m16=True, pair=pair, inv=True) + GATE_DEF.format(target=f'moe_mg_{s}_metal', name=f'q4_moe_gate_bf16_q{f}k', body=n)
        (OUT / f'qwen4_moe_mg_gate_{s}.loom').write_text(txt.replace('{T}', '_mg' + s))
        txt = HEAD.format(what='down kernels', flag='--metal-moe-mg-inv') + CONFIG + QK + DECL + AFFINE + Q6
        for f in (5, 6):
            n = f'qwen4_moe_mg_down_q{f}k_{s}'
            txt += '\n' + body(False, f, False, n, al='w' if f == 6 else False, m16=True, pair=pair, inv=True) + DOWN_DEF.format(b=f, f={5: 3, 6: 4}[f], body=n, s=s)
        (OUT / f'qwen4_moe_mg_down_{s}.loom').write_text(txt.replace('{T}', '_mgd' + s))


main()
