const std = @import("std");
const matmul = @import("../math/matmul.zig");
const pool_mod = @import("../pool.zig");
const vm = @import("../math/vmath.zig");
const V8 = vm.V8;

comptime {
    // カーネルは AVX2 と FMA の命令を直接書いている。
    const x86 = std.Target.x86;
    const cpu = @import("builtin").cpu;
    if (cpu.arch != .x86_64 or !x86.featureSetHasAll(cpu.features, .{ .avx2, .fma }))
        @compileError("AVX2 と FMA を持つ x86-64 が要る。ほかのPC向けに作るときは -Dcpu=x86_64_v3 を付ける");
}

pub const ThreadPool = pool_mod.ThreadPool;

pub const E2M1_TWICE_LUT: [16]i8 align(16) = .{
    0, 1,  2,  3,  4,  6,  8,  12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

// Shifted by +12 so all values are unsigned [0..24] for AVX2 vpmaddubsw (u8 * i8 -> i16)
pub const E2M1_PLUS12_LUT32: [32]u8 align(32) = .{
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
};

pub const ONES_I16_16: [16]i16 align(32) = @splat(1);
pub const MASK_0F_16: [16]u8 align(16) = @splat(0x0F);

fn buildE4M3Lut() [256]f32 {
    @setEvalBranchQuota(10000);
    var lut: [256]f32 = undefined;
    for (0..256) |i| {
        const b: u8 = @intCast(i);
        const sign: f32 = if ((b & 0x80) != 0) -1.0 else 1.0;
        const exp: u8 = (b >> 3) & 0x0F;
        const mant: u8 = b & 0x07;
        if (exp == 15 and mant == 7) {
            lut[i] = 0.0;
        } else if (exp == 0) {
            lut[i] = sign * @as(f32, @floatFromInt(mant)) * (1.0 / 512.0);
        } else {
            const e: i32 = @as(i32, exp) - 7;
            const m: f32 = 1.0 + @as(f32, @floatFromInt(mant)) * 0.125;
            lut[i] = sign * std.math.ldexp(m, e);
        }
    }
    return lut;
}

pub const E4M3_LUT: [256]f32 = buildE4M3Lut();

pub inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub inline fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

pub inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

pub inline fn softplus(x: f32) f32 {
    if (x > 20.0) return x;
    return @log(1.0 + @exp(x));
}

/// 1 / rms(x)
pub fn invRms(x: []const f32, eps: f32) f32 {
    return 1.0 / @sqrt(vm.dot(x, x) / @as(f32, @floatFromInt(x.len)) + eps);
}

/// RMSNorm: out[i] = x[i] * rsqrt(mean(x^2) + eps) * (weight[i] if provided)
pub fn rmsnorm(out: []f32, x: []const f32, weight: ?[]align(1) const f32, eps: f32) void {
    const inv = invRms(x, eps);
    if (weight) |w| {
        for (out, x, w) |*o, v, s| o.* = v * inv * s;
    } else {
        for (out, x) |*o, v| o.* = v * inv;
    }
}

/// Dot product of one bf16 row [k] with f32 vector x [k], SIMD-accelerated.
pub fn dotBf16Row(w_row: [*]align(1) const u16, x: [*]const f32, k: usize) f32 {
    const U8_16 = @Vector(8, u16);
    const U8_32 = @Vector(8, u32);
    var acc0: V8 = @splat(0.0);
    var acc1: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= k) : (i += 16) {
        const b0: U8_16 = w_row[i..][0..8].*;
        const b1: U8_16 = w_row[i + 8 ..][0..8].*;
        const w0: V8 = @bitCast(@as(U8_32, b0) << @splat(16));
        const w1: V8 = @bitCast(@as(U8_32, b1) << @splat(16));
        const x0: V8 = x[i..][0..8].*;
        const x1: V8 = x[i + 8 ..][0..8].*;
        acc0 = @mulAdd(V8, w0, x0, acc0);
        acc1 = @mulAdd(V8, w1, x1, acc1);
    }
    var sum: f32 = @reduce(.Add, acc0 + acc1);
    while (i < k) : (i += 1) {
        sum += bf16ToF32(w_row[i]) * x[i];
    }
    return sum;
}

// --------------------------------------------------------------------------- NVFP4 AVX2 dp4a
/// 16要素ごとに -127..127 へ丸める。bias は、重みの符号を 12 ずらして符号なしにした分の補正。
pub fn quantizeSlice(x: []const f32, q: []i8, scale: []f32, bias: []i32) void {
    const V = @Vector(16, f32);
    for (0..x.len / 16) |b| {
        const v: V = x[b * 16 ..][0..16].*;
        const peak = @reduce(.Max, @abs(v));
        const inv = if (peak > 0.0) 127.0 / peak else 0.0;
        const y = @min(@max(@round(v * @as(V, @splat(inv))), @as(V, @splat(-127.0))), @as(V, @splat(127.0)));
        const codes: @Vector(16, i32) = @intFromFloat(y);
        q[b * 16 ..][0..16].* = @as(@Vector(16, i8), @intCast(codes));
        scale[b] = peak / 127.0;
        bias[b] = 12 * @reduce(.Add, codes);
    }
}

const Dp4aArgs = extern struct {
    w_base: [*]const u8,
    s_base: [*]const u8,
    w_stride: usize,
    s_stride: usize,
    xq: [*]const i8,
    x_scale: [*]const f32,
    x_bias: [*]const i32,
    e4m3: [*]const f32,
    lut: [*]const u8,
    ones: [*]const i16,
    mask: [*]const u8,
    n_pairs: usize,
    out_acc: *[8]f32,
};

pub fn dotFourRowsAvx2Dp4a(
    w_base: [*]const u8,
    s_base: [*]const u8,
    w_stride: usize,
    s_stride: usize,
    xq: [*]const i8,
    x_scale: [*]const f32,
    x_bias: [*]const i32,
    k: usize,
    g_half: f32,
) [4]f32 {
    var acc: [8]f32 align(32) = @splat(0.0);
    var args = Dp4aArgs{
        .w_base = w_base,
        .s_base = s_base,
        .w_stride = w_stride,
        .s_stride = s_stride,
        .xq = xq,
        .x_scale = x_scale,
        .x_bias = x_bias,
        .e4m3 = &E4M3_LUT,
        .lut = &E2M1_PLUS12_LUT32,
        .ones = &ONES_I16_16,
        .mask = &MASK_0F_16,
        .n_pairs = k / 32,
        .out_acc = &acc,
    };

    asm volatile (
        \\mov 0(%[a]), %%r8
        \\mov 16(%[a]), %%rax
        \\lea (%%r8, %%rax, 1), %%r9
        \\lea (%%r9, %%rax, 1), %%r10
        \\lea (%%r10, %%rax, 1), %%r11
        \\mov 8(%[a]), %%r12
        \\mov 24(%[a]), %%rax
        \\lea (%%r12, %%rax, 1), %%r13
        \\lea (%%r13, %%rax, 1), %%r14
        \\lea (%%r14, %%rax, 1), %%r15
        \\mov 64(%[a]), %%rax
        \\vmovdqa (%%rax), %%ymm15
        \\mov 72(%[a]), %%rax
        \\vmovdqa (%%rax), %%ymm13
        \\mov 80(%[a]), %%rax
        \\vmovdqa (%%rax), %%xmm14
        \\vxorps %%ymm12, %%ymm12, %%ymm12
        \\mov 32(%[a]), %%rsi
        \\mov 56(%[a]), %%rdx
        \\xor %%rcx, %%rcx
        \\1:
        \\vmovdqu (%%rsi), %%ymm11
        \\vmovdqu (%%r8), %%xmm4
        \\vpand %%xmm14, %%xmm4, %%xmm5
        \\vpsrlw $4, %%xmm4, %%xmm6
        \\vpand %%xmm14, %%xmm6, %%xmm6
        \\vpunpcklbw %%xmm6, %%xmm5, %%xmm0
        \\vpunpckhbw %%xmm6, %%xmm5, %%xmm4
        \\vinserti128 $1, %%xmm4, %%ymm0, %%ymm0
        \\vpshufb %%ymm0, %%ymm15, %%ymm0
        \\vpmaddubsw %%ymm11, %%ymm0, %%ymm0
        \\vpmaddwd %%ymm13, %%ymm0, %%ymm0
        \\vmovdqu (%%r9), %%xmm4
        \\vpand %%xmm14, %%xmm4, %%xmm5
        \\vpsrlw $4, %%xmm4, %%xmm6
        \\vpand %%xmm14, %%xmm6, %%xmm6
        \\vpunpcklbw %%xmm6, %%xmm5, %%xmm1
        \\vpunpckhbw %%xmm6, %%xmm5, %%xmm4
        \\vinserti128 $1, %%xmm4, %%ymm1, %%ymm1
        \\vpshufb %%ymm1, %%ymm15, %%ymm1
        \\vpmaddubsw %%ymm11, %%ymm1, %%ymm1
        \\vpmaddwd %%ymm13, %%ymm1, %%ymm1
        \\vmovdqu (%%r10), %%xmm4
        \\vpand %%xmm14, %%xmm4, %%xmm5
        \\vpsrlw $4, %%xmm4, %%xmm6
        \\vpand %%xmm14, %%xmm6, %%xmm6
        \\vpunpcklbw %%xmm6, %%xmm5, %%xmm2
        \\vpunpckhbw %%xmm6, %%xmm5, %%xmm4
        \\vinserti128 $1, %%xmm4, %%ymm2, %%ymm2
        \\vpshufb %%ymm2, %%ymm15, %%ymm2
        \\vpmaddubsw %%ymm11, %%ymm2, %%ymm2
        \\vpmaddwd %%ymm13, %%ymm2, %%ymm2
        \\vmovdqu (%%r11), %%xmm4
        \\vpand %%xmm14, %%xmm4, %%xmm5
        \\vpsrlw $4, %%xmm4, %%xmm6
        \\vpand %%xmm14, %%xmm6, %%xmm6
        \\vpunpcklbw %%xmm6, %%xmm5, %%xmm3
        \\vpunpckhbw %%xmm6, %%xmm5, %%xmm4
        \\vinserti128 $1, %%xmm4, %%ymm3, %%ymm3
        \\vpshufb %%ymm3, %%ymm15, %%ymm3
        \\vpmaddubsw %%ymm11, %%ymm3, %%ymm3
        \\vpmaddwd %%ymm13, %%ymm3, %%ymm3
        \\vphaddd %%ymm1, %%ymm0, %%ymm0
        \\vphaddd %%ymm3, %%ymm2, %%ymm2
        \\vphaddd %%ymm2, %%ymm0, %%ymm0
        \\mov 48(%[a]), %%rax
        \\vbroadcastss (%%rax, %%rcx, 8), %%xmm4
        \\vbroadcastss 4(%%rax, %%rcx, 8), %%xmm5
        \\vinserti128 $1, %%xmm5, %%ymm4, %%ymm4
        \\vpsubd %%ymm4, %%ymm0, %%ymm0
        \\vcvtdq2ps %%ymm0, %%ymm0
        \\mov 40(%[a]), %%rax
        \\vbroadcastss (%%rax, %%rcx, 8), %%xmm4
        \\vbroadcastss 4(%%rax, %%rcx, 8), %%xmm5
        \\vinserti128 $1, %%xmm5, %%ymm4, %%ymm4
        \\vmulps %%ymm4, %%ymm0, %%ymm0
        \\movzbl (%%r12, %%rcx, 2), %%eax
        \\vmovss (%%rdx, %%rax, 4), %%xmm4
        \\movzbl (%%r13, %%rcx, 2), %%eax
        \\vinsertps $0x10, (%%rdx, %%rax, 4), %%xmm4, %%xmm4
        \\movzbl (%%r14, %%rcx, 2), %%eax
        \\vinsertps $0x20, (%%rdx, %%rax, 4), %%xmm4, %%xmm4
        \\movzbl (%%r15, %%rcx, 2), %%eax
        \\vinsertps $0x30, (%%rdx, %%rax, 4), %%xmm4, %%xmm4
        \\movzbl 1(%%r12, %%rcx, 2), %%eax
        \\vmovss (%%rdx, %%rax, 4), %%xmm5
        \\movzbl 1(%%r13, %%rcx, 2), %%eax
        \\vinsertps $0x10, (%%rdx, %%rax, 4), %%xmm5, %%xmm5
        \\movzbl 1(%%r14, %%rcx, 2), %%eax
        \\vinsertps $0x20, (%%rdx, %%rax, 4), %%xmm5, %%xmm5
        \\movzbl 1(%%r15, %%rcx, 2), %%eax
        \\vinsertps $0x30, (%%rdx, %%rax, 4), %%xmm5, %%xmm5
        \\vinserti128 $1, %%xmm5, %%ymm4, %%ymm4
        \\vfmadd231ps %%ymm4, %%ymm0, %%ymm12
        \\add $16, %%r8
        \\add $16, %%r9
        \\add $16, %%r10
        \\add $16, %%r11
        \\add $32, %%rsi
        \\inc %%rcx
        \\cmp 88(%[a]), %%rcx
        \\jb 1b
        \\mov 96(%[a]), %%rax
        \\vmovaps %%ymm12, (%%rax)
        :
        : [a] "{rdi}" (&args),
        : .{
          .rax = true,
          .rcx = true,
          .rdx = true,
          .rsi = true,
          .r8 = true,
          .r9 = true,
          .r10 = true,
          .r11 = true,
          .r12 = true,
          .r13 = true,
          .r14 = true,
          .r15 = true,
          .ymm0 = true,
          .ymm1 = true,
          .ymm2 = true,
          .ymm3 = true,
          .ymm4 = true,
          .ymm5 = true,
          .ymm6 = true,
          .ymm11 = true,
          .ymm12 = true,
          .ymm13 = true,
          .ymm14 = true,
          .ymm15 = true,
          .memory = true,
          .cc = true,
        });

    return .{
        (acc[0] + acc[4]) * g_half,
        (acc[1] + acc[5]) * g_half,
        (acc[2] + acc[6]) * g_half,
        (acc[3] + acc[7]) * g_half,
    };
}

// --------------------------------------------------------------------------- GDN single-step recurrence
/// 1層ぶんの GDN の1ステップ。状態と直近3ステップの入力をその場で更新する。
pub const GdnStep = struct {
    out: []f32, // [v_heads * hd]
    mixed: []const f32, // [conv_dim + value_dim + 2 * v_heads]
    conv_w: []const f32, // [4, conv_dim]
    a_log: []align(1) const f32, // [v_heads]
    dt_bias: []align(1) const f32, // [v_heads]
    out_weight: []align(1) const f32, // [hd]
    state: []f32, // [v_heads, hd, hd]
    tail: []f32, // [3, conv_dim]
    conv: []f32, // [conv_dim] 作業用
    qk_heads: usize,
    v_heads: usize,
    hd: usize,

    const CHUNK = 768;
    const MAX_HD = 256;

    pub fn run(self: *const GdnStep, pool: *ThreadPool) void {
        matmul.parallelFor(pool, matmul.panels(self.conv.len, CHUNK), self, convolve);
        for (0..2 * self.qk_heads) |h| { // q と k を L2 正規化
            const row = self.conv[h * self.hd ..][0..self.hd];
            const inv = 1.0 / @sqrt(vm.dot(row, row) + 1e-6);
            for (row) |*v| v.* *= inv;
        }
        matmul.parallelFor(pool, self.v_heads, self, updateHead);
    }

    /// 4点の因果的な畳み込みと SiLU。
    fn convolve(self: *const GdnStep, chunk: usize) void {
        const n = self.conv.len;
        const w = self.conv_w;
        const t = self.tail;
        var i = chunk * CHUNK;
        const end = @min(i + CHUNK, n);
        while (i < end) : (i += 8) {
            const t1: V8 = t[n + i ..][0..8].*;
            const t2: V8 = t[2 * n + i ..][0..8].*;
            const t3: V8 = self.mixed[i..][0..8].*;
            var s = @as(V8, t[i..][0..8].*) * @as(V8, w[i..][0..8].*);
            s = @mulAdd(V8, t1, w[n + i ..][0..8].*, s);
            s = @mulAdd(V8, t2, w[2 * n + i ..][0..8].*, s);
            s = @mulAdd(V8, t3, w[3 * n + i ..][0..8].*, s);
            self.conv[i..][0..8].* = vm.silu(s);
            t[i..][0..8].* = t1;
            t[n + i ..][0..8].* = t2;
            t[2 * n + i ..][0..8].* = t3;
        }
    }

    /// 値の頭1つ: 状態を減衰させ、k との差分を書き込み、q で読む。
    fn updateHead(self: *const GdnStep, vh: usize) void {
        const hd = self.hd;
        const inner = self.qk_heads * hd;
        const conv_dim = self.conv.len;
        const qk = vh / (self.v_heads / self.qk_heads);
        const q = self.conv[qk * hd ..][0..hd];
        const k = self.conv[inner + qk * hd ..][0..hd];
        const v = self.conv[2 * inner + vh * hd ..][0..hd];
        const gates = self.mixed[conv_dim..];
        const z = gates[vh * hd ..][0..hd];
        const a = gates[self.v_heads * hd + vh];
        const b = gates[self.v_heads * hd + self.v_heads + vh];
        const st = self.state[vh * hd * hd ..][0 .. hd * hd];
        const o = self.out[vh * hd ..][0..hd];

        const decay: V8 = @splat(@exp(-@exp(self.a_log[vh]) * softplus(a + self.dt_bias[vh])));
        const beta: V8 = @splat(sigmoid(b));

        // read[j] = sum_i decay * state[i, j] * k[i]
        var read: [MAX_HD]f32 = @splat(0.0);
        for (0..hd) |i| {
            const row = st[i * hd ..][0..hd];
            const vk: V8 = @splat(k[i]);
            var j: usize = 0;
            while (j + 8 <= hd) : (j += 8) {
                const s = @as(V8, row[j..][0..8].*) * decay;
                row[j..][0..8].* = s;
                read[j..][0..8].* = @mulAdd(V8, s, vk, read[j..][0..8].*);
            }
        }
        var j: usize = 0;
        while (j < hd) : (j += 8) read[j..][0..8].* = (@as(V8, v[j..][0..8].*) - @as(V8, read[j..][0..8].*)) * beta;

        // state[i, j] += k[i] * read[j]、o[j] = sum_i state[i, j] * q[i]
        @memset(o, 0.0);
        for (0..hd) |i| {
            const row = st[i * hd ..][0..hd];
            const vk: V8 = @splat(k[i]);
            const vq: V8 = @splat(q[i]);
            j = 0;
            while (j + 8 <= hd) : (j += 8) {
                const s = @mulAdd(V8, vk, read[j..][0..8].*, row[j..][0..8].*);
                row[j..][0..8].* = s;
                o[j..][0..8].* = @mulAdd(V8, s, vq, o[j..][0..8].*);
            }
        }
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        for (o) |*x| x.* *= scale;
        rmsnorm(o, o, self.out_weight, 1e-5);
        j = 0;
        while (j < hd) : (j += 8) o[j..][0..8].* = @as(V8, o[j..][0..8].*) * vm.silu(z[j..][0..8].*);
    }
};

// --------------------------------------------------------------------------- AttnResBank
pub const AttnResBank = struct {
    src: []f32, // [(n_blocks + 1) * dim]
    inv_rms: []f32, // [n_blocks + 1]
    dim: usize,
    max_blocks: usize,
    eps: f32,
    done: usize = 0,

    pub fn init(alloc: std.mem.Allocator, n_blocks: usize, dim: usize, eps: f32) !AttnResBank {
        return .{
            .src = try alloc.alloc(f32, (n_blocks + 1) * dim),
            .inv_rms = try alloc.alloc(f32, n_blocks + 1),
            .dim = dim,
            .max_blocks = n_blocks,
            .eps = eps,
        };
    }

    pub fn deinit(self: *AttnResBank, alloc: std.mem.Allocator) void {
        alloc.free(self.src);
        alloc.free(self.inv_rms);
    }

    pub fn reset(self: *AttnResBank) void {
        self.done = 0;
    }

    pub fn push(self: *AttnResBank, x: []const f32) void {
        const dst = self.src[self.done * self.dim ..][0..self.dim];
        @memcpy(dst, x);
        self.inv_rms[self.done] = invRms(x, self.eps);
        self.done += 1;
    }

    pub fn mixNormed(
        self: *AttnResBank,
        out: []f32,
        partial: []const f32,
        query: []align(1) const f32,
        norm_w: []align(1) const f32,
    ) void {
        const count = self.done + 1;
        var scores: [32]f32 = undefined;
        var max_s: f32 = -std.math.inf(f32);

        for (0..self.done) |b| {
            scores[b] = vm.dot(self.src[b * self.dim ..][0..self.dim], query) * self.inv_rms[b];
            max_s = @max(max_s, scores[b]);
        }
        scores[self.done] = vm.dot(partial, query) * invRms(partial, self.eps);
        max_s = @max(max_s, scores[self.done]);

        var sum_exp: f32 = 0.0;
        for (0..count) |b| {
            scores[b] = @exp(scores[b] - max_s);
            sum_exp += scores[b];
        }
        const inv_sum = 1.0 / sum_exp;
        for (0..count) |b| scores[b] *= inv_sum;

        const w_last = scores[self.done];
        for (0..self.dim) |d| out[d] = partial[d] * w_last;
        for (0..self.done) |b| {
            vm.addScaled(out, self.src[b * self.dim ..][0..self.dim], scores[b]);
        }
        rmsnorm(out, out, norm_w, self.eps);
    }
};

test "rmsnorm and dotBf16Row accuracy" {
    const w_f32 = [_]f32{ 1.0, -2.0, 0.5, 4.0, 0.25, -1.5, 2.0, 0.75, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    var w_bf16: [16]u16 = undefined;
    for (0..16) |i| w_bf16[i] = f32ToBf16(w_f32[i]);

    var x: [16]f32 = undefined;
    for (0..16) |i| x[i] = @as(f32, @floatFromInt(i + 1)) * 0.1;

    var expected: f32 = 0.0;
    for (0..16) |i| expected += bf16ToF32(w_bf16[i]) * x[i];
    try std.testing.expectApproxEqAbs(expected, dotBf16Row(&w_bf16, &x, 16), 1e-4);

    var normed: [16]f32 = undefined;
    rmsnorm(&normed, &x, null, 1e-6);
    var ms: f32 = 0.0;
    for (normed) |v| ms += v * v;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), ms / 16.0, 1e-4);
}
