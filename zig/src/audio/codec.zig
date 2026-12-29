//! ZAC-1 のデコーダ。10 x 4096 の符号(毎秒15フレーム)を 44.1 kHz の波形にする。
//! 公式実装 `zonos3/codec/codec.py` を fp32 で動かしたときと同じ計算をする。
const std = @import("std");
const matmul_mod = @import("../math/matmul.zig");
const pool_mod = @import("../pool.zig");
const GpuTrunk = @import("../gpu/codec.zig").GpuTrunk;
const st_mod = @import("../safetensors.zig");
const vm = @import("../math/vmath.zig");

const SafeTensors = st_mod.SafeTensors;
const ThreadPool = pool_mod.ThreadPool;
const V8 = vm.V8;
const Weight = matmul_mod.Weight;
const matmul = matmul_mod.matmul;
const parallelFor = matmul_mod.parallelFor;

pub const SAMPLE_RATE = 44100;
pub const N_CODEBOOKS = 10;
pub const SAMPLES_PER_FRAME = 2940;
const CODEBOOK_SIZE = 4096;
const CODEBOOK_DIM = 8;
const SEMANTIC_DIM = 768;
pub const LATENT_DIM = 1024;
pub const CONVNEXT_HIDDEN = 2048;
pub const HEAD_WIDTH = 768;
const HOP = 184; // 44.16 kHz での1ヘッドフレーム
const FFT_SIZES = [2]usize{ 736, 2208 };
const MIXER_TAPS = 127;
const RESAMPLE_IN = 736;
const RESAMPLE_OUT = 735;
const RESAMPLE_TAPS = 770;

pub const StageSpec = struct { in: usize, dim: usize, out: ?usize, heads: usize, layers: usize, ffn: usize, context: usize };
pub const STAGES = [5]StageSpec{
    .{ .in = 1024, .dim = 1280, .out = 1280, .heads = 20, .layers = 32, .ffn = 5120, .context = 150 },
    .{ .in = 640, .dim = 768, .out = 768, .heads = 12, .layers = 12, .ffn = 3072, .context = 300 },
    .{ .in = 384, .dim = 768, .out = 768, .heads = 12, .layers = 12, .ffn = 3072, .context = 480 },
    .{ .in = 384, .dim = 768, .out = 768, .heads = 12, .layers = 12, .ffn = 3072, .context = 480 },
    .{ .in = 384, .dim = 768, .out = null, .heads = 12, .layers = 12, .ffn = 3072, .context = 480 },
};

pub const Norm = struct { weight: []f32, bias: []f32, eps: f32 };
const Vq = struct { codebook: []align(1) const f32, out: Weight, bias: []f32, dim: usize };
pub const ConvNeXt = struct {
    taps: []f32, // [7][768]: フレームの並びのまま足せる向き
    dw_bias: []f32,
    norm: Norm,
    up: Weight,
    up_bias: []f32,
    down: Weight,
    down_bias: []f32,
};
pub const Layer = struct { norm1: Norm, qkv: Weight, attn_out: Weight, attn_scale: []f32, norm2: Norm, ffn_in: Weight, ffn_out: Weight, ffn_scale: []f32 };
pub const Stage = struct { input: Weight, layers: []Layer, output: ?Weight };
const Spectrum = struct { proj: Weight, bias: []f32, basis: []f32, window: []f32 };

/// 名前を組み立てながら重みを引く。形が違えばここで止まる。
const Loader = struct {
    st: *const SafeTensors,
    arena: std.mem.Allocator,

    fn get(self: Loader, comptime fmt: []const u8, args: anytype, n: usize) !Weight {
        var buf: [128]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, fmt, args);
        const w: Weight = switch ((try self.st.info(name)).dtype) {
            .bf16 => .{ .bf16 = try self.st.sliceU16(name) },
            .f32 => .{ .f32 = try self.st.sliceF32(name) },
            else => return error.UnsupportedDType,
        };
        if (w.len() != n) return error.TensorShapeMismatch;
        return w;
    }

    fn vec(self: Loader, comptime fmt: []const u8, args: anytype, n: usize) ![]f32 {
        return (try self.get(fmt, args, n)).widen(self.arena);
    }

    fn norm(self: Loader, comptime fmt: []const u8, args: anytype, n: usize, eps: f32) !Norm {
        return .{ .weight = try self.vec(fmt ++ ".weight", args, n), .bias = try self.vec(fmt ++ ".bias", args, n), .eps = eps };
    }

    fn vq(self: Loader, comptime fmt: []const u8, args: anytype, dim: usize) !Vq {
        return .{
            .codebook = switch (try self.get(fmt ++ ".codebook.weight", args, CODEBOOK_SIZE * CODEBOOK_DIM)) {
                .f32 => |s| s,
                .bf16 => return error.UnsupportedDType,
            },
            .out = try self.get(fmt ++ ".out_proj.weight", args, dim * CODEBOOK_DIM),
            .bias = try self.vec(fmt ++ ".out_proj.bias", args, dim),
            .dim = dim,
        };
    }

    fn convnext(self: Loader, comptime fmt: []const u8, i: usize) !ConvNeXt {
        const w = SEMANTIC_DIM; // 量子化器とヘッドは同じ幅
        const dw = try self.get(fmt ++ ".dwconv.weight", .{i}, w * 7);
        const taps = try self.arena.alloc(f32, 7 * w);
        for (0..w) |ch| for (0..7) |j| {
            taps[j * w + ch] = dw.at(ch * 7 + j);
        };
        return .{
            .taps = taps,
            .dw_bias = try self.vec(fmt ++ ".dwconv.bias", .{i}, w),
            .norm = try self.norm(fmt ++ ".norm", .{i}, w, 1e-6),
            .up = try self.get(fmt ++ ".pwconv1.weight", .{i}, CONVNEXT_HIDDEN * w),
            .up_bias = try self.vec(fmt ++ ".pwconv1.bias", .{i}, CONVNEXT_HIDDEN),
            .down = try self.get(fmt ++ ".pwconv2.weight", .{i}, CONVNEXT_HIDDEN * w),
            .down_bias = try self.vec(fmt ++ ".pwconv2.bias", .{i}, w),
        };
    }

    fn stage(self: Loader, s: usize, spec: StageSpec) !Stage {
        const layers = try self.arena.alloc(Layer, spec.layers);
        for (layers, 0..) |*l, i| {
            const p = "transformer_stages.{d}.layers.{d}.";
            const at = .{ s, i };
            l.* = .{
                .norm1 = try self.norm(p ++ "norm1", at, spec.dim, 1e-5),
                .qkv = try self.get(p ++ "qkv.weight", at, 3 * spec.dim * spec.dim),
                .attn_out = try self.get(p ++ "attention_out.weight", at, spec.dim * spec.dim),
                .attn_scale = try self.vec(p ++ "attention_scale", at, spec.dim),
                .norm2 = try self.norm(p ++ "norm2", at, spec.dim, 1e-5),
                .ffn_in = try self.get(p ++ "ffn_input.weight", at, spec.dim * spec.ffn),
                .ffn_out = try self.get(p ++ "ffn_output.weight", at, spec.dim * spec.ffn),
                .ffn_scale = try self.vec(p ++ "ffn_scale", at, spec.dim),
            };
        }
        return .{
            .input = try self.get("transformer_stages.{d}.input_proj.weight", .{s}, spec.in * spec.dim),
            .layers = layers,
            .output = if (spec.out) |o| try self.get("transformer_stages.{d}.output_proj.weight", .{s}, spec.dim * o) else null,
        };
    }

    /// 1フレームの逆実FFTを行列にしたもの。入力は [実部 | 虚部]、出力は窓を掛ける前の波形。
    fn spectrum(self: Loader, i: usize, n: usize) !Spectrum {
        const bins = n / 2 + 1;
        const basis = try self.arena.alloc(f32, n * 2 * bins);
        const window = try self.arena.alloc(f32, n);
        const step = 2.0 * std.math.pi / @as(f64, @floatFromInt(n));
        for (0..n) |t| {
            window[t] = @floatCast(0.5 - 0.5 * @cos(step * @as(f64, @floatFromInt(t))));
            for (0..bins) |k| {
                const angle = step * @as(f64, @floatFromInt(k * t % n));
                const edge = k == 0 or k == n / 2; // 直流とナイキストは1回だけ数え、虚部を使わない
                const gain: f64 = (if (edge) @as(f64, 1.0) else 2.0) / @as(f64, @floatFromInt(n));
                basis[(2 * t) * bins + k] = @floatCast(gain * @cos(angle));
                basis[(2 * t + 1) * bins + k] = if (edge) 0.0 else @floatCast(-gain * @sin(angle));
            }
        }
        return .{
            .proj = try self.get("head.outs.{d}.weight", .{i}, 2 * bins * HEAD_WIDTH),
            .bias = try self.vec("head.outs.{d}.bias", .{i}, 2 * bins),
            .basis = basis,
            .window = window,
        };
    }
};

pub const Decoder = struct {
    st: SafeTensors,
    arena: std.heap.ArenaAllocator,
    semantic: Vq,
    residual: [N_CODEBOOKS - 1]Vq,
    semantic_blocks: [4]ConvNeXt,
    semantic_out: Weight,
    semantic_out_bias: []f32,
    stages: [STAGES.len]Stage,
    head_blocks: [8]ConvNeXt,
    head_norm: Norm,
    spectra: [2]Spectrum,
    mixer: []f32, // [2][127]
    resample: Weight, // [735][770]
    gain: f32,
    /// あれば、計算のほとんどを占める Transformer と ConvNeXt を GPU で計算する。
    trunk: ?*GpuTrunk = null,

    pub fn open(gpa: std.mem.Allocator, path: [*:0]const u8) !Decoder {
        var st = try SafeTensors.open(gpa, path);
        errdefer st.close();
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const l = Loader{ .st = &st, .arena = arena.allocator() };

        const headroom_db = try std.fmt.parseFloat(f64, try st.metadata(l.arena, "headroom_db"));
        var residual: [N_CODEBOOKS - 1]Vq = undefined;
        for (&residual, 0..) |*q, i| q.* = try l.vq("quantizer.residual_quantizers.{d}", .{i}, LATENT_DIM);
        var semantic_blocks: [4]ConvNeXt = undefined;
        for (&semantic_blocks, 0..) |*b, i| b.* = try l.convnext("quantizer.semantic_head.{d}", i);
        var stages: [STAGES.len]Stage = undefined;
        for (&stages, STAGES, 0..) |*s, spec, i| s.* = try l.stage(i, spec);
        var head_blocks: [8]ConvNeXt = undefined;
        for (&head_blocks, 0..) |*b, i| b.* = try l.convnext("head.blocks.{d}", i);
        var spectra: [2]Spectrum = undefined;
        for (&spectra, FFT_SIZES, 0..) |*s, n, i| s.* = try l.spectrum(i, n);

        return .{
            .semantic = try l.vq("quantizer.semantic_quantizer", .{}, SEMANTIC_DIM),
            .residual = residual,
            .semantic_blocks = semantic_blocks,
            .semantic_out = try l.get("quantizer.semantic_head.4.weight", .{}, LATENT_DIM * SEMANTIC_DIM),
            .semantic_out_bias = try l.vec("quantizer.semantic_head.4.bias", .{}, LATENT_DIM),
            .stages = stages,
            .head_blocks = head_blocks,
            .head_norm = try l.norm("head.norm", .{}, HEAD_WIDTH, 1e-6),
            .spectra = spectra,
            .mixer = try l.vec("head.mixer.weight", .{}, 2 * MIXER_TAPS),
            .resample = try l.get("to_external_kernel", .{}, RESAMPLE_OUT * RESAMPLE_TAPS),
            .gain = @floatCast(std.math.pow(f64, 10.0, -headroom_db / 20.0)),
            .st = st,
            .arena = arena,
        };
    }

    pub fn close(self: *Decoder) void {
        self.arena.deinit();
        self.st.close();
    }

    /// codes [10][frames] -> 波形 [frames * 2940]。返り値は呼び出し側が解放する。
    pub fn decode(self: *const Decoder, gpa: std.mem.Allocator, pool: *ThreadPool, codes: []const i16) ![]f32 {
        if (codes.len % N_CODEBOOKS != 0) return error.ShapeMismatch;
        for (codes) |c| if (c < 0 or c >= CODEBOOK_SIZE) return error.CodeOutOfRange;
        const frames = codes.len / N_CODEBOOKS;
        if (frames == 0) return gpa.alloc(f32, 0);

        const latent = try self.quantizerDecode(gpa, pool, codes, frames);
        const x = if (self.trunk) |g| blk: {
            defer gpa.free(latent);
            break :blk try g.run(gpa, latent, frames);
        } else try self.runTrunk(gpa, pool, latent, frames);
        defer gpa.free(x);
        const t = x.len / HEAD_WIDTH;

        const internal = try self.synthesize(gpa, pool, x, t);
        defer gpa.free(internal);
        return self.toExternal(gpa, pool, internal);
    }

    /// 符号を足し合わせた値 [frames][1024] -> ヘッドの状態 [16 * frames][768]。`latent` はここで解放する。
    fn runTrunk(self: *const Decoder, gpa: std.mem.Allocator, pool: *ThreadPool, latent: []f32, frames: usize) ![]f32 {
        var x = latent;
        errdefer gpa.free(x);
        var t = frames;
        for (self.stages, STAGES, 0..) |stage, spec, i| {
            if (i > 0) {
                try patchUp(gpa, &x, t, spec.in);
                t *= 2;
            }
            const y = try runStage(gpa, pool, stage, spec, x, t);
            gpa.free(x);
            x = y;
        }
        for (self.head_blocks) |b| try runConvNeXt(gpa, pool, b, x);
        applyNorm(pool, self.head_norm, x, x);
        return x;
    }

    fn quantizerDecode(self: *const Decoder, gpa: std.mem.Allocator, pool: *ThreadPool, codes: []const i16, frames: usize) ![]f32 {
        const semantic = try gpa.alloc(f32, frames * SEMANTIC_DIM);
        defer gpa.free(semantic);
        try lookup(gpa, pool, self.semantic, codes[0..frames], semantic);
        for (self.semantic_blocks) |b| try runConvNeXt(gpa, pool, b, semantic);

        const latent = try gpa.alloc(f32, frames * LATENT_DIM);
        errdefer gpa.free(latent);
        try matmul(gpa, pool, latent, semantic, self.semantic_out, self.semantic_out_bias, SEMANTIC_DIM, LATENT_DIM);
        const part = try gpa.alloc(f32, frames * LATENT_DIM);
        defer gpa.free(part);
        for (self.residual, 1..) |q, i| {
            try lookup(gpa, pool, q, codes[i * frames ..][0..frames], part);
            for (latent, part) |*a, b| a.* += b;
        }
        return latent;
    }

    /// ヘッドの状態 [t][768] -> 44.16 kHz の波形 [t * 184]
    fn synthesize(self: *const Decoder, gpa: std.mem.Allocator, pool: *ThreadPool, x: []const f32, t: usize) ![]f32 {
        const samples = t * HOP;
        var branches: [2][]f32 = undefined;
        for (&branches, self.spectra, FFT_SIZES, 0..) |*b, s, n, i| {
            errdefer for (branches[0..i]) |done| gpa.free(done);
            b.* = try inverseStft(gpa, pool, s, n, x, t);
        }
        defer for (branches) |b| gpa.free(b);

        const out = try gpa.alloc(f32, samples);
        const Ctx = struct { out: []f32, branches: *const [2][]f32, mixer: []const f32 };
        parallelFor(pool, t, &Ctx{ .out = out, .branches = &branches, .mixer = self.mixer }, struct {
            fn body(c: *const Ctx, chunk: usize) void {
                for (chunk * HOP..(chunk + 1) * HOP) |i| {
                    var sum: f32 = 0.0;
                    for (c.branches, 0..) |wave, b| {
                        const taps = c.mixer[b * MIXER_TAPS ..][0..MIXER_TAPS];
                        const half = MIXER_TAPS / 2;
                        const lo: usize = if (i < half) half - i else 0;
                        const hi = @min(MIXER_TAPS, wave.len + half - i);
                        for (lo..hi) |j| sum += taps[j] * wave[i + j - half];
                    }
                    c.out[i] = sum;
                }
            }
        }.body);
        return out;
    }

    /// 44.16 kHz -> 44.1 kHz。736 サンプルずつずらした窓に、735 本の固定フィルタを掛ける。
    fn toExternal(self: *const Decoder, gpa: std.mem.Allocator, pool: *ThreadPool, wave: []const f32) ![]f32 {
        const windows = wave.len / RESAMPLE_IN;
        const lead = (RESAMPLE_TAPS - RESAMPLE_IN) / 2;
        const x = try gpa.alloc(f32, windows * RESAMPLE_TAPS);
        defer gpa.free(x);
        @memset(x, 0.0);
        for (0..windows) |w| {
            const row = x[w * RESAMPLE_TAPS ..][0..RESAMPLE_TAPS];
            const skip: usize = if (w == 0) lead else 0;
            const from = w * RESAMPLE_IN + skip - lead;
            const n = @min(RESAMPLE_TAPS - skip, wave.len - from);
            @memcpy(row[skip..][0..n], wave[from..][0..n]);
        }
        const out = try gpa.alloc(f32, windows * RESAMPLE_OUT);
        errdefer gpa.free(out);
        try matmul(gpa, pool, out, x, self.resample, null, RESAMPLE_TAPS, RESAMPLE_OUT);
        for (out) |*v| v.* *= self.gain;
        return out;
    }
};

fn lookup(gpa: std.mem.Allocator, pool: *ThreadPool, q: Vq, codes: []const i16, out: []f32) !void {
    const x = try gpa.alloc(f32, codes.len * CODEBOOK_DIM);
    defer gpa.free(x);
    for (codes, 0..) |c, t| {
        const entry = q.codebook[@as(usize, @intCast(c)) * CODEBOOK_DIM ..][0..CODEBOOK_DIM];
        for (x[t * CODEBOOK_DIM ..][0..CODEBOOK_DIM], entry) |*o, v| o.* = v;
    }
    try matmul(gpa, pool, out, x, q.out, q.bias, CODEBOOK_DIM, q.dim);
}

/// [t][2c] -> [2t][c]。入力のチャンネル c*2+j が、出力のフレーム t*2+j へ行く。
fn patchUp(gpa: std.mem.Allocator, x: *[]f32, t: usize, channels: usize) !void {
    const out = try gpa.alloc(f32, x.len);
    for (0..t) |f| for (0..channels) |c| for (0..2) |j| {
        out[(f * 2 + j) * channels + c] = x.*[(f * channels + c) * 2 + j];
    };
    gpa.free(x.*);
    x.* = out;
}

fn applyNorm(pool: *ThreadPool, norm: Norm, x: []const f32, out: []f32) void {
    const Ctx = struct { norm: Norm, x: []const f32, out: []f32 };
    const dim = norm.weight.len;
    parallelFor(pool, x.len / dim, &Ctx{ .norm = norm, .x = x, .out = out }, struct {
        fn body(c: *const Ctx, t: usize) void {
            const d = c.norm.weight.len;
            layerNorm(c.norm, c.x[t * d ..][0..d], c.out[t * d ..][0..d]);
        }
    }.body);
}

/// 次元は8の倍数。
fn layerNorm(norm: Norm, x: []const f32, out: []f32) void {
    const n: f32 = @floatFromInt(x.len);
    var sum = vm.splat(0.0);
    var i: usize = 0;
    while (i < x.len) : (i += 8) sum += x[i..][0..8].*;
    const mean = vm.splat(@reduce(.Add, sum) / n);
    var square = vm.splat(0.0);
    i = 0;
    while (i < x.len) : (i += 8) {
        const d = @as(V8, x[i..][0..8].*) - mean;
        square = @mulAdd(V8, d, d, square);
    }
    const inv = vm.splat(1.0 / @sqrt(@reduce(.Add, square) / n + norm.eps));
    i = 0;
    while (i < x.len) : (i += 8) {
        const d = (@as(V8, x[i..][0..8].*) - mean) * inv;
        out[i..][0..8].* = @mulAdd(V8, d, norm.weight[i..][0..8].*, norm.bias[i..][0..8].*);
    }
}

fn applyGelu(pool: *ThreadPool, x: []f32) void {
    const CHUNK = 4096;
    const Ctx = struct { x: []f32 };
    parallelFor(pool, std.math.divCeil(usize, x.len, CHUNK) catch unreachable, &Ctx{ .x = x }, struct {
        fn body(c: *const Ctx, chunk: usize) void {
            var i = chunk * CHUNK;
            const end = @min(i + CHUNK, c.x.len);
            while (i < end) : (i += 8) c.x[i..][0..8].* = vm.gelu(c.x[i..][0..8].*);
        }
    }.body);
}

/// 因果的な ConvNeXt。x [t][768] をその場で更新する。
fn runConvNeXt(gpa: std.mem.Allocator, pool: *ThreadPool, b: ConvNeXt, x: []f32) !void {
    const dim = b.dw_bias.len;
    const frames = x.len / dim;
    const conv = try gpa.alloc(f32, x.len);
    defer gpa.free(conv);
    const hidden = try gpa.alloc(f32, frames * CONVNEXT_HIDDEN);
    defer gpa.free(hidden);
    const Ctx = struct { b: ConvNeXt, x: []const f32, conv: []f32 };
    parallelFor(pool, frames, &Ctx{ .b = b, .x = x, .conv = conv }, struct {
        fn body(c: *const Ctx, t: usize) void {
            const d = c.b.dw_bias.len;
            const out = c.conv[t * d ..][0..d];
            @memcpy(out, c.b.dw_bias);
            for (0..7) |j| {
                if (t + j < 6) continue;
                const src = c.x[(t + j - 6) * d ..][0..d];
                for (out, src, c.b.taps[j * d ..][0..d]) |*o, v, w| o.* += v * w;
            }
            layerNorm(c.b.norm, out, out);
        }
    }.body);
    try matmul(gpa, pool, hidden, conv, b.up, b.up_bias, dim, CONVNEXT_HIDDEN);
    applyGelu(pool, hidden);
    try matmul(gpa, pool, conv, hidden, b.down, b.down_bias, CONVNEXT_HIDDEN, dim);
    for (x, conv) |*a, v| a.* += v;
}

/// 位置の回転角 [t][cos 32 | sin 32]
pub fn fillRope(rope: []f32) void {
    for (0..rope.len / HEAD_DIM) |f| for (0..HEAD_DIM / 2) |i| {
        const freq = @exp(-@log(10000.0) * 2.0 * @as(f32, @floatFromInt(i)) / HEAD_DIM);
        const angle = @as(f32, @floatFromInt(f)) * freq;
        rope[f * HEAD_DIM + i] = @cos(angle);
        rope[f * HEAD_DIM + HEAD_DIM / 2 + i] = @sin(angle);
    };
}

fn runStage(gpa: std.mem.Allocator, pool: *ThreadPool, stage: Stage, spec: StageSpec, input: []const f32, t: usize) ![]f32 {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const h = try arena.alloc(f32, t * spec.dim);
    const normed = try arena.alloc(f32, t * spec.dim);
    const qkv = try arena.alloc(f32, t * 3 * spec.dim);
    const update = try arena.alloc(f32, t * spec.dim);
    const ffn = try arena.alloc(f32, t * spec.ffn);
    const heads = try arena.alloc(f32, t * 3 * spec.dim); // [3][頭][t][64]

    const rope = try arena.alloc(f32, t * HEAD_DIM); // [t][cos 32 | sin 32]
    fillRope(rope);

    try matmul(gpa, pool, h, input, stage.input, null, spec.in, spec.dim);
    for (stage.layers) |l| {
        applyNorm(pool, l.norm1, h, normed);
        try matmul(gpa, pool, qkv, normed, l.qkv, null, spec.dim, 3 * spec.dim);
        attention(pool, spec, qkv, rope, heads, normed, t);
        try matmul(gpa, pool, update, normed, l.attn_out, null, spec.dim, spec.dim);
        addScaled(pool, h, update, l.attn_scale);

        applyNorm(pool, l.norm2, h, normed);
        try matmul(gpa, pool, ffn, normed, l.ffn_in, null, spec.dim, spec.ffn);
        applyGelu(pool, ffn);
        try matmul(gpa, pool, update, ffn, l.ffn_out, null, spec.ffn, spec.dim);
        addScaled(pool, h, update, l.ffn_scale);
    }
    const out = try gpa.alloc(f32, t * (spec.out orelse spec.dim));
    errdefer gpa.free(out);
    if (stage.output) |w| try matmul(gpa, pool, out, h, w, null, spec.dim, spec.out.?) else @memcpy(out, h);
    return out;
}

fn addScaled(pool: *ThreadPool, h: []f32, update: []const f32, scale: []const f32) void {
    const Ctx = struct { h: []f32, update: []const f32, scale: []const f32 };
    parallelFor(pool, h.len / scale.len, &Ctx{ .h = h, .update = update, .scale = scale }, struct {
        fn body(c: *const Ctx, t: usize) void {
            const d = c.scale.len;
            for (c.h[t * d ..][0..d], c.update[t * d ..][0..d], c.scale) |*a, u, s| a.* += u * s;
        }
    }.body);
}

pub const HEAD_DIM = 64; // どの段も同じ
const QUERIES = 8 * matmul_mod.FR; // 1回にまとめて計算する質問の数
const MAX_KEYS = 480 + QUERIES;

/// 直前 `context` フレーム(自分を含む)だけを見る注意。qkv [t][3 * dim] -> out [t][dim]
fn attention(pool: *ThreadPool, spec: StageSpec, qkv: []const f32, rope: []const f32, states: []f32, out: []f32, t: usize) void {
    const Ctx = struct { spec: StageSpec, qkv: []const f32, rope: []const f32, states: []f32, out: []f32, t: usize, blocks: usize };
    const blocks = matmul_mod.panels(t, QUERIES);
    const ctx = Ctx{ .spec = spec, .qkv = qkv, .rope = rope, .states = states, .out = out, .t = t, .blocks = blocks };
    parallelFor(pool, spec.heads, &ctx, struct {
        /// 頭ごとに連続した並びへ移し、q と k を回転する。
        fn body(c: *const Ctx, head: usize) void {
            const dim = c.spec.dim;
            for (0..3) |part| for (0..c.t) |f| {
                const src = c.qkv[f * 3 * dim + part * dim + head * HEAD_DIM ..][0..HEAD_DIM];
                const dst = c.states[((part * c.spec.heads + head) * c.t + f) * HEAD_DIM ..][0..HEAD_DIM];
                if (part == 2) {
                    @memcpy(dst, src);
                    continue;
                }
                const cos = c.rope[f * HEAD_DIM ..][0 .. HEAD_DIM / 2];
                const sin = c.rope[f * HEAD_DIM + HEAD_DIM / 2 ..][0 .. HEAD_DIM / 2];
                for (cos, sin, 0..) |cv, sv, i| {
                    dst[2 * i] = src[2 * i] * cv - src[2 * i + 1] * sv;
                    dst[2 * i + 1] = src[2 * i + 1] * cv + src[2 * i] * sv;
                }
            };
        }
    }.body);
    parallelFor(pool, spec.heads * blocks, &ctx, struct {
        fn body(c: *const Ctx, item: usize) void {
            const head = item / c.blocks;
            const first = (item % c.blocks) * QUERIES;
            const end = @min(first + QUERIES, c.t);
            const from = (first + 1) -| c.spec.context;
            const span = c.t * HEAD_DIM;
            const q = c.states[head * span ..][0..span];
            const k = c.states[(c.spec.heads + head) * span ..][0..span];
            const v = c.states[(2 * c.spec.heads + head) * span ..][0..span];
            attend(
                q[first * HEAD_DIM .. end * HEAD_DIM],
                k[from * HEAD_DIM .. end * HEAD_DIM],
                v[from * HEAD_DIM .. end * HEAD_DIM],
                c.spec.context,
                c.out[first * c.spec.dim + head * HEAD_DIM ..],
                c.spec.dim,
            );
        }
    }.body);
}

/// 続いたフレームの質問をまとめて計算する。鍵と値の末尾は、最後の質問と同じフレーム。
fn attend(q: []const f32, keys: []const f32, values: []const f32, context: usize, out: []f32, out_stride: usize) void {
    const FR = matmul_mod.FR;
    const NR = matmul_mod.NR;
    const n_q = q.len / HEAD_DIM;
    const n_k = keys.len / HEAD_DIM;
    var panel: [MAX_KEYS * FR]f32 align(32) = undefined;
    var bundle: [(MAX_KEYS + NR) * HEAD_DIM]f32 align(32) = undefined; // 鍵は [束][64][16]、値は [16次元の束][鍵][16]
    var scores: [FR][MAX_KEYS + NR]f32 align(32) = undefined;

    const key_panels = matmul_mod.panels(n_k, NR);
    @memset(bundle[0 .. key_panels * HEAD_DIM * NR], 0.0);
    for (0..n_k) |i| for (0..HEAD_DIM) |d| {
        bundle[(i / NR * HEAD_DIM + d) * NR + i % NR] = keys[i * HEAD_DIM + d];
    };
    var all_scores: [QUERIES][MAX_KEYS + NR]f32 = undefined;
    var f: usize = 0;
    while (f < n_q) : (f += FR) {
        const n: usize = @min(FR, n_q - f);
        matmul_mod.packPanel(panel[0 .. HEAD_DIM * FR], q[f * HEAD_DIM ..], HEAD_DIM, n, HEAD_DIM);
        for (&scores) |*row| @memset(row[0 .. key_panels * NR], 0.0);
        for (0..key_panels) |p| {
            const at: [*]align(32) const f32 = @alignCast(bundle[p * HEAD_DIM * NR ..].ptr);
            matmul_mod.addProduct(HEAD_DIM, &panel, at, scores[0][p * NR ..].ptr, MAX_KEYS + NR, n, NR);
        }
        for (0..n) |i| {
            const self = n_k - n_q + f + i; // この質問自身の鍵の番号
            softmax(&scores[i], (self + 1) -| context, self + 1, n_k);
            @memcpy(all_scores[f + i][0..n_k], scores[i][0..n_k]);
        }
    }

    for (0..HEAD_DIM / NR) |s| for (0..n_k) |i| {
        bundle[(s * n_k + i) * NR ..][0..NR].* = values[i * HEAD_DIM + s * NR ..][0..NR].*;
    };
    for (0..n_q) |i| @memset(out[i * out_stride ..][0..HEAD_DIM], 0.0);
    f = 0;
    while (f < n_q) : (f += FR) {
        const n: usize = @min(FR, n_q - f);
        matmul_mod.packPanel(panel[0 .. n_k * FR], all_scores[f][0..].ptr[0 .. (n - 1) * (MAX_KEYS + NR) + n_k], MAX_KEYS + NR, n, n_k);
        for (0..HEAD_DIM / NR) |s| {
            const at: [*]align(32) const f32 = @alignCast(bundle[s * n_k * NR ..].ptr);
            matmul_mod.addProduct(n_k, &panel, at, out[f * out_stride + s * NR ..].ptr, out_stride, n, NR);
        }
    }
}

/// 見える範囲 [lo, hi) の得点を重みにし、範囲の外を 0 にする。得点はまだ sqrt(64) で割っていない。
fn softmax(row: []f32, lo: usize, hi: usize, n: usize) void {
    const scale = vm.splat(1.0 / @sqrt(@as(f32, HEAD_DIM)));
    const none = vm.splat(-std.math.inf(f32));
    const end = std.mem.alignForward(usize, n, 8);
    @memset(row[0..lo], -std.math.inf(f32));
    @memset(row[hi..end], -std.math.inf(f32));
    var top = none;
    var i: usize = 0;
    while (i < end) : (i += 8) top = @max(top, @as(V8, row[i..][0..8].*));
    const peak = vm.splat(@reduce(.Max, top));
    var total = vm.splat(0.0);
    i = 0;
    while (i < end) : (i += 8) {
        const s: V8 = row[i..][0..8].*;
        const e = @select(f32, s > none, vm.exp((s - peak) * scale), vm.splat(0.0));
        row[i..][0..8].* = e;
        total += e;
    }
    const inv = vm.splat(1.0 / @reduce(.Add, total));
    i = 0;
    while (i < end) : (i += 8) row[i..][0..8].* = @as(V8, row[i..][0..8].*) * inv;
}

/// 正規化済みの状態 [t][768] から振幅と位相を作り、`torch.istft(center=True)` と同じ重ね合わせで波形にする。
fn inverseStft(gpa: std.mem.Allocator, pool: *ThreadPool, s: Spectrum, n: usize, x: []const f32, t: usize) ![]f32 {
    const bins = n / 2 + 1;
    const spec = try gpa.alloc(f32, t * 2 * bins);
    defer gpa.free(spec);
    try matmul(gpa, pool, spec, x, s.proj, s.bias, HEAD_WIDTH, 2 * bins);
    const Ctx = struct { spec: []f32, bins: usize };
    parallelFor(pool, t, &Ctx{ .spec = spec, .bins = bins }, struct {
        fn body(c: *const Ctx, f: usize) void {
            const row = c.spec[f * 2 * c.bins ..][0 .. 2 * c.bins];
            for (row[0..c.bins], row[c.bins..]) |*a, *b| {
                const magnitude = @min(@exp(a.*), 100.0);
                const phase = b.*;
                a.* = magnitude * @cos(phase);
                b.* = magnitude * @sin(phase);
            }
        }
    }.body);
    const signal = try gpa.alloc(f32, t * n);
    defer gpa.free(signal);
    try matmul(gpa, pool, signal, spec, .{ .f32 = s.basis }, null, 2 * bins, n);

    const total = n + HOP * (t - 1);
    const sum = try gpa.alloc(f32, total);
    defer gpa.free(sum);
    const envelope = try gpa.alloc(f32, total);
    defer gpa.free(envelope);
    @memset(sum, 0.0);
    @memset(envelope, 0.0);
    for (0..t) |f| {
        const at = f * HOP;
        for (sum[at..][0..n], envelope[at..][0..n], signal[f * n ..][0..n], s.window) |*o, *e, v, w| {
            o.* += v * w;
            e.* += w * w;
        }
    }
    const out = try gpa.alloc(f32, t * HOP);
    for (out, sum[n / 2 ..][0..out.len], envelope[n / 2 ..][0..out.len]) |*o, v, e| o.* = v / e;
    return out;
}
