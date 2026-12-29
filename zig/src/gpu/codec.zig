//! デコーダの中で計算の大半を占める部分(5段の Transformer と、ヘッドの ConvNeXt)を GPU で計算する。
//! 計算の中身は `codec.Decoder.runTrunk` と同じ。
const std = @import("std");
const codec = @import("../audio/codec.zig");
const gpu_mod = @import("device.zig");
const matmul = @import("../math/matmul.zig");
const Weight = matmul.Weight;
const ThreadPool = @import("../pool.zig").ThreadPool;

const Buffer = gpu_mod.Buffer;
const Gpu = gpu_mod.Gpu;
const Pack = gpu_mod.Pack;
const Pipeline = gpu_mod.Pipeline;
const Recorder = gpu_mod.Recorder;
const groups = gpu_mod.groups;
const MAX_GROUPS = gpu_mod.MAX_GROUPS;
const shader = gpu_mod.shader;

const HEAD_DIM = codec.HEAD_DIM;
const STAGES = codec.STAGES;
const TILE = 8; // codec_matmul が1度に扱うフレームと行の数。half.glsl の BUNDLE と同じ
/// 1回に GPU へ渡す積和の数の上限。ドライバは、2秒ほど終わらない命令を故障とみなして打ち切る。
/// 測った内蔵 GPU では約0.1秒の量なので、20倍遅い GPU でも間に合う。
const BATCH = 30e9;
const UP = 1 << (STAGES.len - 1); // 段ごとにフレームが倍になる

const Push = struct {
    const Matmul = extern struct { weight: u64, scale: u64 = 0, bias: u64 = 0, x: u64, y: u64, frames: u32, n_in: u32, n_out: u32, first: u32 = 0 };
    const Norm = extern struct { x: u64, y: u64, weight: u64, bias: u64, taps: u64 = 0, tap_bias: u64 = 0, eps: f32, first: u32 = 0 };
    const Split = extern struct { qkv: u64, states: u64, rope: u64, frames: u32, heads: u32, first: u32 = 0 };
    const Attention = extern struct { states: u64, y: u64, frames: u32, heads: u32, context: u32, first: u32 = 0 };
    const Patch = extern struct { x: u64, y: u64, channels: u32, first: u32 = 0 };
};

const Pipelines = struct {
    plain: Pipeline,
    plain_full: Pipeline, // 足し込んでいく値は 32 bit で持つ
    plain_out: Pipeline, // 32 bit の値から、次の段への 16 bit の値を作る
    gelu: Pipeline,
    gelu_bias: Pipeline,
    add_scaled: Pipeline,
    add_bias: Pipeline,
    norm_first: Pipeline, // 最初の段だけ幅が違う
    norm: Pipeline,
    norm_conv: Pipeline,
    norm_last: Pipeline, // CPU へ渡す分だけ 32 bit で書く
    split: Pipeline,
    attention: Pipeline,
    patch: Pipeline,

    fn init(gpu: *Gpu) !Pipelines {
        const mul = shader("codec_matmul"); // 定数は GELU, ADD, SCALE, BIAS, HALF, FULL_X
        const norm = shader("codec_norm"); // 定数は 幅 / 4, CONV, HALF
        return .{
            .plain = try gpu.createPipeline(Push.Matmul, mul, &.{ 0, 0, 0, 0, 1, 0 }),
            .plain_full = try gpu.createPipeline(Push.Matmul, mul, &.{ 0, 0, 0, 0, 0, 0 }),
            .plain_out = try gpu.createPipeline(Push.Matmul, mul, &.{ 0, 0, 0, 0, 1, 1 }),
            .gelu = try gpu.createPipeline(Push.Matmul, mul, &.{ 1, 0, 0, 0, 1, 0 }),
            .gelu_bias = try gpu.createPipeline(Push.Matmul, mul, &.{ 1, 0, 0, 1, 1, 0 }),
            .add_scaled = try gpu.createPipeline(Push.Matmul, mul, &.{ 0, 1, 1, 0, 0, 0 }),
            .add_bias = try gpu.createPipeline(Push.Matmul, mul, &.{ 0, 1, 0, 1, 0, 0 }),
            .norm_first = try gpu.createPipeline(Push.Norm, norm, &.{ STAGES[0].dim / 4, 0, 1 }),
            .norm = try gpu.createPipeline(Push.Norm, norm, &.{ codec.HEAD_WIDTH / 4, 0, 1 }),
            .norm_conv = try gpu.createPipeline(Push.Norm, norm, &.{ codec.HEAD_WIDTH / 4, 1, 1 }),
            .norm_last = try gpu.createPipeline(Push.Norm, norm, &.{ codec.HEAD_WIDTH / 4, 0, 0 }),
            .split = try gpu.createPipeline(Push.Split, shader("codec_split"), &.{}),
            .attention = try gpu.createPipeline(Push.Attention, shader("codec_attention"), &.{}),
            .patch = try gpu.createPipeline(Push.Patch, shader("codec_patch"), &.{}),
        };
    }
};

const Norm = struct { weight: u64, bias: u64, eps: f32 };
const Layer = struct { norm1: Norm, qkv: u64, attn_out: u64, attn_scale: u64, norm2: Norm, ffn_in: u64, ffn_out: u64, ffn_scale: u64 };
const Stage = struct { input: u64, layers: []Layer, output: ?u64 };
const Block = struct { taps: u64, tap_bias: u64, norm: Norm, up: u64, up_bias: u64, down: u64, down_bias: u64 };

pub const GpuTrunk = struct {
    gpu: *Gpu,
    pool: *ThreadPool,
    pipes: Pipelines,
    buffers: [STAGES.len + 1]Buffer, // 段ごとと、ヘッド
    stages: [STAGES.len]Stage,
    blocks: [8]Block,
    norm: Norm,

    /// 重み(約2 GB)を GPU に置く。`arena` は GpuTrunk と同じだけ生かしておく。
    pub fn init(arena: std.mem.Allocator, gpu: *Gpu, pool: *ThreadPool, d: *const codec.Decoder) !GpuTrunk {
        if (!gpu.half) return error.GpuHasNoHalfFloat;
        var self = GpuTrunk{ .gpu = gpu, .pool = pool, .pipes = undefined, .buffers = undefined, .stages = undefined, .blocks = undefined, .norm = undefined };
        var made: usize = 0;
        // 詰め替えた重みは、GPU へ写したら要らない。
        var temporary = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer temporary.deinit();
        errdefer for (self.buffers[0..made]) |*b| gpu.destroyBuffer(b);
        for (&self.stages, d.stages, STAGES, 0..) |*out, s, spec, i| {
            _ = temporary.reset(.free_all);
            var pack = Pack{ .arena = temporary.allocator() };
            out.* = .{ .input = try matrix(pool, &pack, s.input, spec.in), .layers = try arena.alloc(Layer, s.layers.len), .output = if (s.output) |o| try matrix(pool, &pack, o, spec.dim) else null };
            for (out.layers, s.layers) |*l, w| l.* = .{
                .norm1 = try addNorm(&pack, w.norm1),
                .qkv = try matrix(pool, &pack, w.qkv, spec.dim),
                .attn_out = try matrix(pool, &pack, w.attn_out, spec.dim),
                .attn_scale = try pack.values(w.attn_scale),
                .norm2 = try addNorm(&pack, w.norm2),
                .ffn_in = try matrix(pool, &pack, w.ffn_in, spec.dim),
                .ffn_out = try matrix(pool, &pack, w.ffn_out, spec.ffn),
                .ffn_scale = try pack.values(w.ffn_scale),
            };
            self.buffers[i] = try place(gpu, pool, &pack);
            made += 1;
            const base = self.buffers[i].address;
            out.input += base;
            if (out.output) |*o| o.* += base;
            for (out.layers) |*l| shift(l, base);
        }
        var pack = Pack{ .arena = temporary.allocator() };
        for (&self.blocks, d.head_blocks) |*out, b| out.* = .{
            .taps = try pack.values(b.taps),
            .tap_bias = try pack.values(b.dw_bias),
            .norm = try addNorm(&pack, b.norm),
            .up = try matrix(pool, &pack, b.up, codec.HEAD_WIDTH),
            .up_bias = try pack.values(b.up_bias),
            .down = try matrix(pool, &pack, b.down, codec.CONVNEXT_HIDDEN),
            .down_bias = try pack.values(b.down_bias),
        };
        self.norm = try addNorm(&pack, d.head_norm);
        self.buffers[made] = try place(gpu, pool, &pack);
        made += 1;
        for (&self.blocks) |*b| shift(b, self.buffers[made - 1].address);
        shift(&self.norm, self.buffers[made - 1].address);
        self.pipes = try .init(gpu);
        return self;
    }

    pub fn deinit(self: *GpuTrunk) void {
        for (&self.buffers) |*b| self.gpu.destroyBuffer(b);
        inline for (@typeInfo(Pipelines).@"struct".field_names) |name| self.gpu.destroyPipeline(@field(self.pipes, name));
    }

    /// latent [frames][1024] -> ヘッドの状態 [16 * frames][768]
    pub fn run(self: *GpuTrunk, gpa: std.mem.Allocator, latent: []const f32, frames: usize) ![]f32 {
        const total = frames * UP;
        // どの段でも足りる幅をとる。matmul は 8 フレームずつ書くので、端数の分の余白も要る。
        var width: [3]usize = .{ codec.HEAD_WIDTH, 0, 0 }; // x、qkv と ffn、注意の状態
        for (STAGES, 0..) |s, i| {
            const share = @as(usize, UP) >> @intCast(i); // この段のフレーム数は total / share
            width[0] = @max(width[0], groups(@max(s.in, s.dim, s.out orelse 0), share));
            width[1] = @max(width[1], groups(s.ffn, share));
            width[2] = @max(width[2], groups(3 * s.dim, share));
        }
        const room = struct {
            fn bytes(n: usize, w: usize) u64 {
                return std.mem.alignForward(u64, 4 * (n * w + TILE * 5120), gpu_mod.ALIGN);
            }
        }.bytes;
        const small = room(total, width[0]);
        const large = room(total, width[1]);
        var work = try self.gpu.createBuffer(3 * small + large + room(total, width[2]), .device);
        defer self.gpu.destroyBuffer(&work);
        var rope = try self.gpu.createBuffer(4 * total * HEAD_DIM, .upload);
        defer self.gpu.destroyBuffer(&rope);
        const table = try gpa.alloc(f32, total * HEAD_DIM);
        defer gpa.free(table);
        codec.fillRope(table);
        try self.gpu.write(self.pool, rope, &.{.{ .at = 0, .bytes = std.mem.sliceAsBytes(table) }});
        const n_in = codec.LATENT_DIM;
        const narrow = try gpa.alloc(f16, std.mem.alignForward(usize, frames, TILE) * n_in);
        defer gpa.free(narrow);
        @memset(narrow, 0.0);
        for (latent, 0..) |v, i| narrow[4 * ((i / n_in / TILE * (n_in / 4) + i % n_in / 4) * TILE + i / n_in % TILE) + i % 4] = @floatCast(v);
        try self.gpu.write(self.pool, work, &.{.{ .at = 0, .bytes = std.mem.sliceAsBytes(narrow) }});

        var t = Tape{ .gpu = self.gpu, .p = &self.pipes, .r = try self.gpu.record(), .frames = frames, .x = work.address, .h = work.address + small, .normed = work.address + 2 * small, .wide = work.address + 3 * small, .states = work.address + 3 * small + large, .rope = rope.address };
        defer self.gpu.free(t.r.commands);
        for (self.stages, STAGES, 0..) |stage, spec, i| {
            if (i > 0) {
                try t.run(self.pipes.patch, Push.Patch{ .x = t.x, .y = t.normed, .channels = @intCast(spec.in) }, groups(spec.in, 64), t.frames, 0);
                std.mem.swap(u64, &t.x, &t.normed);
                t.frames *= 2;
            }
            try t.stage(stage, spec, if (i == 0) self.pipes.norm_first else self.pipes.norm);
        }
        for (self.blocks) |b| try t.block(b);
        try t.norm(self.pipes.norm_last, self.norm, t.x, t.h);
        try self.gpu.run(&.{try t.r.end()});

        const out = try gpa.alloc(f32, total * codec.HEAD_WIDTH);
        errdefer gpa.free(out);
        try self.gpu.read(self.pool, std.mem.sliceAsBytes(out), work, t.h - work.address);
        return out;
    }
};

const Tape = struct {
    gpu: *Gpu,
    p: *const Pipelines,
    r: Recorder,
    load: f64 = 0, // r に積んだ積和の数
    frames: usize,
    x: u64,
    h: u64,
    normed: u64,
    wide: u64,
    states: u64,
    rope: u64,

    /// 横 x、縦 y の作業グループを積む。`cost` は縦1つあたりの積和の数。フレームは縦に並べ、BATCH を超えるところで区切る。
    fn run(t: *Tape, p: Pipeline, push: anytype, x: usize, y: usize, cost: usize) !void {
        const each: f64 = @floatFromInt(@max(1, cost));
        var part = push;
        while (part.first < y) {
            if (t.load + each > BATCH and t.load > 0) try t.flush();
            const n = @min(y - part.first, MAX_GROUPS, @max(1, @as(usize, @trunc((BATCH - t.load) / each))));
            t.r.dispatch(p, part, x, n);
            t.load += each * @as(f64, @floatFromInt(n));
            part.first += @intCast(n);
        }
        t.r.barrier();
    }

    /// 積んだ分を実行し、終わるまで待つ。
    fn flush(t: *Tape) !void {
        try t.gpu.run(&.{try t.r.end()});
        const next = try t.gpu.record();
        t.gpu.free(t.r.commands);
        t.r = next;
        t.load = 0;
    }

    fn matmul(t: *Tape, p: Pipeline, y: u64, x: u64, weight: u64, extra: struct { scale: u64 = 0, bias: u64 = 0 }, n_in: usize, n_out: usize) !void {
        try t.run(p, Push.Matmul{ .weight = weight, .scale = extra.scale, .bias = extra.bias, .x = x, .y = y, .frames = @intCast(t.frames), .n_in = @intCast(n_in), .n_out = @intCast(n_out) }, groups(n_out, TILE * TILE), groups(t.frames, TILE * TILE), TILE * TILE * n_in * n_out);
    }

    fn norm(t: *Tape, p: Pipeline, n: Norm, x: u64, y: u64) !void {
        try t.run(p, Push.Norm{ .x = x, .y = y, .weight = n.weight, .bias = n.bias, .eps = n.eps }, 1, t.frames, 0);
    }

    /// x を1段に通す。結果は x に入る。
    fn stage(t: *Tape, s: Stage, spec: codec.StageSpec, norm_pipe: Pipeline) !void {
        const heads: u32 = @intCast(spec.heads);
        const frames: u32 = @intCast(std.mem.alignForward(usize, t.frames, TILE));
        try t.matmul(t.p.plain_full, t.h, t.x, s.input, .{}, spec.in, spec.dim);
        for (s.layers) |l| {
            try t.norm(norm_pipe, l.norm1, t.h, t.normed);
            try t.matmul(t.p.plain, t.wide, t.normed, l.qkv, .{}, spec.dim, 3 * spec.dim);
            try t.run(t.p.split, Push.Split{ .qkv = t.wide, .states = t.states, .rope = t.rope, .frames = frames, .heads = heads }, spec.heads, t.frames, 0);
            try t.run(t.p.attention, Push.Attention{ .states = t.states, .y = t.normed, .frames = frames, .heads = heads, .context = @intCast(spec.context) }, spec.heads, groups(t.frames, TILE), 2 * TILE * spec.context * spec.dim);
            try t.matmul(t.p.add_scaled, t.h, t.normed, l.attn_out, .{ .scale = l.attn_scale }, spec.dim, spec.dim);

            try t.norm(norm_pipe, l.norm2, t.h, t.normed);
            try t.matmul(t.p.gelu, t.wide, t.normed, l.ffn_in, .{}, spec.dim, spec.ffn);
            try t.matmul(t.p.add_scaled, t.h, t.wide, l.ffn_out, .{ .scale = l.ffn_scale }, spec.ffn, spec.dim);
        }
        if (s.output) |w| try t.matmul(t.p.plain_out, t.x, t.h, w, .{}, spec.dim, spec.out.?) else std.mem.swap(u64, &t.x, &t.h);
    }

    /// 因果的な ConvNeXt。x をその場で更新する。
    fn block(t: *Tape, b: Block) !void {
        const width = codec.HEAD_WIDTH;
        try t.run(t.p.norm_conv, Push.Norm{ .x = t.x, .y = t.normed, .weight = b.norm.weight, .bias = b.norm.bias, .taps = b.taps, .tap_bias = b.tap_bias, .eps = b.norm.eps }, 1, t.frames, 0);
        try t.matmul(t.p.gelu_bias, t.wide, t.normed, b.up, .{ .bias = b.up_bias }, width, codec.CONVNEXT_HIDDEN);
        try t.matmul(t.p.add_bias, t.x, t.wide, b.down, .{ .bias = b.down_bias }, codec.CONVNEXT_HIDDEN, width);
    }
};

fn matrix(pool: *ThreadPool, pack: *Pack, w: Weight, n_in: usize) !u64 {
    return switch (w) {
        .bf16 => |values| {
            const half = try pack.arena.alloc(f16, values.len);
            halve(pool, half, values, n_in);
            return pack.add(std.mem.sliceAsBytes(half));
        },
        .f32 => error.UnsupportedDType,
    };
}

/// bf16 -> f16。仮数は bf16 のほうが短いので、6e-5 より小さい値のほかは変わらない。
/// 並びは half.glsl の束にする。
fn halve(pool: *ThreadPool, out: []f16, values: []align(1) const u16, n_in: usize) void {
    const Job = struct {
        out: []f16,
        values: []align(1) const u16,
        n_in: usize,
        fn run(c: *const @This(), bundle: usize) void {
            const size = TILE * c.n_in;
            const to = c.out[bundle * size ..][0..size];
            const from = c.values[bundle * size ..][0..size];
            for (0..TILE) |row| for (0..c.n_in / 4) |word| {
                const wide = @as(@Vector(4, u32), from[row * c.n_in + 4 * word ..][0..4].*) << @splat(16);
                to[4 * (word * TILE + row) ..][0..4].* = @as(@Vector(4, f16), @floatCast(@as(@Vector(4, f32), @bitCast(wide))));
            };
        }
    };
    const job = Job{ .out = out, .values = values, .n_in = n_in };
    matmul.parallelFor(pool, out.len / (TILE * n_in), &job, Job.run);
}

fn addNorm(pack: *Pack, n: codec.Norm) !Norm {
    return .{ .weight = try pack.values(n.weight), .bias = try pack.values(n.bias), .eps = n.eps };
}

fn place(gpu: *Gpu, pool: *ThreadPool, pack: *const Pack) !Buffer {
    var b = try gpu.createBuffer(pack.size, .device);
    errdefer gpu.destroyBuffer(&b);
    try gpu.write(pool, b, pack.pieces.items);
    return b;
}

/// バッファの先頭からの位置を、GPU のアドレスに直す。
fn shift(m: anytype, base: u64) void {
    const info = @typeInfo(@TypeOf(m.*)).@"struct";
    inline for (info.field_names, info.field_types) |name, F| {
        if (F == u64) @field(m, name) += base;
        if (F == Norm) shift(&@field(m, name), base);
    }
}
