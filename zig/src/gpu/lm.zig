//! LM の1回分をまるごと GPU で計算する。計算の中身は `model.step` と同じ。
//! コマンドは最初に1度だけ並べ、毎回同じものを実行する。回ごとに変わる値(入力、位置、回転角)は小さなバッファに書く。
const std = @import("std");
const gpu_mod = @import("device.zig");
const k = @import("../lm/kernels.zig");
const model_mod = @import("../lm/model.zig");
const vk = @import("vulkan.zig");
const Linear = @import("../lm/linear.zig").Linear;

const Buffer = gpu_mod.Buffer;
const Gpu = gpu_mod.Gpu;
const Input = model_mod.Input;
const Model = model_mod.Model;
const Pack = gpu_mod.Pack;
const Pipeline = gpu_mod.Pipeline;
const Recorder = gpu_mod.Recorder;
const groups = gpu_mod.groups;
const shader = gpu_mod.shader;
const State = model_mod.State;
const ThreadPool = @import("../pool.zig").ThreadPool;

const HD = 128; // シェーダの HD と同じ
const MAX_EXPERTS = 256; // route.comp の配列の長さ
const MAX_TOP = 16;
const MAX_BANK = 16;
const ALIGN = gpu_mod.ALIGN;
// 作業グループ1つが受け持つ行の数。4 行ずつがいちばん速かった(2〜32 を比較)。
const ROWS = 4;
const EXPERT_IN_ROWS = 16;
const PRUNED: u32 = 0xffffffff;
const MAX_MARKS = 1024;
/// GPU とメモリを共有するPCで、ほかの用途に残しておく量。
const HOST_RESERVE = 2 << 30;

const Push = struct {
    const Matvec = extern struct { code: u64, scale: u64, x: u64, y: u64, blocks: u32 };
    const Matvec16 = extern struct { weight: u64, x: u64, y: u64, words: u32 };
    const ExpertIn = extern struct { pool: u64, global: u64, x: u64, hidden: u64, route: u64, stride: u32, n_hidden: u32 };
    const ExpertOut = extern struct { pool: u64, global: u64, hidden: u64, y: u64, route: u64, stride: u32, words: u32, start: u32, n_out: u32, top: u32 };
    const Mix = extern struct { bank: u64, add: u64, query: u64, weight: u64, y: u64, done: u32, fresh: u32, eps: f32 };
    const Route = extern struct { raw: u64, u: u64, bias: u64, slots: u64, route: u64, dim: u32, n_experts: u32, top: u32, eps: f32 };
    const Glu = extern struct { raw: u64, hidden: u64 };
    const GdnConv = extern struct { mixed: u64, weight: u64, tail: u64, y: u64, n: u32, n_unit: u32 };
    const GdnHead = extern struct { mixed: u64, conv: u64, a_log: u64, dt_bias: u64, weight: u64, state: u64, y: u64, conv_dim: u32, qk_heads: u32, v_heads: u32 };
    const AttnKv = extern struct { raw: u64, keys: u64, values: u64, now: u64, n_heads: u32, n_kv_heads: u32, max_seq: u32, eps: f32 };
    const AttnHead = extern struct { raw: u64, keys: u64, values: u64, now: u64, temperature: u64, y: u64, n_heads: u32, n_kv_heads: u32, max_seq: u32, eps: f32 };
};

const Pipelines = struct {
    matvec: Pipeline,
    matvec16: Pipeline,
    expert_in: Pipeline,
    expert_out: Pipeline,
    mix: Pipeline,
    route: Pipeline,
    glu: Pipeline,
    gdn_conv: Pipeline,
    gdn_head: Pipeline,
    attn_kv: Pipeline,
    attn_head: Pipeline,

    fn init(gpu: *Gpu, cfg: model_mod.ModelConfig) !Pipelines {
        return .{
            .matvec = try gpu.createPipeline(Push.Matvec, shader("matvec"), &.{ROWS}),
            .matvec16 = try gpu.createPipeline(Push.Matvec16, shader("matvec16"), &.{ROWS}),
            .expert_in = try gpu.createPipeline(Push.ExpertIn, shader("expert_in"), &.{ EXPERT_IN_ROWS, @intCast(cfg.routedDim() / 16) }),
            .expert_out = try gpu.createPipeline(Push.ExpertOut, shader("expert_out"), &.{ROWS}),
            .mix = try gpu.createPipeline(Push.Mix, shader("mix"), &.{@intCast(cfg.dim / 4)}),
            .route = try gpu.createPipeline(Push.Route, shader("route"), &.{}),
            .glu = try gpu.createPipeline(Push.Glu, shader("glu"), &.{}),
            .gdn_conv = try gpu.createPipeline(Push.GdnConv, shader("gdn_conv"), &.{}),
            .gdn_head = try gpu.createPipeline(Push.GdnHead, shader("gdn_head"), &.{}),
            .attn_kv = try gpu.createPipeline(Push.AttnKv, shader("attn_kv"), &.{}),
            .attn_head = try gpu.createPipeline(Push.AttnHead, shader("attn_head"), &.{}),
        };
    }
};

fn addMatrix(pack: *Pack, w: Linear) !Matrix {
    const code = try pack.add(switch (w.data) {
        .bf16 => |values| std.mem.sliceAsBytes(values),
        .q8 => |q| q.code,
    });
    // 端数の行を読んでも、はみ出さないだけの余白をとる。
    pack.size += 2 * ROWS * w.in;
    const scale = switch (w.data) {
        .bf16 => null,
        .q8 => |q| try pack.values(q.scale),
    };
    pack.size += ALIGN;
    return .{ .code = code, .scale = scale, .out = w.out, .in = w.in };
}

const Matrix = struct {
    code: u64,
    scale: ?u64, // bf16 のときは null
    out: usize,
    in: usize,

    fn from(self: Matrix, base: u64) Matrix {
        return .{ .code = base + self.code, .scale = if (self.scale) |s| base + s else null, .out = self.out, .in = self.in };
    }
};

/// 1層の重みを置いた場所。どれも GPU のアドレス。
const Layer = struct {
    attn_norm: u64,
    ffn_norm: u64,
    mixer: union(enum) {
        gdn: struct { in: Matrix, conv: u64, a_log: u64, dt_bias: u64, out_weight: u64, out: Matrix },
        attn: struct { in: Matrix, temperature: u64, out: Matrix },
    },
    ffn: union(enum) {
        dense: struct { in: Matrix, out: Matrix },
        moe: struct { in: Matrix, bias: u64, slots: u64, global: u64, pool: u64, up: Matrix, n_experts: usize },
    },
};

/// 計算の途中の値を置く場所。
const Scratch = struct {
    bank: u64, // [区切りの数 + 1, dim]
    u: u64, // 層への入力 [dim]
    m: u64, // 層の出力 [dim]
    raw: u64, // 最初の行列の出力
    mid: u64,
    y: u64, // 最後の行列への入力
    route: u64,
};

pub const Stage = enum { mix, dense, mixer, route, expert_in, expert_out, head };

pub const GpuModel = struct {
    gpu: *Gpu,
    pool: *ThreadPool,
    model: *const Model,
    max_seq: usize,
    pipes: Pipelines,
    buffers: std.ArrayList(Buffer),
    now: Buffer, // CPU が毎回書く: 入力 [dim]、位置、回転角 [HD]
    state: Buffer,
    kv_at: u64, // state の中で KV が始まる位置
    tail_at: u64,
    result: Buffer, // ロジット
    layers: vk.Handle,
    head: vk.Handle,
    marks: std.ArrayList(Stage) = .empty,
    queries: vk.Object = vk.NONE,

    /// 残す専門家を含めて、重みを全部 GPU に置く。`arena` は GpuModel と同じだけ生かしておく。
    pub fn init(arena: std.mem.Allocator, gpu: *Gpu, pool: *ThreadPool, model: *const Model, max_seq: usize, profile: bool) !GpuModel {
        const cfg = model.cfg;
        if (cfg.head_dim != HD or cfg.gdn_head_dim != HD or cfg.moe_n_experts > MAX_EXPERTS or cfg.moe_router_topk > MAX_TOP or
            cfg.nBlocks() + 1 > MAX_BANK or cfg.dim % 64 != 0) return error.UnsupportedByGpu;
        if (gpu.kind == .integrated) try checkHostMemory(model);

        var buffers: std.ArrayList(Buffer) = .empty;
        const layers = try arena.alloc(Layer, cfg.n_layers);
        for (layers, model.layers) |*l, w| {
            var pack = Pack{ .arena = arena };
            const plan = try packLayer(arena, &pack, w, cfg);
            const b = try gpu.createBuffer(pack.size, .device);
            try buffers.append(arena, b);
            try gpu.write(pool, b, pack.pieces.items);
            l.* = rebase(plan, b.address);
        }
        var pack = Pack{ .arena = arena };
        const queries_at = try pack.values(model.queries);
        const out_norm_at = try pack.values(model.out_norm);
        const head_at = try addMatrix(&pack, model.head_audio);
        const common = try gpu.createBuffer(pack.size, .device);
        try buffers.append(arena, common);
        try gpu.write(pool, common, pack.pieces.items);

        const state_len = cfg.nGdnLayers() * cfg.gdn_v_heads * HD * HD;
        const tail_len = cfg.nGdnLayers() * 3 * cfg.gdnConvDim();
        const kv_len = 2 * cfg.nAttnLayers() * cfg.n_kv_heads * max_seq * HD;
        const n_logits = cfg.n_codebooks * cfg.audioVocab();

        var size: u64 = 0;
        const room = struct {
            fn take(total: *u64, n: usize) u64 {
                const at = total.*;
                // matvec は行をまとめて書くので、端数の分の余白をとる。
                total.* = std.mem.alignForward(u64, at + 4 * (n + ROWS), ALIGN);
                return at;
            }
        }.take;
        var scratch = Scratch{
            .bank = room(&size, (cfg.nBlocks() + 1) * cfg.dim),
            .u = room(&size, cfg.dim),
            .m = room(&size, cfg.dim),
            .raw = room(&size, @max(cfg.gdnMixedDim(), cfg.attnInDim(), 2 * cfg.denseInterDim(), cfg.routedDim() + cfg.moe_n_experts)),
            .mid = room(&size, @max(cfg.gdnConvDim(), cfg.moe_router_topk * cfg.moeInterDim())),
            .y = room(&size, @max(cfg.gdnValueDim(), cfg.n_heads * HD, cfg.denseInterDim(), cfg.routedDim())),
            .route = room(&size, 2 * MAX_TOP),
        };
        const work = try gpu.createBuffer(size, .device);
        try buffers.append(arena, work);
        inline for (@typeInfo(Scratch).@"struct".field_names) |name| @field(scratch, name) += work.address;

        var self = GpuModel{
            .gpu = gpu,
            .pool = pool,
            .model = model,
            .max_seq = max_seq,
            .pipes = try .init(gpu, cfg),
            .buffers = buffers,
            .now = try gpu.createBuffer(4 * (cfg.dim + 1 + HD), .upload),
            .state = try gpu.createBuffer(4 * (state_len + tail_len + kv_len), .device),
            .tail_at = 4 * state_len,
            .kv_at = 4 * (state_len + tail_len),
            .result = try gpu.createBuffer(4 * (n_logits + ROWS), .readback),
            .layers = null,
            .head = null,
        };
        if (profile and gpu.tick_ns > 0) {
            if (gpu.api.vkCreateQueryPool(gpu.device, &.{ .count = MAX_MARKS }, null, &self.queries) != 0) return error.VulkanFailed;
        }
        try self.recordAll(arena, layers, scratch, .{
            .queries = common.address + queries_at,
            .out_norm = common.address + out_norm_at,
            .head = head_at.from(common.address),
        });
        try self.reset();
        return self;
    }

    pub fn deinit(self: *GpuModel) void {
        const gpu = self.gpu;
        gpu.free(self.layers);
        gpu.free(self.head);
        if (self.queries != vk.NONE) gpu.api.vkDestroyQueryPool(gpu.device, self.queries, null);
        inline for (@typeInfo(Pipelines).@"struct".field_names) |name| gpu.destroyPipeline(@field(self.pipes, name));
        for (self.buffers.items) |*b| gpu.destroyBuffer(b);
        for ([_]*Buffer{ &self.now, &self.state, &self.result }) |b| gpu.destroyBuffer(b);
    }

    pub fn reset(self: *GpuModel) !void {
        var r = try self.gpu.record();
        defer self.gpu.free(r.commands);
        r.zero(self.state);
        r.barrier();
        try self.gpu.run(&.{try r.end()});
    }

    /// 1行進める。`logits` を渡すと、次の音声のロジットも計算する。
    pub fn step(self: *GpuModel, input: Input, pos: usize, logits: ?[]f32) !void {
        std.debug.assert(pos < self.max_seq);
        const dim = self.model.cfg.dim;
        const now: []f32 = @alignCast(std.mem.bytesAsSlice(f32, self.now.mapped.?));
        var x: [8192]f32 = undefined; // 書き込み専用のメモリは読むと遅いので、手元で作ってから写す
        model_mod.embed(self.model, input, x[0..dim]);
        @memcpy(now[0..dim], x[0..dim]);
        now[dim] = @bitCast(@as(u32, @intCast(pos)));
        var rope: [HD]f32 = undefined;
        model_mod.ropeAt(&rope, pos, self.model.cfg.rope_theta);
        @memcpy(now[dim + 1 ..][0..HD], &rope);
        const both = [_]vk.Handle{ self.layers, self.head };
        try self.gpu.run(both[0..if (logits != null) 2 else 1]);
        if (logits) |out| {
            const raw: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, self.result.mapped.?));
            model_mod.softcap(self.model.cfg, out, raw[0..out.len]);
        }
    }

    /// GPU の状態を CPU 用の形へ写す。
    pub fn download(self: *GpuModel, st: *const State) !void {
        for (self.places(st)) |p| try self.gpu.read(self.pool, std.mem.sliceAsBytes(p.values), self.state, p.at);
    }

    pub fn upload(self: *GpuModel, st: *const State) !void {
        for (self.places(st)) |p| try self.gpu.write(self.pool, self.state, &.{.{ .at = p.at, .bytes = std.mem.sliceAsBytes(p.values) }});
    }

    const StatePart = struct { values: []f32, at: u64 };

    fn places(self: *const GpuModel, st: *const State) [4]StatePart {
        std.debug.assert(st.max_seq == self.max_seq);
        return .{
            .{ .values = st.gdn_state, .at = 0 },
            .{ .values = st.gdn_tail, .at = self.tail_at },
            .{ .values = st.kv_k, .at = self.kv_at },
            .{ .values = st.kv_v, .at = self.kv_at + 4 * st.kv_k.len },
        };
    }

    /// 直前の1回について、処理の種類ごとの時間(ミリ秒)。`init` で profile を頼んだときだけ使える。
    pub fn times(self: *GpuModel) !std.EnumArray(Stage, f64) {
        var out: std.EnumArray(Stage, f64) = .initFill(0.0);
        var ticks: [MAX_MARKS]u64 = undefined;
        const n: u32 = @intCast(self.marks.items.len + 1);
        if (self.gpu.api.vkGetQueryPoolResults(self.gpu.device, self.queries, 0, n, 8 * n, &ticks, 8, 1 | 2) != 0) return error.VulkanFailed;
        for (self.marks.items, 0..) |s, i| out.getPtr(s).* += @as(f64, @floatFromInt(ticks[i + 1] -% ticks[i])) * self.gpu.tick_ns / 1e6;
        return out;
    }

    const Common = struct { queries: u64, out_norm: u64, head: Matrix };

    fn recordAll(self: *GpuModel, arena: std.mem.Allocator, layers: []const Layer, s: Scratch, common: Common) !void {
        const cfg = self.model.cfg;
        var t = Tape{ .m = self, .arena = arena, .r = try self.gpu.record(), .s = s, .common = common };
        if (self.queries != vk.NONE) {
            self.gpu.api.vkCmdResetQueryPool(t.r.commands, self.queries, 0, MAX_MARKS);
            t.r.queries = self.queries;
            t.r.mark();
        }
        var gdn: usize = 0;
        var attn: usize = 0;
        for (layers, 0..) |l, i| {
            try t.mix(2 * i, l.attn_norm);
            switch (l.mixer) {
                .gdn => |w| {
                    try t.matvec(.dense, w.in, s.u, s.raw);
                    try t.gdn(gdn, w.conv, w.a_log, w.dt_bias, w.out_weight);
                    try t.matvec(.dense, w.out, s.y, s.m);
                    gdn += 1;
                },
                .attn => |w| {
                    try t.matvec(.dense, w.in, s.u, s.raw);
                    try t.attention(attn, w.temperature);
                    try t.matvec(.dense, w.out, s.y, s.m);
                    attn += 1;
                },
            }
            if (cfg.startsBlock(i)) {
                t.done += 1;
                t.fresh = true;
            }
            try t.mix(2 * i + 1, l.ffn_norm);
            switch (l.ffn) {
                .dense => |w| {
                    try t.matvec(.dense, w.in, s.u, s.raw);
                    try t.run(.mixer, self.pipes.glu, Push.Glu{ .raw = s.raw, .hidden = s.y }, cfg.denseInterDim() / 64, 1);
                    try t.matvec(.dense, w.out, s.y, s.m);
                },
                .moe => |w| {
                    try t.matvec(.dense, w.in, s.u, s.raw);
                    try t.experts(w.bias, w.slots, w.global, w.pool, w.n_experts);
                    try t.matvec(.dense, w.up, s.y, s.m);
                },
            }
        }
        try t.mix(2 * cfg.n_layers, common.out_norm);
        self.layers = try t.r.end();

        t.r = .{ .api = &self.gpu.api, .commands = (try self.gpu.record()).commands, .queries = self.queries, .n_marks = t.r.n_marks };
        try t.matvec(.head, common.head, s.u, self.result.address);
        self.head = try t.r.end();
    }
};

/// 1回分のコマンドを並べている途中の状態。
const Tape = struct {
    m: *GpuModel,
    arena: std.mem.Allocator,
    r: Recorder,
    s: Scratch,
    common: GpuModel.Common,
    done: u32 = 0,
    fresh: bool = true,

    fn run(t: *Tape, stage: Stage, p: Pipeline, push: anytype, x: usize, y: usize) !void {
        t.r.dispatch(p, push, x, y);
        t.r.barrier();
        if (t.r.queries == vk.NONE) return;
        t.r.mark();
        try t.m.marks.append(t.arena, stage);
    }

    fn matvec(t: *Tape, stage: Stage, w: Matrix, x: u64, y: u64) !void {
        const scale = w.scale orelse
            return t.run(stage, t.m.pipes.matvec16, Push.Matvec16{ .weight = w.code, .x = x, .y = y, .words = @intCast(w.in / 8) }, groups(w.out, ROWS), 1);
        const push = Push.Matvec{ .code = w.code, .scale = scale, .x = x, .y = y, .blocks = @intCast(w.in / 64) };
        try t.run(stage, t.m.pipes.matvec, push, groups(w.out, ROWS), 1);
    }

    /// 直前の出力を足し込み、過去の区切りの出力と混ぜて、次の層への入力 u を作る。
    fn mix(t: *Tape, query: usize, norm: u64) !void {
        const cfg = t.m.model.cfg;
        const first = query == 0;
        try t.run(.mix, t.m.pipes.mix, Push.Mix{
            .bank = t.s.bank,
            .add = if (first) t.m.now.address else t.s.m,
            .query = t.common.queries + 4 * query * cfg.dim,
            .weight = norm,
            .y = t.s.u,
            .done = t.done,
            .fresh = @intFromBool(t.fresh),
            .eps = cfg.norm_eps,
        }, 1, 1);
        t.fresh = false;
    }

    fn gdn(t: *Tape, index: usize, conv: u64, a_log: u64, dt_bias: u64, weight: u64) !void {
        const cfg = t.m.model.cfg;
        const n = cfg.gdnConvDim();
        const state = t.m.state.address;
        try t.run(.mixer, t.m.pipes.gdn_conv, Push.GdnConv{
            .mixed = t.s.raw,
            .weight = conv,
            .tail = state + t.m.tail_at + 4 * index * 3 * n,
            .y = t.s.mid,
            .n = @intCast(n),
            .n_unit = @intCast(2 * cfg.gdnQkHeads()),
        }, n / HD, 1);
        try t.run(.mixer, t.m.pipes.gdn_head, Push.GdnHead{
            .mixed = t.s.raw,
            .conv = t.s.mid,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .weight = weight,
            .state = state + 4 * index * cfg.gdn_v_heads * HD * HD,
            .y = t.s.y,
            .conv_dim = @intCast(n),
            .qk_heads = @intCast(cfg.gdnQkHeads()),
            .v_heads = @intCast(cfg.gdn_v_heads),
        }, cfg.gdn_v_heads, 1);
    }

    fn attention(t: *Tape, index: usize, temperature: u64) !void {
        const cfg = t.m.model.cfg;
        const per_layer = 4 * cfg.n_kv_heads * t.m.max_seq * HD;
        const keys = t.m.state.address + t.m.kv_at + index * per_layer;
        const values = keys + cfg.nAttnLayers() * per_layer;
        const now = t.m.now.address + 4 * cfg.dim;
        const n_heads: u32 = @intCast(cfg.n_heads);
        const n_kv: u32 = @intCast(cfg.n_kv_heads);
        const max_seq: u32 = @intCast(t.m.max_seq);
        try t.run(.mixer, t.m.pipes.attn_kv, Push.AttnKv{ .raw = t.s.raw, .keys = keys, .values = values, .now = now, .n_heads = n_heads, .n_kv_heads = n_kv, .max_seq = max_seq, .eps = cfg.qk_norm_eps }, n_kv, 1);
        try t.run(.mixer, t.m.pipes.attn_head, Push.AttnHead{ .raw = t.s.raw, .keys = keys, .values = values, .now = now, .temperature = temperature, .y = t.s.y, .n_heads = n_heads, .n_kv_heads = n_kv, .max_seq = max_seq, .eps = cfg.qk_norm_eps }, n_heads, 1);
    }

    fn experts(t: *Tape, bias: u64, slots: u64, global: u64, pool: u64, n_experts: usize) !void {
        const cfg = t.m.model.cfg;
        const rd = cfg.routedDim();
        const id = cfg.moeInterDim();
        const shape = ExpertShape.of(rd, id);
        try t.run(.route, t.m.pipes.route, Push.Route{
            .raw = t.s.raw + 4 * rd,
            .u = t.s.u,
            .bias = bias,
            .slots = slots,
            .route = t.s.route,
            .dim = @intCast(cfg.dim),
            .n_experts = @intCast(n_experts),
            .top = @intCast(cfg.moe_router_topk),
            .eps = cfg.norm_eps,
        }, 1, 1);
        try t.run(.expert_in, t.m.pipes.expert_in, Push.ExpertIn{
            .pool = pool,
            .global = global,
            .x = t.s.raw,
            .hidden = t.s.mid,
            .route = t.s.route,
            .stride = shape.words / 2,
            .n_hidden = @intCast(id),
        }, groups(2 * id, EXPERT_IN_ROWS), cfg.moe_router_topk);
        try t.run(.expert_out, t.m.pipes.expert_out, Push.ExpertOut{
            .pool = pool,
            .global = global,
            .hidden = t.s.mid,
            .y = t.s.y,
            .route = t.s.route,
            .stride = shape.words,
            .words = @intCast(id / 8),
            .start = shape.out_start,
            .n_out = @intCast(rd),
            .top = @intCast(cfg.moe_router_topk),
        }, groups(rd, ROWS), 1);
    }
};

/// 専門家1つの語数と、その中で w2 が始まる位置。
const ExpertShape = struct {
    words: u32,
    out_start: u32,

    fn of(rd: usize, id: usize) ExpertShape {
        const in = 2 * id * (rd / 2 + rd / 16);
        const out = rd * (id / 2 + id / 16);
        return .{ .words = @intCast((in + out) / 4), .out_start = @intCast(in / 4) };
    }
};

fn packLayer(arena: std.mem.Allocator, pack: *Pack, w: model_mod.LayerWeights, cfg: model_mod.ModelConfig) !Layer {
    return .{
        .attn_norm = try pack.values(w.attn_norm),
        .ffn_norm = try pack.values(w.ffn_norm),
        .mixer = switch (w.mixer) {
            .gdn => |g| .{ .gdn = .{
                .in = try addMatrix(pack, g.gdn_in),
                .conv = try pack.values(g.conv),
                .a_log = try pack.values(g.a_log),
                .dt_bias = try pack.values(g.dt_bias),
                .out_weight = try pack.values(g.out_weight),
                .out = try addMatrix(pack, g.wo),
            } },
            .attn => |a| .{ .attn = .{
                .in = try addMatrix(pack, a.attn_in),
                .temperature = try pack.values(a.temp_abs),
                .out = try addMatrix(pack, a.wo),
            } },
        },
        .ffn = switch (w.ffn) {
            .dense => |d| .{ .dense = .{ .in = try addMatrix(pack, d.ffn_in), .out = try addMatrix(pack, d.ffn_out) } },
            .moe => |m| blk: {
                const slots = try arena.alloc(u32, m.n_experts);
                const global = try arena.alloc(f32, 2 * m.n_experts);
                var kept: u32 = 0;
                for (slots, 0..) |*s, e| {
                    s.* = if (m.keep_mask == null or m.keep_mask.?[e]) kept else PRUNED;
                    if (s.* == PRUNED) continue;
                    global[2 * kept] = m.w13_global[e];
                    global[2 * kept + 1] = m.w2_global[e];
                    kept += 1;
                }
                if (kept < cfg.moe_router_topk) return error.TooFewExperts;
                const first = std.mem.alignForward(u64, pack.size, ALIGN);
                pack.size = first;
                for (slots, 0..) |s, e| {
                    if (s == PRUNED) continue;
                    for ([_][]const u8{ m.w13_packed, m.w13_scale, m.w2_packed, m.w2_scale }) |all| {
                        const size = all.len / m.n_experts;
                        _ = try pack.join(all[e * size ..][0..size]);
                    }
                }
                std.debug.assert(pack.size - first == @as(u64, kept) * 4 * ExpertShape.of(cfg.routedDim(), cfg.moeInterDim()).words);
                pack.size = std.mem.alignForward(u64, pack.size, ALIGN);
                break :blk .{ .moe = .{
                    .in = try addMatrix(pack, m.ffn_in),
                    .bias = try pack.values(m.router_bias),
                    .slots = try pack.add(std.mem.sliceAsBytes(slots)),
                    .global = try pack.values(global[0 .. 2 * kept]),
                    .pool = first,
                    .up = try addMatrix(pack, m.latent_up),
                    .n_experts = m.n_experts,
                } };
            },
        },
    };
}

/// バッファの先頭からの位置を、GPU のアドレスに直す。
fn rebase(plan: Layer, base: u64) Layer {
    var out = plan;
    out.attn_norm += base;
    out.ffn_norm += base;
    switch (out.mixer) {
        inline else => |*m| shift(m, base),
    }
    switch (out.ffn) {
        inline else => |*m| shift(m, base),
    }
    return out;
}

fn shift(m: anytype, base: u64) void {
    const info = @typeInfo(@TypeOf(m.*)).@"struct";
    inline for (info.field_names, info.field_types) |name, F| {
        if (F == Matrix) @field(m, name) = @field(m, name).from(base);
        if (F == u64) @field(m, name) += base;
    }
}

/// GPU とメモリを共有するPCで、足りないまま始めて PC 全体を固めないようにする。
fn checkHostMemory(model: *const Model) !void {
    var need: u64 = HOST_RESERVE;
    if (model.dense_st) |st| need += st.mapped.len;
    for (model.layers) |l| switch (l.ffn) {
        .dense => {},
        .moe => |m| {
            var kept = m.n_experts;
            if (m.keep_mask) |keep| kept = std.mem.count(bool, keep, &.{true});
            need += (m.w13_packed.len + m.w13_scale.len + m.w2_packed.len + m.w2_scale.len) / m.n_experts * kept;
        },
    };
    const free = availableMemory() orelse return;
    if (free >= need) return;
    std.debug.print("GPU で計算するにはメモリの空きが {d:.1} GiB 要る(いまは {d:.1} GiB)。--avg-k を小さくすると減らせる\n", .{ gib(need), gib(free) });
    return error.OutOfGpuMemory;
}

fn gib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 30);
}

fn availableMemory() ?u64 {
    const linux = std.os.linux;
    const rc: isize = @bitCast(linux.open("/proc/meminfo", .{ .ACCMODE = .RDONLY }, 0));
    if (rc < 0) return null;
    const fd: i32 = @intCast(rc);
    defer _ = linux.close(fd);
    var buf: [512]u8 = undefined;
    const n: isize = @bitCast(linux.read(fd, &buf, buf.len));
    if (n <= 0) return null;
    const text = buf[0..@intCast(n)];
    const at = std.mem.indexOf(u8, text, "MemAvailable:") orelse return null;
    var words = std.mem.tokenizeAny(u8, text[at + "MemAvailable:".len ..], " \n");
    return 1024 * (std.fmt.parseInt(u64, words.next() orelse return null, 10) catch return null);
}
