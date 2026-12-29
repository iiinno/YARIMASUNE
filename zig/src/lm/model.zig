const std = @import("std");
const cfg_mod = @import("../config.zig");
const router_mod = @import("router.zig");
const st_mod = @import("../safetensors.zig");
const pool_mod = @import("../pool.zig");
const k = @import("kernels.zig");
const matmul = @import("../math/matmul.zig");
const vm = @import("../math/vmath.zig");
const Linear = @import("linear.zig").Linear;
const V8 = vm.V8;

pub const ModelConfig = cfg_mod.ModelConfig;
pub const KeepPlan = router_mod.KeepPlan;
pub const SafeTensors = st_mod.SafeTensors;
pub const ThreadPool = pool_mod.ThreadPool;

pub const GdnWeights = struct {
    gdn_in: Linear, // [gdn_mixed_dim, dim]
    conv: []const f32, // [4, gdn_conv_dim] 読み込み時に転置した複製
    a_log: []align(1) const f32, // [gdn_v_heads]
    dt_bias: []align(1) const f32, // [gdn_v_heads]
    out_weight: []align(1) const f32, // [gdn_head_dim]
    wo: Linear, // [dim, gdn_value_dim]
};

pub const AttnWeights = struct {
    attn_in: Linear, // [attn_in_dim, dim]
    temp_abs: []align(1) const f32, // [n_heads]
    wo: Linear, // [dim, n_heads * head_dim]
};

pub const DenseFfnWeights = struct {
    ffn_in: Linear, // [2 * dense_inter_dim, dim]
    ffn_out: Linear, // [dim, dense_inter_dim]
};

pub const MoeWeights = struct {
    ffn_in: Linear, // [routed_dim + n_experts, dim]
    router_bias: []align(1) const f32, // [n_experts]
    latent_up: Linear, // [dim, routed_dim]
    w13_packed: []const u8, // [n_experts, 2*moe_inter_dim, routed_dim/2]
    w13_scale: []const u8, // [n_experts, 2*moe_inter_dim, routed_dim/16]
    w13_global: []align(1) const f32, // [n_experts]
    w2_packed: []const u8, // [n_experts, routed_dim, moe_inter_dim/2]
    w2_scale: []const u8, // [n_experts, routed_dim, moe_inter_dim/16]
    w2_global: []align(1) const f32, // [n_experts]
    n_experts: usize,
    /// Optional pruning mask `[n_experts]` from `router.KeepPlan` (null = all experts allowed).
    keep_mask: ?[]const bool = null,

    fn willNeedExpert(w: MoeWeights, e: usize) void {
        for ([_][]const u8{ w.w13_packed, w.w13_scale, w.w2_packed, w.w2_scale }) |all| {
            const size = all.len / w.n_experts;
            willNeed(all[e * size ..][0..size]);
        }
    }
};

pub const LayerWeights = struct {
    attn_norm: []align(1) const f32, // [dim] f32
    ffn_norm: []align(1) const f32, // [dim] f32
    mixer: union(enum) {
        gdn: GdnWeights,
        attn: AttnWeights,
    },
    ffn: union(enum) {
        dense: DenseFfnWeights,
        moe: MoeWeights,
    },
};

pub const Model = struct {
    cfg: ModelConfig,
    emb_audio0: []align(1) const u16,
    emb_audio1: []align(1) const u16,
    emb_text: []align(1) const u16,
    head_audio: Linear, // [n_codebooks * audio_vocab, dim]
    queries: []align(1) const f32, // [2 * n_layers + 1, dim] f32
    out_norm: []align(1) const f32, // [dim] f32
    layers: []LayerWeights,
    dense_st: ?SafeTensors = null,
    experts_st: ?SafeTensors = null,

    /// Zero-copy bind from `lm_dense.safetensors` and `lm_experts_nvfp4.safetensors`.
    pub fn open(
        alloc: std.mem.Allocator,
        dense_path: [*:0]const u8,
        experts_path: [*:0]const u8,
        cfg: ModelConfig,
    ) !Model {
        var dense_st = try SafeTensors.open(alloc, dense_path);
        errdefer dense_st.close();
        var experts_st = try SafeTensors.open(alloc, experts_path);
        errdefer experts_st.close();

        const layers = try alloc.alloc(LayerWeights, cfg.n_layers);
        errdefer alloc.free(layers);

        var key_buf: [128]u8 = undefined;
        for (0..cfg.n_layers) |l| {
            const attn_norm = try dense_st.sliceF32(try std.fmt.bufPrint(&key_buf, "l{d}.attn_norm", .{l}));
            const ffn_norm = try dense_st.sliceF32(try std.fmt.bufPrint(&key_buf, "l{d}.ffn_norm", .{l}));

            if (attn_norm.len != cfg.dim or ffn_norm.len != cfg.dim) return error.TensorShapeMismatch;

            const mixer: @FieldType(LayerWeights, "mixer") = if (cfg.isGdn(l)) blk: {
                const gdn_in = try Linear.bind(&dense_st, try std.fmt.bufPrint(&key_buf, "l{d}.gdn_in", .{l}), cfg.gdnMixedDim(), cfg.dim);
                const conv = try dense_st.sliceF32(try std.fmt.bufPrint(&key_buf, "l{d}.conv", .{l}));
                const a_log = try dense_st.sliceF32(try std.fmt.bufPrint(&key_buf, "l{d}.A_log", .{l}));
                const dt_bias = try dense_st.sliceF32(try std.fmt.bufPrint(&key_buf, "l{d}.dt_bias", .{l}));
                const out_w = try dense_st.sliceF32(try std.fmt.bufPrint(&key_buf, "l{d}.out_weight", .{l}));
                const wo = try Linear.bind(&dense_st, try std.fmt.bufPrint(&key_buf, "l{d}.wo", .{l}), cfg.dim, cfg.gdnValueDim());
                if (conv.len != cfg.gdnConvDim() * 4 or
                    a_log.len != cfg.gdn_v_heads or
                    dt_bias.len != cfg.gdn_v_heads or
                    out_w.len != cfg.gdn_head_dim) return error.TensorShapeMismatch;
                break :blk .{ .gdn = .{
                    .gdn_in = gdn_in,
                    .conv = try transposeTaps(alloc, conv),
                    .a_log = a_log,
                    .dt_bias = dt_bias,
                    .out_weight = out_w,
                    .wo = wo,
                } };
            } else blk: {
                const attn_in = try Linear.bind(&dense_st, try std.fmt.bufPrint(&key_buf, "l{d}.attn_in", .{l}), cfg.attnInDim(), cfg.dim);
                const temp_abs = try dense_st.sliceF32(try std.fmt.bufPrint(&key_buf, "l{d}.temp_abs", .{l}));
                const wo = try Linear.bind(&dense_st, try std.fmt.bufPrint(&key_buf, "l{d}.wo", .{l}), cfg.dim, cfg.n_heads * cfg.head_dim);
                if (temp_abs.len != cfg.n_heads) return error.TensorShapeMismatch;
                break :blk .{ .attn = .{
                    .attn_in = attn_in,
                    .temp_abs = temp_abs,
                    .wo = wo,
                } };
            };

            const ffn: @FieldType(LayerWeights, "ffn") = if (cfg.isMoe(l)) blk: {
                const rb = try dense_st.sliceF32(try std.fmt.bufPrint(&key_buf, "l{d}.router_bias", .{l}));
                const ne = rb.len;
                const rd = cfg.routedDim();
                const id = cfg.moeInterDim();
                const ffn_in = try Linear.bind(&dense_st, try std.fmt.bufPrint(&key_buf, "l{d}.ffn_in", .{l}), rd + ne, cfg.dim);
                const lu = try Linear.bind(&dense_st, try std.fmt.bufPrint(&key_buf, "l{d}.latent_up", .{l}), cfg.dim, rd);
                const w13_p = try experts_st.bytes(try std.fmt.bufPrint(&key_buf, "l{d}.w13.packed", .{l}));
                const w13_s = try experts_st.bytes(try std.fmt.bufPrint(&key_buf, "l{d}.w13.block_scale", .{l}));
                const w13_g = try experts_st.sliceF32(try std.fmt.bufPrint(&key_buf, "l{d}.w13.global_scale", .{l}));
                const w2_p = try experts_st.bytes(try std.fmt.bufPrint(&key_buf, "l{d}.w2.packed", .{l}));
                const w2_s = try experts_st.bytes(try std.fmt.bufPrint(&key_buf, "l{d}.w2.block_scale", .{l}));
                const w2_g = try experts_st.sliceF32(try std.fmt.bufPrint(&key_buf, "l{d}.w2.global_scale", .{l}));
                if (w13_p.len != ne * 2 * id * (rd / 2) or
                    w13_s.len != ne * 2 * id * (rd / 16) or
                    w13_g.len != ne or
                    w2_p.len != ne * rd * (id / 2) or
                    w2_s.len != ne * rd * (id / 16) or
                    w2_g.len != ne) return error.TensorShapeMismatch;
                break :blk .{ .moe = .{
                    .ffn_in = ffn_in,
                    .router_bias = rb,
                    .latent_up = lu,
                    .w13_packed = w13_p,
                    .w13_scale = w13_s,
                    .w13_global = w13_g,
                    .w2_packed = w2_p,
                    .w2_scale = w2_s,
                    .w2_global = w2_g,
                    .n_experts = ne,
                } };
            } else blk: {
                const did = cfg.denseInterDim();
                const ffn_in = try Linear.bind(&dense_st, try std.fmt.bufPrint(&key_buf, "l{d}.ffn_in", .{l}), 2 * did, cfg.dim);
                const ffn_out = try Linear.bind(&dense_st, try std.fmt.bufPrint(&key_buf, "l{d}.ffn_out", .{l}), cfg.dim, did);
                break :blk .{ .dense = .{ .ffn_in = ffn_in, .ffn_out = ffn_out } };
            };

            layers[l] = .{
                .attn_norm = attn_norm,
                .ffn_norm = ffn_norm,
                .mixer = mixer,
                .ffn = ffn,
            };
        }

        return .{
            .cfg = cfg,
            .emb_audio0 = try dense_st.sliceU16("emb.audio0"),
            .emb_audio1 = try dense_st.sliceU16("emb.audio1"),
            .emb_text = try dense_st.sliceU16("emb.text"),
            .head_audio = try Linear.bind(&dense_st, "head.audio", cfg.n_codebooks * cfg.audioVocab(), cfg.dim),
            .queries = try dense_st.sliceF32("queries"),
            .out_norm = try dense_st.sliceF32("out_norm"),
            .layers = layers,
            .dense_st = dense_st,
            .experts_st = experts_st,
        };
    }

    /// Apply a non-uniform expert pruning `KeepPlan` to all MoE layers.
    /// Caller keeps `plan` alive for the lifetime of `Model`.
    pub fn applyKeepPlan(self: *Model, plan: KeepPlan) !void {
        if (plan.n_layers != self.cfg.nMoeLayers()) return error.KeepPlanLayerMismatch;
        var moe_idx: usize = 0;
        for (self.layers) |*lw| {
            switch (lw.ffn) {
                .moe => |*mw| {
                    if (plan.n_experts != mw.n_experts) return error.KeepPlanExpertMismatch;
                    mw.keep_mask = plan.layerMask(moe_idx);
                    moe_idx += 1;
                },
                .dense => {},
            }
        }
    }

    /// 使う重みの先読みを OS に頼む。読み終わるのは待たない。頼まないと、専門家を初めて使うたびにディスクを待つ。
    pub fn preload(self: *const Model) void {
        if (self.dense_st) |st| willNeed(st.mapped);
        for (self.layers) |lw| switch (lw.ffn) {
            .dense => {},
            // 枝刈りなしの専門家(31 GiB)は、メモリに載りきらないPCで読み込み済みの分を追い出してしまうので頼まない。
            .moe => |w| for (w.keep_mask orelse continue, 0..) |kept, e| {
                if (kept) w.willNeedExpert(e);
            },
        };
    }

    pub fn close(self: *Model, alloc: std.mem.Allocator) void {
        for (self.layers) |lw| switch (lw.mixer) {
            .gdn => |g| alloc.free(g.conv),
            .attn => {},
        };
        alloc.free(self.layers);
        if (self.dense_st) |*st| st.close();
        if (self.experts_st) |*st| st.close();
    }
};

fn willNeed(bytes: []const u8) void {
    const page = std.heap.page_size_min;
    const from = std.mem.alignBackward(usize, @intFromPtr(bytes.ptr), page);
    const len = @intFromPtr(bytes.ptr) + bytes.len - from;
    _ = std.os.linux.madvise(@ptrFromInt(from), len, std.os.linux.MADV.WILLNEED); // 速さのための頼みごとなので、断られてもよい
}

/// [channels, 4] -> [4, channels]
fn transposeTaps(alloc: std.mem.Allocator, conv: []align(1) const f32) ![]f32 {
    const out = try alloc.alloc(f32, conv.len);
    const n = conv.len / 4;
    for (0..n) |c| for (0..4) |t| {
        out[t * n + c] = conv[c * 4 + t];
    };
    return out;
}

pub const State = struct {
    cfg: ModelConfig,
    max_seq: usize,
    // Persistent caches
    gdn_state: []f32, // [n_gdn, gdn_v_heads * hd * hd]
    gdn_tail: []f32, // [n_gdn, 3 * gdn_conv_dim]
    kv_k: []f32, // [n_attn, n_kv_heads, max_seq, head_dim]
    kv_v: []f32, // [n_attn, n_kv_heads, max_seq, head_dim]
    bank: k.AttnResBank,
    // Reusable scratch (zero allocations during step)
    x: []f32,
    h: []f32,
    u: []f32,
    mixer_out: []f32,
    gdn_mixed: []f32,
    gdn_conv_scratch: []f32,
    gdn_y: []f32,
    attn_qkvg: []f32,
    attn_y: []f32,
    attn_scores: []f32, // [n_heads, max_seq を8の倍数に切り上げ]
    rope: []f32, // [head_dim] いまの位置の cos と sin
    ffn_raw: []f32,
    dense_hidden: []f32,
    moe_qx: []i8,
    moe_x_scale: []f32,
    moe_x_bias: []i32,
    moe_exp_out: []f32, // [top_k * routed_dim]
    moe_sum: []f32, // [routed_dim]
    moe_worker_hidden: []f32, // [top_k * moe_inter_dim]
    moe_worker_qh: []i8, // [top_k * moe_inter_dim]
    moe_worker_qs: []f32, // [top_k * moe_inter_dim / 16]
    moe_worker_qb: []i32, // [top_k * moe_inter_dim / 16]

    pub fn init(alloc: std.mem.Allocator, cfg: ModelConfig, max_seq: usize) !State {
        const n_gdn = cfg.nGdnLayers();
        const n_attn = cfg.nAttnLayers();
        const gdn_state_per = cfg.gdn_v_heads * cfg.gdn_head_dim * cfg.gdn_head_dim;
        const gdn_tail_per = 3 * cfg.gdnConvDim();
        const kv_per = max_seq * cfg.n_kv_heads * cfg.head_dim;
        const dense_id = cfg.denseInterDim();
        const rd = cfg.routedDim();
        const moe_id = cfg.moeInterDim();
        const ffn_raw_max = @max(2 * dense_id, rd + cfg.moe_n_experts);

        const gdn_state = try alloc.alloc(f32, n_gdn * gdn_state_per);
        @memset(gdn_state, 0.0);
        const gdn_tail = try alloc.alloc(f32, n_gdn * gdn_tail_per);
        @memset(gdn_tail, 0.0);
        const kv_k = try alloc.alloc(f32, n_attn * kv_per);
        @memset(kv_k, 0.0);
        const kv_v = try alloc.alloc(f32, n_attn * kv_per);
        @memset(kv_v, 0.0);

        return .{
            .cfg = cfg,
            .max_seq = max_seq,
            .gdn_state = gdn_state,
            .gdn_tail = gdn_tail,
            .kv_k = kv_k,
            .kv_v = kv_v,
            .bank = try k.AttnResBank.init(alloc, cfg.nBlocks(), cfg.dim, cfg.norm_eps),
            .x = try alloc.alloc(f32, cfg.dim),
            .h = try alloc.alloc(f32, cfg.dim),
            .u = try alloc.alloc(f32, cfg.dim),
            .mixer_out = try alloc.alloc(f32, cfg.dim),
            .gdn_mixed = try alloc.alloc(f32, cfg.gdnMixedDim()),
            .gdn_conv_scratch = try alloc.alloc(f32, cfg.gdnConvDim()),
            .gdn_y = try alloc.alloc(f32, cfg.gdnValueDim()),
            .attn_qkvg = try alloc.alloc(f32, cfg.attnInDim()),
            .attn_y = try alloc.alloc(f32, cfg.n_heads * cfg.head_dim),
            .attn_scores = try alloc.alloc(f32, cfg.n_heads * std.mem.alignForward(usize, max_seq, 8)),
            .rope = try alloc.alloc(f32, cfg.head_dim),
            .ffn_raw = try alloc.alloc(f32, ffn_raw_max),
            .dense_hidden = try alloc.alloc(f32, dense_id),
            .moe_qx = try alloc.alloc(i8, rd),
            .moe_x_scale = try alloc.alloc(f32, rd / 16),
            .moe_x_bias = try alloc.alloc(i32, rd / 16),
            .moe_exp_out = try alloc.alloc(f32, cfg.moe_router_topk * rd),
            .moe_sum = try alloc.alloc(f32, rd),
            .moe_worker_hidden = try alloc.alloc(f32, cfg.moe_router_topk * moe_id),
            .moe_worker_qh = try alloc.alloc(i8, cfg.moe_router_topk * moe_id),
            .moe_worker_qs = try alloc.alloc(f32, cfg.moe_router_topk * (moe_id / 16)),
            .moe_worker_qb = try alloc.alloc(i32, cfg.moe_router_topk * (moe_id / 16)),
        };
    }

    pub fn reset(self: *State) void {
        @memset(self.gdn_state, 0.0);
        @memset(self.gdn_tail, 0.0);
        @memset(self.kv_k, 0.0);
        @memset(self.kv_v, 0.0);
        self.bank.reset();
    }

    pub fn deinit(self: *State, alloc: std.mem.Allocator) void {
        alloc.free(self.gdn_state);
        alloc.free(self.gdn_tail);
        alloc.free(self.kv_k);
        alloc.free(self.kv_v);
        self.bank.deinit(alloc);
        alloc.free(self.x);
        alloc.free(self.h);
        alloc.free(self.u);
        alloc.free(self.mixer_out);
        alloc.free(self.gdn_mixed);
        alloc.free(self.gdn_conv_scratch);
        alloc.free(self.gdn_y);
        alloc.free(self.attn_qkvg);
        alloc.free(self.attn_y);
        alloc.free(self.attn_scores);
        alloc.free(self.rope);
        alloc.free(self.ffn_raw);
        alloc.free(self.dense_hidden);
        alloc.free(self.moe_qx);
        alloc.free(self.moe_x_scale);
        alloc.free(self.moe_x_bias);
        alloc.free(self.moe_exp_out);
        alloc.free(self.moe_sum);
        alloc.free(self.moe_worker_hidden);
        alloc.free(self.moe_worker_qh);
        alloc.free(self.moe_worker_qs);
        alloc.free(self.moe_worker_qb);
    }
};

/// 位置 `pos` の回転角。前半が cos、後半が sin。
pub fn ropeAt(out: []f32, pos: usize, theta: f32) void {
    const half = out.len / 2;
    for (0..half) |i| {
        const exponent = -@as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(half));
        const angle = @as(f64, @floatFromInt(pos)) * std.math.pow(f64, theta, exponent);
        out[i] = @floatCast(@cos(angle));
        out[i + half] = @floatCast(@sin(angle));
    }
}

/// 隣り合う2要素 (2i, 2i+1) を組にして回す。
fn applyRope(vec: []f32, rope: []const f32) void {
    const half = vec.len / 2;
    for (rope[0..half], rope[half..], 0..) |c, s, i| {
        const x0 = vec[2 * i];
        const x1 = vec[2 * i + 1];
        vec[2 * i] = x0 * c - x1 * s;
        vec[2 * i + 1] = x0 * s + x1 * c;
    }
}

test "RoPE は公式の apply_rope と一致する" {
    // zonos3.refcomp: rope_table(8, 16) の位置 3 を arange(1, 9) に当てた値
    const want = [_]f32{ -1.2722325, -1.8388650, 1.6839286, 4.7079067, 4.8177772, 6.1472778, 6.9759684, 8.0209646 };
    var rope: [8]f32 = undefined;
    ropeAt(&rope, 3, 10000.0);
    var vec = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    applyRope(&vec, &rope);
    for (want, vec) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5);
}

const AttnStep = struct {
    cfg: ModelConfig,
    w: AttnWeights,
    st: *State,
    idx: usize, // 注意の層の番号
    pos: usize,

    fn run(self: *const AttnStep, pool: *ThreadPool) void {
        const cfg = self.cfg;
        const st = self.st;
        self.w.attn_in.apply(pool, st.attn_qkvg, st.u);
        const keys = st.attn_qkvg[cfg.n_heads * cfg.head_dim ..];
        for (0..cfg.n_kv_heads) |h| {
            const key = self.cache(st.kv_k, h, self.pos);
            @memcpy(key, keys[h * cfg.head_dim ..][0..cfg.head_dim]);
            k.rmsnorm(key, key, null, cfg.qk_norm_eps);
            applyRope(key, st.rope);
            @memcpy(self.cache(st.kv_v, h, self.pos), keys[(cfg.n_kv_heads + h) * cfg.head_dim ..][0..cfg.head_dim]);
        }
        matmul.parallelFor(pool, cfg.n_heads, self, head);
        self.w.wo.apply(pool, st.mixer_out, st.attn_y);
    }

    fn cache(self: *const AttnStep, all: []f32, kv_head: usize, t: usize) []f32 {
        const at = ((self.idx * self.cfg.n_kv_heads + kv_head) * self.st.max_seq + t) * self.cfg.head_dim;
        return all[at..][0..self.cfg.head_dim];
    }

    fn head(self: *const AttnStep, h: usize) void {
        const cfg = self.cfg;
        const hd = cfg.head_dim;
        const kv_head = h / (cfg.n_heads / cfg.n_kv_heads);
        const len = self.pos + 1;
        const query = self.st.attn_qkvg[h * hd ..][0..hd];
        k.rmsnorm(query, query, null, cfg.qk_norm_eps);
        applyRope(query, self.st.rope);
        const scale = self.w.temp_abs[h] / @sqrt(@as(f32, @floatFromInt(hd)));

        const width = std.mem.alignForward(usize, self.st.max_seq, 8);
        const scores = self.st.attn_scores[h * width ..][0..std.mem.alignForward(usize, len, 8)];
        @memset(scores[len..], -std.math.inf(f32));
        for (scores[0..len], 0..) |*s, t| s.* = vm.dot(query, self.cache(self.st.kv_k, kv_head, t)) * scale;
        const peak = vm.splat(std.mem.max(f32, scores));
        var total = vm.splat(0.0);
        var t: usize = 0;
        while (t < scores.len) : (t += 8) {
            const e = vm.exp(@as(V8, scores[t..][0..8].*) - peak);
            scores[t..][0..8].* = e;
            total += e;
        }
        const gate = self.st.attn_qkvg[(cfg.n_heads + 2 * cfg.n_kv_heads) * hd + h];
        const norm = k.sigmoid(gate) / @reduce(.Add, total);
        const y = self.st.attn_y[h * hd ..][0..hd];
        @memset(y, 0.0);
        for (scores[0..len], 0..) |s, i| vm.addScaled(y, self.cache(self.st.kv_v, kv_head, i), s * norm);
    }
};

fn runMoeLayer(
    cfg: ModelConfig,
    w: MoeWeights,
    st: *State,
    pool: *ThreadPool,
) void {
    const rd = cfg.routedDim();
    const id = cfg.moeInterDim();
    const ne = w.n_experts;
    const topk = cfg.moe_router_topk;

    // 1. Project u -> [routed_in (rd) | router_raw (ne)]
    w.ffn_in.apply(pool, st.ffn_raw[0 .. rd + ne], st.u);

    // 2. Exact ZONOS3-Small routing: logits = raw[rd:] * rsqrt(mean(u^2) + eps), rank = logits - router_bias
    const u_inv_rms = k.invRms(st.u, cfg.norm_eps);

    var top_ids: [16]usize = @splat(0);
    var top_ranks: [16]f32 = @splat(-std.math.inf(f32));
    var top_logits: [16]f32 = @splat(0.0);

    for (0..ne) |e| {
        if (w.keep_mask) |km| {
            if (!km[e]) continue;
        }
        const logit = st.ffn_raw[rd + e] * u_inv_rms;
        const rank = logit - w.router_bias[e];
        if (rank > top_ranks[topk - 1]) {
            var ins = topk - 1;
            while (ins > 0 and rank > top_ranks[ins - 1]) : (ins -= 1) {
                top_ranks[ins] = top_ranks[ins - 1];
                top_ids[ins] = top_ids[ins - 1];
                top_logits[ins] = top_logits[ins - 1];
            }
            top_ranks[ins] = rank;
            top_ids[ins] = e;
            top_logits[ins] = logit;
        }
    }

    // 枝刈りなしの専門家はメモリに載りきらないことがある。1ページずつ読みに行かず、使う分をまとめて頼む。
    if (w.keep_mask == null) for (top_ids[0..topk]) |e| w.willNeedExpert(e);

    // SelectedSoftmax over top_logits
    var max_l: f32 = -std.math.inf(f32);
    for (0..topk) |i| max_l = @max(max_l, top_logits[i]);
    var sum_e: f32 = 0.0;
    var scores: [16]f32 = @splat(0.0);
    for (0..topk) |i| {
        scores[i] = @exp(top_logits[i] - max_l);
        sum_e += scores[i];
    }
    for (0..topk) |i| scores[i] /= sum_e;

    // 3. Quantize routed input once for all top_k experts
    k.quantizeSlice(st.ffn_raw[0..rd], st.moe_qx, st.moe_x_scale, st.moe_x_bias);

    // 4. Parallel execution of the top_k experts across ThreadPool
    const MoeCtx = struct {
        w: MoeWeights,
        rd: usize,
        id: usize,
        topk: usize,
        top_ids: *const [16]usize,
        st: *State,
    };
    var mctx = MoeCtx{ .w = w, .rd = rd, .id = id, .topk = topk, .top_ids = &top_ids, .st = st };
    pool.run(&mctx, struct {
        fn work(c: *MoeCtx, tid: usize, n_threads: usize) void {
            const w13_p_row = c.rd / 2;
            const w13_s_row = c.rd / 16;
            const w13_p_exp = (2 * c.id) * w13_p_row;
            const w13_s_exp = (2 * c.id) * w13_s_row;
            const w2_p_row = c.id / 2;
            const w2_s_row = c.id / 16;
            const w2_p_exp = c.rd * w2_p_row;
            const w2_s_exp = c.rd * w2_s_row;

            var slot: usize = tid;
            while (slot < c.topk) : (slot += n_threads) {
                const e = c.top_ids[slot];
                const hidden = c.st.moe_worker_hidden[slot * c.id ..][0..c.id];
                const qh = c.st.moe_worker_qh[slot * c.id ..][0..c.id];
                const qs = c.st.moe_worker_qs[slot * (c.id / 16) ..][0 .. c.id / 16];
                const qb = c.st.moe_worker_qb[slot * (c.id / 16) ..][0 .. c.id / 16];
                const out = c.st.moe_exp_out[slot * c.rd ..][0..c.rd];

                const w13_p = c.w.w13_packed.ptr + e * w13_p_exp;
                const w13_s = c.w.w13_scale.ptr + e * w13_s_exp;
                const g13_half = c.w.w13_global[e] * 0.5;

                // w13 は値とゲートの行が交互に並ぶ。16行ずつ計算して8要素の SiLU をまとめて取る。
                var r: usize = 0;
                while (r < c.id) : (r += 8) {
                    var rows: [16]f32 = undefined;
                    inline for (0..4) |i| {
                        const at = 2 * r + 4 * i;
                        rows[4 * i ..][0..4].* = k.dotFourRowsAvx2Dp4a(
                            w13_p + at * w13_p_row,
                            w13_s + at * w13_s_row,
                            w13_p_row,
                            w13_s_row,
                            c.st.moe_qx.ptr,
                            c.st.moe_x_scale.ptr,
                            c.st.moe_x_bias.ptr,
                            c.rd,
                            g13_half,
                        );
                    }
                    const lanes = std.simd.deinterlace(2, @as(@Vector(16, f32), rows));
                    hidden[r..][0..8].* = lanes[0] * vm.silu(lanes[1]);
                }

                k.quantizeSlice(hidden, qh, qs, qb);

                const w2_p = c.w.w2_packed.ptr + e * w2_p_exp;
                const w2_s = c.w.w2_scale.ptr + e * w2_s_exp;
                const g2_half = c.w.w2_global[e] * 0.5;

                var o: usize = 0;
                while (o < c.rd) : (o += 4) {
                    out[o..][0..4].* = k.dotFourRowsAvx2Dp4a(
                        w2_p + o * w2_p_row,
                        w2_s + o * w2_s_row,
                        w2_p_row,
                        w2_s_row,
                        qh.ptr,
                        qs.ptr,
                        qb.ptr,
                        c.id,
                        g2_half,
                    );
                }
            }
        }
    }.work);

    // 5. Weighted sum over top_k experts -> latent_up
    @memset(st.moe_sum, 0.0);
    for (0..topk) |slot| {
        vm.addScaled(st.moe_sum, st.moe_exp_out[slot * rd ..][0..rd], scores[slot]);
    }
    w.latent_up.apply(pool, st.mixer_out, st.moe_sum);
}

/// One input row of the backbone.
pub const Input = union(enum) {
    /// Token ids whose embeddings are summed.
    tokens: struct { audio0: usize, audio1: usize, text: usize },
    /// An already embedded row `[dim]`, e.g. one row of a voice file.
    row: []align(1) const f32,
};

/// 入力の行を埋め込み、RMSNorm をかける。
pub fn embed(model: *const Model, input: Input, x: []f32) void {
    const dim = model.cfg.dim;
    switch (input) {
        .tokens => |t| {
            const e0 = model.emb_audio0[t.audio0 * dim ..][0..dim];
            const e1 = model.emb_audio1[t.audio1 * dim ..][0..dim];
            const et = model.emb_text[t.text * dim ..][0..dim];
            for (x, e0, e1, et) |*o, a, b, c| o.* = k.bf16ToF32(a) + k.bf16ToF32(b) + k.bf16ToF32(c);
        },
        .row => |row| for (x, row) |*o, v| {
            o.* = v;
        },
    }
    k.rmsnorm(x, x, null, model.cfg.norm_eps);
}

/// Run one autoregressive step over all layers.
pub fn step(
    model: *const Model,
    st: *State,
    pool: *ThreadPool,
    input: Input,
    pos: usize,
    out_hidden: []f32,
) void {
    const cfg = model.cfg;
    const dim = cfg.dim;

    embed(model, input, st.x);
    ropeAt(st.rope, pos, cfg.rope_theta);

    st.bank.reset();
    var gdn_idx: usize = 0;
    var attn_idx: usize = 0;
    const gdn_state_per = cfg.gdn_v_heads * cfg.gdn_head_dim * cfg.gdn_head_dim;
    const gdn_tail_per = 3 * cfg.gdnConvDim();

    for (0..cfg.n_layers) |l| {
        const lw = model.layers[l];
        const q_attn = model.queries[(2 * l) * dim ..][0..dim];
        st.bank.mixNormed(st.u, st.x, q_attn, lw.attn_norm);

        switch (lw.mixer) {
            .gdn => |gw| {
                gw.gdn_in.apply(pool, st.gdn_mixed, st.u);
                (k.GdnStep{
                    .out = st.gdn_y,
                    .mixed = st.gdn_mixed,
                    .conv_w = gw.conv,
                    .a_log = gw.a_log,
                    .dt_bias = gw.dt_bias,
                    .out_weight = gw.out_weight,
                    .state = st.gdn_state[gdn_idx * gdn_state_per ..][0..gdn_state_per],
                    .tail = st.gdn_tail[gdn_idx * gdn_tail_per ..][0..gdn_tail_per],
                    .conv = st.gdn_conv_scratch,
                    .qk_heads = cfg.gdnQkHeads(),
                    .v_heads = cfg.gdn_v_heads,
                    .hd = cfg.gdn_head_dim,
                }).run(pool);
                gw.wo.apply(pool, st.mixer_out, st.gdn_y);
                gdn_idx += 1;
            },
            .attn => |aw| {
                (AttnStep{ .cfg = cfg, .w = aw, .st = st, .idx = attn_idx, .pos = pos }).run(pool);
                attn_idx += 1;
            },
        }

        if (cfg.startsBlock(l)) {
            st.bank.push(st.x);
            @memcpy(st.h, st.mixer_out);
        } else {
            for (0..dim) |d| st.h[d] = st.x[d] + st.mixer_out[d];
        }

        const q_ffn = model.queries[(2 * l + 1) * dim ..][0..dim];
        st.bank.mixNormed(st.u, st.h, q_ffn, lw.ffn_norm);

        switch (lw.ffn) {
            .dense => |dw| {
                const dense_id = cfg.denseInterDim();
                const raw = st.ffn_raw[0 .. 2 * dense_id];
                dw.ffn_in.apply(pool, raw, st.u);
                var i: usize = 0;
                while (i < dense_id) : (i += 8) {
                    const lanes = std.simd.deinterlace(2, @as(@Vector(16, f32), raw[2 * i ..][0..16].*));
                    st.dense_hidden[i..][0..8].* = lanes[0] * vm.silu(lanes[1]);
                }
                dw.ffn_out.apply(pool, st.mixer_out, st.dense_hidden);
            },
            .moe => |mw| {
                runMoeLayer(cfg, mw, st, pool);
            },
        }

        for (0..dim) |d| st.x[d] = st.h[d] + st.mixer_out[d];
    }

    const q_out = model.queries[(2 * cfg.n_layers) * dim ..][0..dim];
    st.bank.mixNormed(out_hidden, st.x, q_out, model.out_norm);
}

pub fn audioLogits(
    model: *const Model,
    pool: *ThreadPool,
    hidden: []const f32,
    out_logits: []f32,
) void {
    model.head_audio.apply(pool, out_logits, hidden);
    softcap(model.cfg, out_logits, out_logits);
}

/// ロジットを滑らかに ±loss_softcap へ収める。
pub fn softcap(cfg: ModelConfig, out: []f32, raw: []const f32) void {
    const cap = cfg.loss_softcap;
    for (out, raw) |*o, v| o.* = cap * std.math.tanh(v / cap);
}

fn bf16(values: []const u16, out: usize, in: usize) Linear {
    return .{ .out = out, .in = in, .data = .{ .bf16 = values[0 .. out * in] } };
}

test "synthetic 4-layer GDN+Attn+Dense+MoE end-to-end step" {
    const alloc = std.testing.allocator;
    const cfg = ModelConfig{
        .n_layers = 4,
        .dim = 64,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 16,
        .gdn_inner_dim = 32,
        .gdn_v_heads = 4,
        .gdn_head_dim = 16,
        .dense_inter_dim_override = 64,
        .routed_dim_override = 32,
        .moe_inter_dim_override = 32,
        .moe_n_experts = 4,
        .moe_router_topk = 2,
        .n_codebooks = 2,
        .codebook_size = 14,
        .block_attnres_block_size = 8,
    };

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();

    const ones = try a.alloc(f32, cfg.dim);
    @memset(ones, 1.0);
    const small_bf16 = try a.alloc(u16, 256 * 256);
    for (small_bf16, 0..) |*v, i| v.* = k.f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.02);
    const small_f32 = try a.alloc(f32, 4096);
    for (small_f32, small_bf16[0..4096]) |*v, b| v.* = k.bf16ToF32(b);
    const packed_buf = try a.alloc(u8, 4 * 64 * 16);
    @memset(packed_buf, 0x22);
    const scale_buf = try a.alloc(u8, 4 * 64 * 2);
    @memset(scale_buf, 0x38); // 1.0 in E4M3

    const layers = try a.alloc(LayerWeights, cfg.n_layers);
    for (0..cfg.n_layers) |l| {
        layers[l] = .{
            .attn_norm = ones,
            .ffn_norm = ones,
            .mixer = if (cfg.isGdn(l)) .{ .gdn = .{
                .gdn_in = bf16(small_bf16, cfg.gdnMixedDim(), cfg.dim),
                .conv = small_f32[0 .. cfg.gdnConvDim() * 4],
                .a_log = small_f32[0..cfg.gdn_v_heads],
                .dt_bias = small_f32[0..cfg.gdn_v_heads],
                .out_weight = small_f32[0..cfg.gdn_head_dim],
                .wo = bf16(small_bf16, cfg.dim, cfg.gdnValueDim()),
            } } else .{ .attn = .{
                .attn_in = bf16(small_bf16, cfg.attnInDim(), cfg.dim),
                .temp_abs = small_f32[0..cfg.n_heads],
                .wo = bf16(small_bf16, cfg.dim, cfg.n_heads * cfg.head_dim),
            } },
            .ffn = if (cfg.isMoe(l)) .{ .moe = .{
                .ffn_in = bf16(small_bf16, cfg.routedDim() + cfg.moe_n_experts, cfg.dim),
                .router_bias = small_f32[0..cfg.moe_n_experts],
                .latent_up = bf16(small_bf16, cfg.dim, cfg.routedDim()),
                .w13_packed = packed_buf[0 .. cfg.moe_n_experts * 2 * cfg.moeInterDim() * (cfg.routedDim() / 2)],
                .w13_scale = scale_buf[0 .. cfg.moe_n_experts * 2 * cfg.moeInterDim() * (cfg.routedDim() / 16)],
                .w13_global = small_f32[0..cfg.moe_n_experts],
                .w2_packed = packed_buf[0 .. cfg.moe_n_experts * cfg.routedDim() * (cfg.moeInterDim() / 2)],
                .w2_scale = scale_buf[0 .. cfg.moe_n_experts * cfg.routedDim() * (cfg.moeInterDim() / 16)],
                .w2_global = small_f32[0..cfg.moe_n_experts],
                .n_experts = cfg.moe_n_experts,
            } } else .{ .dense = .{
                .ffn_in = bf16(small_bf16, 2 * cfg.denseInterDim(), cfg.dim),
                .ffn_out = bf16(small_bf16, cfg.dim, cfg.denseInterDim()),
            } },
        };
    }

    const model = Model{
        .cfg = cfg,
        .emb_audio0 = small_bf16[0 .. 16 * cfg.dim],
        .emb_audio1 = small_bf16[0 .. 16 * cfg.dim],
        .emb_text = small_bf16[0 .. 16 * cfg.dim],
        .head_audio = bf16(small_bf16, cfg.n_codebooks * cfg.audioVocab(), cfg.dim),
        .queries = small_f32[0 .. (2 * cfg.n_layers + 1) * cfg.dim],
        .out_norm = ones,
        .layers = layers,
    };

    var st = try State.init(alloc, cfg, 16);
    defer st.deinit(alloc);
    var pool: ThreadPool = undefined;
    try pool.init(4);
    defer pool.deinit();

    var hidden: [64]f32 = undefined;
    var logits: [32]f32 = undefined;
    step(&model, &st, &pool, .{ .tokens = .{ .audio0 = 1, .audio1 = 2, .text = 3 } }, 0, &hidden);
    step(&model, &st, &pool, .{ .tokens = .{ .audio0 = 2, .audio1 = 3, .text = 4 } }, 1, &hidden);
    audioLogits(&model, &pool, &hidden, &logits);

    for (hidden) |v| try std.testing.expect(std.math.isFinite(v));
    for (logits) |v| {
        try std.testing.expect(std.math.isFinite(v));
        try std.testing.expect(@abs(v) <= cfg.loss_softcap + 1e-4);
    }
}
