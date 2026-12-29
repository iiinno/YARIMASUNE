const std = @import("std");

// ---------------------------------------------------------------------------
// Text token table (Zyphra/ZONOS3-Small chat format v1, zonos3/config.py)
// ---------------------------------------------------------------------------
pub const BOS: usize = 2;
pub const EOS: usize = 3;
pub const BPE_OFFSET: usize = 4;

pub const TOK_SYSTEM: usize = 40964;
pub const TOK_USER: usize = 40965;
pub const TOK_ASSISTANT: usize = 40966;
pub const TOK_END: usize = 40967;
pub const TOK_AUDIO: usize = 40968;
pub const TOK_TTS: usize = 40969;
pub const TOK_ASR: usize = 40970;
pub const TOK_GENERATE: usize = 40971;
pub const TOK_CAPTION: usize = 40972;
pub const TOK_CHAT: usize = 40973;
pub const TOK_SPEAKER_BASE: usize = 40974; // speaker:k = 40974 + k (k in 1..16)
pub const TOK_STREAM: usize = 40991;
pub const TOK_MORE: usize = 40992;
pub const TOK_EOT: usize = 40993;
pub const TOK_AHEAD: usize = 40994;
pub const TOK_SKIP: usize = 40995;
pub const TOK_BACKCHANNEL_BASE: usize = 40995; // backchannel:k = 40995 + k (k in 1..16)
pub const TOK_PAUSE_BASE: usize = 41011; // pause:k = 41011 + k (k in 1..10)
pub const TOK_PAUSES: usize = 41022;
pub const TOK_CONTEXT_AUDIO: usize = 41087;
pub const TEXT_PAD: usize = 41088;

pub const N_CODEBOOKS: usize = 10;
pub const CODEBOOK_SIZE: usize = 4096;
pub const EOA: usize = 4096;
pub const AUDIO_PAD: usize = 4097;
pub const AUDIO_VOCAB: usize = 4098;

pub const SAMPLE_RATE: usize = 44100;
pub const FRAME_RATE: usize = 15;
pub const SAMPLES_PER_FRAME: usize = SAMPLE_RATE / FRAME_RATE; // 2940

pub const PAUSE_EDGES = [_]f64{ 0.35, 0.5, 0.65, 0.85, 1.15, 1.5, 2.0, 2.8, 3.7, 5.0 };

pub fn pauseBucket(seconds: f64) ?usize {
    const s = seconds + 1e-9;
    var k: usize = 0;
    for (PAUSE_EDGES) |edge| {
        if (edge <= s) {
            k += 1;
        } else {
            break;
        }
    }
    return if (k == 0) null else k;
}

/// Exact ZONOS3-Small LM configuration matching `zonos3/config.py:ModelConfig`.
pub const ModelConfig = struct {
    n_layers: usize = 48,
    dim: usize = 2560,
    head_dim: usize = 128,
    n_heads: usize = 32,
    n_kv_heads: usize = 4,
    ffn_dim_multiplier: f32 = 2.0,
    multiple_of: usize = 64,
    moe_ffn_dim_multiplier: f32 = 1.0,
    moe_multiple_of: usize = 64,
    norm_eps: f32 = 1e-5,
    qk_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 10000.0,
    max_seqlen: usize = 16384,
    n_codebooks: usize = 10,
    codebook_size: usize = 4096,
    eoa_id: usize = 4096,
    audio_pad_id: usize = 4097,
    context_codebooks: usize = 2,
    text_vocab: usize = 41088,
    block_attnres_block_size: usize = 8,
    moe_router_topk: usize = 8,
    moe_n_experts: usize = 256,
    moe_alpha: f32 = 0.25,
    moe_start_from_layer: usize = 1,
    loss_softcap: f32 = 15.0,
    gdn_inner_dim: usize = 1536,
    gdn_head_dim: usize = 128,
    gdn_v_heads: usize = 24,

    // Optional explicit overrides (used by small synthetic unit tests)
    dense_inter_dim_override: ?usize = null,
    routed_dim_override: ?usize = null,
    moe_inter_dim_override: ?usize = null,

    pub fn isGdn(_: ModelConfig, l: usize) bool {
        return (l + 1) % 4 != 0;
    }

    pub fn isMoe(self: ModelConfig, l: usize) bool {
        return l >= self.moe_start_from_layer and self.moe_n_experts > 1;
    }

    pub fn layersPerBlock(self: ModelConfig) usize {
        return self.block_attnres_block_size / 2;
    }

    pub fn startsBlock(self: ModelConfig, l: usize) bool {
        return l % self.layersPerBlock() == 0;
    }

    pub fn denseInterDim(self: ModelConfig) usize {
        if (self.dense_inter_dim_override) |v| return v;
        const h: usize = @intFromFloat(@as(f32, @floatFromInt(self.dim)) * self.ffn_dim_multiplier);
        const m = self.multiple_of;
        return m * ((h + m - 1) / m);
    }

    pub fn routedDim(self: ModelConfig) usize {
        if (self.routed_dim_override) |v| return v;
        const r: usize = @intFromFloat(@round(@as(f32, @floatFromInt(self.dim)) * self.moe_alpha));
        return @max(1, r);
    }

    pub fn moeInterDim(self: ModelConfig) usize {
        if (self.moe_inter_dim_override) |v| return v;
        const h: usize = @intFromFloat(@as(f32, @floatFromInt(self.dim)) * self.moe_ffn_dim_multiplier);
        const m = self.moe_multiple_of;
        return m * ((h + m - 1) / m);
    }

    pub fn gdnQkHeads(self: ModelConfig) usize {
        return self.gdn_inner_dim / self.gdn_head_dim;
    }

    pub fn gdnValueDim(self: ModelConfig) usize {
        return self.gdn_v_heads * self.gdn_head_dim;
    }

    pub fn gdnConvDim(self: ModelConfig) usize {
        return 2 * self.gdn_inner_dim + self.gdnValueDim();
    }

    pub fn gdnMixedDim(self: ModelConfig) usize {
        return self.gdnConvDim() + self.gdnValueDim() + 2 * self.gdn_v_heads;
    }

    pub fn attnInDim(self: ModelConfig) usize {
        return (self.n_heads + 2 * self.n_kv_heads) * self.head_dim + self.n_heads;
    }

    pub fn audioVocab(self: ModelConfig) usize {
        return self.codebook_size + 2;
    }

    pub fn nBlocks(self: ModelConfig) usize {
        var c: usize = 0;
        for (0..self.n_layers) |l| {
            if (self.startsBlock(l)) c += 1;
        }
        return c;
    }

    pub fn nGdnLayers(self: ModelConfig) usize {
        var c: usize = 0;
        for (0..self.n_layers) |l| {
            if (self.isGdn(l)) c += 1;
        }
        return c;
    }

    pub fn nAttnLayers(self: ModelConfig) usize {
        return self.n_layers - self.nGdnLayers();
    }

    pub fn nMoeLayers(self: ModelConfig) usize {
        var c: usize = 0;
        for (0..self.n_layers) |l| {
            if (self.isMoe(l)) c += 1;
        }
        return c;
    }

    const RawModelJson = struct {
        n_layers: ?usize = null,
        dim: ?usize = null,
        head_dim: ?usize = null,
        n_heads: ?usize = null,
        n_kv_heads: ?usize = null,
        ffn_dim_multiplier: ?f32 = null,
        multiple_of: ?usize = null,
        moe_ffn_dim_multiplier: ?f32 = null,
        moe_multiple_of: ?usize = null,
        norm_eps: ?f32 = null,
        rope_theta: ?f32 = null,
        max_seqlen: ?usize = null,
        n_codebooks: ?usize = null,
        codebook_size: ?usize = null,
        eoa_id: ?usize = null,
        audio_pad_id: ?usize = null,
        context_codebooks: ?usize = null,
        text_vocab: ?usize = null,
        block_attnres_block_size: ?usize = null,
        moe_router_topk: ?usize = null,
        moe_n_experts: ?usize = null,
        moe_alpha: ?f32 = null,
        moe_start_from_layer: ?usize = null,
        loss_softcap: ?f32 = null,
        gdn_inner_dim: ?usize = null,
        gdn_head_dim: ?usize = null,
        gdn_v_heads: ?usize = null,
        attention_pattern: ?[]const u8 = null,
        residual_type: ?[]const u8 = null,
        gdn_split_ab: ?bool = null,
        embedding_norm: ?bool = null,
        speaker_enabled: ?bool = null,
    };

    const RawConfigJson = struct {
        model: RawModelJson,
    };

    /// Parse `zonos3/config.json` bytes (`{"model": { ... }}`).
    pub fn parseJson(alloc: std.mem.Allocator, json_bytes: []const u8) !ModelConfig {
        const parsed = try std.json.parseFromSlice(RawConfigJson, alloc, json_bytes, .{
            .ignore_unknown_fields = true,
        });
        defer parsed.deinit();
        const m = parsed.value.model;

        if (m.attention_pattern) |ap| {
            if (!std.mem.eql(u8, ap, "gdn3_global1")) return error.UnsupportedAttentionPattern;
        }
        if (m.residual_type) |rt| {
            if (!std.mem.eql(u8, rt, "block_attnres")) return error.UnsupportedResidualType;
        }
        if (m.gdn_split_ab) |v| {
            if (!v) return error.UnsupportedGdnMode;
        }
        if (m.embedding_norm) |v| {
            if (!v) return error.UnsupportedEmbeddingNorm;
        }
        if (m.speaker_enabled) |v| {
            if (v) return error.UnsupportedSpeakerEnabled;
        }

        var cfg = ModelConfig{};
        if (m.n_layers) |v| cfg.n_layers = v;
        if (m.dim) |v| cfg.dim = v;
        if (m.head_dim) |v| cfg.head_dim = v;
        if (m.n_heads) |v| cfg.n_heads = v;
        if (m.n_kv_heads) |v| cfg.n_kv_heads = v;
        if (m.ffn_dim_multiplier) |v| cfg.ffn_dim_multiplier = v;
        if (m.multiple_of) |v| cfg.multiple_of = v;
        if (m.moe_ffn_dim_multiplier) |v| cfg.moe_ffn_dim_multiplier = v;
        if (m.moe_multiple_of) |v| cfg.moe_multiple_of = v;
        if (m.norm_eps) |v| cfg.norm_eps = v;
        if (m.rope_theta) |v| cfg.rope_theta = v;
        if (m.max_seqlen) |v| cfg.max_seqlen = v;
        if (m.n_codebooks) |v| cfg.n_codebooks = v;
        if (m.codebook_size) |v| cfg.codebook_size = v;
        if (m.eoa_id) |v| cfg.eoa_id = v;
        if (m.audio_pad_id) |v| cfg.audio_pad_id = v;
        if (m.context_codebooks) |v| cfg.context_codebooks = v;
        if (m.text_vocab) |v| cfg.text_vocab = v;
        if (m.block_attnres_block_size) |v| cfg.block_attnres_block_size = v;
        if (m.moe_router_topk) |v| cfg.moe_router_topk = v;
        if (m.moe_n_experts) |v| cfg.moe_n_experts = v;
        if (m.moe_alpha) |v| cfg.moe_alpha = v;
        if (m.moe_start_from_layer) |v| cfg.moe_start_from_layer = v;
        if (m.loss_softcap) |v| cfg.loss_softcap = v;
        if (m.gdn_inner_dim) |v| cfg.gdn_inner_dim = v;
        if (m.gdn_head_dim) |v| cfg.gdn_head_dim = v;
        if (m.gdn_v_heads) |v| cfg.gdn_v_heads = v;
        return cfg;
    }

    pub fn loadFile(alloc: std.mem.Allocator, path: [*:0]const u8) !ModelConfig {
        const linux = std.os.linux;
        const fd_rc = linux.open(path, .{ .ACCMODE = .RDONLY }, 0);
        if (@as(isize, @bitCast(fd_rc)) < 0) return error.OpenFailed;
        const fd: i32 = @intCast(fd_rc);
        defer _ = linux.close(fd);

        const size_rc = linux.lseek(fd, 0, linux.SEEK.END);
        if (@as(isize, @bitCast(size_rc)) < 0) return error.SeekFailed;
        _ = linux.lseek(fd, 0, linux.SEEK.SET);
        const file_size: usize = @intCast(size_rc);
        if (file_size > 16 * 1024 * 1024) return error.ConfigTooLarge;

        const buf = try alloc.alloc(u8, file_size);
        defer alloc.free(buf);
        var read_off: usize = 0;
        while (read_off < file_size) {
            const n_rc = linux.read(fd, buf.ptr + read_off, file_size - read_off);
            const n: isize = @bitCast(n_rc);
            if (n <= 0) return error.ReadFailed;
            read_off += @intCast(n);
        }
        return parseJson(alloc, buf);
    }
};

test "ModelConfig default and json parsing match official ZONOS3-Small" {
    const sample =
        \\{
        \\  "format": 1,
        \\  "model": {
        \\    "n_layers": 48,
        \\    "dim": 2560,
        \\    "head_dim": 128,
        \\    "n_heads": 32,
        \\    "n_kv_heads": 4,
        \\    "ffn_dim_multiplier": 2.0,
        \\    "multiple_of": 64,
        \\    "moe_ffn_dim_multiplier": 1.0,
        \\    "moe_multiple_of": 64,
        \\    "norm_eps": 1e-05,
        \\    "rope_theta": 10000.0,
        \\    "block_attnres_block_size": 8,
        \\    "attention_pattern": "gdn3_global1",
        \\    "residual_type": "block_attnres",
        \\    "moe_router_topk": 8,
        \\    "moe_n_experts": 256,
        \\    "moe_alpha": 0.25,
        \\    "moe_start_from_layer": 1,
        \\    "loss_softcap": 15.0,
        \\    "gdn_inner_dim": 1536,
        \\    "gdn_head_dim": 128,
        \\    "gdn_v_heads": 24,
        \\    "gdn_split_ab": true,
        \\    "embedding_norm": true,
        \\    "speaker_enabled": false
        \\  }
        \\}
    ;
    const cfg = try ModelConfig.parseJson(std.testing.allocator, sample);
    try std.testing.expectEqual(@as(usize, 48), cfg.n_layers);
    try std.testing.expectEqual(@as(usize, 32), cfg.n_heads);
    try std.testing.expectEqual(@as(usize, 5120), cfg.denseInterDim());
    try std.testing.expectEqual(@as(usize, 640), cfg.routedDim());
    try std.testing.expectEqual(@as(usize, 2560), cfg.moeInterDim());
    try std.testing.expectEqual(@as(usize, 12), cfg.gdnQkHeads());
    try std.testing.expectEqual(@as(usize, 36), cfg.nGdnLayers());
    try std.testing.expectEqual(@as(usize, 12), cfg.nAttnLayers());
    try std.testing.expectEqual(@as(usize, 47), cfg.nMoeLayers());
    try std.testing.expectEqual(@as(usize, 12), cfg.nBlocks());
    try std.testing.expect(cfg.startsBlock(0));
    try std.testing.expect(cfg.startsBlock(4));
    try std.testing.expect(!cfg.startsBlock(1));
    try std.testing.expectApproxEqAbs(@as(f32, 1e-5), cfg.norm_eps, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f32, 10000.0), cfg.rope_theta, 1e-3);

    try std.testing.expectEqual(@as(?usize, null), pauseBucket(0.2));
    try std.testing.expectEqual(@as(?usize, 1), pauseBucket(0.35));
    try std.testing.expectEqual(@as(?usize, 10), pauseBucket(5.0));
}
