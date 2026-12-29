const std = @import("std");
const cfg_mod = @import("../config.zig");

pub const N_CODEBOOKS = cfg_mod.N_CODEBOOKS;
pub const CODEBOOK_SIZE = cfg_mod.CODEBOOK_SIZE;
pub const EOA = cfg_mod.EOA;
pub const NEVER = cfg_mod.AUDIO_PAD;
pub const AUDIO_VOCAB = cfg_mod.AUDIO_VOCAB;

pub const WINDOW: usize = 96;
pub const PENALTY_CODEBOOKS: usize = 6;
pub const MAX_CANDIDATES: usize = 128;

pub const Sampling = struct {
    temperature: f32 = 0.75,
    top_k: usize = 80,
    top_p: f32 = 0.69,
    repetition_penalty: f32 = 2.4,
    /// Optional per-codebook temperature override (e.g., cb_temp).
    cb_temp: ?[N_CODEBOOKS]f32 = null,
};

pub const AUDIO_DEFAULT = Sampling{};

/// Deterministic per-stream uniform RNG producing 10 floats in [0, 1) per step.
pub const Rng = struct {
    prng: std.Random.Xoshiro256,

    pub fn init(seed: u64) Rng {
        return .{ .prng = std.Random.Xoshiro256.init(seed) };
    }

    pub fn nextAudio(self: *Rng) [N_CODEBOOKS]f32 {
        var out: [N_CODEBOOKS]f32 = undefined;
        const r = self.prng.random();
        for (0..N_CODEBOOKS) |c| {
            out[c] = r.float(f32);
        }
        return out;
    }
};

/// Exact CPU port of `yarimasune.kernels.GpuSamplerState` & `zonos3.sampling.sample_audio_row`.
pub const SamplerState = struct {
    recent: [PENALTY_CODEBOOKS][WINDOW]u16,
    slot: usize,
    seen: [AUDIO_VOCAB]bool,

    pub fn init() SamplerState {
        var s: SamplerState = undefined;
        s.reset();
        return s;
    }

    pub fn reset(self: *SamplerState) void {
        for (0..PENALTY_CODEBOOKS) |c| {
            @memset(&self.recent[c], @as(u16, @intCast(NEVER)));
        }
        self.slot = 0;
        @memset(&self.seen, false);
    }

    const Cand = struct {
        val: f32,
        idx: u16,
    };

    /// Sample one 10-codebook row from soft-capped logits `[10 * AUDIO_VOCAB]`.
    pub fn sampleRow(
        self: *SamplerState,
        logits: []const f32,
        sampling: Sampling,
        u: [N_CODEBOOKS]f32,
        force: [N_CODEBOOKS]i32,
        allow_eoa: [N_CODEBOOKS]bool,
    ) [N_CODEBOOKS]u16 {
        var codes: [N_CODEBOOKS]u16 = undefined;
        const k_limit: usize = if (sampling.top_k == 0)
            MAX_CANDIDATES
        else
            @min(sampling.top_k, MAX_CANDIDATES);

        for (0..N_CODEBOOKS) |c| {
            if (force[c] >= 0) {
                codes[c] = @intCast(force[c]);
                continue;
            }

            const row = logits[c * AUDIO_VOCAB ..][0..AUDIO_VOCAB];
            const temp = if (sampling.cb_temp) |ct| ct[c] else sampling.temperature;
            const use_pen = c < PENALTY_CODEBOOKS and sampling.repetition_penalty != 1.0;

            if (use_pen) {
                @memset(&self.seen, false);
                for (self.recent[c]) |prev| {
                    if (prev < EOA) self.seen[prev] = true;
                }
            }

            const valid_end: usize = if (allow_eoa[c]) EOA + 1 else EOA;

            if (temp <= 0.0) {
                var best_val: f32 = -std.math.inf(f32);
                var best_idx: u16 = 0;
                for (0..valid_end) |v| {
                    var x = row[v];
                    if (use_pen and self.seen[v]) {
                        x = if (x > 0.0) x / sampling.repetition_penalty else x * sampling.repetition_penalty;
                    }
                    if (x > best_val) {
                        best_val = x;
                        best_idx = @intCast(v);
                    }
                }
                codes[c] = best_idx;
                continue;
            }

            const inv_temp = 1.0 / @max(temp, @as(f32, 1e-8));
            var cands: [MAX_CANDIDATES]Cand = undefined;
            var n_cands: usize = 0;

            // Maintain top-k_limit in descending order with stable (lower idx wins) tie-breaking.
            for (0..valid_end) |v| {
                var x = row[v];
                if (use_pen and self.seen[v]) {
                    x = if (x > 0.0) x / sampling.repetition_penalty else x * sampling.repetition_penalty;
                }
                const scaled = x * inv_temp;
                if (n_cands == k_limit and scaled <= cands[k_limit - 1].val) continue;

                var pos: usize = if (n_cands < k_limit) n_cands else k_limit - 1;
                if (n_cands < k_limit) n_cands += 1;
                while (pos > 0 and scaled > cands[pos - 1].val) : (pos -= 1) {
                    cands[pos] = cands[pos - 1];
                }
                cands[pos] = .{ .val = scaled, .idx = @intCast(v) };
            }

            // Softmax over cands[0..n_cands]
            const max_v = cands[0].val;
            var probs: [MAX_CANDIDATES]f32 = undefined;
            var sum_e: f32 = 0.0;
            for (0..n_cands) |i| {
                probs[i] = @exp(cands[i].val - max_v);
                sum_e += probs[i];
            }
            const inv_sum_e = 1.0 / sum_e;
            for (0..n_cands) |i| probs[i] *= inv_sum_e;

            // Nucleus (top-p) filter: mask where (cumsum - prob) > top_p
            var cum: f32 = 0.0;
            var kept_sum: f32 = 0.0;
            var last_pos: usize = 0;
            for (0..n_cands) |i| {
                const p = probs[i];
                if (cum > sampling.top_p) {
                    probs[i] = 0.0;
                } else {
                    kept_sum += p;
                    if (p > 0.0) last_pos = i;
                }
                cum += p;
            }
            if (kept_sum <= 0.0) {
                probs[0] = 1.0;
                kept_sum = 1.0;
                last_pos = 0;
            }

            // Sample from filtered distribution
            const target = u[c] * kept_sum;
            var run_cum: f32 = 0.0;
            var chosen_pos: usize = last_pos;
            for (0..n_cands) |i| {
                if (probs[i] <= 0.0) continue;
                run_cum += probs[i];
                if (run_cum > target) {
                    chosen_pos = i;
                    break;
                }
            }
            codes[c] = cands[chosen_pos].idx;
        }

        // Update 96-row repetition ring buffer on codebooks 0..5
        for (0..PENALTY_CODEBOOKS) |c| {
            self.recent[c][self.slot] = if (codes[c] < EOA) codes[c] else @intCast(NEVER);
        }
        self.slot = (self.slot + 1) % WINDOW;
        return codes;
    }
};

/// Default frame budget matching `zonos3/program.py:chunk_max_frames` (600s cap @ 15 Hz).
/// It counts characters, not bytes: a Japanese character is 3 bytes.
pub fn chunkMaxFrames(text: []const u8) !usize {
    const chars = try std.unicode.utf8CountCodepoints(text);
    const secs = 5.0 + 0.3 * @as(f64, @floatFromInt(chars));
    const frames: usize = @intFromFloat(@ceil(15.0 * secs));
    return @min(@as(usize, 600 * 15), @max(@as(usize, 1), frames));
}

pub const Controls = struct {
    force: [N_CODEBOOKS]i32,
    allow_eoa: [N_CODEBOOKS]bool,
};

/// Exact port of `zonos3/program.py:AudioSpan` (10-codebook staggered delay pattern).
pub const AudioSpan = struct {
    max_frames: usize,
    j: usize = 0,
    end: ?usize = null,
    length_stop: bool = false,
    emitted: usize = 0,
    rows: std.ArrayList([N_CODEBOOKS]u16) = .empty,

    pub fn init(max_frames: usize) AudioSpan {
        return .{ .max_frames = @max(@as(usize, 1), max_frames) };
    }

    pub fn deinit(self: *AudioSpan, alloc: std.mem.Allocator) void {
        self.rows.deinit(alloc);
    }

    pub fn isComplete(self: AudioSpan) bool {
        if (self.end) |e| {
            return self.j > e + N_CODEBOOKS - 1;
        }
        return false;
    }

    pub fn controls(self: AudioSpan) Controls {
        var force: [N_CODEBOOKS]i32 = @splat(-1);
        var allow: [N_CODEBOOKS]bool = @splat(false);
        const j: isize = @intCast(self.j);
        for (0..N_CODEBOOKS) |c| {
            const f: isize = j - @as(isize, @intCast(c));
            allow[c] = f >= 1;
        }
        if (self.end == null and self.j == self.max_frames) {
            force[0] = @intCast(EOA);
        }
        return .{ .force = force, .allow_eoa = allow };
    }

    /// Record one sampled row `[10]` and append any newly completed un-sheared frames to `out_frames`.
    pub fn push(
        self: *AudioSpan,
        alloc: std.mem.Allocator,
        codes: [N_CODEBOOKS]u16,
        out_frames: *std.ArrayList([N_CODEBOOKS]i16),
    ) !void {
        const j = self.j;
        try self.rows.append(alloc, codes);
        if (self.end == null) {
            var c_max: ?usize = null;
            for (0..N_CODEBOOKS) |c| {
                if (codes[c] == EOA) c_max = c;
            }
            if (c_max) |cm| {
                self.end = if (j >= cm) j - cm else 0;
                self.length_stop = (j == self.max_frames and cm == 0);
            }
        }
        self.j += 1;

        if (j + 1 < N_CODEBOOKS) return;
        const last = j - (N_CODEBOOKS - 1);
        const stop = if (self.end) |e| @min(last + 1, e) else last + 1;
        if (stop <= self.emitted) return;

        for (self.emitted..stop) |f| {
            var frame: [N_CODEBOOKS]i16 = undefined;
            for (0..N_CODEBOOKS) |c| {
                const raw = self.rows.items[f + c][c];
                frame[c] = @intCast(@min(raw, @as(u16, CODEBOOK_SIZE - 1)));
            }
            try out_frames.append(alloc, frame);
        }
        self.emitted = stop;
    }

    pub fn stopReason(self: AudioSpan) []const u8 {
        return if (self.length_stop) "length" else "stop";
    }
};

test "SamplerState repetition penalty, EOA masking, and force" {
    var st = SamplerState.init();
    var logits: [N_CODEBOOKS * AUDIO_VOCAB]f32 = @splat(-10.0);
    // Codebook 0: token 7 has logit 5.0, token 8 has logit 3.0, EOA has logit 100.0
    logits[0 * AUDIO_VOCAB + 7] = 5.0;
    logits[0 * AUDIO_VOCAB + 8] = 3.0;
    logits[0 * AUDIO_VOCAB + EOA] = 100.0;
    // Codebook 1: force = 42
    logits[1 * AUDIO_VOCAB + 1] = 9.0;

    const u: [N_CODEBOOKS]f32 = @splat(0.0);
    var force: [N_CODEBOOKS]i32 = @splat(-1);
    force[1] = 42;
    const allow_eoa: [N_CODEBOOKS]bool = @splat(false);

    // Step 1: greedy (temp=0), EOA masked out -> cb0 picks 7, cb1 forced to 42
    const c1 = st.sampleRow(&logits, .{ .temperature = 0.0, .repetition_penalty = 2.4 }, u, force, allow_eoa);
    try std.testing.expectEqual(@as(u16, 7), c1[0]);
    try std.testing.expectEqual(@as(u16, 42), c1[1]);

    // Step 2: token 7 is now in repetition window -> 5.0 / 2.4 = 2.083 < 3.0 -> cb0 picks 8!
    const c2 = st.sampleRow(&logits, .{ .temperature = 0.0, .repetition_penalty = 2.4 }, u, force, allow_eoa);
    try std.testing.expectEqual(@as(u16, 8), c2[0]);

    // Step 3: allow_eoa[0] = true -> cb0 picks EOA (4096)
    var allow2 = allow_eoa;
    allow2[0] = true;
    const c3 = st.sampleRow(&logits, .{ .temperature = 0.0, .repetition_penalty = 2.4 }, u, force, allow2);
    try std.testing.expectEqual(@as(u16, EOA), c3[0]);
}

test "AudioSpan delay-pattern un-shearing and EOA flush" {
    const alloc = std.testing.allocator;
    var span = AudioSpan.init(10);
    defer span.deinit(alloc);

    var frames: std.ArrayList([N_CODEBOOKS]i16) = .empty;
    defer frames.deinit(alloc);

    // Synthesize 3 real frames (f=0,1,2) with code[f, c] = 100*f + c, then EOA at f=3.
    // Delay-sheared rows j = 0 .. 3 + 9 = 12 (13 rows total).
    for (0..13) |j| {
        try std.testing.expect(!span.isComplete());
        const ctrl = span.controls();
        if (j == 0) {
            for (0..N_CODEBOOKS) |c| try std.testing.expect(!ctrl.allow_eoa[c]);
        }
        var row: [N_CODEBOOKS]u16 = @splat(0);
        for (0..N_CODEBOOKS) |c| {
            if (j >= c) {
                const f = j - c;
                if (f < 3) {
                    row[c] = @intCast(100 * f + c);
                } else if (f == 3) {
                    row[c] = EOA;
                }
            }
        }
        try span.push(alloc, row, &frames);
    }

    try std.testing.expect(span.isComplete());
    try std.testing.expectEqual(@as(?usize, 3), span.end);
    try std.testing.expectEqual(@as(usize, 3), frames.items.len);
    for (0..3) |f| {
        for (0..N_CODEBOOKS) |c| {
            try std.testing.expectEqual(@as(i16, @intCast(100 * f + c)), frames.items[f][c]);
        }
    }
}
