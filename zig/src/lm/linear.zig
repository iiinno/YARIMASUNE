//! LM の密な行列。1回の生成で全部の重みを読むので、読む量がそのまま時間になる。bf16 のほか、8 bit で持てる。
//! 専門家と同じ 4 bit は試して外した。1回 87 ms が 67〜78 ms になる代わりに、ロジットのずれ(KL)が 0.002 から 0.02〜0.14 に増えた。
const std = @import("std");
const k = @import("kernels.zig");
const matmul = @import("../math/matmul.zig");
const st_mod = @import("../safetensors.zig");
const V8 = @import("../math/vmath.zig").V8;

const SafeTensors = st_mod.SafeTensors;
const ThreadPool = k.ThreadPool;

pub const Q8_BLOCK = 64;
/// 入力の長さの上限。量子化した入力をスタックに置くため。
const MAX_IN = 8192;
const ROW_CHUNK = 64;

/// 重み [out, in] と、その持ち方。
pub const Linear = struct {
    out: usize,
    in: usize,
    data: union(enum) {
        bf16: []align(1) const u16,
        /// w[r, c] = code[r, c] * scale[r, c / 64]、code は -127..127
        q8: struct { code: []const u8, scale: []align(1) const f32 },
    },

    /// `name` か、量子化した `name.q8` を読む。
    pub fn bind(st: *const SafeTensors, name: []const u8, out: usize, in: usize) !Linear {
        var buf: [128]u8 = undefined;
        const n = out * in;
        if (st.bytes(try std.fmt.bufPrint(&buf, "{s}.q8", .{name}))) |code| {
            const scale = try st.sliceF32(try std.fmt.bufPrint(&buf, "{s}.q8_scale", .{name}));
            if (code.len != n or scale.len != n / Q8_BLOCK) return error.TensorShapeMismatch;
            return .{ .out = out, .in = in, .data = .{ .q8 = .{ .code = code, .scale = scale } } };
        } else |_| {}
        const w = try st.sliceU16(name);
        if (w.len != n) return error.TensorShapeMismatch;
        return .{ .out = out, .in = in, .data = .{ .bf16 = w } };
    }

    /// y[out] = w @ x[in]
    pub fn apply(self: Linear, pool: *ThreadPool, y: []f32, x: []const f32) void {
        std.debug.assert(y.len == self.out and x.len == self.in and self.in <= MAX_IN);
        var job = Job{ .w = self, .x = x, .y = y };
        if (self.data == .q8) quantizeInput(x, &job.q, &job.scale);
        matmul.parallelFor(pool, matmul.panels(self.out, ROW_CHUNK), &job, Job.run);
    }
};

const Job = struct {
    w: Linear,
    x: []const f32,
    y: []f32,
    q: [MAX_IN]i16 align(32) = undefined,
    scale: [MAX_IN / Q8_BLOCK]f32 = undefined,

    fn run(c: *const Job, chunk: usize) void {
        const in = c.w.in;
        const r0 = chunk * ROW_CHUNK;
        const r1 = @min(r0 + ROW_CHUNK, c.w.out);
        switch (c.w.data) {
            .bf16 => |w| for (r0..r1) |r| {
                c.y[r] = k.dotBf16Row(w.ptr + r * in, c.x.ptr, in);
            },
            .q8 => |w| for (r0..r1) |r| {
                c.y[r] = dotQ8(w.code.ptr + r * in, w.scale.ptr + r * (in / Q8_BLOCK), &c.q, &c.scale, in / Q8_BLOCK);
            },
        }
    }
};

/// 入力は 16 bit にする。8 bit だと、大きな要素と同じ区画に入った残りの要素が粗くなり、ロジットのずれが重みの丸めより大きくなる。
fn quantizeInput(x: []const f32, q: []i16, scale: []f32) void {
    const V = @Vector(Q8_BLOCK, f32);
    for (0..x.len / Q8_BLOCK) |b| {
        const v: V = x[b * Q8_BLOCK ..][0..Q8_BLOCK].*;
        const peak = @reduce(.Max, @abs(v));
        scale[b] = peak / 32767.0;
        const inv = if (peak > 0.0) 32767.0 / peak else 0.0;
        const y = @min(@max(@round(v * @as(V, @splat(inv))), @as(V, @splat(-32767.0))), @as(V, @splat(32767.0)));
        q[b * Q8_BLOCK ..][0..Q8_BLOCK].* = @as(@Vector(Q8_BLOCK, i16), @intFromFloat(y));
    }
}

/// 1区画を -127..127 に丸める。scale を掛けると元に戻る。
pub fn quantizeBlock(x: *align(4) const [Q8_BLOCK]f32, scale: *align(1) f32) @Vector(Q8_BLOCK, i8) {
    const V = @Vector(Q8_BLOCK, f32);
    const v: V = x.*;
    const peak = @reduce(.Max, @abs(v));
    scale.* = peak / 127.0;
    if (peak == 0.0) return @splat(0);
    const y = @round(v * @as(V, @splat(127.0 / peak)));
    return @intFromFloat(@min(@max(y, @as(V, @splat(-127.0))), @as(V, @splat(127.0))));
}

fn dotQ8(w: [*]const u8, ws: [*]align(1) const f32, q: [*]const i16, xs: [*]const f32, blocks: usize) f32 {
    var acc: V8 = @splat(0.0);
    for (0..blocks) |b| {
        const at = b * Q8_BLOCK;
        // 1つの i32 に積が8個入る。127 * 32767 * 8 は溢れない。
        const sum = (pairs(w + at, q + at) + pairs(w + at + 16, q + at + 16)) + (pairs(w + at + 32, q + at + 32) + pairs(w + at + 48, q + at + 48));
        acc = @mulAdd(V8, @floatFromInt(sum), @splat(ws[b] * xs[b]), acc);
    }
    return @reduce(.Add, acc);
}

/// 16組の i8 と i16 の積を、2組ずつ足した i32 x 8。
inline fn pairs(w: [*]const u8, q: [*]const i16) @Vector(8, i32) {
    return asm (
        \\vpmovsxbw (%[w]), %[out]
        \\vpmaddwd (%[q]), %[out], %[out]
        : [out] "=x" (-> @Vector(8, i32)),
        : [w] "r" (w),
          [q] "r" (q),
        : .{ .memory = true });
}

test "量子化した行列の積は bf16 の積に近い" {
    const gpa = std.testing.allocator;
    const q = @import("quantize.zig");
    var pool: ThreadPool = undefined;
    try pool.init(4);
    defer pool.deinit();
    var prng = std.Random.DefaultPrng.init(3);
    const rand = prng.random();
    const out = 132;
    const in = 640;
    const w = try gpa.alloc(u16, out * in);
    defer gpa.free(w);
    for (w) |*v| v.* = k.f32ToBf16(rand.floatNorm(f32) * 0.02);
    var x: [in]f32 = undefined;
    for (&x) |*v| v.* = rand.floatNorm(f32);
    var want: [out]f32 = undefined;
    var got: [out]f32 = undefined;
    (Linear{ .out = out, .in = in, .data = .{ .bf16 = w } }).apply(&pool, &want, &x);
    const data = try q.quantize(gpa, &pool, w, out, in);
    defer data.deinit(gpa);
    data.linear().apply(&pool, &got, &x);
    var signal: f64 = 0;
    var noise: f64 = 0;
    for (want, got) |a, b| {
        signal += a * a;
        noise += (a - b) * (a - b);
    }
    try std.testing.expect(10.0 * std.math.log10(signal / noise) > 42.0);
}
