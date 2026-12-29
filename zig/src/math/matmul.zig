//! 何フレームも同時に掛ける行列積。1フレームずつの `linear.Linear.apply` と違い、重みを読む量がフレーム数に比例しない。
const std = @import("std");
const pool_mod = @import("../pool.zig");
const V8 = @import("vmath.zig").V8;

const ThreadPool = pool_mod.ThreadPool;

/// 重み。bf16 は safetensors の値をそのまま読む。
pub const Weight = union(enum) {
    bf16: []align(1) const u16,
    f32: []align(1) const f32,

    pub fn len(self: Weight) usize {
        return switch (self) {
            inline else => |s| s.len,
        };
    }

    pub fn at(self: Weight, i: usize) f32 {
        return switch (self) {
            .bf16 => |s| @bitCast(@as(u32, s[i]) << 16),
            .f32 => |s| s[i],
        };
    }

    /// f32 に広げた複製。正規化の係数のような小さな重みに使う。
    pub fn widen(self: Weight, alloc: std.mem.Allocator) ![]f32 {
        const out = try alloc.alloc(f32, self.len());
        for (out, 0..) |*o, i| o.* = self.at(i);
        return out;
    }
};

// x は FR フレームずつ、重みは NR 行ずつ束ね直してから掛ける。元の並びのままだと、フレームの間隔が 4096 の倍数になる
// 次元(3072, 5120)で L1 の同じ場所を取り合い、速さが半分以下になる。
pub const FR = 6;
pub const NR = 16;
const DEPTH = 256; // 重みの束 256 x 16 x 4 = 16 KiB が L1 に載る
const ROW_CHUNK = 3 * NR;
const FRAME_TILE = 40 * FR; // 束ねた x の1区画 (240 x 256 x 4 = 240 KiB) が L2 に載る

pub fn panels(n: usize, width: usize) usize {
    return (n + width - 1) / width;
}

/// x[frames][stride] の先頭 `depth` 列を、束 [panels][depth][FR] に並べ替える。端数は 0 で埋める。
pub fn packPanel(dst: []f32, x: []const f32, stride: usize, frames: usize, depth: usize) void {
    std.debug.assert(frames <= FR and dst.len == depth * FR);
    if (frames < FR) @memset(dst, 0.0);
    for (0..frames) |f| {
        const row = x[f * stride ..][0..depth];
        for (row, 0..) |v, k| dst[k * FR + f] = v;
    }
}

/// out[f][r] += sum_k x[k][f] * w[k][r]。x は束1つ、w は [depth][NR]。
pub fn kernel(depth: usize, x: [*]align(4) const f32, w: [*]align(32) const f32, out: *align(32) [FR][NR]f32) void {
    comptime var body: []const u8 = "vmovaps (%[w]), %%ymm12\nvmovaps 32(%[w]), %%ymm13\n";
    comptime var load: []const u8 = "";
    comptime var store: []const u8 = "";
    comptime for (0..FR) |f| {
        body = body ++ std.fmt.comptimePrint(
            "vbroadcastss {d}(%[x]), %%ymm14\nvfmadd231ps %%ymm12, %%ymm14, %%ymm{d}\nvfmadd231ps %%ymm13, %%ymm14, %%ymm{d}\n",
            .{ f * 4, 2 * f, 2 * f + 1 },
        );
        for (0..2) |h| {
            load = load ++ std.fmt.comptimePrint("vmovaps {d}(%[out]), %%ymm{d}\n", .{ (f * 2 + h) * 32, f * 2 + h });
            store = store ++ std.fmt.comptimePrint("vmovaps %%ymm{d}, {d}(%[out])\n", .{ f * 2 + h, (f * 2 + h) * 32 });
        }
    };
    if (depth == 0) return;
    var xp = x;
    var wp = w;
    var left = depth;
    asm volatile (load ++ "1:\n" ++ body ++ std.fmt.comptimePrint("add ${d}, %[x]\nadd ${d}, %[w]\ndec %[left]\njnz 1b\n", .{ FR * 4, NR * 4 }) ++ store
        : [x] "+r" (xp),
          [w] "+r" (wp),
          [left] "+r" (left),
        : [out] "r" (out),
        : .{ .ymm0 = true, .ymm1 = true, .ymm2 = true, .ymm3 = true, .ymm4 = true, .ymm5 = true, .ymm6 = true, .ymm7 = true, .ymm8 = true, .ymm9 = true, .ymm10 = true, .ymm11 = true, .ymm12 = true, .ymm13 = true, .ymm14 = true, .memory = true, .cc = true });
}

/// 束1つ分の積を y[frames][y_stride] の左端 `rows` 列へ足す。
pub fn addProduct(depth: usize, x: [*]align(4) const f32, w: [*]align(32) const f32, y: [*]f32, y_stride: usize, frames: usize, n_rows: usize) void {
    var out: [FR][NR]f32 align(32) = @splat(@splat(0.0));
    kernel(depth, x, w, &out);
    for (0..frames) |f| for (y[f * y_stride ..][0..n_rows], out[f][0..n_rows]) |*o, v| {
        o.* += v;
    };
}

/// 原子的な番号札で `n` 個の仕事を配る。混んだコアがあっても全体が待たされにくい。
pub fn parallelFor(pool: *ThreadPool, n: usize, ctx: anytype, comptime body: fn (@TypeOf(ctx), usize) void) void {
    const Shared = struct { next: std.atomic.Value(usize), n: usize, ctx: @TypeOf(ctx) };
    var shared = Shared{ .next = .init(0), .n = n, .ctx = ctx };
    pool.run(&shared, struct {
        fn work(s: *Shared, _: usize, _: usize) void {
            while (true) {
                const i = s.next.fetchAdd(1, .monotonic);
                if (i >= s.n) return;
                body(s.ctx, i);
            }
        }
    }.work);
}

/// y[frames, out] = x[frames, in] * w[out, in]^T + bias
pub fn matmul(
    gpa: std.mem.Allocator,
    pool: *ThreadPool,
    y: []f32,
    x: []const f32,
    w: Weight,
    bias: ?[]const f32,
    in_dim: usize,
    out_dim: usize,
) !void {
    const frames = x.len / in_dim;
    std.debug.assert(x.len == frames * in_dim and y.len == frames * out_dim and w.len() == in_dim * out_dim);
    const tile = @min(FRAME_TILE, panels(frames, FR) * FR);
    const bundle = try gpa.alignedAlloc(f32, .@"32", tile * in_dim);
    defer gpa.free(bundle);
    var t0: usize = 0;
    while (t0 < frames) : (t0 += tile) {
        const n = @min(tile, frames - t0);
        const job = Job{ .y = y[t0 * out_dim ..][0 .. n * out_dim], .x = x[t0 * in_dim ..][0 .. n * in_dim], .w = w, .bias = bias, .in = in_dim, .out = out_dim, .frames = n, .bundle = bundle };
        parallelFor(pool, panels(n, FR), &job, Job.pack);
        parallelFor(pool, panels(out_dim, ROW_CHUNK), &job, Job.multiply);
    }
}

const Job = struct {
    y: []f32,
    x: []const f32,
    w: Weight,
    bias: ?[]const f32,
    in: usize,
    out: usize,
    frames: usize,
    bundle: []align(32) f32, // [束][in][FR]

    fn pack(c: *const Job, p: usize) void {
        const size = c.in * FR;
        packPanel(c.bundle[p * size ..][0..size], c.x[p * FR * c.in ..], c.in, @min(FR, c.frames - p * FR), c.in);
    }

    fn multiply(c: *const Job, chunk: usize) void {
        const r0 = chunk * ROW_CHUNK;
        const r1 = @min(r0 + ROW_CHUNK, c.out);
        for (0..c.frames) |t| {
            const part = c.y[t * c.out + r0 .. t * c.out + r1];
            if (c.bias) |b| @memcpy(part, b[r0..r1]) else @memset(part, 0.0);
        }
        var rows: [DEPTH * NR]f32 align(32) = undefined;
        var k0: usize = 0;
        while (k0 < c.in) : (k0 += DEPTH) {
            const depth = @min(DEPTH, c.in - k0);
            var r = r0;
            while (r < r1) : (r += NR) {
                const n_rows = @min(NR, r1 - r);
                switch (c.w) {
                    inline else => |s| packRows(std.meta.Child(@TypeOf(s)), &rows, s.ptr + r * c.in + k0, c.in, n_rows, depth),
                }
                for (0..panels(c.frames, FR)) |p| {
                    const t = p * FR;
                    addProduct(depth, c.bundle.ptr + (p * c.in + k0) * FR, &rows, c.y.ptr + t * c.out + r, c.out, @min(FR, c.frames - t), n_rows);
                }
            }
        }
    }
};

/// 重み `n_rows` 行を f32 に広げて [depth][NR] に転置する。8行 x 8列ずつ。
fn packRows(comptime T: type, dst: *align(32) [DEPTH * NR]f32, w: [*]align(1) const T, stride: usize, n_rows: usize, depth: usize) void {
    var k: usize = 0;
    if (n_rows == NR) while (k + 8 <= depth) : (k += 8) {
        inline for (0..NR / 8) |half| {
            var m: [8]V8 = undefined;
            inline for (0..8) |i| m[i] = load8(T, w + (half * 8 + i) * stride + k);
            const t = transpose8(m);
            inline for (0..8) |i| dst[(k + i) * NR + half * 8 ..][0..8].* = t[i];
        }
    };
    while (k < depth) : (k += 1) {
        for (0..NR) |i| dst[k * NR + i] = if (i < n_rows) scalar(T, w[i * stride + k]) else 0.0;
    }
}

inline fn load8(comptime T: type, p: [*]align(1) const T) V8 {
    if (T == f32) return @as(*align(1) const [8]f32, @ptrCast(p)).*;
    const b: @Vector(8, u16) = @as(*align(1) const [8]u16, @ptrCast(p)).*;
    return @bitCast(@as(@Vector(8, u32), b) << @splat(16));
}

inline fn scalar(comptime T: type, v: T) f32 {
    return if (T == f32) v else @bitCast(@as(u32, v) << 16);
}

pub inline fn transpose8(m: [8]V8) [8]V8 {
    const lo = [8]i32{ 0, -1, 1, -2, 4, -5, 5, -6 };
    const hi = [8]i32{ 2, -3, 3, -4, 6, -7, 7, -8 };
    const pair_lo = [8]i32{ 0, 1, -1, -2, 4, 5, -5, -6 };
    const pair_hi = [8]i32{ 2, 3, -3, -4, 6, 7, -7, -8 };
    var a: [8]V8 = undefined;
    inline for (0..4) |i| {
        a[2 * i] = @shuffle(f32, m[2 * i], m[2 * i + 1], lo);
        a[2 * i + 1] = @shuffle(f32, m[2 * i], m[2 * i + 1], hi);
    }
    var b: [8]V8 = undefined;
    inline for (0..2) |i| inline for (0..2) |j| {
        b[4 * i + 2 * j] = @shuffle(f32, a[4 * i + j], a[4 * i + j + 2], pair_lo);
        b[4 * i + 2 * j + 1] = @shuffle(f32, a[4 * i + j], a[4 * i + j + 2], pair_hi);
    };
    var out: [8]V8 = undefined;
    inline for (0..4) |i| {
        out[i] = @shuffle(f32, b[i], b[i + 4], [8]i32{ 0, 1, 2, 3, -1, -2, -3, -4 });
        out[i + 4] = @shuffle(f32, b[i], b[i + 4], [8]i32{ 4, 5, 6, 7, -5, -6, -7, -8 });
    }
    return out;
}

test "matmul は端数のある大きさでも素朴な計算と一致する" {
    const gpa = std.testing.allocator;
    var pool: ThreadPool = undefined;
    try pool.init(4);
    defer pool.deinit();
    var prng = std.Random.DefaultPrng.init(7);
    const rand = prng.random();
    for ([_][3]usize{ .{ 1, 8, 5 }, .{ 7, 26, 50 }, .{ 53, 40, 101 }, .{ 9, 1093, 50 }, .{ 250, 24, 32 } }) |s| {
        const x = try gpa.alloc(f32, s[0] * s[1]);
        defer gpa.free(x);
        const bits = try gpa.alloc(u16, s[1] * s[2]);
        defer gpa.free(bits);
        const bias = try gpa.alloc(f32, s[2]);
        defer gpa.free(bias);
        const y = try gpa.alloc(f32, s[0] * s[2]);
        defer gpa.free(y);
        for (x) |*v| v.* = rand.floatNorm(f32);
        for (bias) |*v| v.* = rand.floatNorm(f32);
        for (bits) |*v| v.* = @truncate(@as(u32, @bitCast(rand.floatNorm(f32))) >> 16);
        const w = Weight{ .bf16 = bits };
        try matmul(gpa, &pool, y, x, w, bias, s[1], s[2]);
        for (0..s[0]) |t| for (0..s[2]) |r| {
            var want: f64 = bias[r];
            for (0..s[1]) |i| want += @as(f64, w.at(r * s[1] + i)) * x[t * s[1] + i];
            try std.testing.expectApproxEqAbs(want, @as(f64, y[t * s[2] + r]), 1e-4);
        };
    }
}
