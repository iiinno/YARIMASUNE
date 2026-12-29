//! AVX2 幅(8要素)の初等関数。`@exp` をベクトルに使うと1要素ずつの呼び出しに落ちるため、多項式で持つ。
const std = @import("std");

pub const V8 = @Vector(8, f32);
const I8 = @Vector(8, i32);

pub inline fn splat(x: f32) V8 {
    return @splat(x);
}

/// 相対誤差 2e-7 程度。範囲外は f32 の正規化数の端に張り付く。
pub inline fn exp(x_in: V8) V8 {
    const x = @min(@max(x_in, splat(-87.0)), splat(88.0));
    const n = @floor(@mulAdd(V8, x, splat(1.44269504088896341), splat(0.5)));
    const r = @mulAdd(V8, n, splat(2.12194440e-4), @mulAdd(V8, n, splat(-0.693359375), x));
    var p = splat(1.9875691500e-4);
    p = @mulAdd(V8, p, r, splat(1.3981999507e-3));
    p = @mulAdd(V8, p, r, splat(8.3334519073e-3));
    p = @mulAdd(V8, p, r, splat(4.1665795894e-2));
    p = @mulAdd(V8, p, r, splat(1.6666665459e-1));
    p = @mulAdd(V8, p, r, splat(5.0000001201e-1));
    p = @mulAdd(V8, p, r * r, r + splat(1.0));
    const biased = @as(I8, @intFromFloat(n)) + @as(I8, @splat(127));
    const scale: V8 = @bitCast(biased << @as(@Vector(8, u5), @splat(23)));
    return p * scale;
}

pub inline fn silu(x: V8) V8 {
    return x / (splat(1.0) + exp(-x));
}

/// 内積。`@reduce(.Add)` を毎回使う素朴な繰り返しは逐次加算になるので、4本に分けて足す。
pub fn dot(a: []const f32, b: []align(1) const f32) f32 {
    std.debug.assert(a.len == b.len);
    var acc: [4]V8 = @splat(splat(0.0));
    var i: usize = 0;
    while (i + 32 <= a.len) : (i += 32) {
        inline for (&acc, 0..) |*s, j| s.* = @mulAdd(V8, a[i + 8 * j ..][0..8].*, b[i + 8 * j ..][0..8].*, s.*);
    }
    while (i + 8 <= a.len) : (i += 8) acc[0] = @mulAdd(V8, a[i..][0..8].*, b[i..][0..8].*, acc[0]);
    var sum = @reduce(.Add, (acc[0] + acc[1]) + (acc[2] + acc[3]));
    while (i < a.len) : (i += 1) sum += a[i] * b[i];
    return sum;
}

/// y += x * s
pub fn addScaled(y: []f32, x: []const f32, s: f32) void {
    for (y, x) |*o, v| o.* = @mulAdd(f32, v, s, o.*);
}

/// 誤差関数を使う GELU(`F.gelu` の既定)。erf は Abramowitz-Stegun 7.1.26、絶対誤差 1.5e-7。
pub inline fn gelu(x: V8) V8 {
    const z = @abs(x) * splat(std.math.sqrt1_2);
    const t = splat(1.0) / @mulAdd(V8, z, splat(0.3275911), splat(1.0));
    var p = splat(1.061405429);
    p = @mulAdd(V8, p, t, splat(-1.453152027));
    p = @mulAdd(V8, p, t, splat(1.421413741));
    p = @mulAdd(V8, p, t, splat(-0.284496736));
    p = @mulAdd(V8, p, t, splat(0.254829592));
    const tail = p * t * exp(-z * z) * splat(0.5); // 1 - Phi(|x|)
    const phi = @select(f32, x >= splat(0.0), splat(1.0) - tail, tail);
    return x * phi;
}

test "dot は端数のある長さでも一致する" {
    var a: [77]f32 = undefined;
    for (&a, 0..) |*v, i| v.* = @floatFromInt(i % 9);
    for ([_]usize{ 0, 5, 8, 40, 77 }) |n| {
        var want: f32 = 0.0;
        for (a[0..n]) |v| want += v * v;
        try std.testing.expectEqual(want, dot(a[0..n], a[0..n]));
    }
}

test "exp, silu, gelu は倍精度の基準と一致する" {
    var x: f32 = -30.0;
    while (x < 30.0) : (x += 0.0137) {
        const d: f64 = x;
        const e = exp(splat(x))[3];
        try std.testing.expectApproxEqRel(@exp(d), @as(f64, e), 4e-7);
        try std.testing.expectApproxEqAbs(d / (1.0 + @exp(-d)), @as(f64, silu(splat(x))[0]), 4e-6);
    }
    // scipy.stats.norm.cdf(x) * x
    const cases = [_][2]f64{ .{ -3.0, -0.004049694095 }, .{ -1.0, -0.158655253931 }, .{ -0.25, -0.100323418092 }, .{ 0.0, 0.0 }, .{ 0.5, 0.345731230631 }, .{ 2.0, 1.954499736104 }, .{ 8.0, 8.0 } };
    for (cases) |c| try std.testing.expectApproxEqAbs(c[1], @as(f64, gelu(splat(@floatCast(c[0])))[5]), 1e-6);
}
