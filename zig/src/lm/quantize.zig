//! bf16 の密な重みを 8 bit に落とし、`Linear.bind` が読む safetensors に書く。
const std = @import("std");
const linux = std.os.linux;
const k = @import("kernels.zig");
const linear = @import("linear.zig");
const matmul = @import("../math/matmul.zig");
const st_mod = @import("../safetensors.zig");

const Q8_BLOCK = linear.Q8_BLOCK;
const ThreadPool = k.ThreadPool;

pub const Quantized = struct {
    out: usize,
    in: usize,
    code: []u8,
    scale: []f32,

    pub fn deinit(self: Quantized, gpa: std.mem.Allocator) void {
        gpa.free(self.code);
        gpa.free(self.scale);
    }

    pub fn linear(self: Quantized) @import("linear.zig").Linear {
        return .{ .out = self.out, .in = self.in, .data = .{ .q8 = .{ .code = self.code, .scale = self.scale } } };
    }
};

pub fn quantize(gpa: std.mem.Allocator, pool: *ThreadPool, w: []align(1) const u16, out: usize, in: usize) !Quantized {
    std.debug.assert(w.len == out * in and in % Q8_BLOCK == 0);
    const code = try gpa.alloc(u8, w.len);
    errdefer gpa.free(code);
    const result = Quantized{ .out = out, .in = in, .code = code, .scale = try gpa.alloc(f32, w.len / Q8_BLOCK) };
    const Ctx = struct { w: []align(1) const u16, q: Quantized };
    const ctx = Ctx{ .w = w, .q = result };
    matmul.parallelFor(pool, out, &ctx, struct {
        fn row(c: *const Ctx, r: usize) void {
            const blocks = c.q.in / Q8_BLOCK;
            for (r * blocks..(r + 1) * blocks) |b| {
                var x: [Q8_BLOCK]f32 = undefined;
                for (&x, c.w[b * Q8_BLOCK ..][0..Q8_BLOCK]) |*o, v| o.* = k.bf16ToF32(v);
                const codes: [Q8_BLOCK]i8 = linear.quantizeBlock(&x, &c.q.scale[b]);
                @memcpy(c.q.code[b * Q8_BLOCK ..][0..Q8_BLOCK], std.mem.asBytes(&codes));
            }
        }
    }.row);
    return result;
}

/// 出力する1テンソル。
const Entry = struct { name: []const u8, dtype: []const u8, shape: []const usize, bytes: []const u8 };

/// `src` の行列を 8 bit で書き直す。量子化しないものは、使わない `head.text` を除いてそのまま写す。
pub fn convert(arena: std.mem.Allocator, gpa: std.mem.Allocator, pool: *ThreadPool, src: *const st_mod.SafeTensors, out_path: [*:0]const u8) !void {
    var entries: std.ArrayList(Entry) = .empty;
    var it = src.tensors.iterator();
    while (it.next()) |e| {
        const name = e.key_ptr.*;
        const info = e.value_ptr.*;
        if (std.mem.eql(u8, name, "head.text")) continue;
        const bytes = try src.bytes(name);
        if (info.dtype != .bf16 or std.mem.startsWith(u8, name, "emb.")) {
            const dtype = switch (info.dtype) {
                .f32 => "F32",
                .bf16 => "BF16",
                else => return error.UnsupportedDType,
            };
            try entries.append(arena, .{ .name = name, .dtype = dtype, .shape = try arena.dupe(usize, info.shape[0..info.ndim]), .bytes = bytes });
            continue;
        }
        const out = info.shape[0];
        const in = info.shape[1];
        const q = try quantize(gpa, pool, std.mem.bytesAsSlice(u16, bytes), out, in);
        try entries.append(arena, .{ .name = try std.fmt.allocPrint(arena, "{s}.q8", .{name}), .dtype = "I8", .shape = try arena.dupe(usize, &.{ out, in }), .bytes = q.code });
        try entries.append(arena, .{ .name = try std.fmt.allocPrint(arena, "{s}.q8_scale", .{name}), .dtype = "F32", .shape = try arena.dupe(usize, &.{ out, in / Q8_BLOCK }), .bytes = std.mem.sliceAsBytes(q.scale) });
    }
    try writeSafeTensors(arena, out_path, entries.items);
}

fn writeSafeTensors(arena: std.mem.Allocator, path: [*:0]const u8, entries: []const Entry) !void {
    var header: std.ArrayList(u8) = .empty;
    try header.append(arena, '{');
    var at: usize = 0;
    for (entries, 0..) |e, i| {
        if (i > 0) try header.append(arena, ',');
        try header.print(arena, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ e.name, e.dtype });
        for (e.shape, 0..) |s, j| try header.print(arena, "{s}{d}", .{ if (j > 0) "," else "", s });
        try header.print(arena, "],\"data_offsets\":[{d},{d}]}}", .{ at, at + e.bytes.len });
        at += e.bytes.len;
    }
    try header.append(arena, '}');
    while (header.items.len % 8 != 0) try header.append(arena, ' ');

    const tmp = try std.fmt.allocPrintSentinel(arena, "{s}.tmp", .{path}, 0);
    const rc: isize = @bitCast(linux.open(tmp, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, 0o644));
    if (rc < 0) return error.OpenFailed;
    const fd: i32 = @intCast(rc);
    errdefer _ = linux.unlink(tmp);
    {
        defer _ = linux.close(fd);
        const len: u64 = header.items.len;
        try writeAll(fd, std.mem.asBytes(&len));
        try writeAll(fd, header.items);
        for (entries) |e| try writeAll(fd, e.bytes);
    }
    if (@as(isize, @bitCast(linux.rename(tmp, path))) < 0) return error.RenameFailed;
}

fn writeAll(fd: i32, bytes: []const u8) !void {
    var off: usize = 0;
    while (off < bytes.len) {
        const n: isize = @bitCast(linux.write(fd, bytes.ptr + off, bytes.len - off));
        if (n <= 0) return error.WriteFailed;
        off += @intCast(n);
    }
}
