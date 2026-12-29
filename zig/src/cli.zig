//! 構造体のフィールド名をそのまま `--名前` として読む引数解析。`_` は `-` と書く。
const std = @import("std");

pub fn parse(comptime T: type, args: []const [*:0]const u8) !T {
    var out: T = .{};
    var i: usize = 0;
    outer: while (i < args.len) : (i += 1) {
        const arg = std.mem.span(args[i]);
        const info = @typeInfo(T).@"struct";
        inline for (info.field_names, info.field_types) |name, F| {
            if (std.mem.eql(u8, arg, comptime flag(name))) {
                if (F == bool) {
                    @field(out, name) = true;
                } else {
                    i += 1;
                    if (i >= args.len) {
                        std.debug.print("{s} に値がない\n", .{arg});
                        return error.InvalidArgs;
                    }
                    @field(out, name) = value(F, args[i]) catch {
                        std.debug.print("{s} の値を読めない: {s}\n", .{ arg, args[i] });
                        return error.InvalidArgs;
                    };
                }
                continue :outer;
            }
        }
        std.debug.print("知らない引数: {s}\n", .{arg});
        return error.InvalidArgs;
    }
    return out;
}

fn flag(comptime name: []const u8) []const u8 {
    comptime {
        var buf: [name.len]u8 = undefined;
        for (name, 0..) |c, i| buf[i] = if (c == '_') '-' else c;
        const done = buf;
        return "--" ++ done;
    }
}

fn value(comptime T: type, raw: [*:0]const u8) !T {
    const text = std.mem.span(raw);
    switch (@typeInfo(T)) {
        .optional => |o| return try value(o.child, raw),
        .int => return std.fmt.parseInt(T, text, 10),
        .float => return std.fmt.parseFloat(T, text),
        .@"enum" => return std.meta.stringToEnum(T, text) orelse error.InvalidArgs,
        .array => |a| { // コンマ区切り。数が違えば誤り
            var out: T = undefined;
            var it = std.mem.splitScalar(u8, text, ',');
            for (&out) |*o| o.* = try std.fmt.parseFloat(a.child, it.next() orelse return error.InvalidArgs);
            if (it.next() != null) return error.InvalidArgs;
            return out;
        },
        else => return raw, // [:0]const u8 と同じ並びの C 文字列
    }
}

test "parse は型ごとに読み、知らない引数を拒む" {
    const Opts = struct { max_frames: ?usize = null, temp: f32 = 0.5, pauses: bool = false, cb_temp: ?[2]f32 = null, text: ?[*:0]const u8 = null, device: enum { cpu, gpu } = .cpu };
    const got = try parse(Opts, &.{ "--max-frames", "12", "--pauses", "--cb-temp", "0.8,0.4", "--text", "やあ", "--device", "gpu" });
    try std.testing.expectEqual(@as(?usize, 12), got.max_frames);
    try std.testing.expectEqual(@as(f32, 0.5), got.temp);
    try std.testing.expect(got.pauses);
    try std.testing.expectEqual([2]f32{ 0.8, 0.4 }, got.cb_temp.?);
    try std.testing.expectEqual(.gpu, got.device);
    try std.testing.expectError(error.InvalidArgs, parse(Opts, &.{ "--device", "tpu" }));
    try std.testing.expectEqualStrings("やあ", std.mem.span(got.text.?));
}
