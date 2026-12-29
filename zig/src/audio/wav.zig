const std = @import("std");
const files = @import("../files.zig");
const linux = std.os.linux;

/// Write mono 16-bit PCM WAV (`samples` in [-1.0, 1.0], clamped cleanly).
pub fn writePcm16(
    alloc: std.mem.Allocator,
    path: [*:0]const u8,
    samples: []const f32,
    sample_rate: u32,
) !void {
    const data_bytes: u32 = @intCast(samples.len * 2);
    const riff_size: u32 = 36 + data_bytes;
    const total: usize = 44 + data_bytes;

    const buf = try alloc.alloc(u8, total);
    defer alloc.free(buf);

    @memcpy(buf[0..4], "RIFF");
    std.mem.writeInt(u32, buf[4..8], riff_size, .little);
    @memcpy(buf[8..12], "WAVE");
    @memcpy(buf[12..16], "fmt ");
    std.mem.writeInt(u32, buf[16..20], 16, .little); // PCM chunk size
    std.mem.writeInt(u16, buf[20..22], 1, .little); // audio format = PCM
    std.mem.writeInt(u16, buf[22..24], 1, .little); // mono
    std.mem.writeInt(u32, buf[24..28], sample_rate, .little);
    std.mem.writeInt(u32, buf[28..32], sample_rate * 2, .little); // byte rate
    std.mem.writeInt(u16, buf[32..34], 2, .little); // block align
    std.mem.writeInt(u16, buf[34..36], 16, .little); // bits per sample
    @memcpy(buf[36..40], "data");
    std.mem.writeInt(u32, buf[40..44], data_bytes, .little);

    for (samples, 0..) |s, i| {
        const clamped = std.math.clamp(s, -1.0, 1.0);
        const scaled = @round(clamped * 32767.0);
        const pcm: i16 = @intFromFloat(std.math.clamp(scaled, -32768.0, 32767.0));
        std.mem.writeInt(i16, buf[44 + i * 2 ..][0..2], pcm, .little);
    }

    try files.write(path, buf);
}

test "writePcm16 writes valid RIFF/WAVE header and samples" {
    const alloc = std.testing.allocator;
    const path = "/tmp/yarimasune_test_wav.wav";
    const samples = [_]f32{ 0.0, 0.5, -0.5, 1.0, -1.0 };
    try writePcm16(alloc, path, &samples, 44100);
    defer _ = linux.unlink(path);

    const fd_rc = linux.open(path, .{ .ACCMODE = .RDONLY }, 0);
    try std.testing.expect(@as(isize, @bitCast(fd_rc)) >= 0);
    const fd: i32 = @intCast(fd_rc);
    defer _ = linux.close(fd);

    var raw: [64]u8 = undefined;
    const n_rc = linux.read(fd, &raw, raw.len);
    const n: usize = @intCast(n_rc);
    try std.testing.expectEqual(@as(usize, 44 + 10), n);
    try std.testing.expectEqualStrings("RIFF", raw[0..4]);
    try std.testing.expectEqualStrings("WAVE", raw[8..12]);
    try std.testing.expectEqual(@as(u32, 44100), std.mem.readInt(u32, raw[24..28], .little));
    try std.testing.expectEqual(@as(i16, 0), std.mem.readInt(i16, raw[44..46], .little));
    try std.testing.expectEqual(@as(i16, 32767), std.mem.readInt(i16, raw[50..52], .little));
    try std.testing.expectEqual(@as(i16, -32767), std.mem.readInt(i16, raw[52..54], .little));
}
