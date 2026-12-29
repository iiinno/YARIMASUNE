//! ファイルを丸ごと読み書きする。
const std = @import("std");
const linux = std.os.linux;

/// `max` より大きいファイルは読まない。返り値は呼び出し側が解放する。
pub fn read(alloc: std.mem.Allocator, path: [*:0]const u8, max: usize) ![]u8 {
    const rc: isize = @bitCast(linux.open(path, .{ .ACCMODE = .RDONLY }, 0));
    if (rc < 0) return error.OpenFailed;
    const fd: i32 = @intCast(rc);
    defer _ = linux.close(fd);
    const size: isize = @bitCast(linux.lseek(fd, 0, linux.SEEK.END));
    if (size < 0) return error.SeekFailed;
    if (size > max) return error.FileTooLarge;
    _ = linux.lseek(fd, 0, linux.SEEK.SET);
    const buf = try alloc.alloc(u8, @intCast(size));
    errdefer alloc.free(buf);
    var off: usize = 0;
    while (off < buf.len) {
        const n: isize = @bitCast(linux.read(fd, buf.ptr + off, buf.len - off));
        if (n <= 0) return error.ReadFailed;
        off += @intCast(n);
    }
    return buf;
}

pub fn write(path: [*:0]const u8, bytes: []const u8) !void {
    const fd_rc = linux.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, 0o644);
    if (@as(isize, @bitCast(fd_rc)) < 0) return error.OpenFailed;
    const fd: i32 = @intCast(fd_rc);
    defer _ = linux.close(fd);

    var off: usize = 0;
    while (off < bytes.len) {
        const w: isize = @bitCast(linux.write(fd, bytes.ptr + off, bytes.len - off));
        if (w <= 0) return error.WriteFailed;
        off += @intCast(w);
    }
}
