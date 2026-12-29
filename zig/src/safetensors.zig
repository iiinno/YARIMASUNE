const std = @import("std");
const linux = std.os.linux;

pub const DType = enum {
    f32,
    bf16,
    f16,
    f8_e4m3,
    i64,
    i32,
    u8,
    i8,
    bool_,

    pub fn fromStr(s: []const u8) !DType {
        if (std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        if (std.mem.eql(u8, s, "F16")) return .f16;
        if (std.mem.eql(u8, s, "F8_E4M3")) return .f8_e4m3;
        if (std.mem.eql(u8, s, "I64")) return .i64;
        if (std.mem.eql(u8, s, "I32")) return .i32;
        if (std.mem.eql(u8, s, "U8")) return .u8;
        if (std.mem.eql(u8, s, "I8")) return .i8;
        if (std.mem.eql(u8, s, "BOOL")) return .bool_;
        return error.UnsupportedDType;
    }

    pub fn elemSize(self: DType) usize {
        return switch (self) {
            .f32, .i32 => 4,
            .bf16, .f16 => 2,
            .f8_e4m3, .u8, .i8, .bool_ => 1,
            .i64 => 8,
        };
    }
};

pub const TensorInfo = struct {
    dtype: DType,
    shape: [4]usize = .{ 0, 0, 0, 0 },
    ndim: usize = 0,
    begin: usize,
    end: usize,

    pub fn byteLen(self: TensorInfo) usize {
        return self.end - self.begin;
    }

    pub fn numel(self: TensorInfo) usize {
        var n: usize = 1;
        for (0..self.ndim) |i| n *= self.shape[i];
        return n;
    }
};

pub const SafeTensors = struct {
    alloc: std.mem.Allocator,
    mapped: []align(std.heap.page_size_min) const u8,
    data_start: usize,
    tensors: std.StringHashMap(TensorInfo),

    pub fn open(alloc: std.mem.Allocator, path_z: [*:0]const u8) !SafeTensors {
        const fd_rc = linux.open(path_z, .{ .ACCMODE = .RDONLY }, 0);
        if (@as(isize, @bitCast(fd_rc)) < 0) return error.OpenFailed;
        const fd: linux.fd_t = @intCast(fd_rc);
        defer _ = linux.close(fd);

        const end_rc: isize = @bitCast(linux.lseek(fd, 0, linux.SEEK.END));
        if (end_rc < 0) return error.StatFailed;
        const file_size: usize = @intCast(end_rc);
        if (file_size < 8) return error.InvalidSafeTensors;

        const map_rc = linux.mmap(null, file_size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
        if (@as(isize, @bitCast(map_rc)) < 0) return error.MmapFailed;
        const ptr: [*]align(std.heap.page_size_min) const u8 = @ptrFromInt(map_rc);
        const mapped = ptr[0..file_size];
        errdefer _ = linux.munmap(@constCast(mapped.ptr), mapped.len);

        const header_len: usize = @intCast(std.mem.readInt(u64, mapped[0..8], .little));
        if (8 + header_len > file_size) return error.InvalidHeaderLength;
        const data_start = 8 + header_len;
        const header_json = mapped[8..data_start];

        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, header_json, .{});
        defer parsed.deinit();

        if (parsed.value != .object) return error.InvalidHeaderJson;

        var tensors = std.StringHashMap(TensorInfo).init(alloc);
        errdefer {
            var it = tensors.keyIterator();
            while (it.next()) |k| alloc.free(k.*);
            tensors.deinit();
        }

        var it = parsed.value.object.iterator();
        while (it.next()) |entry| {
            const name = entry.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) continue;
            if (entry.value_ptr.* != .object) continue;
            const obj = entry.value_ptr.object;

            const dtype_val = obj.get("dtype") orelse return error.MissingDType;
            const shape_val = obj.get("shape") orelse return error.MissingShape;
            const off_val = obj.get("data_offsets") orelse return error.MissingOffsets;

            if (dtype_val != .string or shape_val != .array or off_val != .array) {
                return error.InvalidTensorEntry;
            }
            if (off_val.array.items.len != 2) return error.InvalidOffsets;

            var ti = TensorInfo{
                .dtype = try DType.fromStr(dtype_val.string),
                .ndim = shape_val.array.items.len,
                .begin = @intCast(off_val.array.items[0].integer),
                .end = @intCast(off_val.array.items[1].integer),
            };
            if (ti.ndim > 4) return error.RankTooHigh;
            for (shape_val.array.items, 0..) |dim, idx| {
                ti.shape[idx] = @intCast(dim.integer);
            }
            if (data_start + ti.end > file_size or ti.end < ti.begin) {
                return error.OutOfBoundsOffset;
            }

            const owned_name = try alloc.dupe(u8, name);
            try tensors.put(owned_name, ti);
        }

        return .{
            .alloc = alloc,
            .mapped = mapped,
            .data_start = data_start,
            .tensors = tensors,
        };
    }

    pub fn close(self: *SafeTensors) void {
        var it = self.tensors.keyIterator();
        while (it.next()) |k| self.alloc.free(k.*);
        self.tensors.deinit();
        _ = linux.munmap(@constCast(self.mapped.ptr), self.mapped.len);
    }

    /// `__metadata__` の値の複製。
    pub fn metadata(self: *const SafeTensors, alloc: std.mem.Allocator, key: []const u8) ![]u8 {
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, self.mapped[8..self.data_start], .{});
        defer parsed.deinit();
        const meta = parsed.value.object.get("__metadata__") orelse return error.MetadataNotFound;
        const value = meta.object.get(key) orelse return error.MetadataNotFound;
        return alloc.dupe(u8, value.string);
    }

    pub fn info(self: *const SafeTensors, name: []const u8) !TensorInfo {
        return self.tensors.get(name) orelse error.TensorNotFound;
    }

    pub fn bytes(self: *const SafeTensors, name: []const u8) ![]const u8 {
        const ti = try self.info(name);
        return self.mapped[self.data_start + ti.begin .. self.data_start + ti.end];
    }

    pub fn sliceU16(self: *const SafeTensors, name: []const u8) ![]align(1) const u16 {
        const b = try self.bytes(name);
        return std.mem.bytesAsSlice(u16, b);
    }

    pub fn sliceF32(self: *const SafeTensors, name: []const u8) ![]align(1) const f32 {
        const b = try self.bytes(name);
        return std.mem.bytesAsSlice(f32, b);
    }
};

test "safetensors zero-copy mmap roundtrip" {
    const alloc = std.testing.allocator;
    const tmp_path: [:0]const u8 = "/tmp/yarimasune_zig_st_test.safetensors";

    // Write a minimal valid safetensors file with 2 tensors: f32[4] and u8[8]
    const header =
        \\{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"b":{"dtype":"U8","shape":[2,4],"data_offsets":[16,24]}}
    ;
    var buf: [8 + header.len + 24]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], header.len, .little);
    @memcpy(buf[8 .. 8 + header.len], header);
    const a_vals = [_]f32{ 1.5, -2.0, 3.25, 0.5 };
    @memcpy(buf[8 + header.len .. 8 + header.len + 16], std.mem.asBytes(&a_vals));
    const b_vals = [_]u8{ 10, 20, 30, 40, 50, 60, 70, 80 };
    @memcpy(buf[8 + header.len + 16 .. 8 + header.len + 24], &b_vals);

    const fd_rc = linux.open(tmp_path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, 0o644);
    try std.testing.expect(@as(isize, @bitCast(fd_rc)) >= 0);
    const fd: linux.fd_t = @intCast(fd_rc);
    _ = linux.write(fd, &buf, buf.len);
    _ = linux.close(fd);
    defer _ = linux.unlink(tmp_path);

    var st = try SafeTensors.open(alloc, tmp_path);
    defer st.close();

    const a_info = try st.info("a");
    try std.testing.expectEqual(DType.f32, a_info.dtype);
    try std.testing.expectEqual(@as(usize, 1), a_info.ndim);
    try std.testing.expectEqual(@as(usize, 4), a_info.shape[0]);

    const a_slice = try st.sliceF32("a");
    try std.testing.expectApproxEqAbs(@as(f32, -2.0), a_slice[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 3.25), a_slice[2], 1e-6);

    const b_slice = try st.bytes("b");
    try std.testing.expectEqualSlices(u8, &b_vals, b_slice);
}
