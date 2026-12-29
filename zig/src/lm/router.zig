const std = @import("std");
const files = @import("../files.zig");

/// Per-layer router mass table `[n_layers, n_experts]` (row-major f64).
pub const RouterMass = struct {
    n_layers: usize,
    n_experts: usize,
    data: []f64,

    pub fn deinit(self: *RouterMass, alloc: std.mem.Allocator) void {
        alloc.free(self.data);
    }

    pub fn at(self: RouterMass, layer: usize, expert: usize) f64 {
        return self.data[layer * self.n_experts + expert];
    }
};

/// Non-uniform expert keep plan computed from `RouterMass`.
pub const KeepPlan = struct {
    n_layers: usize,
    n_experts: usize,
    /// Flat bool mask `[n_layers * n_experts]`: `true` if expert is kept.
    mask: []bool,
    /// Per-layer count of kept experts.
    counts: []usize,

    pub fn deinit(self: *KeepPlan, alloc: std.mem.Allocator) void {
        alloc.free(self.mask);
        alloc.free(self.counts);
    }

    pub fn layerMask(self: KeepPlan, moe_layer_idx: usize) []const bool {
        return self.mask[moe_layer_idx * self.n_experts ..][0..self.n_experts];
    }

    pub fn totalKept(self: KeepPlan) usize {
        var s: usize = 0;
        for (self.counts) |c| s += c;
        return s;
    }
};

/// Exact Zig port of `yarimasune.calibrate.compute_nonuniform_keep`.
/// Allocates per-layer expert counts with mean `avg_k` maximizing total normalized router mass.
pub fn computeNonuniformKeep(
    alloc: std.mem.Allocator,
    mass: RouterMass,
    avg_k: usize,
    min_k_in: usize,
    max_k_opt: ?usize,
) !KeepPlan {
    const n_layers = mass.n_layers;
    const n_experts = mass.n_experts;
    const max_k = if (max_k_opt) |mk| @min(mk, n_experts) else n_experts;
    const min_k = @max(@as(usize, 1), @min(min_k_in, max_k));

    var budget = avg_k * n_layers;
    budget = @max(min_k * n_layers, @min(max_k * n_layers, budget));

    // Per-layer descending order of experts by mass + normalized sorted mass.
    const order = try alloc.alloc(usize, n_layers * n_experts);
    defer alloc.free(order);
    const norm = try alloc.alloc(f64, n_layers * n_experts);
    defer alloc.free(norm);

    const IdxVal = struct {
        idx: usize,
        val: f64,
    };
    const scratch = try alloc.alloc(IdxVal, n_experts);
    defer alloc.free(scratch);

    for (0..n_layers) |l| {
        var row_sum: f64 = 0.0;
        for (0..n_experts) |e| {
            const v = mass.at(l, e);
            scratch[e] = .{ .idx = e, .val = v };
            row_sum += v;
        }
        std.mem.sort(IdxVal, scratch, {}, struct {
            fn lessThan(_: void, a: IdxVal, b: IdxVal) bool {
                if (a.val != b.val) return a.val > b.val;
                return a.idx < b.idx;
            }
        }.lessThan);

        const inv_sum: f64 = if (row_sum > 0.0) 1.0 / row_sum else 0.0;
        const uniform: f64 = 1.0 / @as(f64, @floatFromInt(n_experts));
        for (0..n_experts) |rank| {
            order[l * n_experts + rank] = scratch[rank].idx;
            norm[l * n_experts + rank] = if (row_sum > 0.0) scratch[rank].val * inv_sum else uniform;
        }
    }

    const counts = try alloc.alloc(usize, n_layers);
    errdefer alloc.free(counts);
    @memset(counts, min_k);

    const extra = budget - min_k * n_layers;
    if (extra > 0) {
        const Gain = struct {
            val: f64,
            layer: usize,
        };
        const n_gains = n_layers * (max_k - min_k);
        const gains = try alloc.alloc(Gain, n_gains);
        defer alloc.free(gains);

        var gi: usize = 0;
        for (0..n_layers) |l| {
            for (min_k..max_k) |rank| {
                gains[gi] = .{ .val = norm[l * n_experts + rank], .layer = l };
                gi += 1;
            }
        }
        std.mem.sort(Gain, gains, {}, struct {
            fn lessThan(_: void, a: Gain, b: Gain) bool {
                return a.val > b.val;
            }
        }.lessThan);
        for (0..extra) |i| {
            counts[gains[i].layer] += 1;
        }
    }

    const mask = try alloc.alloc(bool, n_layers * n_experts);
    errdefer alloc.free(mask);
    @memset(mask, false);
    for (0..n_layers) |l| {
        const k = counts[l];
        for (0..k) |rank| {
            const e = order[l * n_experts + rank];
            mask[l * n_experts + e] = true;
        }
    }

    return .{
        .n_layers = n_layers,
        .n_experts = n_experts,
        .mask = mask,
        .counts = counts,
    };
}

// ---------------------------------------------------------------------------
// Minimal pure-Zig .npy / .npz reader (for `router.npz` containing `calib.npy`)
// ---------------------------------------------------------------------------

fn readU16Le(b: []const u8, off: usize) u16 {
    return std.mem.readInt(u16, b[off..][0..2], .little);
}

fn readU32Le(b: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, b[off..][0..4], .little);
}

const NpyDType = enum { f64_le, f32_le };

fn parseNpy2D(alloc: std.mem.Allocator, bytes: []const u8) !RouterMass {
    if (bytes.len < 10 or !std.mem.eql(u8, bytes[0..6], "\x93NUMPY")) return error.InvalidNpy;
    const major = bytes[6];
    const header_len: usize = if (major == 1)
        readU16Le(bytes, 8)
    else if (major == 2 or major == 3)
        readU32Le(bytes, 8)
    else
        return error.UnsupportedNpyVersion;
    const header_start: usize = if (major == 1) 10 else 12;
    if (header_start + header_len > bytes.len) return error.InvalidNpyHeader;

    const header = bytes[header_start .. header_start + header_len];
    const dtype: NpyDType = if (std.mem.indexOf(u8, header, "'<f8'") != null or std.mem.indexOf(u8, header, "\"<f8\"") != null)
        .f64_le
    else if (std.mem.indexOf(u8, header, "'<f4'") != null or std.mem.indexOf(u8, header, "\"<f4\"") != null)
        .f32_le
    else
        return error.UnsupportedNpyDtype;

    // Parse 'shape': (rows, cols)
    const shape_key = std.mem.indexOf(u8, header, "shape") orelse return error.MissingNpyShape;
    const lp = std.mem.indexOfScalarPos(u8, header, shape_key, '(') orelse return error.InvalidNpyShape;
    const rp = std.mem.indexOfScalarPos(u8, header, lp, ')') orelse return error.InvalidNpyShape;
    const shape_inner = header[lp + 1 .. rp];
    var it = std.mem.splitScalar(u8, shape_inner, ',');
    const s0 = std.mem.trim(u8, it.next() orelse return error.InvalidNpyShape, " \t\r\n");
    const s1 = std.mem.trim(u8, it.next() orelse return error.InvalidNpyShape, " \t\r\n");
    const n_layers = try std.fmt.parseInt(usize, s0, 10);
    const n_experts = try std.fmt.parseInt(usize, s1, 10);

    const payload = bytes[header_start + header_len ..];
    const n_elems = n_layers * n_experts;
    const data = try alloc.alloc(f64, n_elems);
    errdefer alloc.free(data);

    switch (dtype) {
        .f64_le => {
            if (payload.len < n_elems * 8) return error.TruncatedNpyData;
            for (0..n_elems) |i| {
                const bits = std.mem.readInt(u64, payload[i * 8 ..][0..8], .little);
                data[i] = @bitCast(bits);
            }
        },
        .f32_le => {
            if (payload.len < n_elems * 4) return error.TruncatedNpyData;
            for (0..n_elems) |i| {
                const bits = std.mem.readInt(u32, payload[i * 4 ..][0..4], .little);
                const f: f32 = @bitCast(bits);
                data[i] = @floatCast(f);
            }
        },
    }

    return .{ .n_layers = n_layers, .n_experts = n_experts, .data = data };
}

/// Parse a `router.npz` (uncompressed `np.savez` ZIP archive) or raw `.npy` buffer.
pub fn parseRouterBytes(alloc: std.mem.Allocator, bytes: []const u8) !RouterMass {
    // Allow direct .npy file as well
    if (bytes.len >= 6 and std.mem.eql(u8, bytes[0..6], "\x93NUMPY")) {
        return parseNpy2D(alloc, bytes);
    }

    // Parse ZIP local file headers ("PK\x03\x04") to locate `calib.npy`
    var off: usize = 0;
    while (off + 30 <= bytes.len) {
        if (!std.mem.eql(u8, bytes[off..][0..4], "PK\x03\x04")) break;
        const flags = readU16Le(bytes, off + 6);
        const method = readU16Le(bytes, off + 8);
        const comp_size = readU32Le(bytes, off + 18);
        const uncomp_size = readU32Le(bytes, off + 22);
        const name_len = readU16Le(bytes, off + 26);
        const extra_len = readU16Le(bytes, off + 28);
        const name_start = off + 30;
        if (name_start + name_len + extra_len > bytes.len) return error.InvalidZip;
        const name = bytes[name_start .. name_start + name_len];
        const extra = bytes[name_start + name_len .. name_start + name_len + extra_len];
        const data_start = name_start + name_len + extra_len;

        // Standard `np.savez` uses force_zip64=True, storing 0xFFFFFFFF in the 32-bit fields
        // and placing 64-bit [uncomp_size, comp_size] inside extra field 0x0001.
        var entry_size: usize = comp_size;
        if (comp_size == 0xFFFF_FFFF) {
            var eoff: usize = 0;
            var found_zip64 = false;
            while (eoff + 4 <= extra.len) {
                const eid = readU16Le(extra, eoff);
                const esize = readU16Le(extra, eoff + 2);
                eoff += 4;
                if (eoff + esize > extra.len) return error.InvalidZip;
                if (eid == 0x0001) {
                    var zoff: usize = 0;
                    if (uncomp_size == 0xFFFF_FFFF) {
                        if (zoff + 8 > esize) return error.InvalidZip;
                        zoff += 8;
                    }
                    if (zoff + 8 > esize) return error.InvalidZip;
                    const sz64 = std.mem.readInt(u64, extra[eoff + zoff ..][0..8], .little);
                    entry_size = @intCast(sz64);
                    found_zip64 = true;
                    break;
                }
                eoff += esize;
            }
            if (!found_zip64) return error.InvalidZip;
        }
        if ((flags & 0x08) != 0 and entry_size == 0) {
            return error.UnsupportedStreamingZip;
        }
        if (data_start + entry_size > bytes.len) return error.InvalidZip;

        if (std.mem.eql(u8, name, "calib.npy")) {
            if (method == 0) {
                return parseNpy2D(alloc, bytes[data_start .. data_start + entry_size]);
            } else {
                // `np.savez` uses method 0 (stored); `np.savez_compressed` uses method 8 (deflate).
                return error.CompressedNpzUnsupported;
            }
        }
        off = data_start + entry_size;
    }
    return error.CalibEntryNotFound;
}

/// Load `router.npz` or `calib.npy` from disk.
pub fn loadRouterMass(alloc: std.mem.Allocator, path: [*:0]const u8) !RouterMass {
    const buf = try files.read(alloc, path, 64 << 20);
    defer alloc.free(buf);
    return parseRouterBytes(alloc, buf);
}

/// Write a 2D `int16` array `[rows, cols]` as a standard NumPy `.npy` v1.0 file (e.g. `codes.npy`).
pub fn writeInt16Npy(alloc: std.mem.Allocator, path: [*:0]const u8, data: []const i16, rows: usize, cols: usize) !void {
    if (data.len != rows * cols) return error.ShapeMismatch;

    var hdr_buf: [128]u8 = undefined;
    const dict = try std.fmt.bufPrint(
        &hdr_buf,
        "{{'descr': '<i2', 'fortran_order': False, 'shape': ({d}, {d}), }}",
        .{ rows, cols },
    );
    // Align total header (10 + hdr_len) to 64 bytes with spaces + '\n'
    const unpadded = 10 + dict.len + 1;
    const padded = ((unpadded + 63) / 64) * 64;
    const hdr_len: u16 = @intCast(padded - 10);

    const total = padded + data.len * 2;
    const out = try alloc.alloc(u8, total);
    defer alloc.free(out);

    @memcpy(out[0..6], "\x93NUMPY");
    out[6] = 1;
    out[7] = 0;
    std.mem.writeInt(u16, out[8..10], hdr_len, .little);
    @memcpy(out[10 .. 10 + dict.len], dict);
    @memset(out[10 + dict.len .. padded - 1], ' ');
    out[padded - 1] = '\n';

    for (0..data.len) |i| {
        std.mem.writeInt(i16, out[padded + i * 2 ..][0..2], data[i], .little);
    }

    const linux = std.os.linux;
    const fd_rc = linux.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, 0o644);
    if (@as(isize, @bitCast(fd_rc)) < 0) return error.OpenFailed;
    const fd: i32 = @intCast(fd_rc);
    defer _ = linux.close(fd);

    var off: usize = 0;
    while (off < out.len) {
        const w_rc = linux.write(fd, out.ptr + off, out.len - off);
        const w: isize = @bitCast(w_rc);
        if (w <= 0) return error.WriteFailed;
        off += @intCast(w);
    }
}

pub const Int16Array2D = struct {
    rows: usize,
    cols: usize,
    data: []i16,

    pub fn deinit(self: *Int16Array2D, alloc: std.mem.Allocator) void {
        alloc.free(self.data);
    }
};

/// Read a 2D `int16` (`<i2`) NumPy `.npy` file (e.g. `codes.npy` with shape `[10, T]`).
pub fn readInt16Npy(alloc: std.mem.Allocator, path: [*:0]const u8) !Int16Array2D {
    const buf = try files.read(alloc, path, 256 << 20);
    defer alloc.free(buf);
    if (buf.len < 12) return error.InvalidNpy;

    if (!std.mem.eql(u8, buf[0..6], "\x93NUMPY")) return error.InvalidNpy;
    const major = buf[6];
    var hdr_start: usize = 10;
    var hdr_len: usize = 0;
    if (major == 1) {
        hdr_len = readU16Le(buf, 8);
    } else if (major == 2) {
        hdr_start = 12;
        hdr_len = readU32Le(buf, 8);
    } else return error.UnsupportedNpyVersion;
    if (hdr_start + hdr_len > buf.len) return error.InvalidNpy;
    const hdr = buf[hdr_start .. hdr_start + hdr_len];
    if (std.mem.indexOf(u8, hdr, "'<i2'") == null and std.mem.indexOf(u8, hdr, "\"<i2\"") == null) {
        return error.UnsupportedNpyDtype;
    }
    const shape_idx = std.mem.indexOf(u8, hdr, "shape") orelse return error.InvalidNpy;
    const lparen = std.mem.indexOfScalarPos(u8, hdr, shape_idx, '(') orelse return error.InvalidNpy;
    const rparen = std.mem.indexOfScalarPos(u8, hdr, lparen, ')') orelse return error.InvalidNpy;
    const inner = hdr[lparen + 1 .. rparen];
    const comma = std.mem.indexOfScalar(u8, inner, ',') orelse return error.InvalidNpy;
    const rows = try std.fmt.parseInt(usize, std.mem.trim(u8, inner[0..comma], " \t"), 10);
    const rest = std.mem.trim(u8, inner[comma + 1 ..], " \t,");
    const cols = try std.fmt.parseInt(usize, rest, 10);

    const n_elems = rows * cols;
    const payload = buf[hdr_start + hdr_len ..];
    if (payload.len < n_elems * 2) return error.TruncatedNpyData;
    const data = try alloc.alloc(i16, n_elems);
    for (0..n_elems) |i| {
        data[i] = std.mem.readInt(i16, payload[i * 2 ..][0..2], .little);
    }
    return .{ .rows = rows, .cols = cols, .data = data };
}

test "computeNonuniformKeep allocates budget to higher-mass layers" {
    const alloc = std.testing.allocator;
    // 2 layers, 4 experts. Layer 0 is flat (all equal 0.25); Layer 1 is concentrated (0.9, 0.08, 0.01, 0.01).
    // With avg_k = 2, min_k = 1, max_k = 4 -> total budget = 4, extra = 2.
    // Layer 0 rank 1,2 have normalized mass 0.25 each; Layer 1 rank 1 has 0.08.
    // So Layer 0 gets both extra slots -> counts = [3, 1].
    const raw = try alloc.dupe(f64, &[_]f64{
        1.0,  1.0, 1.0, 1.0,
        90.0, 8.0, 1.0, 1.0,
    });
    var mass = RouterMass{ .n_layers = 2, .n_experts = 4, .data = raw };
    defer mass.deinit(alloc);

    var plan = try computeNonuniformKeep(alloc, mass, 2, 1, 4);
    defer plan.deinit(alloc);

    try std.testing.expectEqual(@as(usize, 3), plan.counts[0]);
    try std.testing.expectEqual(@as(usize, 1), plan.counts[1]);
    try std.testing.expectEqual(@as(usize, 4), plan.totalKept());
    // Layer 1 keeps only expert 0
    try std.testing.expect(plan.layerMask(1)[0]);
    try std.testing.expect(!plan.layerMask(1)[1]);
}

test "parseRouterBytes parses raw .npy and uncompressed .npz" {
    const alloc = std.testing.allocator;
    // Build a valid .npy v1.0 for 2x2 f64
    var npy_buf: [160]u8 = undefined;
    const dict = "{'descr': '<f8', 'fortran_order': False, 'shape': (2, 2), }";
    const hdr_len: u16 = 128 - 10;
    @memcpy(npy_buf[0..6], "\x93NUMPY");
    npy_buf[6] = 1;
    npy_buf[7] = 0;
    std.mem.writeInt(u16, npy_buf[8..10], hdr_len, .little);
    @memcpy(npy_buf[10 .. 10 + dict.len], dict);
    @memset(npy_buf[10 + dict.len .. 127], ' ');
    npy_buf[127] = '\n';
    const vals = [_]f64{ 1.5, 2.5, 3.5, 4.5 };
    for (vals, 0..) |v, i| {
        std.mem.writeInt(u64, npy_buf[128 + i * 8 ..][0..8], @bitCast(v), .little);
    }
    const npy_slice = npy_buf[0 .. 128 + 32];

    var m1 = try parseRouterBytes(alloc, npy_slice);
    defer m1.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 2), m1.n_layers);
    try std.testing.expectEqual(@as(usize, 2), m1.n_experts);
    try std.testing.expectApproxEqAbs(@as(f64, 3.5), m1.at(1, 0), 1e-12);

    // Wrap the same .npy in a minimal stored ZIP entry named "calib.npy"
    const name = "calib.npy";
    const zip_len = 30 + name.len + npy_slice.len;
    const zip = try alloc.alloc(u8, zip_len);
    defer alloc.free(zip);
    @memset(zip, 0);
    @memcpy(zip[0..4], "PK\x03\x04");
    std.mem.writeInt(u32, zip[18..22], @intCast(npy_slice.len), .little);
    std.mem.writeInt(u32, zip[22..26], @intCast(npy_slice.len), .little);
    std.mem.writeInt(u16, zip[26..28], @intCast(name.len), .little);
    @memcpy(zip[30 .. 30 + name.len], name);
    @memcpy(zip[30 + name.len ..], npy_slice);

    var m2 = try parseRouterBytes(alloc, zip);
    defer m2.deinit(alloc);
    try std.testing.expectApproxEqAbs(@as(f64, 4.5), m2.at(1, 1), 1e-12);
}
