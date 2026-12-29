//! 声の行を通した直後の状態を保存しておき、次の実行で読み込む。同じ声なら接頭部の計算が要らなくなる。
const std = @import("std");
const linux = std.os.linux;
const files = @import("../files.zig");
const model_mod = @import("model.zig");
const st_mod = @import("../safetensors.zig");

const Input = model_mod.Input;
const State = model_mod.State;

/// 結果を変えるものを全部混ぜた鍵。重みは大きいので 4 MiB ごとに 4 KiB だけ読む。
pub fn key(model: *const model_mod.Model, rows: []const Input) u64 {
    var h = std.hash.Wyhash.init(1);
    for ([_]?st_mod.SafeTensors{ model.dense_st, model.experts_st }) |maybe| if (maybe) |st| {
        h.update(st.mapped[0..st.data_start]);
        var at = st.data_start;
        while (at + 4096 <= st.mapped.len) : (at += 4 << 20) h.update(st.mapped[at..][0..4096]);
    };
    for (model.layers) |l| switch (l.ffn) {
        .moe => |m| if (m.keep_mask) |keep| h.update(std.mem.sliceAsBytes(keep)),
        .dense => {},
    };
    for (rows) |row| switch (row) {
        .row => |values| h.update(std.mem.sliceAsBytes(values)),
        .tokens => |t| h.update(std.mem.asBytes(&[3]usize{ t.audio0, t.audio1, t.text })),
    };
    return h.final();
}

/// 状態のうち、先頭 `len` 行で決まる部分。KV は1頭ずつ [max_seq] の先頭だけ。
fn parts(gpa: std.mem.Allocator, st: *const State, len: usize) ![][]f32 {
    const heads = st.cfg.nAttnLayers() * st.cfg.n_kv_heads;
    const out = try gpa.alloc([]f32, 2 + 2 * heads);
    out[0] = st.gdn_state;
    out[1] = st.gdn_tail;
    const stride = st.max_seq * st.cfg.head_dim;
    for (0..heads) |h| {
        out[2 + 2 * h] = st.kv_k[h * stride ..][0 .. len * st.cfg.head_dim];
        out[3 + 2 * h] = st.kv_v[h * stride ..][0 .. len * st.cfg.head_dim];
    }
    return out;
}

pub fn save(gpa: std.mem.Allocator, st: *const State, len: usize, path: [*:0]const u8) !void {
    const all = try parts(gpa, st, len);
    defer gpa.free(all);
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(gpa);
    for (all) |p| try bytes.appendSlice(gpa, std.mem.sliceAsBytes(p));
    const tmp = try std.fmt.allocPrintSentinel(gpa, "{s}.tmp", .{path}, 0);
    defer gpa.free(tmp);
    try files.write(tmp, bytes.items);
    if (@as(isize, @bitCast(linux.rename(tmp, path))) < 0) return error.RenameFailed;
}

/// 保存がなければ false。大きさが合わないものは壊れているとみなして読まない。
pub fn load(gpa: std.mem.Allocator, st: *State, len: usize, path: [*:0]const u8) !bool {
    const rc: isize = @bitCast(linux.open(path, .{ .ACCMODE = .RDONLY }, 0));
    if (rc < 0) return false;
    const fd: i32 = @intCast(rc);
    defer _ = linux.close(fd);
    const all = try parts(gpa, st, len);
    defer gpa.free(all);
    var want: usize = 0;
    for (all) |p| want += p.len * 4;
    if (linux.lseek(fd, 0, linux.SEEK.END) != want) return false;
    _ = linux.lseek(fd, 0, linux.SEEK.SET);
    for (all) |p| {
        const bytes = std.mem.sliceAsBytes(p);
        var off: usize = 0;
        while (off < bytes.len) {
            const n: isize = @bitCast(linux.read(fd, bytes.ptr + off, bytes.len - off));
            if (n <= 0) return error.ReadFailed;
            off += @intCast(n);
        }
    }
    return true;
}

test "保存した状態を、長さの上限が違う状態へ読み込める" {
    const gpa = std.testing.allocator;
    const cfg = model_mod.ModelConfig{ .n_layers = 4, .dim = 64, .n_heads = 4, .n_kv_heads = 2, .head_dim = 16, .gdn_inner_dim = 32, .gdn_v_heads = 4, .gdn_head_dim = 16, .dense_inter_dim_override = 64, .routed_dim_override = 32, .moe_inter_dim_override = 32, .moe_n_experts = 4, .moe_router_topk = 2 };
    const path = "/tmp/yarimasune_zig_prefix_test.bin";
    defer _ = linux.unlink(path);
    var a = try State.init(gpa, cfg, 8);
    defer a.deinit(gpa);
    for ([_][]f32{ a.gdn_state, a.gdn_tail, a.kv_k, a.kv_v }, 1..) |s, base| for (s, 0..) |*v, i| {
        v.* = @floatFromInt(base * 100000 + i);
    };
    try save(gpa, &a, 5, path);
    var b = try State.init(gpa, cfg, 13);
    defer b.deinit(gpa);
    try std.testing.expect(!try load(gpa, &b, 6, path));
    try std.testing.expect(try load(gpa, &b, 5, path));
    try std.testing.expectEqualSlices(f32, a.gdn_state, b.gdn_state);
    try std.testing.expectEqualSlices(f32, a.gdn_tail, b.gdn_tail);
    for (0..2) |h| try std.testing.expectEqualSlices(f32, a.kv_v[h * 8 * 16 ..][0 .. 5 * 16], b.kv_v[h * 13 * 16 ..][0 .. 5 * 16]);
}
