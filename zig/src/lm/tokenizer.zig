const std = @import("std");
const files = @import("../files.zig");
const cfg_mod = @import("../config.zig");

/// GPT-2 byte-to-unicode mapping (256 entries, each encoded as 1 or 2 UTF-8 bytes).
const ByteEncoder = struct {
    strs: [256][2]u8,
    lens: [256]u8,

    fn init() ByteEncoder {
        @setEvalBranchQuota(20000);
        var enc: ByteEncoder = undefined;
        var is_direct: [256]bool = @splat(false);
        var b: usize = '!';
        while (b <= '~') : (b += 1) is_direct[b] = true;
        b = 0xA1;
        while (b <= 0xAC) : (b += 1) is_direct[b] = true;
        b = 0xAE;
        while (b <= 0xFF) : (b += 1) is_direct[b] = true;

        var extra: u21 = 256;
        for (0..256) |i| {
            const cp: u21 = if (is_direct[i]) @intCast(i) else blk: {
                const v = extra;
                extra += 1;
                break :blk v;
            };
            var buf: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(cp, &buf) catch unreachable;
            enc.strs[i][0] = buf[0];
            enc.strs[i][1] = if (n > 1) buf[1] else 0;
            enc.lens[i] = @intCast(n);
        }
        return enc;
    }

    fn slice(self: *const ByteEncoder, byte: u8) []const u8 {
        return self.strs[byte][0..self.lens[byte]];
    }
};

const BYTE_ENC = ByteEncoder.init();

fn isUnicodeSpace(cp: u21) bool {
    return switch (cp) {
        0x09...0x0D, 0x20, 0x85, 0xA0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000 => true,
        else => false,
    };
}

fn isUnicodeNumber(cp: u21) bool {
    return switch (cp) {
        '0'...'9',
        0x00B2,
        0x00B3,
        0x00B9,
        0x00BC...0x00BE,
        0x0660...0x0669,
        0x06F0...0x06F9,
        0x0966...0x096F,
        0x2150...0x2189,
        0xFF10...0xFF19, // fullwidth digits
        => true,
        else => false,
    };
}

fn isUnicodeLetter(cp: u21) bool {
    return switch (cp) {
        'A'...'Z',
        'a'...'z',
        0x00C0...0x00D6,
        0x00D8...0x00F6,
        0x00F8...0x02FF,
        0x0370...0x037D,
        0x037F...0x1FFF,
        0x3005...0x3007, // 々〆〇
        0x3041...0x3096,
        0x309D...0x309F, // Hiragana
        0x30A1...0x30FA,
        0x30FC...0x30FF, // Katakana + prolonged sound mark ー
        0x3105...0x312F,
        0x3131...0x318E,
        0x3400...0x4DBF, // CJK Ext A
        0x4E00...0x9FFF, // CJK Unified Ideographs
        0xAC00...0xD7AF, // Hangul Syllables
        0xF900...0xFAFF, // CJK Compatibility Ideographs
        0xFF21...0xFF3A,
        0xFF41...0xFF5A,
        0xFF66...0xFFDC, // Fullwidth Latin + Halfwidth Katakana
        0x20000...0x2EE5D,
        => true,
        else => false,
    };
}

fn decodeNextCp(text: []const u8, pos: usize) struct { cp: u21, len: usize } {
    const len = std.unicode.utf8ByteSequenceLength(text[pos]) catch return .{ .cp = text[pos], .len = 1 };
    if (pos + len > text.len) return .{ .cp = text[pos], .len = 1 };
    const cp = std.unicode.utf8Decode(text[pos .. pos + len]) catch return .{ .cp = text[pos], .len = 1 };
    return .{ .cp = cp, .len = len };
}

/// Match SuperBPE Split pre-tokenizer regex at `pos`:
/// `\p{N}{1,3}| ?[^\s\p{L}\p{N}]{2,}[\r\n/]*| +(?!\S)`
/// Returns end byte offset of match, or null if no match starts at `pos`.
fn matchSplitAt(text: []const u8, pos: usize) ?usize {
    const first = decodeNextCp(text, pos);

    // Alt 1: \p{N}{1,3}
    if (isUnicodeNumber(first.cp)) {
        var cur = pos + first.len;
        var count: usize = 1;
        while (count < 3 and cur < text.len) {
            const nxt = decodeNextCp(text, cur);
            if (!isUnicodeNumber(nxt.cp)) break;
            cur += nxt.len;
            count += 1;
        }
        return cur;
    }

    // Alt 2: ` ?[^\s\p{L}\p{N}]{2,}[\r\n/]*`
    {
        var cur = pos;
        if (text[cur] == ' ') cur += 1;
        var sym_count: usize = 0;
        while (cur < text.len) {
            const nxt = decodeNextCp(text, cur);
            if (isUnicodeSpace(nxt.cp) or isUnicodeLetter(nxt.cp) or isUnicodeNumber(nxt.cp)) break;
            cur += nxt.len;
            sym_count += 1;
        }
        if (sym_count >= 2) {
            while (cur < text.len and (text[cur] == '\r' or text[cur] == '\n' or text[cur] == '/')) {
                cur += 1;
            }
            return cur;
        }
    }

    // Alt 3: ` +(?!\S)` (one or more ASCII spaces not followed by a non-space char)
    if (text[pos] == ' ') {
        var end = pos;
        while (end < text.len and text[end] == ' ') end += 1;
        if (end == text.len) return end;
        const after = decodeNextCp(text, end);
        if (isUnicodeSpace(after.cp)) return end;
        if (end - pos >= 2) return end - 1;
    }

    return null;
}

/// Pure-Zig SuperBPE tokenizer loaded from `tokenizer.json` (matching `zonos3/tokenizer.py`).
pub const SuperBPE = struct {
    arena: std.heap.ArenaAllocator,
    vocab: std.StringHashMapUnmanaged(u32) = .empty,
    /// Map `"first\x00second"` -> merge rank (lower = higher priority).
    ranks: std.StringHashMapUnmanaged(u32) = .empty,
    vocab_size: usize = 0,

    pub fn deinit(self: *SuperBPE) void {
        self.arena.deinit();
    }

    pub fn parseJson(backing_alloc: std.mem.Allocator, json_bytes: []const u8) !SuperBPE {
        var self = SuperBPE{
            .arena = std.heap.ArenaAllocator.init(backing_alloc),
        };
        errdefer self.deinit();
        const a = self.arena.allocator();

        const parsed = try std.json.parseFromSlice(std.json.Value, a, json_bytes, .{});
        const root = parsed.value;
        if (root != .object) return error.InvalidTokenizerJson;
        const model = root.object.get("model") orelse return error.MissingModel;
        if (model != .object) return error.InvalidTokenizerJson;

        // 1. Vocab
        const vocab_val = model.object.get("vocab") orelse return error.MissingVocab;
        if (vocab_val != .object) return error.InvalidVocab;
        try self.vocab.ensureTotalCapacity(a, @intCast(vocab_val.object.count()));
        var max_id: usize = 0;
        var vit = vocab_val.object.iterator();
        while (vit.next()) |entry| {
            const id: u32 = @intCast(entry.value_ptr.*.integer);
            try self.vocab.put(a, entry.key_ptr.*, id);
            if (id > max_id) max_id = id;
        }
        self.vocab_size = max_id + 1;

        // 2. Merges (supports both `["a", "b"]` and `"a b"` formats)
        const merges_val = model.object.get("merges") orelse return error.MissingMerges;
        if (merges_val != .array) return error.InvalidMerges;
        try self.ranks.ensureTotalCapacity(a, @intCast(merges_val.array.items.len));
        for (merges_val.array.items, 0..) |item, rank| {
            var left: []const u8 = undefined;
            var right: []const u8 = undefined;
            switch (item) {
                .array => |arr| {
                    if (arr.items.len != 2 or arr.items[0] != .string or arr.items[1] != .string) continue;
                    left = arr.items[0].string;
                    right = arr.items[1].string;
                },
                .string => |s| {
                    const sp = std.mem.indexOfScalar(u8, s, ' ') orelse continue;
                    left = s[0..sp];
                    right = s[sp + 1 ..];
                },
                else => continue,
            }
            const key = try a.alloc(u8, left.len + 1 + right.len);
            @memcpy(key[0..left.len], left);
            key[left.len] = 0;
            @memcpy(key[left.len + 1 ..], right);
            try self.ranks.put(a, key, @intCast(rank));
        }

        return self;
    }

    pub fn loadFile(backing_alloc: std.mem.Allocator, path: [*:0]const u8) !SuperBPE {
        const buf = try files.read(backing_alloc, path, 128 << 20);
        defer backing_alloc.free(buf);
        return parseJson(backing_alloc, buf);
    }

    fn lookupRank(self: *const SuperBPE, a: []const u8, b: []const u8, scratch: *std.ArrayList(u8), alloc: std.mem.Allocator) !?u32 {
        scratch.clearRetainingCapacity();
        try scratch.ensureTotalCapacity(alloc, a.len + 1 + b.len);
        scratch.appendSliceAssumeCapacity(a);
        scratch.appendAssumeCapacity(0);
        scratch.appendSliceAssumeCapacity(b);
        return self.ranks.get(scratch.items);
    }

    fn encodePiece(self: *const SuperBPE, alloc: std.mem.Allocator, piece: []const u8, out: *std.ArrayList(usize)) !void {
        if (piece.len == 0) return;

        // Byte-level encode into initial symbols (one symbol per byte)
        var sym_arena = std.heap.ArenaAllocator.init(alloc);
        defer sym_arena.deinit();
        const sa = sym_arena.allocator();

        var syms: std.ArrayList([]const u8) = .empty;
        try syms.ensureTotalCapacity(sa, piece.len);
        for (piece) |byte| {
            syms.appendAssumeCapacity(BYTE_ENC.slice(byte));
        }

        var key_buf: std.ArrayList(u8) = .empty;
        defer key_buf.deinit(alloc);

        while (syms.items.len > 1) {
            var best_rank: u32 = std.math.maxInt(u32);
            var best_a: []const u8 = "";
            var best_b: []const u8 = "";

            for (0..syms.items.len - 1) |i| {
                if (try self.lookupRank(syms.items[i], syms.items[i + 1], &key_buf, alloc)) |r| {
                    if (r < best_rank) {
                        best_rank = r;
                        best_a = syms.items[i];
                        best_b = syms.items[i + 1];
                    }
                }
            }
            if (best_rank == std.math.maxInt(u32)) break;

            const merged = try sa.alloc(u8, best_a.len + best_b.len);
            @memcpy(merged[0..best_a.len], best_a);
            @memcpy(merged[best_a.len..], best_b);

            var write_idx: usize = 0;
            var i: usize = 0;
            while (i < syms.items.len) {
                if (i + 1 < syms.items.len and
                    std.mem.eql(u8, syms.items[i], best_a) and
                    std.mem.eql(u8, syms.items[i + 1], best_b))
                {
                    syms.items[write_idx] = merged;
                    write_idx += 1;
                    i += 2;
                } else {
                    syms.items[write_idx] = syms.items[i];
                    write_idx += 1;
                    i += 1;
                }
            }
            syms.items.len = write_idx;
        }

        for (syms.items) |s| {
            const id = self.vocab.get(s) orelse return error.UnknownBpeSymbol;
            try out.append(alloc, @intCast(id));
        }
    }

    fn encodePlain(self: *const SuperBPE, alloc: std.mem.Allocator, text: []const u8, out: *std.ArrayList(usize)) !void {
        var pos: usize = 0;
        var cur: usize = 0;
        while (cur < text.len) {
            if (matchSplitAt(text, cur)) |end| {
                if (end > cur) {
                    if (cur > pos) try self.encodePiece(alloc, text[pos..cur], out);
                    try self.encodePiece(alloc, text[cur..end], out);
                    pos = end;
                    cur = end;
                    continue;
                }
            }
            const step = decodeNextCp(text, cur);
            cur += step.len;
        }
        if (pos < text.len) {
            try self.encodePiece(alloc, text[pos..], out);
        }
    }

    /// Raw BPE IDs (no +4 offset), matching `SuperBPE.encode`.
    pub fn encode(self: *const SuperBPE, alloc: std.mem.Allocator, text: []const u8) ![]usize {
        var out: std.ArrayList(usize) = .empty;
        errdefer out.deinit(alloc);

        var pos: usize = 0;
        while (pos < text.len) {
            const eot = std.mem.indexOfPos(u8, text, pos, "<|endoftext|>");
            const pad = std.mem.indexOfPos(u8, text, pos, "<|pad|>");
            const next_pos: ?usize = if (eot != null and pad != null)
                @min(eot.?, pad.?)
            else
                eot orelse pad;

            if (next_pos) |np| {
                if (np > pos) try self.encodePlain(alloc, text[pos..np], &out);
                if (eot != null and np == eot.?) {
                    try out.append(alloc, 0);
                    pos = np + "<|endoftext|>".len;
                } else {
                    try out.append(alloc, 1);
                    pos = np + "<|pad|>".len;
                }
            } else {
                try self.encodePlain(alloc, text[pos..], &out);
                break;
            }
        }
        return out.toOwnedSlice(alloc);
    }

    /// Model text IDs (`bpe_id + BPE_OFFSET`).
    pub fn textIds(self: *const SuperBPE, alloc: std.mem.Allocator, text: []const u8) ![]usize {
        const raw = try self.encode(alloc, text);
        for (raw) |*id| id.* += cfg_mod.BPE_OFFSET;
        return raw;
    }

    /// Parse special surface tags `[speaker:k]`, `[backchannel:speaker:k]`, `[pause:x]` into model IDs.
    pub fn chatTextIds(self: *const SuperBPE, alloc: std.mem.Allocator, text: []const u8) ![]usize {
        var out: std.ArrayList(usize) = .empty;
        errdefer out.deinit(alloc);

        var pos: usize = 0;
        var scan: usize = 0;
        while (scan < text.len) {
            if (text[scan] == '[') {
                if (std.mem.indexOfScalarPos(u8, text, scan + 1, ']')) |close| {
                    const inner = text[scan + 1 .. close];
                    if (parseSpecialSurface(inner)) |special_id| {
                        if (scan > pos) {
                            const chunk = try self.textIds(alloc, text[pos..scan]);
                            defer alloc.free(chunk);
                            try out.appendSlice(alloc, chunk);
                        }
                        try out.append(alloc, special_id);
                        pos = close + 1;
                        scan = close + 1;
                        continue;
                    }
                }
            }
            scan += 1;
        }
        if (pos < text.len) {
            const tail = try self.textIds(alloc, text[pos..]);
            defer alloc.free(tail);
            try out.appendSlice(alloc, tail);
        }
        return out.toOwnedSlice(alloc);
    }
};

fn parseSpecialSurface(inner: []const u8) ?usize {
    if (std.mem.startsWith(u8, inner, "pause:")) {
        var num = inner["pause:".len..];
        if (num.len > 0 and num[num.len - 1] == 's') num = num[0 .. num.len - 1];
        const secs = std.fmt.parseFloat(f64, num) catch return null;
        const bucket = cfg_mod.pauseBucket(secs) orelse return null;
        return cfg_mod.TOK_PAUSE_BASE + bucket;
    }
    if (std.mem.startsWith(u8, inner, "speaker:") or std.mem.startsWith(u8, inner, "speaker ")) {
        const k = std.fmt.parseInt(usize, inner["speaker:".len..], 10) catch return null;
        if (k >= 1 and k <= 16) return cfg_mod.TOK_SPEAKER_BASE + k;
    }
    if (std.mem.startsWith(u8, inner, "backchannel:speaker:") or std.mem.startsWith(u8, inner, "backchannel:speaker ")) {
        const k = std.fmt.parseInt(usize, inner["backchannel:speaker:".len..], 10) catch return null;
        if (k >= 1 and k <= 16) return cfg_mod.TOK_BACKCHANNEL_BASE + k;
    }
    return null;
}

pub const PromptRow = [cfg_mod.N_CODEBOOKS + 1]usize;

pub fn makeTextRow(tok_id: usize) PromptRow {
    var r: PromptRow = @splat(cfg_mod.AUDIO_PAD);
    r[cfg_mod.N_CODEBOOKS] = tok_id;
    return r;
}

pub fn makeAudioRow(codes: [cfg_mod.N_CODEBOOKS]u16) PromptRow {
    var r: PromptRow = undefined;
    for (0..cfg_mod.N_CODEBOOKS) |c| r[c] = codes[c];
    r[cfg_mod.N_CODEBOOKS] = cfg_mod.TEXT_PAD;
    return r;
}

/// Build TTS prompt rows matching `zonos3/prompt.py:_tts` (zero-reference mode):
/// `⟨system⟩⟨tts⟩ [⟨pauses⟩] [" " + instructions] ⟨user⟩ text ⟨assistant⟩⟨audio⟩`
pub fn buildTtsPromptRows(
    alloc: std.mem.Allocator,
    tok: *const SuperBPE,
    text: []const u8,
    instructions: ?[]const u8,
    pauses: bool,
) ![]PromptRow {
    var rows: std.ArrayList(PromptRow) = .empty;
    errdefer rows.deinit(alloc);

    try rows.append(alloc, makeTextRow(cfg_mod.TOK_SYSTEM));
    try rows.append(alloc, makeTextRow(cfg_mod.TOK_TTS));
    if (pauses) {
        try rows.append(alloc, makeTextRow(cfg_mod.TOK_PAUSES));
    }
    if (instructions) |inst| {
        if (inst.len > 0) {
            const pref = try alloc.alloc(u8, inst.len + 1);
            defer alloc.free(pref);
            pref[0] = ' ';
            @memcpy(pref[1..], inst);
            const ids = try tok.chatTextIds(alloc, pref);
            defer alloc.free(ids);
            for (ids) |id| try rows.append(alloc, makeTextRow(id));
        }
    }
    try rows.append(alloc, makeTextRow(cfg_mod.TOK_USER));
    const text_ids = try tok.chatTextIds(alloc, text);
    defer alloc.free(text_ids);
    for (text_ids) |id| try rows.append(alloc, makeTextRow(id));

    try rows.append(alloc, makeTextRow(cfg_mod.TOK_ASSISTANT));
    try rows.append(alloc, makeTextRow(cfg_mod.TOK_AUDIO));
    return rows.toOwnedSlice(alloc);
}

test "SuperBPE byte-level BPE, special surfaces, and TTS prompt rows" {
    const alloc = std.testing.allocator;
    const mini_json =
        \\{
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {
        \\      "<|endoftext|>": 0,
        \\      "<|pad|>": 1,
        \\      "h": 2,
        \\      "i": 3,
        \\      "hi": 4,
        \\      "Ġ": 5,
        \\      "1": 6,
        \\      "2": 7,
        \\      "3": 8,
        \\      "4": 9,
        \\      "12": 10,
        \\      "123": 11
        \\    },
        \\    "merges": [
        \\      ["h", "i"],
        \\      ["1", "2"],
        \\      ["12", "3"]
        \\    ]
        \\  }
        \\}
    ;
    var tok = try SuperBPE.parseJson(alloc, mini_json);
    defer tok.deinit();

    // "hi 1234" -> "hi" (4), " " (5), "123" (11), "4" (9) due to \p{N}{1,3} split!
    const raw = try tok.encode(alloc, "hi 1234");
    defer alloc.free(raw);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 4, 5, 11, 9 }, raw);

    // Special surface [pause:0.5] -> TOK_PAUSE_BASE + 2 = 41013
    const chat = try tok.chatTextIds(alloc, "hi[pause:0.5]hi");
    defer alloc.free(chat);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 4 + 4, 41013, 4 + 4 }, chat);

    // TTS prompt layout
    const rows = try buildTtsPromptRows(alloc, &tok, "hi", null, false);
    defer alloc.free(rows);
    try std.testing.expectEqual(@as(usize, 6), rows.len); // system, tts, user, "hi", assistant, audio
    try std.testing.expectEqual(cfg_mod.TOK_SYSTEM, rows[0][10]);
    try std.testing.expectEqual(cfg_mod.TOK_TTS, rows[1][10]);
    try std.testing.expectEqual(cfg_mod.TOK_USER, rows[2][10]);
    try std.testing.expectEqual(@as(usize, 8), rows[3][10]);
    try std.testing.expectEqual(cfg_mod.TOK_ASSISTANT, rows[4][10]);
    try std.testing.expectEqual(cfg_mod.TOK_AUDIO, rows[5][10]);
    try std.testing.expectEqual(cfg_mod.AUDIO_PAD, rows[0][0]);
}
