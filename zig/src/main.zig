const std = @import("std");
const linux = std.os.linux;
const cfg_mod = @import("config.zig");
const cli = @import("cli.zig");
const codec_mod = @import("audio/codec.zig");
const files = @import("files.zig");
const model_mod = @import("lm/model.zig");
const pool_mod = @import("pool.zig");
const prefix_mod = @import("lm/prefix.zig");
const quantize_mod = @import("lm/quantize.zig");
const router_mod = @import("lm/router.zig");
const sampler_mod = @import("lm/sampler.zig");
const st_mod = @import("safetensors.zig");
const tok_mod = @import("lm/tokenizer.zig");
const wav = @import("audio/wav.zig");

const Engine = @import("engine.zig").Engine;
const Gpu = @import("gpu/device.zig").Gpu;
const GpuTrunk = @import("gpu/codec.zig").GpuTrunk;
const Input = model_mod.Input;
const Model = model_mod.Model;
const N_CODEBOOKS = cfg_mod.N_CODEBOOKS;
const Path = [*:0]const u8;
const ThreadPool = pool_mod.ThreadPool;

const USAGE =
    \\使い方:
    \\  yarimasune-zig speak --text "..." [--out out.wav] [--voice 声.safetensors]
    \\  yarimasune-zig decode --codes codes.npy [--out out.wav]
    \\  yarimasune-zig logits --text "..." [--voice ...] [--codes codes.npy] --out logits.f32   (検証用: 全行のロジット)
    \\  yarimasune-zig tokenize --text "..."
    \\  yarimasune-zig inspect-router --router router.npz
    \\  yarimasune-zig bench                       (LM の1回の時間。--profile で処理ごとの内訳も出す)
    \\  yarimasune-zig quantize                    (専門家以外の重みを 8 bit にする。最初に1回)
    \\
    \\共通:
    \\  --model-dir <dir>     重みの場所 (既定 ~/.local/share/yarimasune/ZONOS3-Small)
    \\  --dense <file>        専門家以外の重み (既定は 8 bit の lm_dense_q8.safetensors。元の精度は lm_dense.safetensors)
    \\  --device auto|cpu|gpu 既定 auto。Vulkan 1.2 の GPU に重みが載れば GPU、だめなら CPU
    \\  --gpu-name <str>      GPU が複数あるとき、使うものの名前の一部
    \\  --threads <n>         既定は物理コアの数 (16 まで)
    \\  --jobs <jsonl>        speak と logits で、続けて処理する文。1行に {"text", "out", "seed", "codes", "codes_out"} (text のほかは省ける)
    \\話す内容:
    \\  --instructions <str>  話し方の指示
    \\  --pauses              [pause:X] だけで間を取る
    \\  --seed <n>            既定 333
    \\  --max-frames <n>      長さの上限 (毎秒15。既定は文字数から決める)
    \\  --codes-out <path>    符号も int16 [10, T] の .npy で残す
    \\サンプリング:
    \\  --temp 0.75  --top-p 0.69  --top-k 80  --rep-penalty 2.4
    \\  --cb-temp a,b,...     コードブックごとの温度 (10個)
    \\専門家の枝刈り:
    \\  --router <npz>        これを渡すと使用頻度の高い専門家だけを残す
    \\  --avg-k 160  --min-k 16  --max-k 256   (1層あたり残す数の平均、下限、上限。減らすほど元のモデルからずれる)
    \\
;

const DENSE_Q8 = "lm_dense_q8.safetensors";

const Options = struct {
    model_dir: ?Path = null,
    dense: Path = DENSE_Q8,
    device: enum { auto, cpu, gpu } = .auto,
    gpu_name: ?Path = null,
    profile: bool = false,
    threads: ?usize = null,
    jobs: ?Path = null,
    text: ?Path = null,
    voice: ?Path = null,
    instructions: ?Path = null,
    pauses: bool = false,
    seed: u64 = 333,
    max_frames: ?usize = null,
    out: ?Path = null,
    codes: ?Path = null,
    codes_out: ?Path = null,
    temp: f32 = sampler_mod.AUDIO_DEFAULT.temperature,
    top_p: f32 = sampler_mod.AUDIO_DEFAULT.top_p,
    top_k: usize = sampler_mod.AUDIO_DEFAULT.top_k,
    rep_penalty: f32 = sampler_mod.AUDIO_DEFAULT.repetition_penalty,
    cb_temp: ?[N_CODEBOOKS]f32 = null,
    router: ?Path = null,
    avg_k: usize = 160,
    min_k: usize = 16,
    max_k: usize = 256,
};

fn seconds(since: u64) f64 {
    return @as(f64, @floatFromInt(nowNs() - since)) / 1e9;
}

fn nowNs() u64 {
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn required(value: ?Path, name: []const u8) !Path {
    return value orelse {
        std.debug.print("{s} が要る\n", .{name});
        return error.InvalidArgs;
    };
}

/// 続けて処理する文の1つ。`--jobs` の1行と同じ形。
const Job = struct {
    text: []const u8,
    out: ?[:0]const u8 = null,
    seed: ?u64 = null,
    codes: ?[:0]const u8 = null,
    codes_out: ?[:0]const u8 = null,
};

/// 1回の実行で使う場所と引数。確保は終了時にまとめて返す。
const App = struct {
    arena: std.mem.Allocator,
    gpa: std.mem.Allocator,
    opts: Options,
    model_dir: []const u8,
    cache_dir: []const u8,

    fn file(self: App, name: []const u8) ![:0]u8 {
        return std.fmt.allocPrintSentinel(self.arena, "{s}/{s}", .{ self.model_dir, name }, 0);
    }

    fn tokenize(self: App) !void {
        const text = std.mem.span(try required(self.opts.text, "--text"));
        const tok = try tok_mod.SuperBPE.loadFile(self.arena, try self.file("tokenizer.json"));
        const rows = try tok_mod.buildTtsPromptRows(self.arena, &tok, text, self.instructions(), self.opts.pauses);
        for (rows) |r| std.debug.print("{d} ", .{r[N_CODEBOOKS]});
        std.debug.print("\n{d} 行、長さの上限 {d} フレーム\n", .{ rows.len, try sampler_mod.chunkMaxFrames(text) });
    }

    fn inspectRouter(self: App) !void {
        const mass = try router_mod.loadRouterMass(self.arena, try required(self.opts.router, "--router"));
        const plan = try router_mod.computeNonuniformKeep(self.arena, mass, self.opts.avg_k, self.opts.min_k, self.opts.max_k);
        std.debug.print("{d} 層 x {d} 専門家のうち {d} を残す。層ごと: {any}\n", .{ mass.n_layers, mass.n_experts, plan.totalKept(), plan.counts });
    }

    fn jobs(self: App) ![]const Job {
        const o = self.opts;
        var out: std.ArrayList(Job) = .empty;
        if (o.jobs) |path| {
            const lines = try files.read(self.arena, path, 16 << 20);
            var it = std.mem.tokenizeScalar(u8, lines, '\n');
            while (it.next()) |line| try out.append(self.arena, try std.json.parseFromSliceLeaky(Job, self.arena, line, .{ .ignore_unknown_fields = true }));
            return out.toOwnedSlice(self.arena);
        }
        const span = struct {
            fn of(p: ?Path) ?[:0]const u8 {
                return if (p) |v| std.mem.span(v) else null;
            }
        }.of;
        try out.append(self.arena, .{ .text = std.mem.span(try required(o.text, "--text")), .out = span(o.out), .codes = span(o.codes), .codes_out = span(o.codes_out) });
        return out.toOwnedSlice(self.arena);
    }

    fn instructions(self: App) ?[]const u8 {
        return if (self.opts.instructions) |i| std.mem.span(i) else null;
    }

    fn decode(self: App, pool: *ThreadPool) !void {
        const codes = try router_mod.readInt16Npy(self.arena, try required(self.opts.codes, "--codes"));
        if (codes.rows != N_CODEBOOKS) return error.ShapeMismatch;
        const gpu = try self.openGpu();
        defer if (gpu) |g| g.close();
        const t0 = nowNs();
        var decoder = try self.openDecoder(pool, gpu);
        defer closeDecoder(&decoder);
        std.debug.print("復号の準備 {d:.2} 秒\n", .{seconds(t0)});
        try self.writeWave(pool, &decoder, codes.data, self.opts.out orelse "out.wav");
    }

    fn closeDecoder(decoder: *codec_mod.Decoder) void {
        if (decoder.trunk) |t| t.deinit();
        decoder.close();
    }

    fn writeWave(self: App, pool: *ThreadPool, decoder: *const codec_mod.Decoder, codes: []const i16, out: Path) !void {
        const t0 = nowNs();
        const wave = try decoder.decode(self.gpa, pool, codes);
        defer self.gpa.free(wave);
        const t_decode = seconds(t0);
        try wav.writePcm16(self.gpa, out, wave, codec_mod.SAMPLE_RATE);
        const audio = @as(f64, @floatFromInt(wave.len)) / codec_mod.SAMPLE_RATE;
        std.debug.print("復号: {d:.2} 秒、音声 {d:.2} 秒 (RTF {d:.3}) -> {s}\n", .{ t_decode, audio, t_decode / audio, out });
    }

    /// 声の行(あれば)とプロンプトをつないだ入力。声の行は、先頭の合図から参照音声までを丸ごと置き換える。
    fn prompt(self: App, model: *const Model, tok: *const tok_mod.SuperBPE, text: []const u8) ![]Input {
        var out: std.ArrayList(Input) = .empty;
        const rows = try tok_mod.buildTtsPromptRows(self.arena, tok, text, self.instructions(), self.opts.pauses);
        var from: usize = 0;
        if (self.opts.voice) |path| {
            const voice = try st_mod.SafeTensors.open(self.arena, path);
            const dim = model.cfg.dim;
            const values = try voice.sliceF32("rows");
            if (values.len == 0 or values.len % dim != 0) return error.TensorShapeMismatch;
            for (0..values.len / dim) |i| {
                // 声のファイルは間モードの印なしで作るので、プロンプトと同じ位置(system, tts の次)に足す。
                if (i == 2 and self.opts.pauses) try out.append(self.arena, asInput(rows[2]));
                try out.append(self.arena, .{ .row = values[i * dim ..][0..dim] });
            }
            from = if (self.opts.pauses) 3 else 2;
        }
        for (rows[from..]) |r| try out.append(self.arena, asInput(r));
        return out.toOwnedSlice(self.arena);
    }

    /// プロンプトのあとに、符号 [10, T] を生成したときと同じ入力の行を続ける。
    fn withSpeech(self: App, rows: []const Input, path: Path) ![]Input {
        const codes = try router_mod.readInt16Npy(self.arena, path);
        if (codes.rows != N_CODEBOOKS) return error.ShapeMismatch;
        const frames = codes.data.len / N_CODEBOOKS;
        const out = try self.arena.alloc(Input, rows.len + frames);
        @memcpy(out[0..rows.len], rows);
        for (out[rows.len..], 0..) |*o, j| o.* = .{ .tokens = .{
            .audio0 = @intCast(codes.data[j]),
            .audio1 = if (j == 0) cfg_mod.AUDIO_PAD else @intCast(codes.data[frames + j - 1]),
            .text = cfg_mod.TEXT_PAD,
        } };
        return out;
    }

    fn openModel(self: App) !Model {
        const cfg = try cfg_mod.ModelConfig.loadFile(self.arena, try self.file("config.json"));
        const dense = try self.file(std.mem.span(self.opts.dense));
        if (linux.access(dense, linux.F_OK) != 0) {
            std.debug.print("{s} がない。8 bit の重みは `yarimasune-zig quantize` で作る\n", .{dense});
            return error.MissingWeights;
        }
        var model = try Model.open(self.arena, dense, try self.file("lm_experts_nvfp4.safetensors"), cfg);
        if (self.opts.router) |path| {
            const mass = try router_mod.loadRouterMass(self.arena, path);
            try model.applyKeepPlan(try router_mod.computeNonuniformKeep(self.arena, mass, self.opts.avg_k, self.opts.min_k, self.opts.max_k));
        }
        return model;
    }

    /// 使う GPU。`--device cpu` のときと、auto で使えるものがないときは null。
    fn openGpu(self: App) !?*Gpu {
        if (self.opts.device == .cpu) return null;
        const gpu = try self.arena.create(Gpu);
        gpu.* = Gpu.open(if (self.opts.gpu_name) |n| std.mem.span(n) else null) catch |err| {
            try self.withoutGpu("LM と復号", err);
            return null;
        };
        std.debug.print("GPU: {s}\n", .{std.mem.sliceTo(&gpu.name, 0)});
        return gpu;
    }

    /// GPU に載せられなかったとき。auto なら知らせて CPU で続ける。
    fn withoutGpu(self: App, what: []const u8, err: anyerror) !void {
        if (self.opts.device == .gpu) return err;
        std.debug.print("{s}は CPU で計算する ({s})\n", .{ what, @errorName(err) });
    }

    fn engine(self: App, model: *const Model, pool: *ThreadPool, max_seq: usize, gpu: ?*Gpu) !Engine {
        return Engine.init(self.arena, model, pool, max_seq, gpu, self.opts.profile) catch |err| {
            if (gpu == null) return err;
            try self.withoutGpu("LM ", err);
            return .init(self.arena, model, pool, max_seq, null, false);
        };
    }

    /// デコーダを開き、できれば重い部分を GPU に載せる。
    fn openDecoder(self: App, pool: *ThreadPool, gpu: ?*Gpu) !codec_mod.Decoder {
        var decoder = try codec_mod.Decoder.open(self.gpa, try self.file("codec_decoder.safetensors"));
        errdefer decoder.close();
        const g = gpu orelse return decoder;
        const trunk = try self.arena.create(GpuTrunk);
        trunk.* = GpuTrunk.init(self.arena, g, pool, &decoder) catch |err| {
            try self.withoutGpu("復号", err);
            return decoder;
        };
        decoder.trunk = trunk;
        return decoder;
    }

    fn quantize(self: App, pool: *ThreadPool) !void {
        const src = try st_mod.SafeTensors.open(self.arena, try self.file("lm_dense.safetensors"));
        const out = try self.file(DENSE_Q8);
        const t0 = nowNs();
        try quantize_mod.convert(self.arena, self.gpa, pool, &src, out);
        std.debug.print("{s} を書いた ({d:.1} 秒)\n", .{ out, seconds(t0) });
    }

    fn logits(self: App, pool: *ThreadPool) !void {
        const model = try self.openModel();
        const tok = try tok_mod.SuperBPE.loadFile(self.arena, try self.file("tokenizer.json"));
        const list = try self.jobs();
        const all_rows = try self.arena.alloc([]Input, list.len);
        var longest: usize = 0;
        for (all_rows, list) |*rows, job| {
            rows.* = try self.prompt(&model, &tok, job.text);
            if (job.codes) |path| rows.* = try self.withSpeech(rows.*, path);
            longest = @max(longest, rows.len);
        }
        const gpu = try self.openGpu();
        defer if (gpu) |g| g.close();
        var lm = try self.engine(&model, pool, longest, gpu);
        defer lm.deinit();
        const width = N_CODEBOOKS * model.cfg.audioVocab();
        const all = try self.arena.alloc(f32, longest * width);
        for (all_rows, list) |rows, job| {
            try lm.reset();
            for (rows, 0..) |row, pos| try lm.step(row, pos, all[pos * width ..][0..width]);
            try files.write(job.out orelse return error.InvalidArgs, std.mem.sliceAsBytes(all[0 .. rows.len * width]));
        }
    }

    /// 声の行までを状態に入れ、その行数を返す。一度計算した結果は `cache_dir` に残して使い回す。
    fn voicePrefix(self: App, lm: *Engine, rows: []const Input) !usize {
        var len = rows.len;
        while (len > 0 and rows[len - 1] != .row) len -= 1;
        if (len == 0) return 0;
        _ = linux.mkdir(try self.arena.dupeSentinel(u8, self.cache_dir, 0), 0o755);
        const path = try std.fmt.allocPrintSentinel(self.arena, "{s}/{x:0>16}.voice", .{ self.cache_dir, prefix_mod.key(lm.model, rows[0..len]) }, 0);
        if (try prefix_mod.load(self.gpa, &lm.state, len, path)) {
            try lm.restore();
            return len;
        }
        for (rows[0..len], 0..) |row, pos| try lm.step(row, pos, null);
        try lm.save();
        try prefix_mod.save(self.gpa, &lm.state, len, path);
        return len;
    }

    /// 同じ入力列を2回通し、重みがメモリに載ったあとの2回目だけを測る。
    fn bench(self: App, pool: *ThreadPool) !void {
        const n = 40;
        const model = try self.openModel();
        const gpu = try self.openGpu();
        defer if (gpu) |g| g.close();
        var lm = try self.engine(&model, pool, n, gpu);
        defer lm.deinit();
        const scores = try self.arena.alloc(f32, N_CODEBOOKS * model.cfg.audioVocab());
        var ms: [n]f64 = undefined;
        for (0..2) |_| {
            try lm.reset();
            var rng = std.Random.DefaultPrng.init(self.opts.seed);
            for (&ms, 0..) |*t, pos| {
                const code = rng.random().uintLessThan(usize, cfg_mod.CODEBOOK_SIZE);
                const t0 = nowNs();
                try lm.step(.{ .tokens = .{ .audio0 = code, .audio1 = code, .text = cfg_mod.TEXT_PAD } }, pos, scores);
                t.* = 1000.0 * seconds(t0);
            }
        }
        std.mem.sort(f64, &ms, {}, std.sort.asc(f64));
        std.debug.print("1回: 中央値 {d:.1} ms、最速 {d:.1} ms、上位1割 {d:.1} ms (実時間に追いつくには {d:.1} ms)\n", .{ ms[n / 2], ms[0], ms[n * 9 / 10], 1000.0 / @as(f64, cfg_mod.FRAME_RATE) });
        if (self.opts.profile) if (lm.gpu) |g| {
            var times = try g.times();
            var it = times.iterator();
            while (it.next()) |e| std.debug.print("  {s:<10} {d:6.2} ms\n", .{ @tagName(e.key), e.value.* });
        };
    }

    fn speak(self: App, pool: *ThreadPool) !void {
        const t_start = nowNs();
        const list = try self.jobs();
        const model = try self.openModel();
        const tok = try tok_mod.SuperBPE.loadFile(self.arena, try self.file("tokenizer.json"));
        const lines = try self.arena.alloc(Line, list.len);
        var longest: usize = 0;
        for (lines, list) |*l, job| {
            l.* = .{ .job = job, .rows = try self.prompt(&model, &tok, job.text), .max_frames = self.opts.max_frames orelse try sampler_mod.chunkMaxFrames(job.text) };
            longest = @max(longest, l.rows.len + l.max_frames + N_CODEBOOKS);
        }
        const reader = try std.Thread.spawn(.{}, Model.preload, .{&model});
        defer reader.join();
        const gpu = try self.openGpu();
        defer if (gpu) |g| g.close();
        var lm = try self.engine(&model, pool, longest, gpu);
        defer lm.deinit();
        var decoder = try self.openDecoder(pool, gpu);
        defer closeDecoder(&decoder);
        std.debug.print("準備 {d:.2} 秒\n", .{seconds(t_start)});
        for (lines) |l| {
            try lm.reset();
            const codes = try self.generate(&lm, l);
            if (l.job.codes_out) |path| try router_mod.writeInt16Npy(self.gpa, path, codes, N_CODEBOOKS, codes.len / N_CODEBOOKS);
            try self.writeWave(pool, &decoder, codes, l.job.out orelse "out.wav");
        }
    }

    const Line = struct { job: Job, rows: []Input, max_frames: usize };

    /// 1文を話し、符号 [10, T] を返す。
    fn generate(self: App, lm: *Engine, l: Line) ![]i16 {
        const rows = l.rows;
        const scores = try self.arena.alloc(f32, N_CODEBOOKS * lm.model.cfg.audioVocab());
        const t_prefill = nowNs();
        const voice = try self.voicePrefix(lm, rows);
        for (rows[voice..], voice..) |row, pos| try lm.step(row, pos, if (pos + 1 == rows.len) scores else null);
        std.debug.print("プロンプト: {d} 行 (うち声 {d} 行) {d:.2} 秒\n", .{ rows.len, voice, seconds(t_prefill) });

        const sampling = sampler_mod.Sampling{
            .temperature = self.opts.temp,
            .top_k = self.opts.top_k,
            .top_p = self.opts.top_p,
            .repetition_penalty = self.opts.rep_penalty,
            .cb_temp = self.opts.cb_temp,
        };
        var sampler = sampler_mod.SamplerState.init();
        var rng = sampler_mod.Rng.init(l.job.seed orelse self.opts.seed);
        var span = sampler_mod.AudioSpan.init(l.max_frames);
        var frames: std.ArrayList([N_CODEBOOKS]i16) = .empty;
        const t_gen = nowNs();
        var steps: usize = 0;
        while (true) : (steps += 1) {
            const ctrl = span.controls();
            const codes = sampler.sampleRow(scores, sampling, rng.nextAudio(), ctrl.force, ctrl.allow_eoa);
            try span.push(self.arena, codes, &frames);
            if (span.isComplete()) break;
            const next = Input{ .tokens = .{ .audio0 = codes[0], .audio1 = codes[1], .text = cfg_mod.TEXT_PAD } };
            try lm.step(next, rows.len + steps, scores);
        }
        const t = seconds(t_gen);
        const audio = @as(f64, @floatFromInt(frames.items.len)) / cfg_mod.FRAME_RATE;
        std.debug.print("生成: {d} 回 {d:.2} 秒 (1回 {d:.1} ms)、音声 {d:.2} 秒 (RTF {d:.2})、終わり方 {s}\n", .{
            steps, t, 1000.0 * t / @as(f64, @floatFromInt(@max(steps, 1))), audio, t / audio, span.stopReason(),
        });
        const codes = try self.arena.alloc(i16, N_CODEBOOKS * frames.items.len);
        for (frames.items, 0..) |f, i| for (f, 0..) |v, c| {
            codes[c * frames.items.len + i] = v;
        };
        return codes;
    }
};

fn asInput(row: tok_mod.PromptRow) Input {
    return .{ .tokens = .{ .audio0 = row[0], .audio1 = row[1], .text = row[N_CODEBOOKS] } };
}

pub fn main(init: std.process.Init) !void {
    const args = init.minimal.args.vector;
    const command = if (args.len < 2) "help" else std.mem.span(args[1]);
    if (std.mem.eql(u8, command, "help") or std.mem.eql(u8, command, "--help")) return std.debug.print("{s}", .{USAGE});

    const arena = init.arena.allocator();
    const opts = try cli.parse(Options, args[2..]);
    const home = init.environ_map.get("HOME") orelse return error.MissingHome;
    const app = App{
        .arena = arena,
        .gpa = init.gpa,
        .opts = opts,
        .model_dir = if (opts.model_dir) |d| std.mem.span(d) else try std.fmt.allocPrint(arena, "{s}/.local/share/yarimasune/ZONOS3-Small", .{home}),
        .cache_dir = try std.fmt.allocPrint(arena, "{s}/.cache/yarimasune", .{home}),
    };
    if (std.mem.eql(u8, command, "tokenize")) return app.tokenize();
    if (std.mem.eql(u8, command, "inspect-router")) return app.inspectRouter();

    var pool: ThreadPool = undefined;
    try pool.init(opts.threads orelse pool_mod.physicalCores());
    defer pool.deinit();
    if (std.mem.eql(u8, command, "decode")) return app.decode(&pool);
    if (std.mem.eql(u8, command, "quantize")) return app.quantize(&pool);
    if (std.mem.eql(u8, command, "bench")) return app.bench(&pool);
    if (std.mem.eql(u8, command, "logits")) return app.logits(&pool);
    if (std.mem.eql(u8, command, "speak")) return app.speak(&pool);
    std.debug.print("知らない命令: {s}\n{s}", .{ command, USAGE });
    return error.InvalidArgs;
}

test {
    std.testing.refAllDecls(@This());
}
