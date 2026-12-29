const std = @import("std");
const linux = std.os.linux;

pub const MAX_THREADS: usize = 16;

/// 物理コアの数。計算はメモリ待ちが大半なので、同じコアの2本目のスレッドを使っても速くならない。
pub fn physicalCores() usize {
    var cores: usize = 0;
    for (0..1024) |cpu| {
        var path: [96]u8 = undefined;
        const name = std.fmt.bufPrintSentinel(&path, "/sys/devices/system/cpu/cpu{d}/topology/thread_siblings_list", .{cpu}, 0) catch unreachable;
        const rc: isize = @bitCast(linux.open(name, .{ .ACCMODE = .RDONLY }, 0));
        if (rc < 0) break;
        const fd: i32 = @intCast(rc);
        defer _ = linux.close(fd);
        var buf: [64]u8 = undefined;
        const n: isize = @bitCast(linux.read(fd, &buf, buf.len));
        if (n <= 0) break;
        // "0,8" や "0-1" のように、同じコアの番号が並ぶ。先頭の番号のときだけ数える。
        var it = std.mem.tokenizeAny(u8, buf[0..@intCast(n)], ",-\n");
        const first = std.fmt.parseInt(usize, it.next() orelse break, 10) catch break;
        if (first == cpu) cores += 1;
    }
    if (cores == 0) cores = std.Thread.getCpuCount() catch 4;
    return @min(cores, MAX_THREADS);
}

test "物理コアの数は、論理コアの数を超えない" {
    const n = physicalCores();
    try std.testing.expect(n >= 1 and n <= try std.Thread.getCpuCount());
}

/// Persistent low-latency worker pool for parallel matvec / MoE dispatch.
/// Avoids OS thread spawn overhead on every layer (48 layers x 15 Hz = 720 dispatches/sec).
pub const ThreadPool = struct {
    n_threads: usize,
    workers: [MAX_THREADS]std.Thread = undefined,
    generation: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    remaining: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    stop: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

    task_fn: ?*const fn (ctx: *anyopaque, tid: usize, n_threads: usize) void = null,
    task_ctx: *anyopaque = undefined,

    pub fn init(self: *ThreadPool, n_threads: usize) !void {
        const clamped = std.math.clamp(n_threads, 1, MAX_THREADS);
        self.* = .{ .n_threads = clamped };
        // Main thread is tid=0; spawn (n_threads - 1) background workers for tid=1..n_threads-1.
        for (1..clamped) |tid| {
            self.workers[tid] = try std.Thread.spawn(.{}, workerLoop, .{ self, tid });
        }
    }

    pub fn deinit(self: *ThreadPool) void {
        self.stop.store(1, .release);
        _ = self.generation.fetchAdd(1, .acq_rel);
        _ = linux.futex_3arg(
            @ptrCast(&self.generation.raw),
            .{ .cmd = .WAKE, .private = true },
            std.math.maxInt(i32),
        );
        for (1..self.n_threads) |tid| {
            self.workers[tid].join();
        }
    }

    pub fn run(
        self: *ThreadPool,
        ctx: anytype,
        comptime func: fn (ctx: @TypeOf(ctx), tid: usize, n_threads: usize) void,
    ) void {
        if (self.n_threads == 1) {
            func(ctx, 0, 1);
            return;
        }
        const Wrapper = struct {
            fn call(raw: *anyopaque, tid: usize, n: usize) void {
                const typed: @TypeOf(ctx) = @ptrCast(@alignCast(raw));
                func(typed, tid, n);
            }
        };
        self.task_ctx = @ptrCast(@constCast(ctx));
        self.task_fn = &Wrapper.call;
        self.remaining.store(@intCast(self.n_threads - 1), .release);
        _ = self.generation.fetchAdd(1, .acq_rel);
        _ = linux.futex_3arg(
            @ptrCast(&self.generation.raw),
            .{ .cmd = .WAKE, .private = true },
            std.math.maxInt(i32),
        );

        // Execute tid=0 on caller thread
        func(ctx, 0, self.n_threads);

        // Wait for workers (short spin for sub-millisecond layers, then futex wait)
        var spins: usize = 0;
        while (true) {
            const rem = self.remaining.load(.acquire);
            if (rem == 0) break;
            if (spins < 4096) {
                std.atomic.spinLoopHint();
                spins += 1;
            } else {
                _ = linux.futex_4arg(
                    @ptrCast(&self.remaining.raw),
                    .{ .cmd = .WAIT, .private = true },
                    rem,
                    null,
                );
            }
        }
    }

    fn workerLoop(self: *ThreadPool, tid: usize) void {
        var seen_gen: u32 = 0;
        while (true) {
            var spins: usize = 0;
            while (true) {
                const cur = self.generation.load(.acquire);
                if (cur != seen_gen) {
                    seen_gen = cur;
                    break;
                }
                if (spins < 2048) {
                    std.atomic.spinLoopHint();
                    spins += 1;
                } else {
                    _ = linux.futex_4arg(
                        @ptrCast(&self.generation.raw),
                        .{ .cmd = .WAIT, .private = true },
                        seen_gen,
                        null,
                    );
                }
            }
            if (self.stop.load(.acquire) != 0) return;
            if (self.task_fn) |f| {
                f(self.task_ctx, tid, self.n_threads);
            }
            if (self.remaining.fetchSub(1, .acq_rel) == 1) {
                _ = linux.futex_4arg(
                    @ptrCast(&self.remaining.raw),
                    .{ .cmd = .WAKE, .private = true },
                    1,
                    null,
                );
            }
        }
    }
};

test "thread pool dispatches work across 8 threads" {
    var pool: ThreadPool = undefined;
    try pool.init(8);
    defer pool.deinit();

    var slots: [8]usize = @splat(0);
    const Ctx = struct { slots: *[8]usize };
    var ctx = Ctx{ .slots = &slots };

    for (0..20) |_| {
        pool.run(&ctx, struct {
            fn work(c: *Ctx, tid: usize, _: usize) void {
                c.slots[tid] += 1;
            }
        }.work);
    }

    for (slots) |v| {
        try std.testing.expectEqual(@as(usize, 20), v);
    }
}
