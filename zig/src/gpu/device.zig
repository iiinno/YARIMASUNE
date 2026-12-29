//! Vulkan の装置1つと、計算に要る最小限の操作。特定の GPU を前提にせず、使えるメモリの種類は実行時に調べる。
const std = @import("std");
const vk = @import("vulkan.zig");
const matmul = @import("../math/matmul.zig");
const ThreadPool = @import("../pool.zig").ThreadPool;

const LIBRARY = "libvulkan.so.1";
const STAGING = 64 << 20;
const COPY_PIECE = 4 << 20;
/// バッファの中で、別々のものを置く間隔
pub const ALIGN = 256;
pub const MAX_GROUPS = 65535; // 1方向の作業グループの数。どの GPU でも使える上限
const WAIT_NS = 10 * std.time.ns_per_s;

pub const Buffer = struct {
    handle: vk.Object,
    memory: vk.Object,
    address: u64,
    size: u64,
    heap: u32,
    /// CPU から直接書けるときだけ。GPU 専用のメモリでは null。
    mapped: ?[]u8,
};

pub const Pipeline = struct { handle: vk.Object, layout: vk.Object };

/// バッファの中の書き込み先と、書く中身。
pub const Piece = struct { at: u64, bytes: []const u8 };

pub const Place = enum {
    /// GPU から速く読める場所。CPU から直接書ければなおよい。
    device,
    /// CPU が毎回少しだけ書く場所。
    upload,
    /// CPU が読む場所。
    readback,
};

fn check(result: vk.Result) !void {
    return switch (result) {
        0 => {},
        vk.OUT_OF_HOST_MEMORY, vk.OUT_OF_DEVICE_MEMORY => error.OutOfGpuMemory,
        else => error.VulkanFailed,
    };
}

pub const Gpu = struct {
    lib: std.DynLib,
    api: vk.Api,
    instance: vk.Handle,
    device: vk.Handle,
    queue: vk.Handle,
    pool: vk.Object,
    fence: vk.Object,
    memory: vk.MemoryProperties,
    used: [16]u64 = @splat(0),
    name: [256]u8,
    kind: vk.DeviceType,
    /// タイムスタンプ1目盛りのナノ秒。0 なら測れない。
    tick_ns: f32,
    /// 16 bit の浮動小数点数で計算できるか。
    half: bool,
    staging: ?Buffer = null,
    /// GPU が応答しなくなった。片付けの命令も返ってこないことがあるので、以後は何も頼まない。
    lost: bool = false,

    const Found = struct { device: vk.Handle, family: u32, properties: vk.PhysicalDeviceProperties, timestamps: bool, half: bool, score: u32 };

    /// 条件に合う GPU のうち、独立した GPU を優先して1つ開く。`want` は名前の一部。
    pub fn open(want: ?[]const u8) !Gpu {
        var lib = std.DynLib.open(LIBRARY) catch return error.NoVulkan;
        errdefer lib.close();
        const get = lib.lookup(vk.GetInstanceProcAddr, "vkGetInstanceProcAddr") orelse return error.NoVulkan;
        const global = try vk.load(vk.Global, get, null);
        var instance: vk.Handle = null;
        const app = vk.ApplicationInfo{};
        try check(global.vkCreateInstance(&.{ .app = &app }, null, &instance));
        const api = try vk.load(vk.Api, get, instance);
        errdefer api.vkDestroyInstance(instance, null);

        const found = try pick(api, instance, want) orelse return error.NoSuitableGpu;
        const priority: f32 = 1.0;
        const queue_info = vk.DeviceQueueCreateInfo{ .family = found.family, .priorities = @ptrCast(&priority) };
        var features11 = vk.Vulkan11Features{ .storage_16bit = @intFromBool(found.half) };
        const features = vk.Vulkan12Features{ .next = &features11, .buffer_device_address = 1, .shader_float16 = @intFromBool(found.half) };
        var device: vk.Handle = null;
        try check(api.vkCreateDevice(found.device, &.{ .next = &features, .queues = &queue_info }, null, &device));
        errdefer api.vkDestroyDevice(device, null);

        var self = Gpu{
            .lib = lib,
            .api = api,
            .instance = instance,
            .device = device,
            .queue = null,
            .pool = vk.NONE,
            .fence = vk.NONE,
            .memory = undefined,
            .name = found.properties.name,
            .kind = found.properties.type,
            .tick_ns = if (found.timestamps) found.properties.limits.timestamp_period else 0.0,
            .half = found.half,
        };
        api.vkGetDeviceQueue(device, found.family, 0, &self.queue);
        api.vkGetPhysicalDeviceMemoryProperties(found.device, &self.memory);
        try check(api.vkCreateCommandPool(device, &.{ .family = found.family }, null, &self.pool));
        errdefer api.vkDestroyCommandPool(device, self.pool, null);
        try check(api.vkCreateFence(device, &.{}, null, &self.fence));
        return self;
    }

    fn pick(api: vk.Api, instance: vk.Handle, want: ?[]const u8) !?Found {
        var devices: [16]vk.Handle = undefined;
        var count: u32 = devices.len;
        const rc = api.vkEnumeratePhysicalDevices(instance, &count, &devices);
        if (rc < 0) try check(rc);
        var best: ?Found = null;
        for (devices[0..count]) |device| {
            const found = inspect(api, device) orelse continue;
            if (want) |w| if (std.mem.indexOf(u8, std.mem.sliceTo(&found.properties.name, 0), w) == null) continue;
            if (best == null or found.score > best.?.score) best = found;
        }
        return best;
    }

    /// 要る機能: バッファのアドレスを直接渡せることと、計算シェーダでのサブグループの和。
    fn inspect(api: vk.Api, device: vk.Handle) ?Found {
        var subgroups = vk.SubgroupProperties{};
        var props = vk.PhysicalDeviceProperties2{ .next = &subgroups, .properties = undefined };
        api.vkGetPhysicalDeviceProperties2(device, &props);
        const p = props.properties;
        if (p.api_version < vk.API_1_2) return null;
        var features11 = vk.Vulkan11Features{};
        var features12 = vk.Vulkan12Features{ .next = &features11 };
        var features = vk.PhysicalDeviceFeatures2{ .next = &features12 };
        api.vkGetPhysicalDeviceFeatures2(device, &features);
        if (features12.buffer_device_address == 0) return null;
        if (subgroups.stages & vk.SHADER_STAGE_COMPUTE == 0 or subgroups.operations & vk.SUBGROUP_ARITHMETIC == 0) return null;
        const score: u32 = switch (p.type) {
            .discrete => 4,
            .integrated => 3,
            .virtual => 2,
            .cpu => return null, // CPU で Vulkan を真似るものは、CPU 用の計算より遅い
            else => 1,
        };
        var families: [16]vk.QueueFamily = undefined;
        var count: u32 = families.len;
        api.vkGetPhysicalDeviceQueueFamilyProperties(device, &count, &families);
        var family: ?u32 = null;
        for (families[0..count], 0..) |f, i| {
            if (f.flags & vk.QUEUE_COMPUTE == 0) continue;
            // 画面の描画と別の列があれば、そちらを使う。
            if (family == null or f.flags & vk.QUEUE_GRAPHICS == 0) family = @intCast(i);
            if (f.flags & vk.QUEUE_GRAPHICS == 0) break;
        }
        const chosen = family orelse return null;
        return .{ .device = device, .family = chosen, .properties = p, .timestamps = families[chosen].timestamp_bits == 64, .half = features11.storage_16bit != 0 and features12.shader_float16 != 0, .score = score };
    }

    pub fn close(self: *Gpu) void {
        if (self.lost) return;
        if (self.staging) |*s| self.destroyBuffer(s);
        self.api.vkDestroyFence(self.device, self.fence, null);
        self.api.vkDestroyCommandPool(self.device, self.pool, null);
        self.api.vkDestroyDevice(self.device, null);
        self.api.vkDestroyInstance(self.instance, null);
        self.lib.close();
    }

    pub fn createBuffer(self: *Gpu, size: u64, place: Place) !Buffer {
        const M = vk.Memory;
        const host = M.HOST_VISIBLE | M.HOST_COHERENT;
        const wants: []const u32 = switch (place) {
            // 最後の候補は、CPU と GPU がメモリを共有する PC で、GPU 用の枠が足りないときに使う。
            .device => if (self.kind == .integrated) &.{ M.DEVICE_LOCAL | host, M.DEVICE_LOCAL, host } else &.{ M.DEVICE_LOCAL | host, M.DEVICE_LOCAL },
            .upload => &.{ M.DEVICE_LOCAL | host, host },
            .readback => &.{ host | M.HOST_CACHED, host },
        };
        var handle: vk.Object = vk.NONE;
        const usage = vk.Usage.STORAGE | vk.Usage.DEVICE_ADDRESS | vk.Usage.TRANSFER_SRC | vk.Usage.TRANSFER_DST;
        try check(self.api.vkCreateBuffer(self.device, &.{ .size = size, .usage = usage }, null, &handle));
        errdefer self.api.vkDestroyBuffer(self.device, handle, null);
        var need: vk.MemoryRequirements = undefined;
        self.api.vkGetBufferMemoryRequirements(self.device, handle, &need);
        const flags = vk.MemoryAllocateFlagsInfo{};
        for (wants) |want| for (self.memory.types[0..self.memory.n_types], 0..) |t, i| {
            if (need.type_bits & (@as(u32, 1) << @intCast(i)) == 0 or t.flags & want != want) continue;
            // 枠いっぱいまで取ると、画面の描画に要る分がなくなる。
            if (self.used[t.heap] + need.size > self.memory.heaps[t.heap].size / 20 * 19) continue;
            var memory: vk.Object = vk.NONE;
            check(self.api.vkAllocateMemory(self.device, &.{ .next = &flags, .size = need.size, .memory_type = @intCast(i) }, null, &memory)) catch continue;
            errdefer self.api.vkFreeMemory(self.device, memory, null);
            try check(self.api.vkBindBufferMemory(self.device, handle, memory, 0));
            var ptr: ?[*]u8 = null;
            if (t.flags & host == host) try check(self.api.vkMapMemory(self.device, memory, 0, size, 0, &ptr));
            self.used[t.heap] += need.size;
            return .{
                .handle = handle,
                .memory = memory,
                .address = self.api.vkGetBufferDeviceAddress(self.device, &.{ .buffer = handle }),
                .size = need.size,
                .heap = t.heap,
                .mapped = if (ptr) |p| p[0..size] else null,
            };
        };
        return error.OutOfGpuMemory;
    }

    pub fn destroyBuffer(self: *Gpu, b: *Buffer) void {
        if (self.lost) return;
        self.api.vkDestroyBuffer(self.device, b.handle, null);
        self.api.vkFreeMemory(self.device, b.memory, null);
        self.used[b.heap] -= b.size;
        b.* = undefined;
    }

    /// `constants` は、シェーダの constant_id 0, 1, ... の値。
    pub fn createPipeline(self: *Gpu, comptime Push: type, code: []align(4) const u8, constants: []const u32) !Pipeline {
        comptime std.debug.assert(@sizeOf(Push) <= 128); // どの GPU でも使える上限
        var module: vk.Object = vk.NONE;
        try check(self.api.vkCreateShaderModule(self.device, &.{ .size = code.len, .code = @ptrCast(code.ptr) }, null, &module));
        defer self.api.vkDestroyShaderModule(self.device, module, null);
        const range = vk.PushConstantRange{ .size = @sizeOf(Push) };
        var layout: vk.Object = vk.NONE;
        try check(self.api.vkCreatePipelineLayout(self.device, &.{ .ranges = &range }, null, &layout));
        errdefer self.api.vkDestroyPipelineLayout(self.device, layout, null);
        var entries: [8]vk.SpecializationMapEntry = undefined;
        for (entries[0..constants.len], 0..) |*e, i| e.* = .{ .id = @intCast(i), .offset = @intCast(4 * i) };
        const special = vk.SpecializationInfo{ .n_entries = @intCast(constants.len), .entries = &entries, .size = 4 * constants.len, .data = @ptrCast(constants.ptr) };
        var handle: vk.Object = vk.NONE;
        try check(self.api.vkCreateComputePipelines(self.device, vk.NONE, 1, &.{ .stage = .{ .module = module, .specialization = &special }, .layout = layout }, null, &handle));
        return .{ .handle = handle, .layout = layout };
    }

    pub fn destroyPipeline(self: *Gpu, p: Pipeline) void {
        if (self.lost) return;
        self.api.vkDestroyPipeline(self.device, p.handle, null);
        self.api.vkDestroyPipelineLayout(self.device, p.layout, null);
    }

    pub fn record(self: *Gpu) !Recorder {
        var commands: vk.Handle = null;
        try check(self.api.vkAllocateCommandBuffers(self.device, &.{ .pool = self.pool }, &commands));
        errdefer self.api.vkFreeCommandBuffers(self.device, self.pool, 1, &commands);
        try check(self.api.vkBeginCommandBuffer(commands, &.{}));
        return .{ .api = &self.api, .commands = commands };
    }

    pub fn free(self: *Gpu, commands: vk.Handle) void {
        if (self.lost) return;
        self.api.vkFreeCommandBuffers(self.device, self.pool, 1, &commands);
    }

    /// 並べたコマンドを順に実行し、終わるまで待つ。
    pub fn run(self: *Gpu, commands: []const vk.Handle) !void {
        try check(self.api.vkQueueSubmit(self.queue, 1, &.{ .n_commands = @intCast(commands.len), .commands = commands.ptr }, self.fence));
        const rc = self.api.vkWaitForFences(self.device, 1, &self.fence, 1, WAIT_NS);
        if (rc != 0) {
            self.lost = true;
            return error.GpuHung;
        }
        try check(self.api.vkResetFences(self.device, 1, &self.fence));
    }

    fn staged(self: *Gpu) !Buffer {
        if (self.staging == null) self.staging = try self.createBuffer(STAGING, .readback);
        return self.staging.?;
    }

    fn copyNow(self: *Gpu, src: Buffer, src_at: u64, dst: Buffer, dst_at: u64, size: u64) !void {
        var r = try self.record();
        defer self.free(r.commands);
        self.api.vkCmdCopyBuffer(r.commands, src.handle, dst.handle, 1, &.{ .src = src_at, .dst = dst_at, .size = size });
        r.barrier();
        try self.run(&.{try r.end()});
    }

    /// CPU の値をバッファへ書く。
    pub fn write(self: *Gpu, pool: *ThreadPool, dst: Buffer, pieces: []const Piece) !void {
        for (pieces) |p| {
            if (dst.mapped) |m| {
                copyParallel(pool, m[p.at..][0..p.bytes.len], p.bytes);
                continue;
            }
            const stage = try self.staged();
            var off: u64 = 0;
            while (off < p.bytes.len) : (off += STAGING) {
                const n = @min(STAGING, p.bytes.len - off);
                copyParallel(pool, stage.mapped.?[0..n], p.bytes[off..][0..n]);
                try self.copyNow(stage, 0, dst, p.at + off, n);
            }
        }
    }

    /// バッファの値を CPU へ読む。CPU から直接読むと遅いメモリがあるので、必ず読み取り用の場所を通す。
    pub fn read(self: *Gpu, pool: *ThreadPool, dst: []u8, src: Buffer, at: u64) !void {
        const stage = try self.staged();
        var off: u64 = 0;
        while (off < dst.len) : (off += STAGING) {
            const n = @min(STAGING, dst.len - off);
            try self.copyNow(src, at + off, stage, 0, n);
            copyParallel(pool, dst[off..][0..n], stage.mapped.?[0..n]);
        }
    }
};

/// `zig build shaders` で作った SPIR-V
pub fn shader(comptime name: []const u8) []align(4) const u8 {
    const code align(4) = @embedFile("shaders/" ++ name ++ ".spv").*;
    return &struct {
        const data align(4) = code;
    }.data;
}

/// 1つのバッファにまとめて置くものを集める。返すのはバッファの先頭からの位置。
pub const Pack = struct {
    arena: std.mem.Allocator,
    pieces: std.ArrayList(Piece) = .empty,
    size: u64 = 0,

    pub fn add(self: *Pack, bytes: []const u8) !u64 {
        const at = try self.join(bytes);
        self.size = std.mem.alignForward(u64, self.size, ALIGN);
        return at;
    }

    /// 直前のものに隙間なく続ける。
    pub fn join(self: *Pack, bytes: []const u8) !u64 {
        const at = self.size;
        try self.pieces.append(self.arena, .{ .at = at, .bytes = bytes });
        self.size += bytes.len;
        return at;
    }

    pub fn values(self: *Pack, v: []align(1) const f32) !u64 {
        return self.add(std.mem.sliceAsBytes(v));
    }
};

/// `total` 個を `each` 個ずつ受け持つのに要る作業グループの数
pub fn groups(total: usize, each: usize) usize {
    return (total + each - 1) / each;
}

fn copyParallel(pool: *ThreadPool, dst: []u8, src: []const u8) void {
    const Job = struct {
        dst: []u8,
        src: []const u8,
        fn run(c: *const @This(), i: usize) void {
            const at = i * COPY_PIECE;
            const n = @min(COPY_PIECE, c.src.len - at);
            @memcpy(c.dst[at..][0..n], c.src[at..][0..n]);
        }
    };
    const job = Job{ .dst = dst, .src = src };
    matmul.parallelFor(pool, matmul.panels(src.len, COPY_PIECE), &job, Job.run);
}

/// コマンドを並べる。一度並べたものは何度でも実行できる。
pub const Recorder = struct {
    api: *const vk.Api,
    commands: vk.Handle,
    /// 渡すと、`mark` ごとに時刻を残す。
    queries: vk.Object = vk.NONE,
    n_marks: u32 = 0,

    pub fn dispatch(self: *Recorder, p: Pipeline, push: anytype, x: usize, y: usize) void {
        std.debug.assert(x <= MAX_GROUPS and y <= MAX_GROUPS);
        self.api.vkCmdBindPipeline(self.commands, vk.BIND_COMPUTE, p.handle);
        self.api.vkCmdPushConstants(self.commands, p.layout, vk.SHADER_STAGE_COMPUTE, 0, @sizeOf(@TypeOf(push)), &push);
        self.api.vkCmdDispatch(self.commands, @intCast(x), @intCast(y), 1);
    }

    /// ここまでの書き込みを、これ以降の読み書きから見えるようにする。
    pub fn barrier(self: *Recorder) void {
        const A = vk.Access;
        const work = vk.Stage.COMPUTE | vk.Stage.TRANSFER;
        self.api.vkCmdPipelineBarrier(self.commands, work, work | vk.Stage.HOST, 0, 1, &.{
            .src = A.SHADER_WRITE | A.TRANSFER_WRITE,
            .dst = A.SHADER_READ | A.SHADER_WRITE | A.TRANSFER_READ | A.TRANSFER_WRITE | A.HOST_READ,
        }, 0, null, 0, null);
    }

    pub fn zero(self: *Recorder, b: Buffer) void {
        self.api.vkCmdFillBuffer(self.commands, b.handle, 0, std.math.maxInt(u64), 0);
    }

    pub fn mark(self: *Recorder) void {
        if (self.queries == vk.NONE) return;
        self.api.vkCmdWriteTimestamp(self.commands, vk.Stage.COMPUTE, self.queries, self.n_marks);
        self.n_marks += 1;
    }

    pub fn end(self: *Recorder) !vk.Handle {
        try check(self.api.vkEndCommandBuffer(self.commands));
        return self.commands;
    }
};
