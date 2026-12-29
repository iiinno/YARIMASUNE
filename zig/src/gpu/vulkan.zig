//! Vulkan 1.2 のうち、計算だけに使う分の宣言。libvulkan は実行時に探すので、ビルドにヘッダは要らない。
const std = @import("std");

pub const Handle = ?*opaque {};
/// ディスパッチできないハンドル(バッファなど)は、32 bit の環境でも 64 bit の整数になる。
pub const Object = u64;
pub const Result = i32;
pub const NONE: Object = 0;

pub const OUT_OF_HOST_MEMORY: Result = -1;
pub const OUT_OF_DEVICE_MEMORY: Result = -2;

pub const API_1_2: u32 = (1 << 22) | (2 << 12);
pub const QUEUE_GRAPHICS: u32 = 1;
pub const QUEUE_COMPUTE: u32 = 2;
pub const SHADER_STAGE_COMPUTE: u32 = 32;
pub const BIND_COMPUTE: u32 = 1;
pub const SUBGROUP_ARITHMETIC: u32 = 4;

pub const DeviceType = enum(u32) { other, integrated, discrete, virtual, cpu, _ };

pub const Memory = struct {
    pub const DEVICE_LOCAL: u32 = 1;
    pub const HOST_VISIBLE: u32 = 2;
    pub const HOST_COHERENT: u32 = 4;
    pub const HOST_CACHED: u32 = 8;
};

pub const Usage = struct {
    pub const TRANSFER_SRC: u32 = 1;
    pub const TRANSFER_DST: u32 = 2;
    pub const STORAGE: u32 = 32;
    pub const DEVICE_ADDRESS: u32 = 131072;
};

pub const Stage = struct {
    pub const COMPUTE: u32 = 2048;
    pub const TRANSFER: u32 = 4096;
    pub const HOST: u32 = 16384;
};

pub const Access = struct {
    pub const SHADER_READ: u32 = 32;
    pub const SHADER_WRITE: u32 = 64;
    pub const TRANSFER_READ: u32 = 2048;
    pub const TRANSFER_WRITE: u32 = 4096;
    pub const HOST_READ: u32 = 8192;
};

pub const ApplicationInfo = extern struct {
    type: u32 = 0,
    next: ?*const anyopaque = null,
    app_name: ?[*:0]const u8 = null,
    app_version: u32 = 0,
    engine_name: ?[*:0]const u8 = null,
    engine_version: u32 = 0,
    api_version: u32 = API_1_2,
};

pub const InstanceCreateInfo = extern struct {
    type: u32 = 1,
    next: ?*const anyopaque = null,
    flags: u32 = 0,
    app: *const ApplicationInfo,
    n_layers: u32 = 0,
    layers: ?[*]const [*:0]const u8 = null,
    n_extensions: u32 = 0,
    extensions: ?[*]const [*:0]const u8 = null,
};

pub const PhysicalDeviceProperties = extern struct {
    api_version: u32,
    driver_version: u32,
    vendor: u32,
    device: u32,
    type: DeviceType,
    name: [256]u8,
    cache_uuid: [16]u8,
    limits: extern struct { skipped: [53]u64, timestamp_period: f32, rest: [19]u32 },
    sparse: [5]u32,
};

pub const SubgroupProperties = extern struct {
    type: u32 = 1000094000,
    next: ?*anyopaque = null,
    size: u32 = 0,
    stages: u32 = 0,
    operations: u32 = 0,
    quad_in_all_stages: u32 = 0,
};

pub const PhysicalDeviceProperties2 = extern struct {
    type: u32 = 1000059001,
    next: ?*anyopaque = null,
    properties: PhysicalDeviceProperties,
};

pub const Vulkan11Features = extern struct {
    type: u32 = 49,
    next: ?*anyopaque = null,
    storage_16bit: u32 = 0,
    rest: [11]u32 = @splat(0),
};

pub const Vulkan12Features = extern struct {
    type: u32 = 51,
    next: ?*anyopaque = null,
    before: [7]u32 = @splat(0),
    shader_float16: u32 = 0,
    between: [30]u32 = @splat(0),
    buffer_device_address: u32 = 0,
    after: [8]u32 = @splat(0),
};

pub const PhysicalDeviceFeatures2 = extern struct {
    type: u32 = 1000059000,
    next: ?*anyopaque = null,
    features: [55]u32 = @splat(0),
};

pub const MemoryProperties = extern struct {
    n_types: u32,
    types: [32]extern struct { flags: u32, heap: u32 },
    n_heaps: u32,
    heaps: [16]extern struct { size: u64, flags: u32 },
};

pub const QueueFamily = extern struct { flags: u32, count: u32, timestamp_bits: u32, granularity: [3]u32 };

pub const DeviceQueueCreateInfo = extern struct {
    type: u32 = 2,
    next: ?*const anyopaque = null,
    flags: u32 = 0,
    family: u32,
    count: u32 = 1,
    priorities: [*]const f32,
};

pub const DeviceCreateInfo = extern struct {
    type: u32 = 3,
    next: ?*const anyopaque = null,
    flags: u32 = 0,
    n_queues: u32 = 1,
    queues: *const DeviceQueueCreateInfo,
    n_layers: u32 = 0,
    layers: ?*const anyopaque = null,
    n_extensions: u32 = 0,
    extensions: ?*const anyopaque = null,
    features: ?*const anyopaque = null,
};

pub const BufferCreateInfo = extern struct {
    type: u32 = 12,
    next: ?*const anyopaque = null,
    flags: u32 = 0,
    size: u64,
    usage: u32,
    sharing: u32 = 0,
    n_families: u32 = 0,
    families: ?*const u32 = null,
};

pub const MemoryRequirements = extern struct { size: u64, alignment: u64, type_bits: u32 };

pub const MemoryAllocateFlagsInfo = extern struct { type: u32 = 1000060000, next: ?*const anyopaque = null, flags: u32 = 2, device_mask: u32 = 0 };

pub const MemoryAllocateInfo = extern struct { type: u32 = 5, next: ?*const anyopaque = null, size: u64, memory_type: u32 };

pub const BufferDeviceAddressInfo = extern struct { type: u32 = 1000244001, next: ?*const anyopaque = null, buffer: Object };

pub const ShaderModuleCreateInfo = extern struct { type: u32 = 16, next: ?*const anyopaque = null, flags: u32 = 0, size: usize, code: [*]const u32 };

pub const SpecializationMapEntry = extern struct { id: u32, offset: u32, size: usize = 4 };

pub const SpecializationInfo = extern struct { n_entries: u32, entries: [*]const SpecializationMapEntry, size: usize, data: *const anyopaque };

pub const PipelineShaderStageCreateInfo = extern struct {
    type: u32 = 18,
    next: ?*const anyopaque = null,
    flags: u32 = 0,
    stage: u32 = SHADER_STAGE_COMPUTE,
    module: Object,
    name: [*:0]const u8 = "main",
    specialization: ?*const SpecializationInfo = null,
};

pub const ComputePipelineCreateInfo = extern struct {
    type: u32 = 29,
    next: ?*const anyopaque = null,
    flags: u32 = 0,
    stage: PipelineShaderStageCreateInfo,
    layout: Object,
    base: Object = NONE,
    base_index: i32 = -1,
};

pub const PushConstantRange = extern struct { stages: u32 = SHADER_STAGE_COMPUTE, offset: u32 = 0, size: u32 };

pub const PipelineLayoutCreateInfo = extern struct {
    type: u32 = 30,
    next: ?*const anyopaque = null,
    flags: u32 = 0,
    n_sets: u32 = 0,
    sets: ?*const Object = null,
    n_ranges: u32 = 1,
    ranges: *const PushConstantRange,
};

pub const CommandPoolCreateInfo = extern struct { type: u32 = 39, next: ?*const anyopaque = null, flags: u32 = 0, family: u32 };

pub const CommandBufferAllocateInfo = extern struct { type: u32 = 40, next: ?*const anyopaque = null, pool: Object, level: u32 = 0, count: u32 = 1 };

pub const CommandBufferBeginInfo = extern struct { type: u32 = 42, next: ?*const anyopaque = null, flags: u32 = 0, inheritance: ?*const anyopaque = null };

pub const MemoryBarrier = extern struct { type: u32 = 46, next: ?*const anyopaque = null, src: u32, dst: u32 };

pub const BufferCopy = extern struct { src: u64, dst: u64, size: u64 };

pub const SubmitInfo = extern struct {
    type: u32 = 4,
    next: ?*const anyopaque = null,
    n_wait: u32 = 0,
    wait: ?*const Object = null,
    wait_stages: ?*const u32 = null,
    n_commands: u32,
    commands: [*]const Handle,
    n_signal: u32 = 0,
    signal: ?*const Object = null,
};

pub const FenceCreateInfo = extern struct { type: u32 = 8, next: ?*const anyopaque = null, flags: u32 = 0 };

pub const QueryPoolCreateInfo = extern struct { type: u32 = 11, next: ?*const anyopaque = null, flags: u32 = 0, query_type: u32 = 2, count: u32, statistics: u32 = 0 };

const Alloc = ?*const anyopaque;

pub const GetInstanceProcAddr = *const fn (Handle, [*:0]const u8) callconv(.c) ?*const anyopaque;

/// インスタンスを作るための入口。
pub const Global = struct {
    vkCreateInstance: *const fn (*const InstanceCreateInfo, Alloc, *Handle) callconv(.c) Result,
};

/// 残り全部。どれも Vulkan 1.2 の本体にあるので、必ず見つかる。
pub const Api = struct {
    vkDestroyInstance: *const fn (Handle, Alloc) callconv(.c) void,
    vkEnumeratePhysicalDevices: *const fn (Handle, *u32, ?[*]Handle) callconv(.c) Result,
    vkGetPhysicalDeviceProperties2: *const fn (Handle, *PhysicalDeviceProperties2) callconv(.c) void,
    vkGetPhysicalDeviceFeatures2: *const fn (Handle, *PhysicalDeviceFeatures2) callconv(.c) void,
    vkGetPhysicalDeviceMemoryProperties: *const fn (Handle, *MemoryProperties) callconv(.c) void,
    vkGetPhysicalDeviceQueueFamilyProperties: *const fn (Handle, *u32, ?[*]QueueFamily) callconv(.c) void,
    vkCreateDevice: *const fn (Handle, *const DeviceCreateInfo, Alloc, *Handle) callconv(.c) Result,
    vkDestroyDevice: *const fn (Handle, Alloc) callconv(.c) void,
    vkGetDeviceQueue: *const fn (Handle, u32, u32, *Handle) callconv(.c) void,
    vkCreateBuffer: *const fn (Handle, *const BufferCreateInfo, Alloc, *Object) callconv(.c) Result,
    vkDestroyBuffer: *const fn (Handle, Object, Alloc) callconv(.c) void,
    vkGetBufferMemoryRequirements: *const fn (Handle, Object, *MemoryRequirements) callconv(.c) void,
    vkAllocateMemory: *const fn (Handle, *const MemoryAllocateInfo, Alloc, *Object) callconv(.c) Result,
    vkFreeMemory: *const fn (Handle, Object, Alloc) callconv(.c) void,
    vkBindBufferMemory: *const fn (Handle, Object, Object, u64) callconv(.c) Result,
    vkMapMemory: *const fn (Handle, Object, u64, u64, u32, *?[*]u8) callconv(.c) Result,
    vkGetBufferDeviceAddress: *const fn (Handle, *const BufferDeviceAddressInfo) callconv(.c) u64,
    vkCreateShaderModule: *const fn (Handle, *const ShaderModuleCreateInfo, Alloc, *Object) callconv(.c) Result,
    vkDestroyShaderModule: *const fn (Handle, Object, Alloc) callconv(.c) void,
    vkCreatePipelineLayout: *const fn (Handle, *const PipelineLayoutCreateInfo, Alloc, *Object) callconv(.c) Result,
    vkDestroyPipelineLayout: *const fn (Handle, Object, Alloc) callconv(.c) void,
    vkCreateComputePipelines: *const fn (Handle, Object, u32, *const ComputePipelineCreateInfo, Alloc, *Object) callconv(.c) Result,
    vkDestroyPipeline: *const fn (Handle, Object, Alloc) callconv(.c) void,
    vkCreateCommandPool: *const fn (Handle, *const CommandPoolCreateInfo, Alloc, *Object) callconv(.c) Result,
    vkDestroyCommandPool: *const fn (Handle, Object, Alloc) callconv(.c) void,
    vkAllocateCommandBuffers: *const fn (Handle, *const CommandBufferAllocateInfo, *Handle) callconv(.c) Result,
    vkFreeCommandBuffers: *const fn (Handle, Object, u32, *const Handle) callconv(.c) void,
    vkBeginCommandBuffer: *const fn (Handle, *const CommandBufferBeginInfo) callconv(.c) Result,
    vkEndCommandBuffer: *const fn (Handle) callconv(.c) Result,
    vkCmdBindPipeline: *const fn (Handle, u32, Object) callconv(.c) void,
    vkCmdPushConstants: *const fn (Handle, Object, u32, u32, u32, *const anyopaque) callconv(.c) void,
    vkCmdDispatch: *const fn (Handle, u32, u32, u32) callconv(.c) void,
    vkCmdPipelineBarrier: *const fn (Handle, u32, u32, u32, u32, ?*const MemoryBarrier, u32, ?*const anyopaque, u32, ?*const anyopaque) callconv(.c) void,
    vkCmdCopyBuffer: *const fn (Handle, Object, Object, u32, *const BufferCopy) callconv(.c) void,
    vkCmdFillBuffer: *const fn (Handle, Object, u64, u64, u32) callconv(.c) void,
    vkCreateFence: *const fn (Handle, *const FenceCreateInfo, Alloc, *Object) callconv(.c) Result,
    vkDestroyFence: *const fn (Handle, Object, Alloc) callconv(.c) void,
    vkResetFences: *const fn (Handle, u32, *const Object) callconv(.c) Result,
    vkWaitForFences: *const fn (Handle, u32, *const Object, u32, u64) callconv(.c) Result,
    vkQueueSubmit: *const fn (Handle, u32, *const SubmitInfo, Object) callconv(.c) Result,
    vkCreateQueryPool: *const fn (Handle, *const QueryPoolCreateInfo, Alloc, *Object) callconv(.c) Result,
    vkDestroyQueryPool: *const fn (Handle, Object, Alloc) callconv(.c) void,
    vkCmdResetQueryPool: *const fn (Handle, Object, u32, u32) callconv(.c) void,
    vkCmdWriteTimestamp: *const fn (Handle, u32, Object, u32) callconv(.c) void,
    vkGetQueryPoolResults: *const fn (Handle, Object, u32, u32, usize, [*]u64, u64, u32) callconv(.c) Result,
};

/// T のフィールド名をそのまま関数名として引く。
pub fn load(comptime T: type, get: GetInstanceProcAddr, instance: Handle) !T {
    var out: T = undefined;
    const info = @typeInfo(T).@"struct";
    inline for (info.field_names) |name| {
        @field(out, name) = @ptrCast(get(instance, name) orelse return error.VulkanTooOld);
    }
    return out;
}

test "構造体の大きさが vulkan_core.h と一致する" {
    const eq = std.testing.expectEqual;
    try eq(824, @sizeOf(PhysicalDeviceProperties));
    try eq(296, @offsetOf(PhysicalDeviceProperties, "limits"));
    try eq(296 + 424, @offsetOf(PhysicalDeviceProperties, "limits") + @offsetOf(@FieldType(PhysicalDeviceProperties, "limits"), "timestamp_period"));
    try eq(64, @sizeOf(Vulkan11Features));
    try eq(208, @sizeOf(Vulkan12Features));
    try eq(44, @offsetOf(Vulkan12Features, "shader_float16"));
    try eq(168, @offsetOf(Vulkan12Features, "buffer_device_address"));
    try eq(520, @sizeOf(MemoryProperties));
}
