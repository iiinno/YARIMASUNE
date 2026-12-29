const std = @import("std");

const SHADERS = [_][]const u8{ "attn_head", "attn_kv", "codec_attention", "codec_matmul", "codec_norm", "codec_patch", "codec_split", "expert_in", "expert_out", "gdn_conv", "gdn_head", "glu", "matvec", "matvec16", "mix", "route" };

pub fn build(b: *std.Build) void {
    // カーネルは AVX2/FMA を前提に書いてある。既定はビルドする PC の CPU に合わせる。
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{ .preferred_optimize_mode = .ReleaseFast });

    const exe = b.addExecutable(.{
        .name = "yarimasune-zig",
        .use_llvm = true,
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true, // libvulkan を実行時に読み込むため
        }),
    });
    b.installArtifact(exe);

    // 計算シェーダは、作った SPIR-V もリポジトリに入れてある。書き換えたときだけ glslc で作り直す。
    const shaders = b.step("shaders", "src/gpu/shaders/*.comp から SPIR-V を作り直す (glslc が要る)");
    const update = b.addUpdateSourceFiles();
    for (SHADERS) |name| {
        const glslc = b.addSystemCommand(&.{ "glslc", "--target-env=vulkan1.2", "-O", "-MD", "-MF" });
        _ = glslc.addDepFileOutputArg("shader.d");
        glslc.addArg("-o");
        const spv = glslc.addOutputFileArg("shader.spv");
        glslc.addFileArg(b.path(b.fmt("src/gpu/shaders/{s}.comp", .{name})));
        update.addCopyFileToSource(spv, b.fmt("src/gpu/shaders/{s}.spv", .{name}));
    }
    shaders.dependOn(&update.step);

    const tests = b.addTest(.{ .use_llvm = true, .root_module = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
        .link_libc = true,
    }) });
    b.step("test", "単体テスト").dependOn(&b.addRunArtifact(tests).step);
}
