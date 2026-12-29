//! LM を1行ずつ進める窓口。GPU と CPU のどちらで計算しても、同じ入力から同じロジットと同じ状態が得られる。
const std = @import("std");
const model_mod = @import("lm/model.zig");
const Gpu = @import("gpu/device.zig").Gpu;
const GpuModel = @import("gpu/lm.zig").GpuModel;
const ThreadPool = @import("pool.zig").ThreadPool;

const Input = model_mod.Input;
const Model = model_mod.Model;
const State = model_mod.State;

pub const Engine = struct {
    model: *const Model,
    pool: *ThreadPool,
    /// CPU で計算するときの状態。GPU のときは、保存と読み込みで受け渡すためだけに使う。
    state: State,
    hidden: []f32,
    gpu: ?*GpuModel = null,

    /// `gpu` を渡すと GPU で計算する。`arena` は Engine と同じだけ生かしておく。
    pub fn init(arena: std.mem.Allocator, model: *const Model, pool: *ThreadPool, max_seq: usize, gpu: ?*Gpu, profile: bool) !Engine {
        var self = Engine{
            .model = model,
            .pool = pool,
            .state = try State.init(arena, model.cfg, max_seq),
            .hidden = try arena.alloc(f32, model.cfg.dim),
        };
        if (gpu) |g| {
            const m = try arena.create(GpuModel);
            m.* = try .init(arena, g, pool, model, max_seq, profile);
            self.gpu = m;
        }
        return self;
    }

    pub fn deinit(self: *Engine) void {
        if (self.gpu) |g| g.deinit();
    }

    /// 1行進める。`logits` を渡すと、次の音声のロジット [コードブック x 語彙] も計算する。
    pub fn step(self: *Engine, input: Input, pos: usize, logits: ?[]f32) !void {
        if (self.gpu) |g| return g.step(input, pos, logits);
        model_mod.step(self.model, &self.state, self.pool, input, pos, self.hidden);
        if (logits) |out| model_mod.audioLogits(self.model, self.pool, self.hidden, out);
    }

    pub fn reset(self: *Engine) !void {
        if (self.gpu) |g| return g.reset();
        self.state.reset();
    }

    /// いまの状態を `state` に写す。
    pub fn save(self: *Engine) !void {
        if (self.gpu) |g| try g.download(&self.state);
    }

    /// `state` に入れた値から計算を続けられるようにする。
    pub fn restore(self: *Engine) !void {
        if (self.gpu) |g| try g.upload(&self.state);
    }
};
