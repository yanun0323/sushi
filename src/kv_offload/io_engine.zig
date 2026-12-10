//! Page I/O engine: a persistent offset-sorted `pread` worker pool for slab fills, and one low-priority flush worker
//! that drains sealed pages to SSD while yielding to reads.
//!
//! The read pool is `engram_store.PoolCore`'s exact-count scheme: `preadBatch` sorts the misses by `(fd, offset)`,
//! cuts them into `parts = min(misses, W_max)` contiguous runs, runs part 0 on the *caller*, and wakes exactly
//! `parts - 1` workers (`part_cv.signal` once per wake, a `wake_budget` so a worker that is late finds nothing and
//! sleeps again). Waking more threads than there are runs regresses small miss lists on `8P+2E` cores (plan §2.4.1:
//! 4 pages: `W=4` 150 us vs `W=16` 179 us vs `W=32` 296 us). Workers spawn lazily, block on a condition variable (no
//! idle spin) and are joined by `destroy`. One batch runs at a time; callers queue behind it.
//!
//! Reads announce themselves to the governor: a P0 batch holds `enterP0` for its duration (so flushes yield), a
//! background batch takes a `tryAcquireBgRead` slot and reports `busy` when none is free or a P0 read is in flight.
//!
//! The flush worker runs a registered `FlushFn` when kicked. The function reports `more` (call again), `blocked` (the
//! governor said a read is in flight: retry after a short sleep, with backoff) or `idle` (nothing dirty: sleep until
//! kicked). It runs at background QoS so it stays on efficiency cores.
//! MLX-free and arch-free.

const std = @import("std");
const builtin = @import("builtin");
const governor_mod = @import("../ssd_io_governor.zig");
const store = @import("store.zig");
const io_util = @import("../io_util.zig");

pub const max_workers: usize = 16;
pub const default_workers: usize = 16;

pub const ReadReq = struct {
    fd: c_int,
    offset: u64,
    dst: []u8,
    /// Caller bookkeeping that survives the in-place offset sort (e.g. the slab the read lands in).
    tag: u32 = 0,
};

pub const Prio = enum { p0, bg };
pub const BatchResult = enum { ok, io_error, busy };

pub const FlushStatus = enum { idle, more, blocked };
pub const FlushFn = *const fn (ctx: *anyopaque) FlushStatus;

pub const TestHook = struct {
    ctx: ?*anyopaque = null,
    /// Replaces the `pread` of one request (tests: failure injection, barriers).
    pread: *const fn (ctx: ?*anyopaque, req: ReadReq) bool,
};

extern "c" fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: c_int) c_int;
const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;

fn setInteractiveQos() void {
    if (comptime builtin.os.tag == .macos) _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
}

fn ioNow() std.Io {
    return std.Io.Threaded.global_single_threaded.io();
}

fn lessThan(_: void, a: ReadReq, b: ReadReq) bool {
    if (a.fd != b.fd) return a.fd < b.fd;
    return a.offset < b.offset;
}

const BatchCtx = struct {
    engine: *IoEngine,
    reqs: []ReadReq,
    parts: usize,
};

pub const IoEngine = struct {
    gpa: std.mem.Allocator,
    gov: *governor_mod.Governor,
    w_max: usize,

    // Read pool (guarded by `part_mu`).
    part_mu: std.Io.Mutex = .init,
    part_cv: std.Io.Condition = .init,
    part_done_cv: std.Io.Condition = .init,
    batch: ?*PartBatch = null,
    batch_seq: u64 = 0,
    part_busy: bool = false,
    part_stop: bool = false,
    workers: [max_workers - 1]?std.Thread = @splat(null),
    n_workers: usize = 0,

    // Flush worker (guarded by `fl_mu`).
    fl_mu: std.Io.Mutex = .init,
    fl_cv: std.Io.Condition = .init,
    fl_kick: bool = false,
    fl_stop: bool = false,
    fl_thread: ?std.Thread = null,
    fl_ctx: ?*anyopaque = null,
    fl_fn: ?FlushFn = null,

    // Counters.
    reads: std.atomic.Value(u64) = .init(0),
    read_bytes: std.atomic.Value(u64) = .init(0),
    batches: std.atomic.Value(u64) = .init(0),
    /// Total worker entries into batches (tests assert exact-count wakeups).
    workers_entered: std.atomic.Value(u64) = .init(0),
    flush_runs: std.atomic.Value(u64) = .init(0),

    test_hook: ?TestHook = null,

    const PartBatch = struct {
        next_part: std.atomic.Value(usize) align(2 * std.atomic.cache_line),
        failed: std.atomic.Value(bool) align(2 * std.atomic.cache_line) = .init(false),
        ctx: *BatchCtx align(std.atomic.cache_line),
        parts: usize,
        wake_budget: usize = 0,
        active_workers: usize = 0,
    };

    pub const Options = struct {
        w_max: usize = default_workers,
        gov: ?*governor_mod.Governor = null,
    };

    pub fn create(gpa: std.mem.Allocator, opts: Options) std.mem.Allocator.Error!*IoEngine {
        const self = try gpa.create(IoEngine);
        self.* = .{
            .gpa = gpa,
            .gov = opts.gov orelse governor_mod.global(),
            .w_max = std.math.clamp(opts.w_max, 1, max_workers),
        };
        return self;
    }

    /// Stops and joins every worker, then frees the engine. A running batch finishes first.
    pub fn destroy(self: *IoEngine) void {
        const io = ioNow();
        // Flush worker.
        self.fl_mu.lockUncancelable(io);
        self.fl_stop = true;
        const ft = self.fl_thread;
        self.fl_thread = null;
        self.fl_cv.broadcast(io);
        self.fl_mu.unlock(io);
        if (ft) |t| t.join();
        // Read workers.
        self.part_mu.lockUncancelable(io);
        while (self.part_busy) self.part_done_cv.wait(io, &self.part_mu) catch {};
        self.part_stop = true;
        var to_join: [max_workers - 1]?std.Thread = undefined;
        for (&to_join, 0..) |*slot, i| {
            slot.* = self.workers[i];
            self.workers[i] = null;
        }
        self.n_workers = 0;
        self.part_cv.broadcast(io);
        self.part_mu.unlock(io);
        for (to_join) |maybe| if (maybe) |t| t.join();
        const gpa = self.gpa;
        gpa.destroy(self);
    }

    // ---------------------------------------------------------------- reads

    /// Reads every request, `min(reqs.len, w_max)` parts wide, offset-sorted per part (`reqs` is sorted in place).
    /// `.busy` (background only): the governor had no background slot, or a P0 read is in flight; nothing was read.
    pub fn preadBatch(self: *IoEngine, reqs: []ReadReq, prio: Prio) BatchResult {
        if (reqs.len == 0) return .ok;
        switch (prio) {
            .p0 => self.gov.enterP0(),
            .bg => if (!self.gov.tryAcquireBgRead(@intCast(self.w_max))) return .busy,
        }
        defer switch (prio) {
            .p0 => self.gov.exitP0(),
            .bg => self.gov.releaseBgRead(),
        };
        std.mem.sort(ReadReq, reqs, {}, lessThan);
        const parts = @min(reqs.len, self.w_max);
        var ctx: BatchCtx = .{ .engine = self, .reqs = reqs, .parts = parts };
        _ = self.batches.fetchAdd(1, .monotonic);
        const ok = self.runParts(&ctx, parts);
        return if (ok) .ok else .io_error;
    }

    fn runPart(ctx: *BatchCtx, part: usize) bool {
        const n = ctx.reqs.len;
        const lo = part * n / ctx.parts;
        const hi = (part + 1) * n / ctx.parts;
        var ok = true;
        for (ctx.reqs[lo..hi]) |r| {
            if (!ctx.engine.readOne(r)) ok = false;
        }
        return ok;
    }

    fn readOne(self: *IoEngine, r: ReadReq) bool {
        _ = self.reads.fetchAdd(1, .monotonic);
        _ = self.read_bytes.fetchAdd(r.dst.len, .monotonic);
        if (comptime builtin.is_test) {
            if (self.test_hook) |h| return h.pread(h.ctx, r);
        }
        return store.preadAll(r.fd, r.dst, r.offset);
    }

    fn runParts(self: *IoEngine, ctx: *BatchCtx, parts: usize) bool {
        const io = ioNow();
        var batch: PartBatch = .{ .ctx = ctx, .parts = parts, .next_part = .init(1) };
        var inline_only = false;
        {
            self.part_mu.lockUncancelable(io);
            defer self.part_mu.unlock(io);
            while (self.part_busy and !self.part_stop) self.part_done_cv.wait(io, &self.part_mu) catch {};
            if (self.part_stop) {
                inline_only = true;
            } else {
                const want = @min(parts - 1, self.workers.len);
                while (self.n_workers < want) : (self.n_workers += 1) {
                    const slot_idx = self.n_workers;
                    self.workers[slot_idx] = std.Thread.spawn(.{}, workerMain, .{self}) catch break;
                }
                const wake_n = @min(want, self.n_workers);
                batch.wake_budget = wake_n;
                self.batch = &batch;
                self.batch_seq +%= 1;
                self.part_busy = true;
                for (0..wake_n) |_| self.part_cv.signal(io);
            }
        }
        if (inline_only) {
            var ok = true;
            for (0..parts) |k| ok = runPart(ctx, k) and ok;
            return ok;
        }
        var failed = false;
        if (!runPart(ctx, 0)) failed = true;
        while (true) {
            const k = batch.next_part.fetchAdd(1, .monotonic);
            if (k >= parts) break;
            if (!runPart(ctx, k)) failed = true;
        }
        self.part_mu.lockUncancelable(io);
        if (self.batch == &batch) self.batch = null;
        while (batch.active_workers > 0) self.part_done_cv.wait(io, &self.part_mu) catch {};
        self.part_busy = false;
        self.part_done_cv.broadcast(io);
        self.part_mu.unlock(io);
        return !failed and !batch.failed.load(.acquire);
    }

    fn workerMain(self: *IoEngine) void {
        setInteractiveQos();
        const io = ioNow();
        var seen_seq: u64 = 0;
        while (true) {
            self.part_mu.lockUncancelable(io);
            while (!self.part_stop and (self.batch == null or self.batch_seq == seen_seq or self.batch.?.wake_budget == 0)) {
                self.part_cv.wait(io, &self.part_mu) catch {};
            }
            if (self.part_stop) {
                self.part_mu.unlock(io);
                return;
            }
            seen_seq = self.batch_seq;
            const b = self.batch.?;
            b.wake_budget -= 1;
            b.active_workers += 1;
            _ = self.workers_entered.fetchAdd(1, .monotonic);
            self.part_mu.unlock(io);

            while (true) {
                const k = b.next_part.fetchAdd(1, .monotonic);
                if (k >= b.parts) break;
                if (!runPart(b.ctx, k)) b.failed.store(true, .release);
            }

            self.part_mu.lockUncancelable(io);
            b.active_workers -= 1;
            if (b.active_workers == 0) self.part_done_cv.broadcast(io);
            self.part_mu.unlock(io);
        }
    }

    // ---------------------------------------------------------------- flush

    /// Registers the drain function (call once, before the first `kickFlush`).
    pub fn setFlusher(self: *IoEngine, ctx: *anyopaque, f: FlushFn) void {
        const io = ioNow();
        self.fl_mu.lockUncancelable(io);
        defer self.fl_mu.unlock(io);
        self.fl_ctx = ctx;
        self.fl_fn = f;
    }

    /// Wakes the flush worker (spawning it on first use). Cheap and idempotent.
    pub fn kickFlush(self: *IoEngine) void {
        const io = ioNow();
        self.fl_mu.lockUncancelable(io);
        defer self.fl_mu.unlock(io);
        if (self.fl_stop or self.fl_fn == null) return;
        if (self.fl_thread == null) {
            self.fl_thread = std.Thread.spawn(.{}, flushMain, .{self}) catch return;
        }
        self.fl_kick = true;
        self.fl_cv.signal(io);
    }

    fn flushMain(self: *IoEngine) void {
        io_util.setBackgroundThreadQos();
        const io = ioNow();
        var backoff_ns: u64 = 100_000;
        while (true) {
            self.fl_mu.lockUncancelable(io);
            while (!self.fl_kick and !self.fl_stop) self.fl_cv.wait(io, &self.fl_mu) catch {};
            if (self.fl_stop) {
                self.fl_mu.unlock(io);
                return;
            }
            self.fl_kick = false;
            const f = self.fl_fn.?;
            const ctx = self.fl_ctx.?;
            self.fl_mu.unlock(io);

            backoff_ns = 100_000;
            while (true) {
                self.fl_mu.lockUncancelable(io);
                const stop = self.fl_stop;
                self.fl_mu.unlock(io);
                if (stop) return;
                _ = self.flush_runs.fetchAdd(1, .monotonic);
                switch (f(ctx)) {
                    .idle => break,
                    .more => backoff_ns = 100_000,
                    .blocked => {
                        // A read is in flight: sleep (woken early by stop), doubling up to 2 ms.
                        self.fl_mu.lockUncancelable(io);
                        if (!self.fl_stop) {
                            self.fl_cv.waitTimeout(io, &self.fl_mu, .{ .duration = .{
                                .raw = .fromNanoseconds(@intCast(backoff_ns)),
                                .clock = .awake,
                            } }) catch {};
                        }
                        self.fl_mu.unlock(io);
                        backoff_ns = @min(backoff_ns * 2, 2_000_000);
                    },
                }
            }
        }
    }
};

// ------------------------------------------------------------------------ tests

const testing = std.testing;
const test_wait = @import("../test_wait.zig");

const page: usize = 4096;

fn makePatternFile(tmp: *testing.TmpDir, name: [:0]const u8, pages: usize) !c_int {
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = rb[0..try tmp.dir.realPath(testing.io, &rb)];
    var pb: [std.fs.max_path_bytes:0]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&pb, "{s}/{s}", .{ root, name }, 0);
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
    try testing.expect(fd >= 0);
    var buf: [page]u8 = undefined;
    for (0..pages) |p| {
        for (&buf, 0..) |*b, i| b.* = @truncate(i *% 31 +% p *% 7);
        try testing.expectEqual(@as(isize, page), std.c.pwrite(fd, &buf, page, @intCast(p * page)));
    }
    return fd;
}

fn expectPattern(buf: []const u8, p: usize) !void {
    for (buf, 0..) |b, i| try testing.expectEqual(@as(u8, @truncate(i *% 31 +% p *% 7)), b);
}

test "io engine: shuffled batch of reads lands every page intact, spawning only needed workers" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const fd = try makePatternFile(&tmp, "pages.bin", 64);
    defer _ = std.c.close(fd);
    var gov: governor_mod.Governor = .{};
    const eng = try IoEngine.create(testing.allocator, .{ .w_max = 8, .gov = &gov });
    defer eng.destroy();
    var bufs: [40][page]u8 = undefined;
    var reqs: [40]ReadReq = undefined;
    var prng = std.Random.DefaultPrng.init(7);
    var ids: [64]usize = undefined;
    for (&ids, 0..) |*v, i| v.* = i;
    prng.random().shuffle(usize, &ids);
    for (&reqs, 0..) |*r, i| r.* = .{ .fd = fd, .offset = ids[i] * page, .dst = &bufs[i] };
    // Map back from sorted order via the page bytes: every request's dst must hold its own page.
    try testing.expectEqual(BatchResult.ok, eng.preadBatch(&reqs, .p0));
    for (reqs) |r| try expectPattern(r.dst, @intCast(r.offset / page));
    try testing.expectEqual(@as(usize, 7), eng.n_workers); // parts = min(40, 8) -> 7 workers
    try testing.expectEqual(@as(u64, 40), eng.reads.load(.monotonic));
    // Offsets are sorted after the call.
    for (reqs[1..], 0..) |r, i| try testing.expect(reqs[i].offset <= r.offset);
    try testing.expectEqual(@as(u32, 0), gov.inflight_p0.load(.monotonic));
}

const Barrier = struct {
    need: usize,
    arrived: std.atomic.Value(usize) = .init(0),
    threads_seen: std.atomic.Value(usize) = .init(0),

    fn hook(ctx: ?*anyopaque, req: ReadReq) bool {
        const self: *Barrier = @ptrCast(@alignCast(ctx.?));
        _ = req;
        // Each part's first read joins the barrier: all parts must run at the same time.
        const n = self.arrived.fetchAdd(1, .acq_rel) + 1;
        var w: test_wait.Bounded = .{ .what = "all parts of the batch to run concurrently", .limit_ms = 5000, .silent = false };
        while (self.arrived.load(.acquire) < self.need) w.tick() catch return false;
        _ = n;
        return true;
    }
};

test "io engine: exactly min(misses, W_max) parts run, waking exactly parts-1 workers" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const fd = try makePatternFile(&tmp, "pages.bin", 64);
    defer _ = std.c.close(fd);
    var gov: governor_mod.Governor = .{};
    const eng = try IoEngine.create(testing.allocator, .{ .w_max = 8, .gov = &gov });
    defer eng.destroy();
    var bufs: [64][page]u8 = undefined;

    // 3 misses: 3 parts run at once (caller + 2 workers), never more.
    var b3: Barrier = .{ .need = 3 };
    eng.test_hook = .{ .ctx = &b3, .pread = Barrier.hook };
    var r3: [3]ReadReq = undefined;
    for (&r3, 0..) |*r, i| r.* = .{ .fd = fd, .offset = i * 5 * page, .dst = &bufs[i] };
    try testing.expectEqual(BatchResult.ok, eng.preadBatch(&r3, .p0));
    try testing.expectEqual(@as(usize, 2), eng.n_workers);
    try testing.expectEqual(@as(u64, 2), eng.workers_entered.load(.monotonic));

    // 1 miss: the caller alone, no wakeups.
    eng.test_hook = null;
    const entered = eng.workers_entered.load(.monotonic);
    var r1 = [_]ReadReq{.{ .fd = fd, .offset = 9 * page, .dst = &bufs[0] }};
    try testing.expectEqual(BatchResult.ok, eng.preadBatch(&r1, .p0));
    try expectPattern(&bufs[0], 9);
    try testing.expectEqual(entered, eng.workers_entered.load(.monotonic));

    // 64 misses with W_max=8: 8 parts, 7 workers woken (the third batch reuses the 2 and spawns 5 more).
    var b8: Barrier = .{ .need = 8 };
    eng.test_hook = .{ .ctx = &b8, .pread = Barrier.hook };
    var r64: [64]ReadReq = undefined;
    for (&r64, 0..) |*r, i| r.* = .{ .fd = fd, .offset = i * page, .dst = &bufs[i] };
    // The barrier needs 8 arrivals; the remaining 56 reads pass straight through.
    try testing.expectEqual(BatchResult.ok, eng.preadBatch(&r64, .bg));
    try testing.expectEqual(@as(usize, 7), eng.n_workers);
    try testing.expectEqual(entered + 7, eng.workers_entered.load(.monotonic));
    try testing.expectEqual(@as(u32, 0), gov.inflight_bg.load(.monotonic));
}

const Peek = struct {
    gov: *governor_mod.Governor,
    p0_seen: std.atomic.Value(u32) = .init(0),
    fail_offset: u64 = std.math.maxInt(u64),

    fn hook(ctx: ?*anyopaque, req: ReadReq) bool {
        const self: *Peek = @ptrCast(@alignCast(ctx.?));
        self.p0_seen.store(self.gov.inflight_p0.load(.acquire), .release);
        @memset(req.dst, 0xCD);
        return req.offset != self.fail_offset;
    }
};

test "io engine: P0 batches hold the governor (flush yields), bg batches yield to P0, failures surface" {
    var gov: governor_mod.Governor = .{};
    const eng = try IoEngine.create(testing.allocator, .{ .w_max = 4, .gov = &gov });
    defer eng.destroy();
    var peek: Peek = .{ .gov = &gov };
    eng.test_hook = .{ .ctx = &peek, .pread = Peek.hook };
    var buf: [2][page]u8 = undefined;
    var reqs = [_]ReadReq{ .{ .fd = 3, .offset = 0, .dst = &buf[0] }, .{ .fd = 3, .offset = page, .dst = &buf[1] } };
    try testing.expectEqual(BatchResult.ok, eng.preadBatch(&reqs, .p0));
    try testing.expectEqual(@as(u32, 1), peek.p0_seen.load(.acquire));
    try testing.expect(gov.canIssuePwrite());
    // A background batch refuses while a P0 read is in flight, and takes no slot.
    gov.enterP0();
    try testing.expectEqual(BatchResult.busy, eng.preadBatch(&reqs, .bg));
    gov.exitP0();
    try testing.expectEqual(@as(u32, 0), gov.inflight_bg.load(.monotonic));
    // Saturated background slots also refuse.
    for (0..4) |_| try testing.expect(gov.tryAcquireBgRead(4));
    try testing.expectEqual(BatchResult.busy, eng.preadBatch(&reqs, .bg));
    for (0..4) |_| gov.releaseBgRead();
    // A failing read fails the batch (and still releases the governor).
    peek.fail_offset = page;
    try testing.expectEqual(BatchResult.io_error, eng.preadBatch(&reqs, .p0));
    try testing.expectEqual(@as(u32, 0), gov.inflight_p0.load(.monotonic));
}

test "io engine: concurrent callers serialize onto the pool without losing or mixing reads" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const fd = try makePatternFile(&tmp, "pages.bin", 64);
    defer _ = std.c.close(fd);
    var gov: governor_mod.Governor = .{};
    const eng = try IoEngine.create(testing.allocator, .{ .w_max = 6, .gov = &gov });
    defer eng.destroy();
    const Caller = struct {
        fn run(e: *IoEngine, f: c_int, seed: u64, ok: *std.atomic.Value(u32)) void {
            var prng = std.Random.DefaultPrng.init(seed);
            var bufs: [20][page]u8 = undefined;
            for (0..100) |_| {
                var reqs: [20]ReadReq = undefined;
                const n = prng.random().intRangeAtMost(usize, 1, 20);
                for (reqs[0..n], 0..) |*r, i| r.* = .{ .fd = f, .offset = prng.random().uintLessThan(u64, 64) * page, .dst = &bufs[i] };
                if (e.preadBatch(reqs[0..n], if (seed % 2 == 0) .p0 else .bg) == .busy) continue;
                for (reqs[0..n]) |r| {
                    for (r.dst, 0..) |b, i| {
                        const want: u8 = @truncate(i *% 31 +% (r.offset / page) *% 7);
                        if (b != want) return;
                    }
                }
                _ = ok.fetchAdd(1, .monotonic);
            }
        }
    };
    var ok: std.atomic.Value(u32) = .init(0);
    var ts: [4]std.Thread = undefined;
    for (&ts, 0..) |*t, i| t.* = try std.Thread.spawn(.{}, Caller.run, .{ eng, fd, @as(u64, i) + 1, &ok });
    for (ts) |t| t.join();
    // Every batch that ran verified clean; the p0 callers (seeds 2, 4) always run.
    try testing.expect(ok.load(.monotonic) >= 200);
    try testing.expectEqual(@as(u32, 0), gov.inflight_p0.load(.monotonic));
    try testing.expectEqual(@as(u32, 0), gov.inflight_bg.load(.monotonic));
}

const FlushScript = struct {
    calls: std.atomic.Value(u32) = .init(0),
    script: []const FlushStatus,
    done: std.atomic.Value(bool) = .init(false),

    fn run(ctx: *anyopaque) FlushStatus {
        const self: *FlushScript = @ptrCast(@alignCast(ctx));
        const i = self.calls.fetchAdd(1, .acq_rel);
        if (i >= self.script.len) {
            self.done.store(true, .release);
            return .idle;
        }
        const st = self.script[i];
        if (st == .idle) self.done.store(true, .release);
        return st;
    }
};

test "io engine: flush worker drains on kick, backs off while blocked, sleeps when idle, joins on destroy" {
    var gov: governor_mod.Governor = .{};
    const eng = try IoEngine.create(testing.allocator, .{ .gov = &gov });
    var script: FlushScript = .{ .script = &.{ .more, .more, .blocked, .blocked, .more, .idle } };
    eng.setFlusher(&script, FlushScript.run);
    try testing.expect(eng.fl_thread == null); // lazy
    eng.kickFlush();
    var w: test_wait.Bounded = .{ .what = "flush script to finish" };
    while (!script.done.load(.acquire)) try w.tick();
    try testing.expectEqual(@as(u32, 6), script.calls.load(.monotonic));
    // Idle: no further calls without a kick.
    var spin: test_wait.Bounded = .{ .what = "idle settle", .limit_ms = 20, .silent = true };
    while (true) spin.tick() catch break;
    try testing.expectEqual(@as(u32, 6), script.calls.load(.monotonic));
    // A second kick runs again.
    script.script = &.{.idle};
    script.calls.store(0, .release);
    script.done.store(false, .release);
    eng.kickFlush();
    var w2: test_wait.Bounded = .{ .what = "second flush" };
    while (!script.done.load(.acquire)) try w2.tick();
    eng.destroy();
}

test "io engine: destroy interrupts a flusher that is blocked behind reads" {
    var gov: governor_mod.Governor = .{};
    const eng = try IoEngine.create(testing.allocator, .{ .gov = &gov });
    const forever: [1000]FlushStatus = @splat(.blocked);
    var script: FlushScript = .{ .script = &forever };
    eng.setFlusher(&script, FlushScript.run);
    eng.kickFlush();
    var w: test_wait.Bounded = .{ .what = "flusher to start blocking" };
    while (script.calls.load(.acquire) < 3) try w.tick();
    eng.destroy(); // returns: stop wakes the timed wait and the loop exits
    try testing.expect(script.calls.load(.monotonic) < 1000);
}
