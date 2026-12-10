//! Vocabulary of the KV offload core. Strictly MLX-free and arch-free: `std` only, so lint, billing and every arch
//! can import it. Nothing here allocates or does I/O.

const std = @import("std");

/// Process-wide bytes of live KV slab-pool backing, the figure D97 bills as `kv_slab` (symmetric with
/// `expert_io.slab_bytes`). A host-allocated `Pool` adds its backing on init and subtracts it on deinit; whoever
/// allocates an external `MTLBuffer` for a pool adds and subtracts that buffer's length the same way.
pub var slab_bytes: std.atomic.Value(u64) = .init(0);

/// `--kv-offload auto|off|on`.
pub const Mode = enum(u8) { auto, off, on };

/// How a sparse layer's page set reaches the slab pool before its attention reads it (plan §5).
pub const Policy = enum(u8) { exact_lookahead, host_predictive_exact, inline_cached };

/// Where an `exact_lookahead` arch taps its indices.
pub const TapSite = enum(u8) { pre_attn, pre_ffn, post_layer };

/// When an `exact_lookahead` arch commits a tap.
pub const CommitSite = enum(u8) { immediate, end_of_layer };

/// Index of a slab inside the pool's single flat buffer.
pub const SlabId = u32;
pub const invalid_slab: SlabId = std.math.maxInt(SlabId);

/// Identity of one KV page. `req_gen` is a monotonic per-slot request generation: bumping it invalidates every page
/// of the slot's previous request without touching the pool (4 B requests before wrap).
pub const PageKey = extern struct {
    req_slot: u8,
    layer: u8,
    _pad: u16 = 0,
    req_gen: u32,
    page_id: u32,

    pub fn eql(a: PageKey, b: PageKey) bool {
        return a.req_slot == b.req_slot and a.layer == b.layer and a.req_gen == b.req_gen and a.page_id == b.page_id;
    }

    /// 64-bit mix of the four fields (splitmix-style finalizer; the pool masks it to its table size).
    pub fn hash(k: PageKey) u64 {
        var x: u64 = (@as(u64, k.req_slot) << 56) ^ (@as(u64, k.layer) << 48) ^ (@as(u64, k.req_gen) << 16) ^ @as(u64, k.page_id) *% 0x9E3779B97F4A7C15;
        x ^= x >> 30;
        x *%= 0xBF58476D1CE4E5B9;
        x ^= x >> 27;
        x *%= 0x94D049BB133111EB;
        x ^= x >> 31;
        return x;
    }
};

comptime {
    std.debug.assert(@sizeOf(PageKey) == 12);
}

/// Per-arch page geometry; the offload core treats a page as `page_bytes` opaque interleaved bytes.
pub const PageGeometry = struct {
    /// Native Apple NVMe quantum: every plane of a page is interleaved into one `page_bytes` read.
    page_bytes: u32 = 16384,
    page_tokens: u16 = 8,
    offloaded_layers: u16 = 0,
    /// Sink + active tail + verify overflow slabs pinned in-pool per `(req_slot, layer)`.
    pinned_tail_slabs_per_layer: u8 = 3,
    max_unique_pages_per_window: u32 = 0,
    max_pinned_windows: u16 = 2,
    /// RAM-resident per-token side state, billed by the arch, carried for the plan.
    page_index_bytes_per_token: u32 = 0,
    summary_bytes_per_token: u32 = 0,

    /// Slabs permanently pinned as tails across `c` concurrent requests.
    pub fn activeTailSlabs(g: PageGeometry, c: u32) u64 {
        return @as(u64, c) * g.offloaded_layers * g.pinned_tail_slabs_per_layer;
    }

    /// Plan §4.1 static admission: `active_tail + c * unique_pages_per_window * pinned_windows + lru_headroom`.
    /// With this many slabs the evictor can never find every slab pinned, so allocation cannot deadlock.
    pub fn requiredSlabs(g: PageGeometry, c: u32, lru_headroom_slabs: u32) u64 {
        const window = @as(u64, c) * g.max_unique_pages_per_window * g.max_pinned_windows;
        return g.activeTailSlabs(c) + window + lru_headroom_slabs;
    }

    pub fn valid(g: PageGeometry) bool {
        return g.page_bytes >= 4096 and g.page_bytes % 4096 == 0 and g.page_tokens > 0 and g.pinned_tail_slabs_per_layer > 0;
    }
};

pub const Config = struct {
    mode: Mode = .auto,
    /// RAM given to the slab pool in GiB; `0` means the D97 plan sizes it.
    ram_gb: f32 = 0,
    /// Sidecar root (`<dir>/kvp/` holds the page files); null keeps pages RAM-only.
    dir: ?[]const u8 = null,
};

/// Counters snapshot (`KvOffloadManager.stats`).
pub const OffloadStats = struct {
    pool_hits: u64 = 0,
    pool_misses: u64 = 0,
    evictions: u64 = 0,
    /// Pages invalidated by truncation or a generation bump.
    invalidated: u64 = 0,
    preads: u64 = 0,
    pread_bytes: u64 = 0,
    pwrites: u64 = 0,
    pwrite_bytes: u64 = 0,
    /// Flushes deferred because the governor reported a P0/expert read in flight.
    pwrite_yields: u64 = 0,
    dirty_pages: u32 = 0,
    resident_pages: u32 = 0,
    pinned_pages: u32 = 0,
    free_slabs: u32 = 0,

    pub fn hitRate(s: OffloadStats) f64 {
        const total = s.pool_hits + s.pool_misses;
        if (total == 0) return 1.0;
        return @as(f64, @floatFromInt(s.pool_hits)) / @as(f64, @floatFromInt(total));
    }
};

/// The static pool plan for one load: how many slabs fit, whether `max_c` requests are admitted.
pub const HostPlan = struct {
    geometry: PageGeometry = .{},
    n_slabs: u64 = 0,
    pool_bytes: u64 = 0,
    lru_headroom_slabs: u32 = 0,
    /// Concurrency asked for / largest concurrency the pool statically admits (`0` if even one is refused).
    requested_c: u32 = 0,
    admitted_c: u32 = 0,
    required_slabs: u64 = 0,

    pub fn admitsRequested(p: HostPlan) bool {
        return p.admitted_c >= p.requested_c and p.requested_c > 0;
    }

    /// Sizes the plan for `ram_bytes` of pool RAM.
    pub fn compute(geometry: PageGeometry, ram_bytes: u64, requested_c: u32, lru_headroom_slabs: u32) HostPlan {
        const n_slabs = if (geometry.page_bytes == 0) 0 else ram_bytes / geometry.page_bytes;
        var admitted: u32 = 0;
        var c: u32 = 1;
        while (c <= requested_c) : (c += 1) {
            if (geometry.requiredSlabs(c, lru_headroom_slabs) > n_slabs) break;
            admitted = c;
        }
        return .{
            .geometry = geometry,
            .n_slabs = n_slabs,
            .pool_bytes = n_slabs * geometry.page_bytes,
            .lru_headroom_slabs = lru_headroom_slabs,
            .requested_c = requested_c,
            .admitted_c = admitted,
            .required_slabs = geometry.requiredSlabs(requested_c, lru_headroom_slabs),
        };
    }
};

test "PageKey is 12 bytes, hashes all four fields, and compares field-wise" {
    const a: PageKey = .{ .req_slot = 1, .layer = 2, .req_gen = 3, .page_id = 4 };
    try std.testing.expect(a.eql(a));
    inline for (.{ "req_slot", "layer", "req_gen", "page_id" }) |f| {
        var b = a;
        @field(b, f) += 1;
        try std.testing.expect(!a.eql(b));
        try std.testing.expect(a.hash() != b.hash());
    }
}

test "geometry required slabs matches plan 4.1 and HostPlan admits the largest fitting concurrency" {
    const g: PageGeometry = .{ .offloaded_layers = 23, .max_unique_pages_per_window = 100, .max_pinned_windows = 2 };
    // tails: c*23*3 = 69c ; windows: c*100*2 = 200c ; headroom 10.
    try std.testing.expectEqual(@as(u64, 69 + 200 + 10), g.requiredSlabs(1, 10));
    try std.testing.expectEqual(@as(u64, 4 * 269 + 10), g.requiredSlabs(4, 10));
    const plan = HostPlan.compute(g, (3 * 269 + 10) * 16384, 4, 10);
    try std.testing.expectEqual(@as(u32, 3), plan.admitted_c);
    try std.testing.expect(!plan.admitsRequested());
    const plan2 = HostPlan.compute(g, (4 * 269 + 10) * 16384, 4, 10);
    try std.testing.expect(plan2.admitsRequested());
    try std.testing.expectEqual(@as(u32, 0), HostPlan.compute(g, 1024, 2, 0).admitted_c);
}

test "OffloadStats hit rate" {
    var s: OffloadStats = .{};
    try std.testing.expectEqual(@as(f64, 1.0), s.hitRate());
    s.pool_hits = 9;
    s.pool_misses = 1;
    try std.testing.expectApproxEqAbs(@as(f64, 0.9), s.hitRate(), 1e-9);
}
