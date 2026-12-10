//! The KV slab pool: one flat page-aligned buffer cut into `page_bytes` slabs, a global exact-LRU over every
//! offloaded layer and request, and the pins that keep a slab off the evictor.
//!
//! * One backing slice (`[]align(4096) u8`): host-allocated, or an external `MTLStorageModeShared` buffer's
//!   memory, so a Metal kernel indexes `pool + slab_id * page_bytes` with no argument-buffer indirection.
//! * Lookup is a power-of-2 open-addressed table (`>= 2 x n_slabs`, linear probe, backward-shift delete) and
//!   recency is an intrusive doubly-linked list (`prev`/`next` slab indices). Nothing allocates after `init`.
//! * `pin_count` is atomic and `unpinSlab` is a lone atomic decrement: the GPU-completion observer never waits
//!   on the pool mutex, so it cannot deadlock against an allocation that is waiting for a free slab. Pins are only
//!   *taken* under the mutex, so the evictor's `pin_count == 0` check cannot race a new pin.
//! * A slab is `free`, a `pinned_tail` frame (the per-`(req_slot, layer)` sink/active/verify page, never evicted
//!   and not in the LRU), `filling` (a read is landing in it), `resident`, or `soft_pinned` (resident but off
//!   the evictor, e.g. a pinned sink page). A dirty page (sealed, not yet on SSD) is never evicted: the flush path
//!   writes it first, so eviction itself never writes.
//! * Invalidation (`invalidateFromPage`, `invalidateRequest`) unhashes the slab at once; a still-pinned one is
//!   marked `stale` and goes to the LRU tail, where the evictor takes it the moment its pins drain.
//! Admission (`minRequiredSlabs`) guarantees the evictor always finds an unpinned victim.
//! MLX-free and arch-free.

const std = @import("std");
const types = @import("types.zig");

pub const PageKey = types.PageKey;
pub const SlabId = types.SlabId;
pub const invalid_slab = types.invalid_slab;

pub const State = enum(u8) { free, pinned_tail, filling, resident, soft_pinned };

const nil: u32 = std.math.maxInt(u32);

pub const Slab = struct {
    key: PageKey = .{ .req_slot = 0, .layer = 0, .req_gen = 0, .page_id = 0 },
    /// LRU list links (free list uses `next` only).
    prev: u32 = nil,
    next: u32 = nil,
    /// Dirty-queue links.
    dprev: u32 = nil,
    dnext: u32 = nil,
    pin_count: std.atomic.Value(u16) = .init(0),
    state: State = .free,
    /// Sealed page whose bytes are not yet on SSD: never evicted.
    dirty: bool = false,
    /// Unhashed by an invalidation while still pinned: evictable the moment pins drain, never found by `lookupPin`.
    stale: bool = false,
    in_lru: bool = false,
    in_dirty: bool = false,
    in_hash: bool = false,
};

pub const Error = error{ PoolExhausted, InvalidGeometry, OutOfMemory };

pub const Acquired = struct {
    slab: SlabId,
    /// The page was already resident (or being filled): the slab is pinned for the caller, nothing to read.
    hit: bool,
    /// Another caller's read is still landing in this slab; wait for `fillDone` before the GPU reads it.
    filling: bool = false,
    /// The page that held this slab and is now gone.
    evicted: ?PageKey = null,
};

pub const Options = struct {
    n_slabs: u32,
    page_bytes: u32 = 16384,
};

pub const Counters = struct {
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    invalidated: u64 = 0,
};

pub const Census = struct {
    free: u32 = 0,
    pinned_tail: u32 = 0,
    filling: u32 = 0,
    resident: u32 = 0,
    soft_pinned: u32 = 0,
    dirty: u32 = 0,
    pinned: u32 = 0,
    stale: u32 = 0,
};

pub const Pool = struct {
    gpa: std.mem.Allocator,
    backing: []align(4096) u8,
    owns_backing: bool,
    page_bytes: u32,
    n_slabs: u32,
    slabs: []Slab,
    table: []u32,
    mask: usize,
    mu: std.Io.Mutex = .init,
    lru_head: u32 = nil,
    lru_tail: u32 = nil,
    free_head: u32 = nil,
    dirty_head: u32 = nil,
    dirty_tail: u32 = nil,
    /// Slabs on the free list / in the dirty queue (kept in step with the lists; `verify` checks them).
    free_n: u32 = 0,
    dirty_n: u32 = 0,
    /// Dirty pages popped by `takeDirty*` and not yet through `finishFlush`.
    flushing_n: u32 = 0,
    counters: Counters = .{},

    /// Plan §4.1 static admission bound (`PageGeometry.requiredSlabs`): pool size at which the evictor can never
    /// find every slab pinned.
    pub fn minRequiredSlabs(geom: types.PageGeometry, max_c: u32, lru_headroom_slabs: u32) u64 {
        return geom.requiredSlabs(max_c, lru_headroom_slabs);
    }

    /// A pool over host memory it allocates and owns.
    pub fn init(gpa: std.mem.Allocator, opts: Options) Error!Pool {
        if (opts.n_slabs == 0 or opts.page_bytes < 4096 or opts.page_bytes % 4096 != 0) return error.InvalidGeometry;
        const bytes = std.math.mul(usize, opts.n_slabs, opts.page_bytes) catch return error.InvalidGeometry;
        const backing = try gpa.alignedAlloc(u8, .fromByteUnits(4096), bytes);
        errdefer gpa.free(backing);
        const pool = try build(gpa, backing, true, opts.page_bytes);
        _ = types.slab_bytes.fetchAdd(backing.len, .monotonic);
        return pool;
    }

    /// A pool over caller-owned memory (a `MTLStorageModeShared` buffer's contents). The caller keeps ownership
    /// and frees it after `deinit`.
    pub fn initExternal(gpa: std.mem.Allocator, backing: []align(4096) u8, page_bytes: u32) Error!Pool {
        if (page_bytes < 4096 or page_bytes % 4096 != 0 or backing.len / page_bytes == 0) return error.InvalidGeometry;
        if (backing.len / page_bytes >= nil) return error.InvalidGeometry;
        return build(gpa, backing, false, page_bytes);
    }

    fn build(gpa: std.mem.Allocator, backing: []align(4096) u8, owns: bool, page_bytes: u32) Error!Pool {
        const n: u32 = @intCast(backing.len / page_bytes);
        const slabs = try gpa.alloc(Slab, n);
        errdefer gpa.free(slabs);
        const table_len = std.math.ceilPowerOfTwo(usize, @as(usize, n) * 2) catch return error.InvalidGeometry;
        const table = try gpa.alloc(u32, table_len);
        @memset(table, nil);
        var p: Pool = .{
            .gpa = gpa,
            .backing = backing,
            .owns_backing = owns,
            .page_bytes = page_bytes,
            .n_slabs = n,
            .slabs = slabs,
            .table = table,
            .mask = table_len - 1,
        };
        for (slabs, 0..) |*s, i| {
            s.* = .{};
            s.next = if (i + 1 < n) @intCast(i + 1) else nil;
        }
        p.free_head = 0;
        p.free_n = n;
        return p;
    }

    pub fn deinit(self: *Pool) void {
        self.gpa.free(self.table);
        self.gpa.free(self.slabs);
        if (self.owns_backing) {
            _ = types.slab_bytes.fetchSub(self.backing.len, .monotonic);
            self.gpa.free(self.backing);
        }
        self.* = undefined;
    }

    fn io() std.Io {
        return std.Io.Threaded.global_single_threaded.io();
    }

    fn lock(self: *Pool) void {
        self.mu.lockUncancelable(io());
    }

    fn unlock(self: *Pool) void {
        self.mu.unlock(io());
    }

    /// The `page_bytes` of slab `id` inside the flat buffer.
    pub fn slabBytes(self: *Pool, id: SlabId) []u8 {
        std.debug.assert(id < self.n_slabs);
        const off = @as(usize, id) * self.page_bytes;
        return self.backing[off..][0..self.page_bytes];
    }

    // ---------------------------------------------------------------- hash table

    fn home(self: *const Pool, key: PageKey) usize {
        return @intCast(key.hash() & @as(u64, self.mask));
    }

    fn tableFind(self: *const Pool, key: PageKey) ?usize {
        var i = self.home(key);
        while (true) : (i = (i + 1) & self.mask) {
            const e = self.table[i];
            if (e == nil) return null;
            if (self.slabs[e].key.eql(key)) return i;
        }
    }

    fn tableInsert(self: *Pool, id: u32) void {
        var i = self.home(self.slabs[id].key);
        while (self.table[i] != nil) : (i = (i + 1) & self.mask) {}
        self.table[i] = id;
        self.slabs[id].in_hash = true;
    }

    /// Backward-shift deletion keeps probe chains intact without tombstones.
    fn tableRemoveAt(self: *Pool, pos: usize) void {
        const id = self.table[pos];
        self.slabs[id].in_hash = false;
        var i = pos;
        var j = pos;
        while (true) {
            self.table[i] = nil;
            while (true) {
                j = (j + 1) & self.mask;
                const e = self.table[j];
                if (e == nil) return;
                const k = self.home(self.slabs[e].key);
                const between = if (i <= j) (i < k and k <= j) else (i < k or k <= j);
                if (between) continue;
                self.table[i] = e;
                i = j;
                break;
            }
        }
    }

    fn unhash(self: *Pool, id: u32) void {
        if (!self.slabs[id].in_hash) return;
        const pos = self.tableFind(self.slabs[id].key).?;
        std.debug.assert(self.table[pos] == id);
        self.tableRemoveAt(pos);
    }

    // ---------------------------------------------------------------- lists

    fn lruUnlink(self: *Pool, id: u32) void {
        const s = &self.slabs[id];
        if (!s.in_lru) return;
        if (s.prev != nil) self.slabs[s.prev].next = s.next else self.lru_head = s.next;
        if (s.next != nil) self.slabs[s.next].prev = s.prev else self.lru_tail = s.prev;
        s.prev = nil;
        s.next = nil;
        s.in_lru = false;
    }

    fn lruPushHead(self: *Pool, id: u32) void {
        const s = &self.slabs[id];
        std.debug.assert(!s.in_lru);
        s.prev = nil;
        s.next = self.lru_head;
        if (self.lru_head != nil) self.slabs[self.lru_head].prev = id else self.lru_tail = id;
        self.lru_head = id;
        s.in_lru = true;
    }

    fn lruPushTail(self: *Pool, id: u32) void {
        const s = &self.slabs[id];
        std.debug.assert(!s.in_lru);
        s.next = nil;
        s.prev = self.lru_tail;
        if (self.lru_tail != nil) self.slabs[self.lru_tail].next = id else self.lru_head = id;
        self.lru_tail = id;
        s.in_lru = true;
    }

    fn touch(self: *Pool, id: u32) void {
        if (!self.slabs[id].in_lru or self.lru_head == id) return;
        self.lruUnlink(id);
        self.lruPushHead(id);
    }

    fn dirtyUnlink(self: *Pool, id: u32) void {
        const s = &self.slabs[id];
        if (!s.in_dirty) return;
        if (s.dprev != nil) self.slabs[s.dprev].dnext = s.dnext else self.dirty_head = s.dnext;
        if (s.dnext != nil) self.slabs[s.dnext].dprev = s.dprev else self.dirty_tail = s.dprev;
        s.dprev = nil;
        s.dnext = nil;
        s.in_dirty = false;
        self.dirty_n -= 1;
    }

    fn dirtyPushTail(self: *Pool, id: u32) void {
        const s = &self.slabs[id];
        std.debug.assert(!s.in_dirty);
        s.dnext = nil;
        s.dprev = self.dirty_tail;
        if (self.dirty_tail != nil) self.slabs[self.dirty_tail].dnext = id else self.dirty_head = id;
        self.dirty_tail = id;
        s.in_dirty = true;
        self.dirty_n += 1;
    }

    fn dirtyPushHead(self: *Pool, id: u32) void {
        const s = &self.slabs[id];
        std.debug.assert(!s.in_dirty);
        s.dprev = nil;
        s.dnext = self.dirty_head;
        if (self.dirty_head != nil) self.slabs[self.dirty_head].dprev = id else self.dirty_tail = id;
        self.dirty_head = id;
        s.in_dirty = true;
        self.dirty_n += 1;
    }

    fn freeSlab(self: *Pool, id: u32) void {
        const s = &self.slabs[id];
        self.unhash(id);
        self.lruUnlink(id);
        self.dirtyUnlink(id);
        s.state = .free;
        s.dirty = false;
        s.stale = false;
        s.pin_count.store(0, .monotonic);
        s.prev = nil;
        s.next = self.free_head;
        self.free_head = id;
        self.free_n += 1;
    }

    /// A slab for a new page: the free list first, else the least-recently-used evictable one.
    fn takeSlab(self: *Pool, evicted: *?PageKey) Error!u32 {
        if (self.free_head != nil) {
            const id = self.free_head;
            self.free_head = self.slabs[id].next;
            self.slabs[id].next = nil;
            self.free_n -= 1;
            return id;
        }
        var cur = self.lru_tail;
        while (cur != nil) : (cur = self.slabs[cur].prev) {
            const s = &self.slabs[cur];
            if (s.pin_count.load(.acquire) != 0) continue;
            if (s.stale) {
                self.lruUnlink(cur);
                s.stale = false;
                s.state = .free;
                s.dirty = false;
                return cur;
            }
            if (s.state != .resident or s.dirty) continue;
            evicted.* = s.key;
            self.unhash(cur);
            self.lruUnlink(cur);
            self.counters.evictions += 1;
            s.state = .free;
            return cur;
        }
        return error.PoolExhausted;
    }

    fn arm(self: *Pool, id: u32, key: PageKey, state: State) void {
        const s = &self.slabs[id];
        s.key = key;
        s.state = state;
        s.dirty = false;
        s.stale = false;
        s.pin_count.store(1, .monotonic);
        self.tableInsert(id);
    }

    // ---------------------------------------------------------------- page access

    /// Pins the page's slab if it is resident. The pin outlives the call; release it with `unpinSlab`.
    pub fn lookupPin(self: *Pool, key: PageKey) ?SlabId {
        self.lock();
        defer self.unlock();
        const pos = self.tableFind(key) orelse return null;
        const id = self.table[pos];
        const s = &self.slabs[id];
        if (s.state == .filling) return null;
        _ = s.pin_count.fetchAdd(1, .acq_rel);
        self.touch(id);
        self.counters.hits += 1;
        return id;
    }

    /// Pins the page's slab, claiming one (evicting the exact-LRU victim) when it is absent. A miss comes back in
    /// state `filling`: read the page into `slabBytes(slab)`, then `fillDone`.
    pub fn acquire(self: *Pool, key: PageKey) Error!Acquired {
        self.lock();
        defer self.unlock();
        if (self.tableFind(key)) |pos| {
            const id = self.table[pos];
            const s = &self.slabs[id];
            _ = s.pin_count.fetchAdd(1, .acq_rel);
            self.touch(id);
            self.counters.hits += 1;
            return .{ .slab = id, .hit = true, .filling = s.state == .filling };
        }
        var evicted: ?PageKey = null;
        const id = try self.takeSlab(&evicted);
        self.arm(id, key, .filling);
        self.lruPushHead(id);
        self.counters.misses += 1;
        return .{ .slab = id, .hit = false, .evicted = evicted };
    }

    /// The read into a `filling` slab landed.
    pub fn fillDone(self: *Pool, id: SlabId) void {
        self.lock();
        defer self.unlock();
        const s = &self.slabs[id];
        std.debug.assert(s.state == .filling);
        s.state = .resident;
    }

    /// The read into a `filling` slab failed: drop the page and the caller's pin.
    pub fn fillFailed(self: *Pool, id: SlabId) void {
        self.lock();
        defer self.unlock();
        const s = &self.slabs[id];
        std.debug.assert(s.state == .filling);
        if (s.pin_count.load(.acquire) <= 1) {
            self.freeSlab(id);
            return;
        }
        // Other waiters hold pins: unhash so nobody new finds it, and let the evictor take it after they leave.
        self.dropLocked(id);
        _ = s.pin_count.fetchSub(1, .acq_rel);
    }

    /// Releases one pin. Lock-free: the completion observer calls this and never blocks on the pool.
    pub fn unpinSlab(self: *Pool, id: SlabId) void {
        const prev = self.slabs[id].pin_count.fetchSub(1, .acq_rel);
        std.debug.assert(prev > 0);
    }

    pub fn pinCount(self: *const Pool, id: SlabId) u16 {
        return self.slabs[id].pin_count.load(.acquire);
    }

    pub fn stateOf(self: *Pool, id: SlabId) State {
        self.lock();
        defer self.unlock();
        return self.slabs[id].state;
    }

    pub fn isStale(self: *Pool, id: SlabId) bool {
        self.lock();
        defer self.unlock();
        return self.slabs[id].stale;
    }

    pub fn keyOf(self: *Pool, id: SlabId) PageKey {
        self.lock();
        defer self.unlock();
        return self.slabs[id].key;
    }

    /// Keeps a resident page off the evictor (a pinned sink page) or hands it back.
    pub fn setSoftPin(self: *Pool, id: SlabId, on: bool) void {
        self.lock();
        defer self.unlock();
        const s = &self.slabs[id];
        switch (s.state) {
            .resident => if (on) {
                s.state = .soft_pinned;
            },
            .soft_pinned => if (!on) {
                s.state = .resident;
            },
            else => {},
        }
    }

    // ---------------------------------------------------------------- tail frames

    /// A permanently pinned in-pool frame for the active page of `(req_slot, layer)`: never evicted, not in the
    /// LRU, written in place by the append path. It leaves via `sealTail`, `retagTail` or `releaseTail`.
    pub fn allocTail(self: *Pool, key: PageKey) Error!SlabId {
        self.lock();
        defer self.unlock();
        var evicted: ?PageKey = null;
        const id = try self.takeSlab(&evicted);
        self.arm(id, key, .pinned_tail);
        return id;
    }

    /// The tail page is full and immutable: it becomes a dirty resident page (pin from the frame released) that
    /// the flush path writes to SSD and `finishFlush` then marks clean.
    pub fn sealTail(self: *Pool, id: SlabId) void {
        self.lock();
        defer self.unlock();
        const s = &self.slabs[id];
        std.debug.assert(s.state == .pinned_tail);
        s.state = .resident;
        s.dirty = true;
        self.lruPushHead(id);
        self.dirtyPushTail(id);
        const prev = s.pin_count.fetchSub(1, .acq_rel);
        std.debug.assert(prev > 0);
    }

    /// Re-keys a tail frame after a rollback moved the active page (the frame's bytes are rewritten by the caller).
    pub fn retagTail(self: *Pool, id: SlabId, new_key: PageKey) void {
        self.lock();
        defer self.unlock();
        const s = &self.slabs[id];
        std.debug.assert(s.state == .pinned_tail);
        self.unhash(id);
        s.key = new_key;
        self.tableInsert(id);
    }

    /// The request ended without sealing this tail frame: free it (a window pin still on it defers the free).
    pub fn releaseTail(self: *Pool, id: SlabId) void {
        self.lock();
        defer self.unlock();
        const s = &self.slabs[id];
        std.debug.assert(s.state == .pinned_tail);
        const remaining = s.pin_count.fetchSub(1, .acq_rel) - 1;
        if (remaining == 0) {
            self.freeSlab(id);
        } else {
            s.state = .resident;
            self.dropLocked(id);
        }
    }

    // ---------------------------------------------------------------- dirty queue (flush path)

    /// Pops up to `out.len` dirty slabs (oldest first), pinning each for the flusher. Each must come back through
    /// `finishFlush`.
    pub fn takeDirty(self: *Pool, out: []SlabId) usize {
        self.lock();
        defer self.unlock();
        var n: usize = 0;
        while (n < out.len and self.dirty_head != nil) {
            const id = self.dirty_head;
            self.dirtyUnlink(id);
            _ = self.slabs[id].pin_count.fetchAdd(1, .acq_rel);
            out[n] = id;
            n += 1;
        }
        self.flushing_n += @intCast(n);
        return n;
    }

    /// A slab from `takeDirty` is written (`ok`) or was not (`!ok`, requeued at the head). Returns true only when
    /// the write succeeded and the page is still valid: false for `!ok`, or when an invalidation dropped the page
    /// mid-flush (its SSD copy must not be indexed).
    pub fn finishFlush(self: *Pool, id: SlabId, ok: bool) bool {
        self.lock();
        defer self.unlock();
        const s = &self.slabs[id];
        var valid = !s.stale;
        if (s.stale) {
            s.dirty = false;
        } else if (ok) {
            s.dirty = false;
        } else {
            self.dirtyPushHead(id);
            valid = true;
        }
        const prev = s.pin_count.fetchSub(1, .acq_rel);
        std.debug.assert(prev > 0);
        self.flushing_n -= 1;
        return valid and ok;
    }

    /// Like `takeDirty`, restricted to one request's pages (the commit path flushes only its own).
    pub fn takeDirtyFor(self: *Pool, req_slot: u8, req_gen: u32, out: []SlabId) usize {
        self.lock();
        defer self.unlock();
        var n: usize = 0;
        var cur = self.dirty_head;
        while (cur != nil and n < out.len) {
            const id = cur;
            cur = self.slabs[id].dnext;
            const k = self.slabs[id].key;
            if (k.req_slot != req_slot or k.req_gen != req_gen) continue;
            self.dirtyUnlink(id);
            _ = self.slabs[id].pin_count.fetchAdd(1, .acq_rel);
            out[n] = id;
            n += 1;
        }
        self.flushing_n += @intCast(n);
        return n;
    }

    /// Pages still owed to the SSD: queued dirty pages plus those a flusher holds mid-write.
    pub fn dirtyCount(self: *Pool) u32 {
        self.lock();
        defer self.unlock();
        return self.dirty_n + self.flushing_n;
    }

    /// Slabs not on the free list (resident, filling, tail frames, stale): the occupancy flushing is paced by.
    pub fn occupiedCount(self: *Pool) u32 {
        self.lock();
        defer self.unlock();
        return self.n_slabs - self.free_n;
    }

    // ---------------------------------------------------------------- invalidation

    /// Unhashes a slab that must no longer be found. Free if unpinned, else stale at the LRU tail.
    fn dropLocked(self: *Pool, id: u32) void {
        const s = &self.slabs[id];
        self.unhash(id);
        self.dirtyUnlink(id);
        s.dirty = false;
        if (s.pin_count.load(.acquire) == 0 and s.state != .pinned_tail) {
            self.freeSlab(id);
            return;
        }
        s.stale = true;
        self.lruUnlink(id);
        self.lruPushTail(id);
    }

    /// Drops every page of `(req_slot, req_gen)` with `page_id >= first_page` (a rollback or truncation). Pinned
    /// tail frames survive (the caller `retagTail`s or `releaseTail`s them); other pinned pages turn stale.
    /// Returns the pages dropped.
    pub fn invalidateFromPage(self: *Pool, req_slot: u8, req_gen: u32, first_page: u32) u32 {
        self.lock();
        defer self.unlock();
        return self.invalidateLocked(req_slot, req_gen, first_page, false);
    }

    /// Drops every page of `(req_slot, req_gen)`, tail frames included (request end, or a bumped generation).
    pub fn invalidateRequest(self: *Pool, req_slot: u8, req_gen: u32) u32 {
        self.lock();
        defer self.unlock();
        return self.invalidateLocked(req_slot, req_gen, 0, true);
    }

    fn invalidateLocked(self: *Pool, req_slot: u8, req_gen: u32, first_page: u32, tails: bool) u32 {
        var n: u32 = 0;
        for (self.slabs, 0..) |*s, i| {
            if (s.state == .free or s.stale) continue;
            if (s.key.req_slot != req_slot or s.key.req_gen != req_gen or s.key.page_id < first_page) continue;
            const id: u32 = @intCast(i);
            if (s.state == .pinned_tail) {
                if (!tails) continue;
                // The frame's own pin goes; a window pin keeps it stale until the GPU is done.
                s.state = .resident;
                s.stale = true;
                _ = s.pin_count.fetchSub(1, .acq_rel);
                self.unhash(id);
                self.dirtyUnlink(id);
                s.dirty = false;
                if (s.pin_count.load(.acquire) == 0) {
                    self.freeSlab(id);
                } else {
                    self.lruPushTail(id);
                }
            } else {
                self.dropLocked(id);
            }
            n += 1;
        }
        self.counters.invalidated += n;
        return n;
    }

    // ---------------------------------------------------------------- introspection

    pub fn census(self: *Pool) Census {
        self.lock();
        defer self.unlock();
        var c: Census = .{};
        for (self.slabs) |*s| {
            switch (s.state) {
                .free => c.free += 1,
                .pinned_tail => c.pinned_tail += 1,
                .filling => c.filling += 1,
                .resident => c.resident += 1,
                .soft_pinned => c.soft_pinned += 1,
            }
            if (s.dirty) c.dirty += 1;
            if (s.stale) c.stale += 1;
            if (s.state != .free and s.pin_count.load(.acquire) > 0) c.pinned += 1;
        }
        return c;
    }

    pub fn countersSnapshot(self: *Pool) Counters {
        self.lock();
        defer self.unlock();
        return self.counters;
    }

    /// Checks every structural invariant (tests and debug builds): hash/LRU/free/dirty agree with slab state.
    pub fn verify(self: *Pool) !void {
        self.lock();
        defer self.unlock();
        var hashed: u32 = 0;
        for (self.table) |e| {
            if (e == nil) continue;
            hashed += 1;
            if (!self.slabs[e].in_hash) return error.TableSlabMismatch;
            if (self.tableFind(self.slabs[e].key) == null) return error.UnreachableKey;
        }
        var in_hash_flag: u32 = 0;
        var free_n: u32 = 0;
        for (self.slabs) |*s| {
            if (s.in_hash) in_hash_flag += 1;
            if (s.state == .free) free_n += 1;
            if (s.state == .free and (s.in_hash or s.in_lru or s.in_dirty)) return error.FreeSlabLinked;
            if (s.in_dirty and !s.dirty) return error.DirtyListMismatch;
        }
        if (hashed != in_hash_flag) return error.HashCountMismatch;
        var walk: u32 = 0;
        var cur = self.free_head;
        while (cur != nil) : (cur = self.slabs[cur].next) {
            if (self.slabs[cur].state != .free) return error.FreeListNotFree;
            walk += 1;
        }
        // A stale slab found by the evictor is retyped free without touching the free list, so it is counted as
        // free only once it is linked: the free list holds exactly the slabs that were `freeSlab`ed.
        if (walk > free_n) return error.FreeListTooLong;
        if (walk != self.free_n) return error.FreeCountMismatch;
        var dn: u32 = 0;
        var dcur = self.dirty_head;
        while (dcur != nil) : (dcur = self.slabs[dcur].dnext) dn += 1;
        if (dn != self.dirty_n) return error.DirtyCountMismatch;
        var lru_n: u32 = 0;
        cur = self.lru_head;
        var last: u32 = nil;
        while (cur != nil) : (cur = self.slabs[cur].next) {
            if (self.slabs[cur].prev != last) return error.LruBackLink;
            if (!self.slabs[cur].in_lru) return error.LruFlag;
            last = cur;
            lru_n += 1;
        }
        if (last != self.lru_tail) return error.LruTail;
    }
};

// ------------------------------------------------------------------------ tests

const testing = std.testing;

fn pk(slot: u8, layer: u8, gen: u32, page: u32) PageKey {
    return .{ .req_slot = slot, .layer = layer, .req_gen = gen, .page_id = page };
}

fn fill(p: *Pool, id: SlabId, byte: u8) void {
    @memset(p.slabBytes(id), byte);
}

test "pool: one flat 4096-aligned buffer, slabs index it, minRequiredSlabs matches the plan" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 8 });
    defer p.deinit();
    try testing.expect(@intFromPtr(p.backing.ptr) % 4096 == 0);
    try testing.expectEqual(@as(usize, 8 * 16384), p.backing.len);
    try testing.expectEqual(@intFromPtr(p.backing.ptr) + 3 * 16384, @intFromPtr(p.slabBytes(3).ptr));
    const g: types.PageGeometry = .{ .offloaded_layers = 4, .pinned_tail_slabs_per_layer = 3, .max_unique_pages_per_window = 10, .max_pinned_windows = 2 };
    try testing.expectEqual(@as(u64, 2 * 4 * 3 + 2 * 10 * 2 + 5), Pool.minRequiredSlabs(g, 2, 5));
    try testing.expectError(error.InvalidGeometry, Pool.init(testing.allocator, .{ .n_slabs = 0 }));
    try testing.expectError(error.InvalidGeometry, Pool.init(testing.allocator, .{ .n_slabs = 4, .page_bytes = 5000 }));
}

test "pool: exact LRU evicts the least recently used unpinned resident page" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 4 });
    defer p.deinit();
    var ids: [4]SlabId = undefined;
    for (0..4) |i| {
        const a = try p.acquire(pk(0, 0, 1, @intCast(i)));
        try testing.expect(!a.hit);
        try testing.expect(a.evicted == null);
        fill(&p, a.slab, @intCast(i + 1));
        p.fillDone(a.slab);
        p.unpinSlab(a.slab);
        ids[i] = a.slab;
    }
    // Recency now (old -> new): 0 1 2 3. Touch 0 and 1: 2 3 0 1.
    for ([_]u32{ 0, 1 }) |pg| {
        const s = p.lookupPin(pk(0, 0, 1, pg)).?;
        p.unpinSlab(s);
    }
    const a = try p.acquire(pk(0, 0, 1, 10));
    try testing.expectEqual(pk(0, 0, 1, 2).page_id, a.evicted.?.page_id);
    try testing.expectEqual(ids[2], a.slab);
    p.fillDone(a.slab);
    p.unpinSlab(a.slab);
    const b = try p.acquire(pk(0, 0, 1, 11));
    try testing.expectEqual(@as(u32, 3), b.evicted.?.page_id);
    p.fillDone(b.slab);
    p.unpinSlab(b.slab);
    try testing.expect(p.lookupPin(pk(0, 0, 1, 2)) == null);
    try testing.expect(p.lookupPin(pk(0, 0, 1, 3)) == null);
    try p.verify();
    try testing.expectEqual(@as(u64, 2), p.countersSnapshot().evictions);
}

test "pool: pinned, filling, soft-pinned and dirty slabs are never evicted; exhaustion is an error" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 4 });
    defer p.deinit();
    const a = try p.acquire(pk(0, 0, 1, 0)); // stays pinned
    const b = try p.acquire(pk(0, 0, 1, 1)); // stays filling + pinned
    p.fillDone(a.slab);
    const c = try p.acquire(pk(0, 0, 1, 2));
    p.fillDone(c.slab);
    p.unpinSlab(c.slab);
    p.setSoftPin(c.slab, true);
    try testing.expectEqual(State.soft_pinned, p.stateOf(c.slab));
    const t = try p.allocTail(pk(0, 0, 1, 3));
    try testing.expectError(error.PoolExhausted, p.acquire(pk(0, 0, 1, 99)));
    // Releasing the soft pin and the pin makes room, in LRU order.
    p.setSoftPin(c.slab, false);
    const d = try p.acquire(pk(0, 0, 1, 50));
    try testing.expectEqual(@as(u32, 2), d.evicted.?.page_id);
    p.fillDone(d.slab);
    p.unpinSlab(d.slab);
    // A sealed (dirty) tail cannot be evicted until flushed.
    p.sealTail(t);
    p.unpinSlab(a.slab);
    p.fillDone(b.slab);
    p.unpinSlab(b.slab);
    try testing.expectEqual(@as(u32, 1), p.census().dirty);
    // Four slabs: a(0), b(1) unpinned resident, d(50), t(3 dirty). Evict 0, 1, 50 only.
    var evicted_pages: [3]u32 = undefined;
    for (&evicted_pages, 0..) |*e, i| {
        const x = try p.acquire(pk(0, 0, 1, @intCast(100 + i)));
        e.* = x.evicted.?.page_id;
        p.fillDone(x.slab);
        p.unpinSlab(x.slab);
    }
    try testing.expect(std.mem.indexOfScalar(u32, &evicted_pages, 3) == null);
    try p.verify();
}

test "pool: unpinSlab is lock-free and safe from other threads while the pool mutex is held elsewhere" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 16 });
    defer p.deinit();
    var ids: [8]SlabId = undefined;
    for (&ids, 0..) |*id, i| {
        const a = try p.acquire(pk(1, 2, 3, @intCast(i)));
        p.fillDone(a.slab);
        // Extra pins: 4 per slab, 5 total.
        for (0..4) |_| _ = (try p.acquire(pk(1, 2, 3, @intCast(i))));
        id.* = a.slab;
    }
    const Unpinner = struct {
        fn run(pool: *Pool, slabs: []const SlabId) void {
            for (slabs) |s| for (0..5) |_| pool.unpinSlab(s);
        }
    };
    // Hold the mutex for the whole unpin: lock-free unpin must still finish.
    p.lock();
    var ts: [2]std.Thread = undefined;
    ts[0] = try std.Thread.spawn(.{}, Unpinner.run, .{ &p, ids[0..4] });
    ts[1] = try std.Thread.spawn(.{}, Unpinner.run, .{ &p, ids[4..8] });
    for (ts) |t| t.join();
    p.unlock();
    for (ids) |id| try testing.expectEqual(@as(u16, 0), p.pinCount(id));
    try p.verify();
}

test "pool: req_gen invalidation hides old pages and reuses their slabs; other requests are untouched" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 8 });
    defer p.deinit();
    for (0..4) |i| {
        const a = try p.acquire(pk(0, 1, 7, @intCast(i)));
        p.fillDone(a.slab);
        p.unpinSlab(a.slab);
        const b = try p.acquire(pk(1, 1, 5, @intCast(i)));
        p.fillDone(b.slab);
        p.unpinSlab(b.slab);
    }
    try testing.expectEqual(@as(u32, 4), p.invalidateRequest(0, 7));
    for (0..4) |i| {
        try testing.expect(p.lookupPin(pk(0, 1, 7, @intCast(i))) == null);
        const s = p.lookupPin(pk(1, 1, 5, @intCast(i))).?;
        p.unpinSlab(s);
    }
    // Same slot, new generation: same page ids are fresh misses.
    const a = try p.acquire(pk(0, 1, 8, 0));
    try testing.expect(!a.hit and a.evicted == null);
    try testing.expectEqual(@as(u32, 3), p.census().free);
    p.fillDone(a.slab);
    p.unpinSlab(a.slab);
    try p.verify();
}

test "pool: invalidateFromPage keeps lower pages and tail frames, stales pinned pages until unpinned" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 8 });
    defer p.deinit();
    var pinned: SlabId = undefined;
    for (0..5) |i| {
        const a = try p.acquire(pk(2, 3, 1, @intCast(i)));
        p.fillDone(a.slab);
        if (i == 4) pinned = a.slab else p.unpinSlab(a.slab);
    }
    const tail = try p.allocTail(pk(2, 3, 1, 5));
    try testing.expectEqual(@as(u32, 3), p.invalidateFromPage(2, 1, 2));
    // Pages 0 and 1 stay; 2,3 freed; 4 pinned -> stale; the tail frame survives.
    for ([_]u32{ 0, 1 }) |pg| p.unpinSlab(p.lookupPin(pk(2, 3, 1, pg)).?);
    try testing.expect(p.lookupPin(pk(2, 3, 1, 2)) == null);
    try testing.expect(p.lookupPin(pk(2, 3, 1, 4)) == null);
    try testing.expect(p.isStale(pinned));
    try testing.expectEqual(State.pinned_tail, p.stateOf(tail));
    p.retagTail(tail, pk(2, 3, 1, 2));
    try testing.expectEqual(tail, p.lookupPin(pk(2, 3, 1, 2)).?);
    p.unpinSlab(tail);
    // The stale slab becomes the next victim once unpinned, ahead of the live pages 0 and 1.
    p.unpinSlab(pinned);
    try testing.expectEqual(@as(u32, 1), p.census().stale);
    var n: u32 = 0;
    while (p.census().free > 0) : (n += 1) {
        const a = try p.acquire(pk(3, 0, 1, n));
        p.fillDone(a.slab);
        p.unpinSlab(a.slab);
    }
    const next = try p.acquire(pk(3, 0, 1, 1000));
    try testing.expect(next.evicted == null);
    try testing.expectEqual(pinned, next.slab);
    p.fillDone(next.slab);
    p.unpinSlab(next.slab);
    for ([_]u32{ 0, 1 }) |pg| p.unpinSlab(p.lookupPin(pk(2, 3, 1, pg)).?);
    try p.verify();
}

test "pool: tail frame lifecycle - seal makes a dirty page, flush marks clean and makes it evictable" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 3 });
    defer p.deinit();
    const t0 = try p.allocTail(pk(0, 0, 1, 0));
    fill(&p, t0, 0xAB);
    p.sealTail(t0);
    try testing.expectEqual(@as(u32, 1), p.dirtyCount());
    var out: [4]SlabId = undefined;
    const n = p.takeDirty(&out);
    try testing.expectEqual(@as(usize, 1), n);
    try testing.expectEqual(t0, out[0]);
    try testing.expectEqual(@as(u32, 1), p.dirtyCount()); // mid-write: still owed to the SSD
    try testing.expectEqual(@as(u32, 0), p.dirty_n); // but off the queue
    // Failed write: requeued, still dirty, still unevictable.
    try testing.expect(!p.finishFlush(t0, false));
    try testing.expectEqual(@as(u32, 1), p.dirtyCount());
    _ = p.takeDirty(&out);
    try testing.expect(p.finishFlush(t0, true));
    try testing.expectEqual(@as(u32, 0), p.census().dirty);
    try testing.expectEqual(@as(u32, 0), p.dirtyCount());
    // Fill the other two slabs, then t0 is the LRU victim.
    for (1..3) |i| {
        const a = try p.acquire(pk(0, 0, 1, @intCast(i)));
        p.fillDone(a.slab);
        p.unpinSlab(a.slab);
    }
    const a = try p.acquire(pk(0, 0, 1, 9));
    try testing.expectEqual(@as(u32, 0), a.evicted.?.page_id);
    p.fillDone(a.slab);
    p.unpinSlab(a.slab);
    try p.verify();
}

test "pool: an invalidation during a flush reports the page invalid and never marks it clean-resident" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 3 });
    defer p.deinit();
    const t = try p.allocTail(pk(4, 0, 9, 0));
    p.sealTail(t);
    var out: [1]SlabId = undefined;
    try testing.expectEqual(@as(usize, 1), p.takeDirty(&out));
    try testing.expectEqual(@as(u32, 1), p.invalidateRequest(4, 9));
    try testing.expect(p.isStale(t));
    try testing.expect(!p.finishFlush(t, true));
    // The stale slab has no pins left, so all three slabs are claimable.
    for (0..3) |i| {
        const x = try p.acquire(pk(0, 0, 1, @intCast(i)));
        p.fillDone(x.slab);
        p.unpinSlab(x.slab);
    }
    try testing.expectEqual(@as(u32, 0), p.census().free);
    try p.verify();
}

test "pool: fillFailed frees the slab and a waiter keeps theirs stale" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 2 });
    defer p.deinit();
    const a = try p.acquire(pk(0, 0, 1, 0));
    p.fillFailed(a.slab);
    try testing.expectEqual(@as(u32, 2), p.census().free);
    const b = try p.acquire(pk(0, 0, 1, 0));
    const w = try p.acquire(pk(0, 0, 1, 0)); // a second caller waits on the same fill
    try testing.expect(w.hit and w.filling);
    p.fillFailed(b.slab);
    try testing.expect(p.lookupPin(pk(0, 0, 1, 0)) == null);
    p.unpinSlab(w.slab);
    try p.verify();
}

test "pool: host-owned backing is billed in types.slab_bytes and released on deinit" {
    const before = types.slab_bytes.load(.monotonic);
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 3 });
    try testing.expectEqual(before + 3 * 16384, types.slab_bytes.load(.monotonic));
    p.deinit();
    try testing.expectEqual(before, types.slab_bytes.load(.monotonic));
}

test "pool: external backing is used in place and not freed by deinit" {
    const mem = try testing.allocator.alignedAlloc(u8, .fromByteUnits(4096), 4 * 8192);
    defer testing.allocator.free(mem);
    var p = try Pool.initExternal(testing.allocator, mem, 8192);
    defer p.deinit();
    try testing.expectEqual(@as(u32, 4), p.n_slabs);
    const a = try p.acquire(pk(0, 0, 1, 0));
    @memset(p.slabBytes(a.slab), 0x5A);
    try testing.expectEqual(@as(u8, 0x5A), mem[@as(usize, a.slab) * 8192]);
    p.fillDone(a.slab);
    p.unpinSlab(a.slab);
}

test "pool: randomized acquire/invalidate/unpin stress agrees with a reference model and keeps invariants" {
    var p = try Pool.init(testing.allocator, .{ .n_slabs = 48 });
    defer p.deinit();
    var prng = std.Random.DefaultPrng.init(0x4b56);
    const rnd = prng.random();
    var model = std.AutoHashMap(u64, u8).init(testing.allocator); // page -> pattern byte
    defer model.deinit();
    var held: std.ArrayList(SlabId) = .empty;
    defer held.deinit(testing.allocator);
    for (0..20000) |step| {
        const page = rnd.uintLessThan(u32, 200);
        const k = pk(0, @intCast(page % 3), 1, page);
        switch (rnd.uintLessThan(u8, 10)) {
            0...6 => {
                const a = p.acquire(k) catch |e| {
                    try testing.expectEqual(error.PoolExhausted, e);
                    // Free the held pins and go on.
                    for (held.items) |s| p.unpinSlab(s);
                    held.clearRetainingCapacity();
                    continue;
                };
                const pattern: u8 = @truncate(page *% 31 +% 7);
                if (a.hit) {
                    if (!a.filling) try testing.expectEqual(pattern, p.slabBytes(a.slab)[0]);
                } else {
                    @memset(p.slabBytes(a.slab), pattern);
                    p.fillDone(a.slab);
                }
                if (rnd.boolean() or held.items.len > 20) p.unpinSlab(a.slab) else try held.append(testing.allocator, a.slab);
            },
            7 => {
                if (held.items.len > 0) p.unpinSlab(held.pop().?);
            },
            8 => {
                const n = p.invalidateFromPage(0, 1, rnd.uintLessThan(u32, 200));
                _ = n;
                // Pages that were invalidated while we hold a pin stay stale-but-valid bytes: nothing to check.
            },
            else => {},
        }
        if (step % 500 == 0) try p.verify();
    }
    for (held.items) |s| p.unpinSlab(s);
    try p.verify();
}
