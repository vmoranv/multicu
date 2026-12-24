use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Condvar, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};
use uuid::Uuid;

pub const LEASE_TTL: Duration = Duration::from_secs(120);

const IN_FLIGHT_SHARDS: usize = 16;

#[repr(align(64))]
struct CachePadded<T>(T);

impl<T: Default> Default for CachePadded<T> {
    fn default() -> Self {
        Self(T::default())
    }
}

#[inline]
fn clock_origin() -> Instant {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    *ORIGIN.get_or_init(Instant::now)
}

#[inline]
fn instant_to_ns(instant: Instant) -> u64 {
    let dur = instant.saturating_duration_since(clock_origin());
    u64::try_from(dur.as_nanos()).unwrap_or(u64::MAX)
}

/// Strictly parses a canonical 36-byte lowercase hyphenated UUID string
/// (`xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`) into its big-endian `(hi, lo)`
/// 128-bit representation. Rejects uppercase, unhyphenated, braced, or any
/// non-canonical encoding so equality matches `active.lease_id == lease_id`
/// bit-for-bit.
#[inline]
fn parse_canonical_uuid_bytes(s: &str) -> Option<(u64, u64)> {
    let b = s.as_bytes();
    if b.len() != 36 || b[8] != b'-' || b[13] != b'-' || b[18] != b'-' || b[23] != b'-' {
        return None;
    }
    #[inline]
    fn hex_nibble(c: u8) -> Option<u64> {
        match c {
            b'0'..=b'9' => Some(u64::from(c - b'0')),
            b'a'..=b'f' => Some(u64::from(c - b'a' + 10)),
            _ => None,
        }
    }
    #[inline]
    fn parse_hex_range(b: &[u8], start: usize, end: usize, acc: &mut u64) -> bool {
        let mut i = start;
        while i < end {
            let Some(n) = hex_nibble(b[i]) else {
                return false;
            };
            *acc = (*acc << 4) | n;
            i += 1;
        }
        true
    }
    let mut hi = 0u64;
    let mut lo = 0u64;
    if !parse_hex_range(b, 0, 8, &mut hi)
        || !parse_hex_range(b, 9, 13, &mut hi)
        || !parse_hex_range(b, 14, 18, &mut hi)
        || !parse_hex_range(b, 19, 23, &mut lo)
        || !parse_hex_range(b, 24, 36, &mut lo)
    {
        return None;
    }
    Some((hi, lo))
}

#[inline]
fn thread_shard_index() -> usize {
    static NEXT_SHARD: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static SHARD: usize = NEXT_SHARD.fetch_add(1, Ordering::Relaxed) & (IN_FLIGHT_SHARDS - 1);
    }
    SHARD.with(|&idx| idx)
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct LeaseInfo {
    pub agent_id: String,
    pub lease_id: String,
    /// Monotonically increasing fencing token for this endpoint lease.
    pub lease_epoch: u64,
    pub expires_in_seconds: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct LeaseStatus {
    pub agent_id: String,
    pub expires_in_seconds: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AcquireError {
    Busy {
        current_owner: String,
        expires_in_seconds: u64,
    },
    LeaseEpochExhausted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlError {
    LeaseExpired,
    LeaseRejected,
    ReleaseFailed,
    LeaseEpochExhausted,
}

impl std::fmt::Display for ControlError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::LeaseExpired => "control lease is absent or expired; acquire a new lease",
            Self::LeaseRejected => "lease_id does not own this endpoint",
            Self::ReleaseFailed => "could not release active touch contacts",
            Self::LeaseEpochExhausted => "endpoint lease epoch space is exhausted",
        })
    }
}

impl std::error::Error for ControlError {}

#[derive(Clone, Debug)]
struct ActiveLease {
    agent_id: String,
    lease_id: String,
    lease_id_hi: u64,
    lease_id_lo: u64,
    lease_epoch: u64,
    expires_at: Instant,
}

struct State {
    active: Option<ActiveLease>,
    next_lease_epoch: u64,
}

impl Default for State {
    fn default() -> Self {
        Self {
            active: None,
            next_lease_epoch: 1,
        }
    }
}

#[derive(Default)]
struct FastLeaseSnapshot {
    draining: AtomicBool,
    seq: AtomicU64,
    epoch: AtomicU64,
    expires_ns: AtomicU64,
    lease_id_hi: AtomicU64,
    lease_id_lo: AtomicU64,
}

#[derive(Clone, Copy)]
struct LeaseSnapshot {
    epoch: u64,
    expires_ns: u64,
    lease_id_hi: u64,
    lease_id_lo: u64,
}

#[derive(Default)]
struct SlowState {
    // Serializes lease transitions (acquire/renew/release/expire) and slow-path
    // admission during draining; steady-state actions bypass this mutex.
    operation: Mutex<()>,
    state: Mutex<State>,
    idle: Condvar,
}

pub struct ControlRegistry {
    // Read-mostly snapshot line: stays Shared (S) across all cores during steady state.
    fast: CachePadded<FastLeaseSnapshot>,
    // Per-thread-sharded in-flight counters: each shard occupies its own 64-byte line
    // to eliminate cross-core cache-line ping-pong under concurrent submissions.
    shards: [CachePadded<AtomicUsize>; IN_FLIGHT_SHARDS],
    // Cold lease transition locks, isolated on a separate cache line.
    slow: CachePadded<SlowState>,
}

impl Default for ControlRegistry {
    fn default() -> Self {
        let _ = clock_origin();
        Self {
            fast: CachePadded::default(),
            shards: std::array::from_fn(|_| CachePadded(AtomicUsize::new(0))),
            slow: CachePadded::default(),
        }
    }
}

struct ActionPermit<'a> {
    registry: &'a ControlRegistry,
    shard_idx: usize,
}

impl Drop for ActionPermit<'_> {
    fn drop(&mut self) {
        // SeqCst decrement + SeqCst draining check forms the Dekker pair with
        // DrainGuard::enter (`draining.store(true, SeqCst)`) + `all_shards_zero()`
        // under `slow.state` lock, preventing any lost wakeup on `slow.idle`.
        self.registry.shards[self.shard_idx]
            .0
            .fetch_sub(1, Ordering::SeqCst);
        if self.registry.fast.0.draining.load(Ordering::SeqCst) {
            let _state = self
                .registry
                .slow
                .0
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            self.registry.slow.0.idle.notify_all();
        }
    }
}

/// RAII guard that sets `draining = true` while draining in-flight actions and
/// running release/expiry cleanup, guaranteeing `draining` resets even on error
/// or unwind.
struct DrainGuard<'a> {
    registry: &'a ControlRegistry,
}

impl<'a> DrainGuard<'a> {
    fn enter(registry: &'a ControlRegistry) -> Self {
        registry.fast.0.draining.store(true, Ordering::SeqCst);
        Self { registry }
    }
}

impl Drop for DrainGuard<'_> {
    fn drop(&mut self) {
        self.registry.fast.0.draining.store(false, Ordering::Release);
    }
}

impl ControlRegistry {
    fn publish_snapshot(&self, active: Option<(u64, Instant, u64, u64)>) {
        let seq = self.fast.0.seq.load(Ordering::Relaxed);
        self.fast.0.seq.store(seq.wrapping_add(1), Ordering::Release);
        fence(Ordering::Release);
        match active {
            Some((epoch, expires_at, hi, lo)) => {
                self.fast.0.epoch.store(epoch, Ordering::Relaxed);
                self.fast
                    .0
                    .expires_ns
                    .store(instant_to_ns(expires_at), Ordering::Relaxed);
                self.fast.0.lease_id_hi.store(hi, Ordering::Relaxed);
                self.fast.0.lease_id_lo.store(lo, Ordering::Relaxed);
            }
            None => {
                self.fast.0.epoch.store(0, Ordering::Relaxed);
                self.fast.0.expires_ns.store(0, Ordering::Relaxed);
                self.fast.0.lease_id_hi.store(0, Ordering::Relaxed);
                self.fast.0.lease_id_lo.store(0, Ordering::Relaxed);
            }
        }
        self.fast.0.seq.store(seq.wrapping_add(2), Ordering::Release);
    }

    #[inline]
    fn read_fast_snapshot(&self) -> Option<LeaseSnapshot> {
        let s1 = self.fast.0.seq.load(Ordering::Acquire);
        if s1 & 1 != 0 {
            return None;
        }
        let epoch = self.fast.0.epoch.load(Ordering::Relaxed);
        let expires_ns = self.fast.0.expires_ns.load(Ordering::Relaxed);
        let lease_id_hi = self.fast.0.lease_id_hi.load(Ordering::Relaxed);
        let lease_id_lo = self.fast.0.lease_id_lo.load(Ordering::Relaxed);
        fence(Ordering::Acquire);
        let s2 = self.fast.0.seq.load(Ordering::Relaxed);
        if s1 != s2 || expires_ns == u64::MAX {
            return None;
        }
        Some(LeaseSnapshot {
            epoch,
            expires_ns,
            lease_id_hi,
            lease_id_lo,
        })
    }

    #[inline]
    fn enter_flight_fast(&self) -> Option<ActionPermit<'_>> {
        if self.fast.0.draining.load(Ordering::Acquire) {
            return None;
        }
        let shard_idx = thread_shard_index();
        self.shards[shard_idx].0.fetch_add(1, Ordering::SeqCst);
        if self.fast.0.draining.load(Ordering::SeqCst) {
            self.shards[shard_idx].0.fetch_sub(1, Ordering::SeqCst);
            let _state = self
                .slow
                .0
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            self.slow.0.idle.notify_all();
            return None;
        }
        Some(ActionPermit {
            registry: self,
            shard_idx,
        })
    }

    #[inline]
    fn check_epoch_snapshot(snap: LeaseSnapshot, epoch: u64) -> Result<(), ControlError> {
        if snap.epoch == 0 || snap.expires_ns <= instant_to_ns(Instant::now()) {
            return Err(ControlError::LeaseExpired);
        }
        if snap.epoch == epoch {
            Ok(())
        } else {
            Err(ControlError::LeaseRejected)
        }
    }

    #[inline]
    fn check_lease_id_snapshot(snap: LeaseSnapshot, lease_id: &str) -> Result<(), ControlError> {
        if snap.epoch == 0 {
            return Err(ControlError::LeaseExpired);
        }
        let Some((hi, lo)) = parse_canonical_uuid_bytes(lease_id) else {
            return Err(ControlError::LeaseRejected);
        };
        if hi != snap.lease_id_hi || lo != snap.lease_id_lo {
            return Err(ControlError::LeaseRejected);
        }
        if snap.expires_ns > instant_to_ns(Instant::now()) {
            Ok(())
        } else {
            Err(ControlError::LeaseExpired)
        }
    }

    #[inline]
    fn check_binding_snapshot(
        snap: LeaseSnapshot,
        lease_id: &str,
        epoch: u64,
    ) -> Result<(), ControlError> {
        if snap.epoch == 0 {
            return Err(ControlError::LeaseExpired);
        }
        if snap.epoch != epoch {
            return Err(ControlError::LeaseRejected);
        }
        let Some((hi, lo)) = parse_canonical_uuid_bytes(lease_id) else {
            return Err(ControlError::LeaseRejected);
        };
        if hi != snap.lease_id_hi || lo != snap.lease_id_lo {
            return Err(ControlError::LeaseRejected);
        }
        if snap.expires_ns > instant_to_ns(Instant::now()) {
            Ok(())
        } else {
            Err(ControlError::LeaseExpired)
        }
    }

    #[inline]
    fn check_lease_and_epoch_snapshot(
        snap: LeaseSnapshot,
        lease_id: &str,
        epoch: u64,
    ) -> Result<(), ControlError> {
        if snap.epoch == 0 {
            return Err(ControlError::LeaseExpired);
        }
        let Some((hi, lo)) = parse_canonical_uuid_bytes(lease_id) else {
            return Err(ControlError::LeaseRejected);
        };
        if hi != snap.lease_id_hi || lo != snap.lease_id_lo {
            return Err(ControlError::LeaseRejected);
        }
        if snap.expires_ns <= instant_to_ns(Instant::now()) {
            return Err(ControlError::LeaseExpired);
        }
        if snap.epoch == epoch {
            Ok(())
        } else {
            Err(ControlError::LeaseRejected)
        }
    }

    /// Lock-free check indicating whether an active lease is currently expired.
    pub fn has_expired_lease(&self) -> bool {
        if let Some(snap) = self.read_fast_snapshot() {
            return snap.epoch != 0 && snap.expires_ns <= instant_to_ns(Instant::now());
        }
        let now = Instant::now();
        self.slow
            .0
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .active
            .as_ref()
            .is_some_and(|lease| lease.expires_at <= now)
    }

    /// Admission check only; execution must additionally hold the operation fence.
    pub fn authorize_epoch(&self, epoch: u64) -> Result<(), ControlError> {
        if let Some(snap) = self.read_fast_snapshot() {
            return Self::check_epoch_snapshot(snap, epoch);
        }
        let now = Instant::now();
        let state = self
            .slow
            .0
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        match state.active.as_ref() {
            Some(active) if active.expires_at <= now => Err(ControlError::LeaseExpired),
            Some(active) if active.lease_epoch == epoch => Ok(()),
            Some(_) => Err(ControlError::LeaseRejected),
            None => Err(ControlError::LeaseExpired),
        }
    }

    pub fn current_lease(&self) -> Option<LeaseStatus> {
        let now = Instant::now();
        if let Some(snap) = self.read_fast_snapshot()
            && (snap.epoch == 0 || snap.expires_ns <= instant_to_ns(now))
        {
            return None;
        }
        let state = self
            .slow
            .0
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        state
            .active
            .as_ref()
            .filter(|lease| lease.expires_at > now)
            .map(|lease| LeaseStatus {
                agent_id: lease.agent_id.clone(),
                expires_in_seconds: lease.expires_at.saturating_duration_since(now).as_secs(),
            })
    }

    pub fn acquire(&self, agent_id: impl Into<String>) -> Result<LeaseInfo, AcquireError> {
        let _operation = self
            .slow
            .0
            .operation
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let now = Instant::now();
        let mut state = self
            .slow
            .0
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(active) = state.active.as_ref() {
            if active.expires_at <= now {
                return Err(AcquireError::Busy {
                    current_owner: active.agent_id.clone(),
                    expires_in_seconds: 0,
                });
            }
            return Err(AcquireError::Busy {
                current_owner: active.agent_id.clone(),
                expires_in_seconds: active.expires_at.saturating_duration_since(now).as_secs(),
            });
        }

        let lease_epoch = state.next_lease_epoch;
        let Some(next_lease_epoch) = lease_epoch.checked_add(1) else {
            return Err(AcquireError::LeaseEpochExhausted);
        };
        let uuid = Uuid::new_v4();
        let raw = uuid.as_u128();
        let lease_id_hi = (raw >> 64) as u64;
        let lease_id_lo = raw as u64;
        let expires_at = now + LEASE_TTL;
        let lease = ActiveLease {
            agent_id: agent_id.into(),
            lease_id: uuid.to_string(),
            lease_id_hi,
            lease_id_lo,
            lease_epoch,
            expires_at,
        };
        let info = lease_info(&lease, now);
        state.next_lease_epoch = next_lease_epoch;
        state.active = Some(lease);
        self.publish_snapshot(Some((lease_epoch, expires_at, lease_id_hi, lease_id_lo)));
        Ok(info)
    }

    pub fn renew(&self, lease_id: &str) -> Result<LeaseInfo, ControlError> {
        let _operation = self
            .slow
            .0
            .operation
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let now = Instant::now();
        let mut state = self
            .slow
            .0
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let Some(active) = state.active.as_mut() else {
            return Err(ControlError::LeaseExpired);
        };
        if active.expires_at <= now {
            return Err(ControlError::LeaseExpired);
        }
        if active.lease_id != lease_id {
            return Err(ControlError::LeaseRejected);
        }
        let expires_at = now + LEASE_TTL;
        active.expires_at = expires_at;
        let info = lease_info(active, now);
        let (epoch, hi, lo) = (active.lease_epoch, active.lease_id_hi, active.lease_id_lo);
        self.publish_snapshot(Some((epoch, expires_at, hi, lo)));
        Ok(info)
    }

    pub fn authorize(&self, lease_id: &str) -> Result<(), ControlError> {
        if let Some(snap) = self.read_fast_snapshot() {
            return Self::check_lease_id_snapshot(snap, lease_id);
        }
        let now = Instant::now();
        let state = self
            .slow
            .0
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        match state.active.as_ref() {
            Some(active) if active.lease_id == lease_id && active.expires_at > now => Ok(()),
            Some(active) if active.lease_id == lease_id => Err(ControlError::LeaseExpired),
            Some(_) => Err(ControlError::LeaseRejected),
            None => Err(ControlError::LeaseExpired),
        }
    }

    /// Validate token and epoch against the same state snapshot.
    pub fn authorize_binding(&self, lease_id: &str, epoch: u64) -> Result<(), ControlError> {
        if let Some(snap) = self.read_fast_snapshot() {
            return Self::check_binding_snapshot(snap, lease_id, epoch);
        }
        let now = Instant::now();
        let state = self
            .slow
            .0
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        match state.active.as_ref() {
            Some(active) if active.lease_id != lease_id || active.lease_epoch != epoch => {
                Err(ControlError::LeaseRejected)
            }
            Some(active) if active.expires_at > now => Ok(()),
            _ => Err(ControlError::LeaseExpired),
        }
    }

    /// Point-in-time validation matching `run_if_authorized(lease_id, || authorize_epoch(epoch))`
    /// error precedence without acquiring the operation or state mutexes.
    pub fn authorize_lease_and_epoch(
        &self,
        lease_id: &str,
        epoch: u64,
    ) -> Result<(), ControlError> {
        if let Some(snap) = self.read_fast_snapshot() {
            return Self::check_lease_and_epoch_snapshot(snap, lease_id, epoch);
        }
        let now = Instant::now();
        let state = self
            .slow
            .0
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        match state.active.as_ref() {
            None => Err(ControlError::LeaseExpired),
            Some(active) if active.lease_id != lease_id => Err(ControlError::LeaseRejected),
            Some(active) if active.expires_at <= now => Err(ControlError::LeaseExpired),
            Some(active) if active.lease_epoch != epoch => Err(ControlError::LeaseRejected),
            Some(_) => Ok(()),
        }
    }

    pub fn run_if_authorized<T>(
        &self,
        lease_id: &str,
        action: impl FnOnce() -> T,
    ) -> Result<T, ControlError> {
        if let Some(_permit) = self.enter_flight_fast()
            && let Some(snap) = self.read_fast_snapshot()
        {
            Self::check_lease_id_snapshot(snap, lease_id)?;
            return Ok(action());
        }
        self.run_if_authorized_slow(lease_id, action)
    }

    #[cold]
    fn run_if_authorized_slow<T>(
        &self,
        lease_id: &str,
        action: impl FnOnce() -> T,
    ) -> Result<T, ControlError> {
        let operation = self
            .slow
            .0
            .operation
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let _permit = {
            let now = Instant::now();
            let state = self
                .slow
                .0
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            match state.active.as_ref() {
                Some(active) if active.lease_id == lease_id && active.expires_at > now => {}
                Some(active) if active.lease_id == lease_id => {
                    return Err(ControlError::LeaseExpired);
                }
                Some(_) => return Err(ControlError::LeaseRejected),
                None => return Err(ControlError::LeaseExpired),
            }
            let shard_idx = thread_shard_index();
            self.shards[shard_idx].0.fetch_add(1, Ordering::SeqCst);
            ActionPermit {
                registry: self,
                shard_idx,
            }
        };
        drop(operation);
        Ok(action())
    }

    /// Runs a realtime command only while the exact lease generation remains active.
    /// Admission is ordered against lease transitions. Release and expiry wait
    /// for admitted commands before clearing ownership or native input state.
    pub fn run_if_epoch_authorized<T>(
        &self,
        lease_epoch: u64,
        action: impl FnOnce() -> T,
    ) -> Result<T, ControlError> {
        if let Some(_permit) = self.enter_flight_fast()
            && let Some(snap) = self.read_fast_snapshot()
        {
            Self::check_epoch_snapshot(snap, lease_epoch)?;
            return Ok(action());
        }
        self.run_if_epoch_authorized_slow(lease_epoch, action)
    }

    #[cold]
    fn run_if_epoch_authorized_slow<T>(
        &self,
        lease_epoch: u64,
        action: impl FnOnce() -> T,
    ) -> Result<T, ControlError> {
        let operation = self
            .slow
            .0
            .operation
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let _permit = {
            let now = Instant::now();
            let state = self
                .slow
                .0
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            match state.active.as_ref() {
                Some(active) if active.expires_at <= now => {
                    return Err(ControlError::LeaseExpired);
                }
                Some(active) if active.lease_epoch != lease_epoch => {
                    return Err(ControlError::LeaseRejected);
                }
                None => return Err(ControlError::LeaseExpired),
                Some(_) => {}
            }
            let shard_idx = thread_shard_index();
            self.shards[shard_idx].0.fetch_add(1, Ordering::SeqCst);
            ActionPermit {
                registry: self,
                shard_idx,
            }
        };
        drop(operation);
        Ok(action())
    }

    pub fn release_with<T>(
        &self,
        lease_id: &str,
        before_release: impl FnOnce() -> Result<T, ControlError>,
    ) -> Result<T, ControlError> {
        let _operation = self
            .slow
            .0
            .operation
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let now = Instant::now();
        let state = self
            .slow
            .0
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        match state.active.as_ref() {
            Some(active) if active.lease_id == lease_id && active.expires_at > now => {
                drop(state);
                let _drain = DrainGuard::enter(self);
                self.wait_for_actions();
                let result = before_release()?;
                let mut state = self
                    .slow
                    .0
                    .state
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                state.active = None;
                self.publish_snapshot(None);
                Ok(result)
            }
            Some(_) => Err(ControlError::LeaseRejected),
            None => Err(ControlError::LeaseExpired),
        }
    }

    pub fn expire_with(&self, cleanup: impl FnOnce() -> bool) -> bool {
        // Fast path: skip the operation fence and state lock when no lease exists or none is expired.
        if !self.has_expired_lease() {
            return false;
        }
        let _operation = self
            .slow
            .0
            .operation
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let expired = {
            let now = Instant::now();
            self.slow
                .0
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .active
                .as_ref()
                .is_some_and(|lease| lease.expires_at <= now)
        };
        if expired {
            let _drain = DrainGuard::enter(self);
            self.wait_for_actions();
            let cleanup_succeeded = cleanup();
            let mut state = self
                .slow
                .0
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            state.active = None;
            self.publish_snapshot(None);
            !cleanup_succeeded
        } else {
            false
        }
    }

    fn all_shards_zero(&self) -> bool {
        self.shards
            .iter()
            .all(|shard| shard.0.load(Ordering::SeqCst) == 0)
    }

    fn wait_for_actions(&self) {
        let mut state = self
            .slow
            .0
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        while !self.all_shards_zero() {
            state = self
                .slow
                .0
                .idle
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

fn lease_info(lease: &ActiveLease, now: Instant) -> LeaseInfo {
    LeaseInfo {
        agent_id: lease.agent_id.clone(),
        lease_id: lease.lease_id.clone(),
        lease_epoch: lease.lease_epoch,
        expires_in_seconds: lease.expires_at.saturating_duration_since(now).as_secs(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    #[test]
    fn canonical_uuid_parser_enforces_exact_lowercase_hyphenated_equality() {
        for _ in 0..32 {
            let uuid = Uuid::new_v4();
            let canonical = uuid.to_string();
            let raw = uuid.as_u128();
            let expected = ((raw >> 64) as u64, raw as u64);
            assert_eq!(parse_canonical_uuid_bytes(&canonical), Some(expected));

            // Uppercase variant must be rejected (must not match active.lease_id == lease_id).
            let upper = canonical.to_ascii_uppercase();
            if upper != canonical {
                assert_eq!(parse_canonical_uuid_bytes(&upper), None);
            }
            // Non-hyphenated, braced, and truncated variants must be rejected.
            let simple = uuid.simple().to_string();
            assert_eq!(parse_canonical_uuid_bytes(&simple), None);
            assert_eq!(
                parse_canonical_uuid_bytes(&format!("{{{canonical}}}")),
                None
            );
            assert_eq!(parse_canonical_uuid_bytes(&canonical[..35]), None);
        }
        assert_eq!(parse_canonical_uuid_bytes(""), None);
        assert_eq!(
            parse_canonical_uuid_bytes("zzzzzzzz-zzzz-zzzz-zzzz-zzzzzzzzzzzz"),
            None
        );
    }

    #[test]
    fn error_precedence_matches_contract_for_all_authorization_paths() {
        let registry = ControlRegistry::default();
        // Absent lease: every path reports LeaseExpired.
        assert_eq!(registry.authorize("any"), Err(ControlError::LeaseExpired));
        assert_eq!(registry.authorize_epoch(1), Err(ControlError::LeaseExpired));
        assert_eq!(
            registry.authorize_binding("any", 1),
            Err(ControlError::LeaseExpired)
        );
        assert_eq!(
            registry.authorize_lease_and_epoch("any", 1),
            Err(ControlError::LeaseExpired)
        );

        let lease = registry.acquire("agent-a").unwrap();
        let upper = lease.lease_id.to_ascii_uppercase();
        if upper != lease.lease_id {
            assert_eq!(registry.authorize(&upper), Err(ControlError::LeaseRejected));
            assert_eq!(
                registry.authorize_binding(&upper, lease.lease_epoch),
                Err(ControlError::LeaseRejected)
            );
            assert_eq!(
                registry.run_if_authorized(&upper, || ()),
                Err(ControlError::LeaseRejected)
            );
        }

        // Force expiration while keeping active lease present in state.
        {
            let past = Instant::now() - Duration::from_secs(1);
            let mut state = registry.slow.0.state.lock().unwrap();
            let active = state.active.as_mut().unwrap();
            active.expires_at = past;
            let (ep, hi, lo) = (active.lease_epoch, active.lease_id_hi, active.lease_id_lo);
            registry.publish_snapshot(Some((ep, past, hi, lo)));
        }

        assert!(registry.has_expired_lease());
        assert_eq!(registry.current_lease(), None);

        // 1) authorize: lease_id mismatch checked BEFORE expiry.
        assert_eq!(
            registry.authorize("wrong-id"),
            Err(ControlError::LeaseRejected)
        );
        assert_eq!(
            registry.authorize(&lease.lease_id),
            Err(ControlError::LeaseExpired)
        );
        assert_eq!(
            registry.run_if_authorized("wrong-id", || ()),
            Err(ControlError::LeaseRejected)
        );
        assert_eq!(
            registry.run_if_authorized(&lease.lease_id, || ()),
            Err(ControlError::LeaseExpired)
        );

        // 2) authorize_epoch / run_if_epoch_authorized: expiry checked BEFORE epoch mismatch.
        assert_eq!(
            registry.authorize_epoch(lease.lease_epoch + 99),
            Err(ControlError::LeaseExpired)
        );
        assert_eq!(
            registry.run_if_epoch_authorized(lease.lease_epoch + 99, || ()),
            Err(ControlError::LeaseExpired)
        );

        // 3) authorize_binding: lease_id || epoch mismatch checked BEFORE expiry.
        assert_eq!(
            registry.authorize_binding(&lease.lease_id, lease.lease_epoch + 99),
            Err(ControlError::LeaseRejected)
        );
        assert_eq!(
            registry.authorize_binding("wrong-id", lease.lease_epoch),
            Err(ControlError::LeaseRejected)
        );
        assert_eq!(
            registry.authorize_binding(&lease.lease_id, lease.lease_epoch),
            Err(ControlError::LeaseExpired)
        );

        // 4) authorize_lease_and_epoch: lease_id mismatch, then expiry, then epoch mismatch.
        assert_eq!(
            registry.authorize_lease_and_epoch("wrong-id", lease.lease_epoch),
            Err(ControlError::LeaseRejected)
        );
        assert_eq!(
            registry.authorize_lease_and_epoch(&lease.lease_id, lease.lease_epoch + 99),
            Err(ControlError::LeaseExpired)
        );
    }

    #[test]
    fn release_waits_for_sharded_in_flight_actions_and_draining_recovers_on_error() {
        let registry = Arc::new(ControlRegistry::default());
        let lease = registry.acquire("agent-drain").unwrap();
        let entered = Arc::new(Barrier::new(5));
        let proceed = Arc::new(Barrier::new(5));
        let completed = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::new();
        for _ in 0..4 {
            let reg = Arc::clone(&registry);
            let entered = Arc::clone(&entered);
            let proceed = Arc::clone(&proceed);
            let completed = Arc::clone(&completed);
            let ep = lease.lease_epoch;
            handles.push(std::thread::spawn(move || {
                reg.run_if_epoch_authorized(ep, || {
                    entered.wait();
                    proceed.wait();
                    completed.fetch_add(1, Ordering::SeqCst);
                })
                .unwrap();
            }));
        }
        entered.wait();

        let reg_rel = Arc::clone(&registry);
        let lid = lease.lease_id.clone();
        let completed_rel = Arc::clone(&completed);
        let rel_handle = std::thread::spawn(move || {
            reg_rel
                .release_with(&lid, || {
                    assert_eq!(completed_rel.load(Ordering::SeqCst), 4);
                    Err::<(), ControlError>(ControlError::ReleaseFailed)
                })
                .unwrap_err()
        });

        // Give release thread a moment to enter drain, then let workers finish.
        std::thread::sleep(Duration::from_millis(10));
        proceed.wait();
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(rel_handle.join().unwrap(), ControlError::ReleaseFailed);
        // DrainGuard must have cleared `draining = false` even though before_release failed.
        assert!(!registry.fast.0.draining.load(Ordering::SeqCst));
        registry
            .run_if_epoch_authorized(lease.lease_epoch, || ())
            .unwrap();
    }

    #[test]
    fn concurrent_acquire_renew_release_and_epoch_submissions_never_hang_or_race() {
        let registry = Arc::new(ControlRegistry::default());
        let stop = Arc::new(AtomicBool::new(false));
        let mut workers = Vec::new();
        for _ in 0..4 {
            let reg = Arc::clone(&registry);
            let stop = Arc::clone(&stop);
            workers.push(std::thread::spawn(move || {
                let mut epoch = 1u64;
                while !stop.load(Ordering::Relaxed) {
                    let _ = reg.run_if_epoch_authorized(epoch, || {
                        std::hint::black_box(epoch);
                    });
                    let _ = reg.authorize_epoch(epoch);
                    epoch = (epoch % 25) + 1;
                }
            }));
        }
        for i in 0..25 {
            let lease = registry.acquire(format!("agent-{i}")).unwrap();
            let _ = registry.renew(&lease.lease_id).unwrap();
            let _ = registry.authorize(&lease.lease_id).unwrap();
            let _ = registry
                .authorize_binding(&lease.lease_id, lease.lease_epoch)
                .unwrap();
            let _ = registry.release_with(&lease.lease_id, || Ok(())).unwrap();
        }
        stop.store(true, Ordering::Relaxed);
        for w in workers {
            w.join().unwrap();
        }
        assert!(registry.all_shards_zero());
    }
}
