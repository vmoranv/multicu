//! Bounded, format-specific handoff between audio devices, codecs and transport.

use std::{
    collections::VecDeque,
    error::Error,
    fmt,
    sync::{
        Condvar, Mutex, PoisonError,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use super::CachePadded;

pub const SAMPLE_RATE: u32 = 48_000;
pub const CHANNELS: usize = 2;
pub const MAX_BLOCK_SAMPLES: usize = 48_000 * CHANNELS / 10;

#[derive(Clone, Debug)]
pub struct PcmBlock {
    samples: Vec<i16>,
    pub captured_at: Instant,
    pub discontinuity: bool,
}

impl PcmBlock {
    /// All blocks use interleaved signed 16-bit, stereo 48 kHz PCM.
    pub fn new(
        samples: Vec<i16>,
        captured_at: Instant,
        discontinuity: bool,
    ) -> Result<Self, AudioError> {
        if samples.is_empty()
            || !samples.len().is_multiple_of(CHANNELS)
            || samples.len() > MAX_BLOCK_SAMPLES
        {
            return Err(AudioError::InvalidBlock(samples.len()));
        }
        Ok(Self {
            samples,
            captured_at,
            discontinuity,
        })
    }
    pub fn samples(&self) -> &[i16] {
        &self.samples
    }
    /// Return the PCM buffer to the queue's bounded recycling pool.
    pub fn into_samples(self) -> Vec<i16> {
        self.samples
    }
    pub fn frames(&self) -> usize {
        self.samples.len() / CHANNELS
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AudioError {
    InvalidBlock(usize),
    InvalidCapacity,
    Closed,
    Device(String),
    Worker(String),
    Codec(String),
    InvalidPacket,
}

impl fmt::Display for AudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBlock(n) => write!(f, "invalid stereo PCM sample count {n}"),
            Self::InvalidCapacity => f.write_str("audio queue capacity must be between 1 and 32"),
            Self::Closed => f.write_str("audio queue closed"),
            Self::Device(s) => write!(f, "audio device: {s}"),
            Self::Worker(s) => write!(f, "audio worker: {s}"),
            Self::Codec(s) => write!(f, "audio codec: {s}"),
            Self::InvalidPacket => f.write_str("unsupported or oversized Opus packet"),
        }
    }
}
impl Error for AudioError {}

struct QueueState {
    blocks: VecDeque<PcmBlock>,
    closed: bool,
    waiters: usize,
    /// Bounded free list of PCM sample buffers returned by downstream
    /// consumers (e.g. the WASAPI render worker). Capacity only, contents are
    /// overwritten by the next decoder fill.
    spare: Vec<Vec<i16>>,
}

impl QueueState {
    /// Append `block`, dropping the oldest queued block when at `capacity`
    /// and marking the lost interval on the next consumed block. Returns any
    /// discarded buffer so the caller can drop it outside the queue lock,
    /// along with whether a block was dropped.
    fn push_block(&mut self, capacity: usize, mut block: PcmBlock) -> (Option<Vec<i16>>, bool) {
        let mut rejected_buffer = None;
        let mut did_drop = false;
        if self.blocks.len() == capacity {
            if let Some(dropped) = self.blocks.pop_front() {
                did_drop = true;
                let buffer = dropped.into_samples();
                if buffer.capacity() > 0 && self.spare.len() < capacity {
                    self.spare.push(buffer);
                } else {
                    rejected_buffer = Some(buffer);
                }
            }
            // The next consumed block must mark the lost interval, not just the newest.
            if let Some(next) = self.blocks.front_mut() {
                next.discontinuity = true;
            } else {
                block.discontinuity = true;
            }
        }
        self.blocks.push_back(block);
        (rejected_buffer, did_drop)
    }

    fn return_spare(&mut self, capacity: usize, buffer: Vec<i16>) -> Option<Vec<i16>> {
        if !self.closed && buffer.capacity() > 0 && self.spare.len() < capacity {
            self.spare.push(buffer);
            None
        } else {
            Some(buffer)
        }
    }
}

/// A drop-oldest queue with a fixed block and allocation bound.
/// A consumer must also discard stale blocks after a slow device or network call.
pub struct AudioQueue {
    capacity: usize,
    closed: CachePadded<AtomicBool>,
    dropped: CachePadded<AtomicU64>,
    state: CachePadded<Mutex<QueueState>>,
    changed: CachePadded<Condvar>,
}
impl AudioQueue {
    pub fn new(capacity: usize) -> Result<Self, AudioError> {
        if !(1..=32).contains(&capacity) {
            return Err(AudioError::InvalidCapacity);
        }
        Ok(Self {
            capacity,
            closed: CachePadded(AtomicBool::new(false)),
            dropped: CachePadded(AtomicU64::new(0)),
            state: CachePadded(Mutex::new(QueueState {
                blocks: VecDeque::with_capacity(capacity),
                closed: false,
                waiters: 0,
                spare: Vec::with_capacity(capacity),
            })),
            changed: CachePadded(Condvar::new()),
        })
    }
    pub fn push(&self, block: PcmBlock) -> Result<(), AudioError> {
        let (dropped, has_waiters) = {
            let mut state = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
            if state.closed {
                drop(state);
                drop(block);
                return Err(AudioError::Closed);
            }
            let (dropped, did_drop) = state.push_block(self.capacity, block);
            if did_drop {
                self.dropped.0.fetch_add(1, Ordering::Relaxed);
            }
            (dropped, state.waiters > 0)
        };
        if has_waiters {
            self.changed.0.notify_one();
        }
        drop(dropped);
        Ok(())
    }
    /// Push a decoded block and return a recycled PCM buffer for the next
    /// decode fill, both under the same queue lock. The returned buffer comes
    /// from the bounded spare pool (including a block dropped by this push),
    /// never from the blocks still queued for playback. Returns `None` when
    /// the pool is empty; unlike [`Self::push`], a closed queue still fails.
    pub fn push_block_and_take_recycled(
        &self,
        block: PcmBlock,
    ) -> Result<Option<Vec<i16>>, AudioError> {
        let (recycled, dropped, has_waiters) = {
            let mut state = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
            if state.closed {
                drop(state);
                drop(block);
                return Err(AudioError::Closed);
            }
            let (dropped, did_drop) = state.push_block(self.capacity, block);
            if did_drop {
                self.dropped.0.fetch_add(1, Ordering::Relaxed);
            }
            (state.spare.pop(), dropped, state.waiters > 0)
        };
        if has_waiters {
            self.changed.0.notify_one();
        }
        drop(dropped);
        Ok(recycled)
    }
    /// Pop the oldest block, leaving the spare buffer pool untouched.
    pub fn pop(&self, timeout: Duration) -> Option<PcmBlock> {
        self.pop_and_recycle(None, timeout)
    }
    /// Return a finished PCM buffer to the bounded spare pool and pop the
    /// oldest queued block under a single mutex acquisition, halving queue
    /// lock overhead on steady-state capture/playback consumers.
    pub fn pop_and_recycle(
        &self,
        recycled: Option<Vec<i16>>,
        timeout: Duration,
    ) -> Option<PcmBlock> {
        let mut deadline = None;
        let mut rejected_spare = None;
        let result = {
            let mut state = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(buffer) = recycled {
                rejected_spare = state.return_spare(self.capacity, buffer);
            }
            loop {
                if state.closed {
                    break None;
                }
                if let Some(block) = state.blocks.pop_front() {
                    break Some(block);
                }
                if timeout.is_zero() {
                    break None;
                }
                let dl = *deadline.get_or_insert_with(|| Instant::now() + timeout);
                let remaining = dl.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break None;
                }
                state.waiters += 1;
                let (mut next, _) = self
                    .changed
                    .0
                    .wait_timeout(state, remaining)
                    .unwrap_or_else(PoisonError::into_inner);
                next.waiters -= 1;
                state = next;
            }
        };
        drop(rejected_spare);
        result
    }
    /// Take a zero-initialized PCM buffer of `len` samples from the recycling
    /// pool when one has enough capacity, otherwise allocate one.
    pub fn acquire_buffer(&self, len: usize) -> Vec<i16> {
        let popped = {
            let mut state = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
            if state.closed {
                None
            } else {
                state.spare.pop()
            }
        };
        if let Some(mut buffer) = popped {
            // `Vec::resize` only zeroes newly appended slots; clear first so a
            // recycled buffer is always returned zero-initialized.
            buffer.clear();
            buffer.resize(len, 0);
            return buffer;
        }
        vec![0; len]
    }
    /// Take a PCM buffer of `len` samples whose contents are guaranteed to be
    /// fully overwritten by the caller before it is published. Recycled
    /// buffers keep their current length when it already matches, avoiding a
    /// zero-fill pass on the capture and decode hot paths.
    pub fn acquire_buffer_for_overwrite(&self, len: usize) -> Vec<i16> {
        let popped = {
            let mut state = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
            if state.closed {
                None
            } else {
                state.spare.pop()
            }
        };
        if let Some(buffer) = popped {
            return resize_for_overwrite(buffer, len);
        }
        vec![0; len]
    }
    /// Return a finished PCM buffer for reuse by the next decode. Bounded by
    /// queue capacity and ignored once the queue is closed.
    pub fn recycle_buffer(&self, buffer: Vec<i16>) {
        if buffer.capacity() == 0 || self.closed.0.load(Ordering::Acquire) {
            return;
        }
        let rejected = {
            let mut state = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
            state.return_spare(self.capacity, buffer)
        };
        drop(rejected);
    }
    pub fn close(&self) {
        let (blocks, spare, has_waiters) = {
            let mut state = self.state.0.lock().unwrap_or_else(PoisonError::into_inner);
            state.closed = true;
            self.closed.0.store(true, Ordering::Release);
            (
                std::mem::take(&mut state.blocks),
                std::mem::take(&mut state.spare),
                state.waiters > 0,
            )
        };
        if has_waiters {
            self.changed.0.notify_all();
        }
        drop(blocks);
        drop(spare);
    }
    pub fn is_closed(&self) -> bool {
        self.closed.0.load(Ordering::Acquire)
    }
    pub fn dropped_blocks(&self) -> u64 {
        self.dropped.0.load(Ordering::Relaxed)
    }
}

/// Resize a recycled PCM buffer for a caller that overwrites every sample.
/// A recycled buffer keeps its existing prefix untouched and only extends the
/// tail with zeroed samples when a longer block needs more room.
pub(crate) fn resize_for_overwrite(mut buffer: Vec<i16>, len: usize) -> Vec<i16> {
    if buffer.len() >= len {
        buffer.truncate(len);
    } else {
        buffer.resize(len, 0);
    }
    buffer
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_push_take_and_pop_recycle_reuses_buffers_and_tracks_drops() {
        let queue = AudioQueue::new(2).unwrap();
        let b1 = PcmBlock::new(vec![1i16; 960], Instant::now(), false).unwrap();
        let b2 = PcmBlock::new(vec![2i16; 960], Instant::now(), false).unwrap();
        let b3 = PcmBlock::new(vec![3i16; 960], Instant::now(), false).unwrap();
        assert!(queue.push_block_and_take_recycled(b1).unwrap().is_none());
        assert!(queue.push_block_and_take_recycled(b2).unwrap().is_none());
        // Pushing a 3rd block overflows capacity=2, drops b1 into spare, and
        // returns b1's buffer immediately in the same lock.
        let recycled = queue
            .push_block_and_take_recycled(b3)
            .unwrap()
            .expect("recycled buffer from overflow");
        assert_eq!(recycled.capacity(), 960);
        assert_eq!(queue.dropped_blocks(), 1);

        let first = queue.pop_and_recycle(Some(recycled), Duration::ZERO).unwrap();
        assert!(first.discontinuity);
        assert_eq!(first.samples()[0], 2);
        let second = queue
            .pop_and_recycle(Some(first.into_samples()), Duration::ZERO)
            .unwrap();
        assert_eq!(second.samples()[0], 3);
        queue.recycle_buffer(second.into_samples());
        assert!(!queue.is_closed());
        queue.close();
        assert!(queue.is_closed());
    }
}
