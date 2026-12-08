use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::time::Instant;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct MonoTime(pub u64);

impl MonoTime {
    pub const ZERO: Self = Self(0);

    pub const fn from_ns(ns: u64) -> Self {
        Self(ns)
    }

    pub const fn from_ms(ms: u64) -> Self {
        Self(ms.saturating_mul(1_000_000))
    }

    pub const fn as_ns(self) -> u64 {
        self.0
    }

    pub const fn as_ms(self) -> u64 {
        self.0 / 1_000_000
    }

    pub const fn saturating_add_ns(self, ns: u64) -> Self {
        Self(self.0.saturating_add(ns))
    }

    pub const fn saturating_add_ms(self, ms: u64) -> Self {
        Self(self.0.saturating_add(ms.saturating_mul(1_000_000)))
    }

    pub const fn saturating_sub_ns(self, earlier: Self) -> u64 {
        self.0.saturating_sub(earlier.0)
    }

    pub const fn saturating_sub_ms(self, earlier: Self) -> u64 {
        self.saturating_sub_ns(earlier) / 1_000_000
    }
}

pub trait Clock: Send + Sync {
    fn now_mono(&self) -> MonoTime;
    fn now_wall(&self) -> DateTime<Utc>;
}

#[derive(Debug)]
pub struct SystemClock {
    origin: Instant,
    wall_origin: Option<DateTime<Utc>>,
}

impl SystemClock {
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
            wall_origin: None,
        }
    }
    pub fn anchored(wall_origin: DateTime<Utc>) -> Self {
        Self {
            origin: Instant::now(),
            wall_origin: Some(wall_origin),
        }
    }
}

impl Default for SystemClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for SystemClock {
    fn now_mono(&self) -> MonoTime {
        let elapsed = self.origin.elapsed().as_nanos();
        MonoTime(u64::try_from(elapsed).unwrap_or(u64::MAX))
    }

    fn now_wall(&self) -> DateTime<Utc> {
        self.wall_origin.map_or_else(Utc::now, |origin| {
            origin + chrono::TimeDelta::from_std(self.origin.elapsed()).unwrap_or_default()
        })
    }
}

#[derive(Debug)]
pub struct ManualClock {
    mono_ns: AtomicU64,
    wall_ns: AtomicI64,
}

impl ManualClock {
    pub fn new(mono: MonoTime, wall: DateTime<Utc>) -> Self {
        Self {
            mono_ns: AtomicU64::new(mono.0),
            wall_ns: AtomicI64::new(wall.timestamp_nanos_opt().unwrap_or(0)),
        }
    }

    pub fn from_epoch_ms(wall_ms: i64) -> Self {
        let wall = DateTime::from_timestamp_millis(wall_ms).unwrap_or(DateTime::UNIX_EPOCH);
        Self::new(MonoTime::ZERO, wall)
    }

    pub fn advance_ns(&self, ns: u64) {
        self.mono_ns.fetch_add(ns, Ordering::SeqCst);
        let delta = i64::try_from(ns).unwrap_or(i64::MAX);
        self.wall_ns.fetch_add(delta, Ordering::SeqCst);
    }

    pub fn advance_ms(&self, ms: u64) {
        self.advance_ns(ms.saturating_mul(1_000_000));
    }

    pub fn set_mono(&self, mono: MonoTime) {
        self.mono_ns.store(mono.0, Ordering::SeqCst);
    }

    pub fn set_wall(&self, wall: DateTime<Utc>) {
        self.wall_ns
            .store(wall.timestamp_nanos_opt().unwrap_or(0), Ordering::SeqCst);
    }
}

impl Default for ManualClock {
    fn default() -> Self {
        Self::new(MonoTime::ZERO, DateTime::UNIX_EPOCH)
    }
}

impl Clock for ManualClock {
    fn now_mono(&self) -> MonoTime {
        MonoTime(self.mono_ns.load(Ordering::SeqCst))
    }

    fn now_wall(&self) -> DateTime<Utc> {
        DateTime::from_timestamp_nanos(self.wall_ns.load(Ordering::SeqCst))
    }
}
