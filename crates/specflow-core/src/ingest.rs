use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use tokio::sync::mpsc;
use tokio::sync::mpsc::error::TrySendError;

use crate::types::{AuthContext, Event};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IngestEnvelope {
    pub event: Event,
    pub auth: Option<AuthContext>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IngestOutcome {
    Enqueued,
    DroppedFull,
    DroppedClosed,
}

impl IngestOutcome {
    pub fn is_enqueued(self) -> bool {
        matches!(self, Self::Enqueued)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IngestSnapshot {
    pub capacity: usize,
    pub ingested_events: u64,
    pub dropped_events: u64,
    pub discontinuity: bool,
}

#[derive(Debug)]
struct IngestStats {
    capacity: usize,
    ingested_events: AtomicU64,
    dropped_events: AtomicU64,
    discontinuity: AtomicBool,
}

impl IngestStats {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            ingested_events: AtomicU64::new(0),
            dropped_events: AtomicU64::new(0),
            discontinuity: AtomicBool::new(false),
        }
    }
}

#[derive(Debug, Clone)]
pub struct IngestQueue {
    tx: mpsc::Sender<IngestEnvelope>,
    stats: Arc<IngestStats>,
}

#[derive(Debug)]
pub struct IngestReceiver {
    rx: mpsc::Receiver<IngestEnvelope>,
    stats: Arc<IngestStats>,
}

impl IngestQueue {
    pub fn bounded(capacity: usize) -> (Self, IngestReceiver) {
        let cap = capacity.max(1);
        let (tx, rx) = mpsc::channel(cap);
        let stats = Arc::new(IngestStats::new(cap));
        (
            Self {
                tx,
                stats: Arc::clone(&stats),
            },
            IngestReceiver { rx, stats },
        )
    }

    pub fn try_ingest(&self, event: Event) -> IngestOutcome {
        self.try_ingest_envelope(IngestEnvelope { event, auth: None })
    }

    pub fn try_ingest_with_auth(&self, event: Event, auth: AuthContext) -> IngestOutcome {
        self.try_ingest_envelope(IngestEnvelope {
            event,
            auth: Some(auth),
        })
    }

    pub fn try_ingest_envelope(&self, envelope: IngestEnvelope) -> IngestOutcome {
        match self.tx.try_send(envelope) {
            Ok(()) => {
                self.stats.ingested_events.fetch_add(1, Ordering::Relaxed);
                IngestOutcome::Enqueued
            }
            Err(TrySendError::Full(_)) => {
                self.stats.dropped_events.fetch_add(1, Ordering::SeqCst);
                self.stats.discontinuity.store(true, Ordering::SeqCst);
                IngestOutcome::DroppedFull
            }
            Err(TrySendError::Closed(_)) => {
                self.stats.dropped_events.fetch_add(1, Ordering::SeqCst);
                self.stats.discontinuity.store(true, Ordering::SeqCst);
                IngestOutcome::DroppedClosed
            }
        }
    }

    pub fn dropped_events(&self) -> u64 {
        self.stats.dropped_events.load(Ordering::SeqCst)
    }

    pub fn ingested_events(&self) -> u64 {
        self.stats.ingested_events.load(Ordering::Relaxed)
    }

    pub fn has_discontinuity(&self) -> bool {
        self.stats.discontinuity.load(Ordering::SeqCst)
    }

    pub fn take_discontinuity(&self) -> bool {
        self.stats.discontinuity.swap(false, Ordering::SeqCst)
    }

    pub fn capacity(&self) -> usize {
        self.stats.capacity
    }

    pub fn snapshot(&self) -> IngestSnapshot {
        IngestSnapshot {
            capacity: self.stats.capacity,
            ingested_events: self.ingested_events(),
            dropped_events: self.dropped_events(),
            discontinuity: self.has_discontinuity(),
        }
    }
}

impl IngestReceiver {
    pub async fn recv(&mut self) -> Option<IngestEnvelope> {
        self.rx.recv().await
    }

    pub fn try_recv(&mut self) -> Option<IngestEnvelope> {
        self.rx.try_recv().ok()
    }

    pub fn take_discontinuity(&self) -> bool {
        self.stats.discontinuity.swap(false, Ordering::SeqCst)
    }

    pub fn dropped_events(&self) -> u64 {
        self.stats.dropped_events.load(Ordering::SeqCst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::MonoTime;
    use crate::types::{SessionId, TranscriptDelta, TurnRef};

    fn sample_delta(rev: u64) -> Event {
        Event::TranscriptDelta(TranscriptDelta {
            turn: TurnRef {
                session: SessionId::new("s1"),
                turn: 1,
                revision: rev,
            },
            stable_prefix_bytes: 5,
            text: format!("hello {rev}"),
            is_final: false,
            audio_end_sample: rev * 160,
            observed_at: MonoTime::from_ms(rev * 10),
        })
    }

    #[test]
    fn nonblocking_overflow_drops_and_marks_discontinuity() {
        let (queue, mut rx) = IngestQueue::bounded(2);

        assert_eq!(queue.try_ingest(sample_delta(1)), IngestOutcome::Enqueued);
        assert_eq!(queue.try_ingest(sample_delta(2)), IngestOutcome::Enqueued);
        assert_eq!(
            queue.try_ingest(sample_delta(3)),
            IngestOutcome::DroppedFull
        );
        assert_eq!(
            queue.try_ingest(sample_delta(4)),
            IngestOutcome::DroppedFull
        );

        assert_eq!(queue.ingested_events(), 2);
        assert_eq!(queue.dropped_events(), 2);
        assert!(queue.has_discontinuity());
        assert!(rx.take_discontinuity());
        assert!(!queue.has_discontinuity());

        assert!(rx.try_recv().is_some());
        assert!(rx.try_recv().is_some());
        assert!(rx.try_recv().is_none());
    }

    #[test]
    fn closed_receiver_returns_dropped_closed_without_blocking() {
        let (queue, rx) = IngestQueue::bounded(4);
        drop(rx);

        assert_eq!(
            queue.try_ingest(sample_delta(1)),
            IngestOutcome::DroppedClosed
        );
        assert_eq!(queue.dropped_events(), 1);
        assert!(queue.has_discontinuity());
    }
}
