//! Time, replaceable in tests.

use std::time::{Duration, Instant};

use chrono::{DateTime, Local};

pub trait Clock: Send + Sync {
    /// Monotonic time since an arbitrary start.
    fn now(&self) -> Duration;

    fn wall(&self) -> DateTime<Local>;

    /// How long a thread may really sleep while `remaining` passes on this clock.
    fn real(&self, remaining: Duration) -> Duration {
        remaining
    }
}

pub struct SystemClock {
    start: Instant,
}

impl SystemClock {
    pub fn new() -> Self {
        Self {
            start: Instant::now(),
        }
    }
}

impl Default for SystemClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for SystemClock {
    fn now(&self) -> Duration {
        self.start.elapsed()
    }

    fn wall(&self) -> DateTime<Local> {
        Local::now()
    }
}
