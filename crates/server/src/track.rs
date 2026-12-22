//! The finished sound of one message at the model's rate, filled while it is being generated.

use parking_lot::Mutex;

pub struct Track {
    pub id: String,
    data: Mutex<Data>,
}

#[derive(Default)]
struct Data {
    samples: Vec<f32>,
    complete: bool,
}

impl Track {
    pub fn new(id: String) -> Self {
        Self {
            id,
            data: Mutex::default(),
        }
    }

    pub fn append(&self, samples: &[f32]) {
        self.data.lock().samples.extend_from_slice(samples);
    }

    /// Nothing will be appended any more.
    pub fn complete(&self) {
        self.data.lock().complete = true;
    }

    /// Gives access to all samples so far and whether they are complete.
    pub fn read<T>(&self, f: impl FnOnce(&[f32], bool) -> T) -> T {
        let data = self.data.lock();
        f(&data.samples, data.complete)
    }

    pub fn is_empty(&self) -> bool {
        self.data.lock().samples.is_empty()
    }
}
