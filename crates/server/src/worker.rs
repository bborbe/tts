//! Loads the model and generates speech. The engine never leaves this thread.

use std::any::Any;
use std::ops::ControlFlow;
use std::panic::{self, AssertUnwindSafe};
use std::sync::Arc;
use std::time::Instant;

use speech::{Engine, EngineLoader, Outcome, Request};

use crate::config::Config;
use crate::queue::{Job, Queue, Work};
use crate::voicing::Voicing;

pub struct Worker {
    pub queue: Arc<Queue>,
    pub config: Arc<Config>,
    pub loader: Arc<dyn EngineLoader>,
}

impl Worker {
    /// Works until the queue shuts down. Fails only if the model cannot be loaded at the start.
    pub fn run(&self) -> Result<(), String> {
        let mut engine = Some(self.load()?);
        self.queue.load_finished(Ok(()));
        loop {
            match self.queue.next_work() {
                Work::Stop => return Ok(()),
                Work::Unload => {
                    release(&mut engine);
                    log::info!("model released after being idle");
                }
                Work::Load => {
                    let result = self.load().map(|loaded| engine = Some(loaded));
                    self.queue.load_finished(result);
                }
                Work::Generate(job) => {
                    let Some(loaded) = &engine else {
                        self.queue
                            .fail(&job.track.id, "the model is not loaded".into());
                        continue;
                    };
                    match guarded(|| self.generate(loaded.as_ref(), &job)) {
                        Ok(Ok(())) => {}
                        Ok(Err(reason)) => self.queue.fail(&job.track.id, reason),
                        Err(panic) => {
                            self.queue.fail(&job.track.id, panic);
                            // Its state is unknown now; the next message loads a fresh one.
                            release(&mut engine);
                            self.queue.engine_lost();
                        }
                    }
                }
            }
        }
    }

    fn load(&self) -> Result<Box<dyn Engine>, String> {
        let model = &self.config.engine.model;
        log::info!("loading the model {}", model.display());
        let start = Instant::now();
        let engine = guarded(|| self.loader.load(model))?.map_err(|e| e.to_string())?;
        log::info!("model loaded in {:.1} s", start.elapsed().as_secs_f32());
        Ok(engine)
    }

    fn generate(&self, engine: &dyn Engine, job: &Job) -> Result<(), String> {
        let id = &job.track.id;
        let settings = &self.config.engine;
        log::debug!("{id} text: {}", job.text);
        let request = Request {
            text: &job.text,
            voice: &job.voice,
            language: &settings.language,
            instruct: job.instruct.as_deref(),
            temperature: settings.temperature,
            seed: settings.seed,
            chunk_seconds: self.config.streaming_interval,
        };
        let mut voicing = Voicing::new(&self.config);
        // Without streaming, playback must not start before everything is there.
        let mut held_back = Vec::new();
        let outcome = engine
            .synthesize(&request, &mut |samples| {
                let mut ready = voicing.push(samples);
                if !self.config.stream {
                    held_back.append(&mut ready);
                }
                if self.queue.append(&job.track, &ready) {
                    ControlFlow::Continue(())
                } else {
                    ControlFlow::Break(())
                }
            })
            .map_err(|e| e.to_string())?;
        match outcome {
            Outcome::Stopped => return Ok(()),
            Outcome::Truncated => log::warn!("{id} reached the length limit and was cut off"),
            Outcome::Finished => {}
        }
        held_back.append(&mut voicing.finish());
        self.queue.append(&job.track, &held_back);
        if job.track.is_empty() {
            return Err("the model generated no sound".into());
        }
        self.queue.generated(&job.track);
        Ok(())
    }
}

/// Frees the memory of the engine, on this thread like everything else that concerns it.
fn release(engine: &mut Option<Box<dyn Engine>>) {
    if let Err(reason) = guarded(|| drop(engine.take())) {
        log::error!("cannot release the model cleanly: {reason}");
    }
}

/// Turns a panic into an error, so that one message cannot take the server down.
fn guarded<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    panic::catch_unwind(AssertUnwindSafe(f)).map_err(|cause| describe(cause.as_ref()))
}

fn describe(cause: &(dyn Any + Send)) -> String {
    let text = cause
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| cause.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("unknown cause");
    format!("the engine panicked: {text}")
}
