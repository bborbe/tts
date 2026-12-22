//! All messages and what happens to them. Requests, worker and player meet here.
//!
//! Every status change goes through this module, under one lock that is never held during I/O.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use parking_lot::{Condvar, Mutex, MutexGuard};

use crate::clock::Clock;
use crate::history;
use crate::message::{Message, Status};
use crate::track::Track;

/// Sound that has been handed to the device can still be on its way to the ear, longest over
/// Bluetooth. A process that ends within this time after a message could cut off its last word.
const QUIET_TIME: Duration = Duration::from_secs(5);

/// Rows per list in a [`Snapshot`].
const LIST_LIMIT: usize = 25;

pub struct Queue {
    state: Mutex<State>,
    changed: Condvar,
    clock: Arc<dyn Clock>,
    /// How many messages may be between "generation started" and "playback ended".
    track_limit: usize,
    idle_unload: Option<Duration>,
}

struct State {
    /// In the order in which they were accepted.
    messages: Vec<Entry>,
    counter: u32,
    hold: bool,
    shutdown: bool,
    /// The worker is loading the model right now.
    loading: bool,
    loaded: bool,
    load_error: Option<String>,
    /// Messages in generation or playback, oldest first.
    tracks: VecDeque<Arc<Track>>,
    last_active: Duration,
    /// Rises with every change, so that a waiting thread cannot miss one.
    version: u64,
    unsaved: bool,
}

struct Entry {
    message: Message,
    /// The prepared text.
    spoken: String,
}

pub struct NewMessage {
    pub text: String,
    pub spoken: String,
    pub engine: String,
    pub voice: String,
    pub instruct: Option<String>,
    pub sender: Option<String>,
    pub session_id: Option<String>,
    pub replay: bool,
}

pub enum Target {
    Current,
    All,
    Message(String),
}

#[derive(Debug, PartialEq, Eq)]
pub struct Affected {
    pub ids: Vec<String>,
    pub queued: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub struct UnknownMessage(pub String);

/// The server is about to end.
#[derive(Debug, PartialEq, Eq)]
pub struct Stopping;

/// What `GET /state` shows.
pub struct Snapshot {
    pub current: Option<Message>,
    pub pending: Vec<Message>,
    pub recent: Vec<Message>,
    pub queued: usize,
    pub hold: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineState {
    pub loaded: bool,
    pub error: Option<String>,
}

/// What the worker has to do next.
pub enum Work {
    Load,
    Generate(Job),
    Unload,
    Stop,
}

pub struct Job {
    pub track: Arc<Track>,
    pub text: String,
    pub voice: String,
    pub instruct: Option<String>,
}

/// What the player needs to know.
pub struct View {
    pub version: u64,
    pub shutdown: bool,
    pub hold: bool,
    pub front: Option<(Arc<Track>, Status)>,
}

impl Queue {
    pub fn new(
        history: Vec<Message>,
        clock: Arc<dyn Clock>,
        track_limit: usize,
        idle_unload: Option<Duration>,
    ) -> Self {
        let messages = history
            .into_iter()
            .map(|message| Entry {
                message,
                spoken: String::new(),
            })
            .collect();
        Self {
            state: Mutex::new(State {
                messages,
                counter: 0,
                hold: false,
                shutdown: false,
                loading: true,
                loaded: false,
                load_error: None,
                tracks: VecDeque::new(),
                last_active: clock.now(),
                version: 0,
                unsaved: true,
            }),
            changed: Condvar::new(),
            clock,
            track_limit,
            idle_unload,
        }
    }

    // --- Requests ---

    /// Adds a message and returns its id and the number of unfinished messages ahead of it.
    /// After the shutdown has begun, nobody would speak the message.
    pub fn accept(&self, new: NewMessage) -> Result<(String, usize), Stopping> {
        let mut state = self.lock();
        if state.shutdown {
            return Err(Stopping);
        }
        let position = state.unfinished();
        let id = self.new_id(&mut state);
        state.messages.push(Entry {
            message: Message {
                id: id.clone(),
                status: Status::Queued,
                text: new.text,
                engine: new.engine,
                voice: new.voice,
                instruct: new.instruct,
                sender: new.sender,
                session_id: new.session_id,
                replay: new.replay,
                audio_file: None,
                error: None,
                accepted_at: Some(self.clock.wall()),
                completed_at: None,
            },
            spoken: new.spoken,
        });
        self.messages_changed(&mut state);
        Ok((id, position))
    }

    pub fn cancel(&self, target: &Target) -> Result<Affected, UnknownMessage> {
        let mut state = self.lock();
        let selected: Vec<usize> = match target {
            Target::Message(id) => vec![state.index(id)?],
            Target::Current => state.current().into_iter().collect(),
            Target::All => {
                let waiting = state.indices(|m| m.status.is_waiting());
                state.current().into_iter().chain(waiting).collect()
            }
        };
        let mut ids = Vec::new();
        for index in selected {
            if !state.messages[index].message.status.is_finished() {
                self.finish(&mut state, index, Status::Cancelled, None);
                ids.push(state.messages[index].message.id.clone());
            }
        }
        self.messages_changed(&mut state);
        Ok(state.affected(ids))
    }

    /// Without an id, new messages are held back as well.
    pub fn pause(&self, id: Option<&str>) -> Result<Affected, UnknownMessage> {
        self.switch(id, true, Status::Playing, Status::Paused)
    }

    /// Without an id, held messages are let go as well.
    pub fn resume(&self, id: Option<&str>) -> Result<Affected, UnknownMessage> {
        self.switch(id, false, Status::Paused, Status::Playing)
    }

    fn switch(
        &self,
        id: Option<&str>,
        hold: bool,
        from: Status,
        to: Status,
    ) -> Result<Affected, UnknownMessage> {
        let mut state = self.lock();
        let index = match id {
            Some(id) => Some(state.index(id)?),
            None => {
                state.hold = hold;
                state.current()
            }
        };
        let mut ids = Vec::new();
        if let Some(entry) = index.map(|i| &mut state.messages[i]) {
            if entry.message.status == from {
                entry.message.status = to;
                log::info!("{} {to:?}", entry.message.id);
                ids.push(entry.message.id.clone());
            }
        }
        self.messages_changed(&mut state);
        Ok(state.affected(ids))
    }

    pub fn message(&self, id: &str) -> Result<Message, UnknownMessage> {
        let state = self.lock();
        let index = state.index(id)?;
        Ok(state.messages[index].message.clone())
    }

    pub fn snapshot(&self) -> Snapshot {
        let state = self.lock();
        let listed = |finished: bool| {
            state.messages.iter().map(|e| &e.message).filter(move |m| {
                !m.replay
                    && if finished {
                        m.status.is_finished()
                    } else {
                        m.status.is_waiting()
                    }
            })
        };
        let mut recent: Vec<&Message> = listed(true).rev().collect();
        // Stable: of two that ended together, the one accepted later comes first.
        recent.sort_by_key(|m| std::cmp::Reverse(m.completed_at));
        Snapshot {
            current: state.current().map(|i| state.messages[i].message.clone()),
            pending: listed(false).take(LIST_LIMIT).cloned().collect(),
            recent: recent.into_iter().take(LIST_LIMIT).cloned().collect(),
            queued: state.waiting(),
            hold: state.hold,
        }
    }

    pub fn engine(&self) -> EngineState {
        let state = self.lock();
        EngineState {
            loaded: state.loaded,
            error: state.load_error.clone(),
        }
    }

    /// Ends all messages and tells every thread to stop.
    pub fn shut_down(&self) {
        let mut state = self.lock();
        for index in state.indices(|m| !m.status.is_finished()) {
            self.finish(&mut state, index, Status::Cancelled, None);
        }
        state.shutdown = true;
        self.messages_changed(&mut state);
    }

    /// Shuts down if no message is unfinished and none has ended in the last few seconds. A queue
    /// hold counts as unfinished business, because it would be forgotten.
    pub fn shut_down_if_idle(&self) -> bool {
        let mut state = self.lock();
        let quiet = self.clock.now().saturating_sub(state.last_active);
        if state.unfinished() == 0 && !state.hold && quiet >= QUIET_TIME {
            state.shutdown = true;
            self.messages_changed(&mut state);
        }
        state.shutdown
    }

    // --- Worker ---

    /// Blocks until there is something to do.
    pub fn next_work(&self) -> Work {
        let mut state = self.lock();
        loop {
            if state.shutdown {
                return Work::Stop;
            }
            if let Some(reason) = state.load_error.clone() {
                // The model does not come back before a restart, so nobody may wait for it.
                self.fail_waiting(&mut state, &reason);
            }
            let ready = !state.hold && state.live_tracks() < self.track_limit;
            if let Some(index) = state.next_ungenerated().filter(|_| ready) {
                if !state.loaded {
                    state.loading = true;
                    self.messages_changed(&mut state);
                    return Work::Load;
                }
                let entry = &state.messages[index];
                let track = Arc::new(Track::new(entry.message.id.clone()));
                let job = Job {
                    track: Arc::clone(&track),
                    text: entry.spoken.clone(),
                    voice: entry.message.voice.clone(),
                    instruct: entry.message.instruct.clone(),
                };
                state.tracks.push_back(track);
                return Work::Generate(job);
            }
            match self.idle_unload {
                Some(limit) if state.loaded && state.unfinished() == 0 => {
                    let idle = self.clock.now().saturating_sub(state.last_active);
                    if idle >= limit {
                        state.loaded = false;
                        return Work::Unload;
                    }
                    let sleep = self.clock.real(limit - idle);
                    self.changed.wait_for(&mut state, sleep);
                }
                _ => self.changed.wait(&mut state),
            }
        }
    }

    pub fn load_finished(&self, result: Result<(), String>) {
        let mut state = self.lock();
        state.loading = false;
        state.last_active = self.clock.now();
        match result {
            Ok(()) => state.loaded = true,
            Err(reason) => {
                self.fail_waiting(&mut state, &reason);
                state.load_error = Some(reason);
            }
        }
        self.messages_changed(&mut state);
    }

    /// The engine is gone without having been told to unload.
    pub fn engine_lost(&self) {
        self.lock().loaded = false;
    }

    /// Adds sound to a message. False means that nobody wants to hear the rest.
    pub fn append(&self, track: &Track, samples: &[f32]) -> bool {
        if !samples.is_empty() {
            track.append(samples);
        }
        let mut state = self.lock();
        self.wake(&mut state);
        let live = state
            .index(&track.id)
            .is_ok_and(|i| !state.messages[i].message.status.is_finished());
        live && !state.shutdown
    }

    pub fn generated(&self, track: &Track) {
        track.complete();
        self.wake(&mut self.lock());
    }

    // --- Player ---

    pub fn view(&self) -> View {
        let state = self.lock();
        let front = state.tracks.front().map(|track| {
            let status = state
                .index(&track.id)
                .map_or(Status::Cancelled, |i| state.messages[i].message.status);
            (Arc::clone(track), status)
        });
        View {
            version: state.version,
            shutdown: state.shutdown,
            hold: state.hold,
            front,
        }
    }

    /// Sleeps for `timeout` or until something has changed since `version`.
    pub fn wait(&self, version: u64, timeout: Duration) {
        let mut state = self.state.lock();
        if state.version == version {
            self.changed.wait_for(&mut state, timeout);
        }
    }

    /// Playback may start now. False if the message or the queue has been stopped meanwhile.
    pub fn begin(&self, id: &str) -> bool {
        let mut state = self.lock();
        let Ok(index) = state.index(id) else {
            return false;
        };
        if state.hold || !state.messages[index].message.status.is_waiting() {
            return false;
        }
        state.messages[index].message.status = Status::Playing;
        log::info!("{id} Playing");
        self.messages_changed(&mut state);
        true
    }

    /// The last sample has been played. False if the message ended otherwise meanwhile.
    pub fn complete(&self, id: &str, audio_file: Option<PathBuf>) -> bool {
        let mut state = self.lock();
        let Ok(index) = state.index(id) else {
            return false;
        };
        if state.messages[index].message.status != Status::Playing {
            return false;
        }
        state.messages[index].message.audio_file = audio_file;
        self.finish(&mut state, index, Status::Completed, None);
        self.messages_changed(&mut state);
        true
    }

    /// Ends a message with an error unless it has already ended.
    pub fn fail(&self, id: &str, reason: String) {
        let mut state = self.lock();
        if let Ok(index) = state.index(id) {
            if !state.messages[index].message.status.is_finished() {
                self.finish(&mut state, index, Status::Error, Some(reason));
                self.messages_changed(&mut state);
            }
        }
    }

    /// The player is done with a message, so the worker may go on.
    pub fn release(&self, id: &str) {
        let mut state = self.lock();
        state.tracks.retain(|t| t.id != id);
        self.wake(&mut state);
    }

    // --- History ---

    /// Blocks until the messages have changed; `None` after the last change of the process.
    pub fn next_unsaved(&self) -> Option<Vec<Message>> {
        let mut state = self.lock();
        loop {
            if state.unsaved {
                state.unsaved = false;
                return Some(state.messages.iter().map(|e| e.message.clone()).collect());
            }
            if state.shutdown {
                return None;
            }
            self.changed.wait(&mut state);
        }
    }

    // --- Internal ---

    /// Locks the state and forgets expired messages.
    fn lock(&self) -> MutexGuard<'_, State> {
        let mut state = self.state.lock();
        let now = self.clock.wall();
        state
            .messages
            .retain(|e| !history::is_expired(&e.message, now));
        state
    }

    fn wake(&self, state: &mut State) {
        state.version += 1;
        self.changed.notify_all();
    }

    fn messages_changed(&self, state: &mut State) {
        if state.loading && !state.hold {
            // It is the turn of the oldest waiting message, and it waits for the model.
            if let Some(index) = state.next_ungenerated() {
                state.messages[index].message.status = Status::Loading;
            }
        }
        state.unsaved = true;
        self.wake(state);
    }

    fn finish(&self, state: &mut State, index: usize, status: Status, error: Option<String>) {
        let message = &mut state.messages[index].message;
        match &error {
            Some(reason) => log::error!("{} failed: {reason}", message.id),
            None => log::info!("{} {status:?}", message.id),
        }
        message.status = status;
        message.error = error;
        message.completed_at = Some(self.clock.wall());
        state.last_active = self.clock.now();
    }

    fn fail_waiting(&self, state: &mut State, reason: &str) {
        for index in state.indices(|m| m.status.is_waiting()) {
            if state.has_track(index) {
                continue;
            }
            self.finish(state, index, Status::Error, Some(reason.to_owned()));
            self.messages_changed(state);
        }
    }

    fn new_id(&self, state: &mut State) -> String {
        let time = self.clock.wall().format("%Y%m%d_%H%M%S");
        loop {
            state.counter = state.counter.wrapping_add(1);
            let id = format!("msg_{time}_{:03}", state.counter);
            // The history may hold a message from this very second.
            if state.index(&id).is_err() {
                return id;
            }
        }
    }
}

impl State {
    fn index(&self, id: &str) -> Result<usize, UnknownMessage> {
        self.messages
            .iter()
            .rposition(|e| e.message.id == id)
            .ok_or_else(|| UnknownMessage(id.to_owned()))
    }

    fn indices(&self, wanted: impl Fn(&Message) -> bool) -> Vec<usize> {
        (0..self.messages.len())
            .filter(|&i| wanted(&self.messages[i].message))
            .collect()
    }

    fn current(&self) -> Option<usize> {
        self.messages
            .iter()
            .position(|e| e.message.status.is_current())
    }

    fn waiting(&self) -> usize {
        self.indices(|m| m.status.is_waiting()).len()
    }

    fn unfinished(&self) -> usize {
        self.indices(|m| !m.status.is_finished()).len()
    }

    fn has_track(&self, index: usize) -> bool {
        let id = &self.messages[index].message.id;
        self.tracks.iter().any(|t| t.id == *id)
    }

    /// Without those that have been cancelled and only wait to be released by the player.
    fn live_tracks(&self) -> usize {
        self.messages
            .iter()
            .enumerate()
            .filter(|(i, e)| !e.message.status.is_finished() && self.has_track(*i))
            .count()
    }

    fn next_ungenerated(&self) -> Option<usize> {
        (0..self.messages.len())
            .find(|&i| self.messages[i].message.status.is_waiting() && !self.has_track(i))
    }

    fn affected(&self, ids: Vec<String>) -> Affected {
        Affected {
            ids,
            queued: self.waiting(),
        }
    }
}
