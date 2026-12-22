//! Puts the parts together, starts the threads and stops them again.

use std::fs;
use std::io;
use std::net::SocketAddr;
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use speech::EngineLoader;
use tokio::net::TcpListener;
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};
use tokio::task::JoinHandle;

use crate::api::Api;
use crate::clock::{Clock, SystemClock};
use crate::config::{Config, DuckConfig};
use crate::device::{AudioBackend, SystemAudio};
use crate::duck::{self, Ducker, SocketLink};
use crate::history::History;
use crate::jump::{JumpClient, JumpServer};
use crate::output::Output;
use crate::player::Player;
use crate::queue::Queue;
use crate::rest;
use crate::sessions::{PaneLister, Panes, Registry, Wezterm};
use crate::worker::Worker;

/// The time all threads together get to finish; the process has to end within 3 seconds.
const STOP_LIMIT: Duration = Duration::from_millis(2_500);

/// Everything the server needs from the outside.
pub struct World {
    pub clock: Arc<dyn Clock>,
    pub loader: Arc<dyn EngineLoader>,
    pub audio: Box<dyn AudioBackend>,
    pub panes: Box<dyn PaneLister>,
    pub jump: Box<dyn JumpClient>,
    /// Directory with Claude Code's session files.
    pub sessions: PathBuf,
}

impl World {
    /// The real one. `home` is the user's home directory.
    pub fn real(loader: Arc<dyn EngineLoader>, home: &Path) -> Self {
        Self {
            clock: Arc::new(SystemClock::new()),
            loader,
            audio: Box::new(SystemAudio::new()),
            panes: Box::new(Wezterm),
            jump: Box::new(JumpServer::local(home.join(".claude/secrets/jump-token"))),
            sessions: home.join(".claude/sessions"),
        }
    }
}

pub struct Server {
    pub address: SocketAddr,
    queue: Arc<Queue>,
    threads: Vec<Running>,
    failures: UnboundedReceiver<String>,
    http: JoinHandle<()>,
}

impl Server {
    /// Binds the address and starts to load the model. Must run inside a Tokio runtime.
    pub async fn start(config: Config, world: World) -> io::Result<Self> {
        let output_dir = config.data_dir.join("output");
        fs::create_dir_all(&output_dir)
            .map_err(|e| in_context(&e, &format!("cannot create {}", output_dir.display())))?;
        let listener = TcpListener::bind((config.host.as_str(), config.port))
            .await
            .map_err(|e| {
                let address = format!("{}:{}", config.host, config.port);
                in_context(&e, &format!("cannot listen on {address}"))
            })?;
        let address = listener.local_addr()?;

        let config = Arc::new(config);
        let clock = world.clock;
        let history = History::new(&config.data_dir);
        let queue = Arc::new(Queue::new(
            history.load(clock.wall()),
            Arc::clone(&clock),
            // Without streaming, the next message is generated while one is being played.
            if config.stream { 1 } else { 2 },
            config.idle_unload,
        ));
        let (failed, failures) = unbounded_channel();
        let mut threads = Vec::new();

        let ducker = match &config.duck {
            None => Ducker::disabled(),
            Some(settings) => {
                let (ducker, thread) = start_ducking(settings, &failed)?;
                threads.push(thread);
                ducker
            }
        };

        let saved = Arc::clone(&queue);
        threads.push(Running::spawn("history", &failed, move || {
            while let Some(messages) = saved.next_unsaved() {
                if let Err(error) = history.save(messages) {
                    log::error!("cannot save the history: {error}");
                }
            }
            Ok(())
        })?);

        let output = Output::new(world.audio, Arc::clone(&clock), config.lead_silence);
        let player = Player::new(
            Arc::clone(&queue),
            Arc::clone(&clock),
            output,
            ducker,
            config.sample_rate,
            config.save_wav.then_some(output_dir),
        );
        threads.push(Running::spawn("player", &failed, move || {
            player.run();
            Ok(())
        })?);

        let worker = Worker {
            queue: Arc::clone(&queue),
            config: Arc::clone(&config),
            loader: world.loader,
        };
        threads.push(Running::spawn("worker", &failed, move || worker.run())?);

        let registry = Registry {
            directory: world.sessions,
        };
        let router = rest::router(Arc::new(Api {
            config,
            queue: Arc::clone(&queue),
            panes: Panes::new(registry, world.panes, clock),
            jump: world.jump,
        }));
        let http = tokio::spawn(async move {
            if let Err(error) = axum::serve(listener, router).await {
                let _ = failed.send(format!("the HTTP server failed: {error}"));
            }
        });
        log::info!("listening on http://{address}");
        Ok(Self {
            address,
            queue,
            threads,
            failures,
            http,
        })
    }

    /// Waits for a problem that the server cannot go on with.
    pub async fn failure(&mut self) -> String {
        let reason = self.failures.recv().await;
        reason.unwrap_or_else(|| "the server has stopped".into())
    }

    /// Refuses new messages from now on, unless there is something to do. Call [`Self::stop`] then.
    pub fn begin_stop_if_idle(&self) -> bool {
        self.queue.shut_down_if_idle()
    }

    /// Stops speech, saves the history and releases other applications. Blocks for a limited time.
    pub fn stop(self) {
        self.http.abort();
        self.queue.shut_down();
        let deadline = Instant::now() + STOP_LIMIT;
        for thread in &self.threads {
            thread.wait_until(deadline);
        }
    }
}

fn start_ducking(
    settings: &DuckConfig,
    failed: &UnboundedSender<String>,
) -> io::Result<(Ducker, Running)> {
    let (sender, lines) = mpsc::channel();
    let mut link = SocketLink {
        path: settings.socket.clone(),
        fade_up: Duration::from_millis(settings.fade_up_ms),
    };
    // Ends as soon as the player has dropped the sender and everything has been sent.
    let thread = Running::spawn("duck", failed, move || {
        duck::run(&lines, &mut link);
        Ok(())
    })?;
    Ok((Ducker::new(settings, sender), thread))
}

fn in_context(error: &io::Error, action: &str) -> io::Error {
    io::Error::new(error.kind(), format!("{action}: {error}"))
}

/// A thread of the server.
struct Running {
    name: &'static str,
    /// Disconnected when the thread has ended.
    ended: Receiver<()>,
}

impl Running {
    /// An error or a panic of `work` is a failure of the server.
    fn spawn(
        name: &'static str,
        failed: &UnboundedSender<String>,
        work: impl FnOnce() -> Result<(), String> + Send + 'static,
    ) -> io::Result<Self> {
        let failed = failed.clone();
        let (alive, ended) = mpsc::channel::<()>();
        thread::Builder::new().name(name.into()).spawn(move || {
            let result = panic::catch_unwind(AssertUnwindSafe(work))
                .unwrap_or_else(|_| Err(format!("the {name} thread panicked")));
            if let Err(reason) = result {
                let _ = failed.send(reason);
            }
            drop(alive);
        })?;
        Ok(Self { name, ended })
    }

    fn wait_until(&self, deadline: Instant) {
        let left = deadline.saturating_duration_since(Instant::now());
        if self.ended.recv_timeout(left) == Err(RecvTimeoutError::Timeout) {
            // Normal for `duck` during a long fade and for `worker` while the model is busy.
            log::info!("not waiting any longer for the {} thread", self.name);
        }
    }
}
