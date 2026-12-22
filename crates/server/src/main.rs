//! The command line of the speech server.

use std::env;
use std::error::Error;
use std::io;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

// The dependency is unused in builds with the fake engine.
#[cfg(feature = "fake-engine")]
use engine as _;
use speech::EngineLoader;
use tokio::signal::unix::{signal, SignalKind};
use tokio::time::{interval, MissedTickBehavior};
use tts_server::config::{Config, Environment};
use tts_server::identity;
use tts_server::logging;
use tts_server::program::Program;
use tts_server::server::{Server, World};

#[cfg(all(feature = "fake-engine", not(debug_assertions)))]
compile_error!("the feature `fake-engine` is for tests and development, not for release builds");

const USAGE: &str = "Usage: tts serve | check-config | --version";

type Outcome<T> = Result<T, Box<dyn Error>>;

/// The only place that decides which engine is used.
#[cfg(feature = "fake-engine")]
fn engine_loader() -> Arc<dyn EngineLoader> {
    Arc::new(tts_server::fake::FakeLoader::default())
}

#[cfg(not(feature = "fake-engine"))]
fn engine_loader() -> Arc<dyn EngineLoader> {
    Arc::new(engine::Qwen3Loader)
}

fn world(home: &Path) -> World {
    let world = World::real(engine_loader(), home);
    // Lets the binary be tested without making a sound.
    #[cfg(feature = "fake-engine")]
    if env::var_os("TTS_FAKE_AUDIO").is_some() {
        return World {
            audio: Box::new(tts_server::fake::FakeAudio::default()),
            ..world
        };
    }
    world
}

/// Time between two looks at the program file.
fn upgrade_check_interval() -> Duration {
    #[cfg(feature = "fake-engine")]
    if let Some(milliseconds) = env::var("TTS_FAKE_CHECK_MS")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        return Duration::from_millis(milliseconds);
    }
    Duration::from_secs(60)
}

fn main() -> ExitCode {
    let program = Program::resolve();
    let arguments: Vec<String> = env::args_os()
        .skip(1)
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    let result = match arguments.as_slice() {
        ["serve"] => serve(program),
        ["check-config"] => load_config().map(|_| println!("The configuration is valid.")),
        ["--version"] => {
            println!("{}", identity::CURRENT);
            Ok(())
        }
        ["--help" | "-h"] => {
            println!("{USAGE}");
            Ok(())
        }
        _ => Err(USAGE.into()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn load_config() -> Outcome<(Config, Environment)> {
    let environment = Environment::from_process()?;
    let path = environment.locate()?;
    let config = Config::load(&path, &environment, engine_loader().as_ref())?;
    Ok((config, environment))
}

fn serve(program: io::Result<Program>) -> Outcome<()> {
    logging::init(env::var("RUST_LOG").ok().as_deref());
    log::info!("{}", identity::CURRENT);
    let program = program
        .inspect(|p| log::info!("{}", p.describe()))
        // It can still speak if the kernels are found, so this is no reason to stop.
        .inspect_err(|e| log::error!("cannot resolve the path of the program: {e}"))
        .ok();
    let (config, environment) = load_config()?;
    let home = environment.home.ok_or("HOME is not set")?;
    let runtime = tokio::runtime::Runtime::new()?;
    let result = runtime.block_on(run(config, world(&home), program));
    if let Err(error) = &result {
        log::error!("{error}");
    }
    // Not `std::process::exit`: that runs the destructors of MLX's global objects on this thread
    // while the worker may still be loading or generating with them.
    // SAFETY: `_exit` has no preconditions. Nothing is left to flush: the history is written and
    // stderr has no buffer.
    unsafe { libc::_exit(i32::from(result.is_err())) }
}

async fn run(config: Config, world: World, mut program: Option<Program>) -> Outcome<()> {
    // Before anything slow, so that a signal during the start is not lost.
    let mut terminate = signal(SignalKind::terminate())?;
    let mut interrupt = signal(SignalKind::interrupt())?;
    let mut server = Server::start(config, world).await?;
    let mut checks = interval(upgrade_check_interval());
    checks.set_missed_tick_behavior(MissedTickBehavior::Delay);
    let failure = loop {
        tokio::select! {
            _ = terminate.recv() => break None,
            _ = interrupt.recv() => break None,
            reason = server.failure() => break Some(reason),
            _ = checks.tick() => {
                let is_superseded = program.as_mut().is_some_and(Program::is_superseded);
                if is_superseded && server.begin_stop_if_idle() {
                    log::info!("another version was installed, making room for it");
                    break None;
                }
            }
        }
    };
    log::info!("stopping");
    server.stop();
    match failure {
        Some(reason) => Err(reason.into()),
        None => Ok(()),
    }
}
