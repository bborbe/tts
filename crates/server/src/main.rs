//! The command line of the speech server.

use std::env;
use std::error::Error;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

// The dependency is unused in builds with the fake engine.
#[cfg(feature = "fake-engine")]
use engine as _;
use speech::EngineLoader;
use tokio::signal::unix::{signal, SignalKind};
use tts_server::config::{Config, Environment};
use tts_server::identity;
use tts_server::logging;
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

fn main() -> ExitCode {
    let arguments: Vec<String> = env::args_os()
        .skip(1)
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    let result = match arguments.as_slice() {
        ["serve"] => serve(),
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

fn serve() -> Outcome<()> {
    logging::init(env::var("RUST_LOG").ok().as_deref());
    log::info!("{}", identity::CURRENT);
    let (config, environment) = load_config()?;
    let home = environment.home.ok_or("HOME is not set")?;
    let runtime = tokio::runtime::Runtime::new()?;
    let result = runtime.block_on(run(config, world(&home)));
    if let Err(error) = &result {
        log::error!("{error}");
    }
    // Not `std::process::exit`: that runs the destructors of MLX's global objects on this thread
    // while the worker may still be loading or generating with them.
    // SAFETY: `_exit` has no preconditions. Nothing is left to flush: the history is written and
    // stderr has no buffer.
    unsafe { libc::_exit(i32::from(result.is_err())) }
}

async fn run(config: Config, world: World) -> Outcome<()> {
    // Before anything slow, so that a signal during the start is not lost.
    let mut terminate = signal(SignalKind::terminate())?;
    let mut interrupt = signal(SignalKind::interrupt())?;
    let mut server = Server::start(config, world).await?;
    let failure = tokio::select! {
        _ = terminate.recv() => None,
        _ = interrupt.recv() => None,
        reason = server.failure() => Some(reason),
    };
    log::info!("stopping");
    server.stop();
    match failure {
        Some(reason) => Err(reason.into()),
        None => Ok(()),
    }
}
