//! Claude Code sessions and the WezTerm panes they run in.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use serde_json::Value;

use crate::clock::Clock;

const LIST_TIMEOUT: Duration = Duration::from_secs(5);
const CACHE_TIME: Duration = Duration::from_secs(2);

/// Claude Code's directory with one JSON file per running session.
pub struct Registry {
    pub directory: PathBuf,
}

impl Registry {
    /// Session names by session id. Unreadable files are skipped; of several files for one session
    /// the newest counts.
    pub fn names(&self) -> HashMap<String, String> {
        let Ok(entries) = fs::read_dir(&self.directory) else {
            return HashMap::new();
        };
        let mut files: Vec<_> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "json"))
            .map(|p| (fs::metadata(&p).and_then(|m| m.modified()).ok(), p))
            .collect();
        files.sort();
        files.iter().filter_map(|(_, path)| read(path)).collect()
    }
}

fn read(path: &Path) -> Option<(String, String)> {
    let session: Value = serde_json::from_slice(&fs::read(path).ok()?).ok()?;
    let id = session.get("sessionId")?.as_str()?;
    let name = session.get("name")?.as_str()?;
    (!name.trim().is_empty()).then(|| (id.to_owned(), name.to_owned()))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pane {
    pub id: u64,
    pub title: String,
}

pub trait PaneLister: Send + Sync {
    fn list(&self) -> Result<Vec<Pane>, String>;
}

/// Finds the pane of a session by comparing its name with the pane titles.
pub struct Panes {
    registry: Registry,
    lister: Box<dyn PaneLister>,
    clock: Arc<dyn Clock>,
    cache: Mutex<Cache>,
}

#[derive(Default)]
struct Cache {
    panes: Option<(Duration, Vec<Pane>)>,
    failing: bool,
}

impl Panes {
    pub fn new(registry: Registry, lister: Box<dyn PaneLister>, clock: Arc<dyn Clock>) -> Self {
        Self {
            registry,
            lister,
            clock,
            cache: Mutex::default(),
        }
    }

    pub fn session_name(&self, session: &str) -> Option<String> {
        self.registry.names().remove(session)
    }

    /// The panes of the given sessions, by session id. Reads the registry once and asks for the
    /// panes at most once, or not at all if they were listed less than two seconds ago.
    pub fn find_all(&self, sessions: &[&str]) -> HashMap<String, u64> {
        if sessions.is_empty() {
            return HashMap::new();
        }
        let mut names = self.registry.names();
        names.retain(|id, _| sessions.contains(&id.as_str()));
        if names.is_empty() {
            return HashMap::new();
        }
        let panes = self.panes(CACHE_TIME);
        names
            .into_iter()
            .filter_map(|(id, name)| Some((id, matching(&name, &panes)?)))
            .collect()
    }

    /// The pane of one session, from a fresh list.
    pub fn find(&self, session: &str) -> Option<u64> {
        let name = self.session_name(session)?;
        matching(&name, &self.panes(Duration::ZERO))
    }

    fn panes(&self, max_age: Duration) -> Vec<Pane> {
        // Held during the call, so that simultaneous requests share one.
        let mut cache = self.cache.lock();
        if let Some((time, panes)) = &cache.panes {
            if self.clock.now() - *time < max_age {
                return panes.clone();
            }
        }
        let panes = match self.lister.list() {
            Ok(panes) => {
                cache.failing = false;
                panes
            }
            Err(reason) => {
                if !cache.failing {
                    log::warn!("cannot list the WezTerm panes: {reason}");
                }
                cache.failing = true;
                Vec::new()
            }
        };
        cache.panes = Some((self.clock.now(), panes.clone()));
        panes
    }
}

/// The only pane with this name; nothing if there are several.
fn matching(name: &str, panes: &[Pane]) -> Option<u64> {
    let name = strip_marks(name);
    if name.is_empty() {
        return None;
    }
    let mut found = panes.iter().filter(|p| strip_marks(&p.title) == name);
    let first = found.next()?;
    found.next().is_none().then_some(first.id)
}

/// Titles begin with status symbols that change all the time.
fn strip_marks(title: &str) -> &str {
    title.trim_start_matches(|c: char| !(c.is_alphanumeric() || "/~._-".contains(c)))
}

pub struct Wezterm;

impl PaneLister for Wezterm {
    fn list(&self) -> Result<Vec<Pane>, String> {
        let program = find_program("wezterm").ok_or("wezterm is not installed")?;
        let arguments = ["cli", "list", "--format", "json"];
        parse_panes(&run(&program, &arguments, LIST_TIMEOUT)?)
    }
}

/// launchd starts the server with a short `PATH`.
fn find_program(name: &str) -> Option<PathBuf> {
    let path = env::var_os("PATH").unwrap_or_default();
    let fixed = [
        "/opt/homebrew/bin",
        "/usr/local/bin",
        "/Applications/WezTerm.app/Contents/MacOS",
    ];
    env::split_paths(&path)
        .chain(fixed.iter().map(PathBuf::from))
        .map(|directory| directory.join(name))
        .find(|p| p.is_file())
}

fn run(program: &Path, arguments: &[&str], timeout: Duration) -> Result<Vec<u8>, String> {
    let deadline = Instant::now() + timeout;
    let mut child = Command::new(program)
        .args(arguments)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("cannot start {}: {e}", program.display()))?;
    // Read at the same time, or a long list would fill the pipe and block the program.
    let reader = child.stdout.take().map(|mut stdout| {
        thread::spawn(move || {
            let mut output = Vec::new();
            stdout.read_to_end(&mut output).map(|_| output)
        })
    });
    let status = loop {
        match child.try_wait().map_err(|e| e.to_string())? {
            Some(status) => break status,
            None if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("no answer within {} seconds", timeout.as_secs()));
            }
            None => thread::sleep(Duration::from_millis(5)),
        }
    };
    if !status.success() {
        return Err(format!("{} ended with {status}", program.display()));
    }
    match reader.map(thread::JoinHandle::join) {
        Some(Ok(Ok(output))) => Ok(output),
        _ => Err("cannot read the output".into()),
    }
}

fn parse_panes(output: &[u8]) -> Result<Vec<Pane>, String> {
    let list: Vec<Value> = serde_json::from_slice(output).map_err(|e| e.to_string())?;
    Ok(list
        .iter()
        .filter_map(|pane| {
            Some(Pane {
                id: pane.get("pane_id")?.as_u64()?,
                title: pane.get("title")?.as_str()?.to_owned(),
            })
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::{matching, parse_panes, run, Pane, Registry};
    use std::fs;
    use std::path::Path;
    use std::time::{Duration, Instant};

    fn pane(id: u64, title: &str) -> Pane {
        Pane {
            id,
            title: title.into(),
        }
    }

    #[test]
    fn matches_exactly_one_pane_ignoring_leading_marks() {
        let panes = [
            pane(1, "✳ Fix the build"),
            pane(2, "⠂ twin"),
            pane(3, "twin"),
            pane(4, "~/work"),
            pane(5, "✳ "),
        ];
        assert_eq!(matching("Fix the build", &panes), Some(1));
        assert_eq!(matching("* Fix the build", &panes), Some(1));
        assert_eq!(matching("~/work", &panes), Some(4));
        assert_eq!(matching("work", &panes), None);
        assert_eq!(matching("twin", &panes), None);
        assert_eq!(matching("fix the build", &panes), None);
        assert_eq!(matching("✳ ", &panes), None);
        assert_eq!(matching("", &panes), None);
    }

    #[test]
    fn registry_skips_unreadable_files() {
        let dir = tempfile::tempdir().unwrap();
        let write = |name: &str, body: &str| fs::write(dir.path().join(name), body).unwrap();
        write("1.json", r#"{"sessionId":"a","name":"Alpha","pid":1}"#);
        write("2.json", "{broken");
        write("3.json", r#"{"sessionId":"b"}"#);
        write("4.json", r#"{"sessionId":"c","name":""}"#);
        write("5.txt", r#"{"sessionId":"d","name":"Delta"}"#);
        fs::create_dir(dir.path().join("6.json")).unwrap();
        let registry = Registry {
            directory: dir.path().into(),
        };
        let names = registry.names();
        assert_eq!(names.len(), 1);
        assert_eq!(names["a"], "Alpha");
        let missing = Registry {
            directory: dir.path().join("none"),
        };
        assert!(missing.names().is_empty());
    }

    #[test]
    fn reads_the_wezterm_list() {
        let json = br#"[{"pane_id":7,"title":"x","cwd":"file:///"},{"title":"no id"}]"#;
        assert_eq!(parse_panes(json).unwrap(), [pane(7, "x")]);
        assert!(parse_panes(b"oops").is_err());
    }

    #[test]
    fn a_hanging_program_is_stopped() {
        let start = Instant::now();
        let result = run(Path::new("/bin/sleep"), &["10"], Duration::from_millis(100));
        assert!(result.is_err());
        assert!(start.elapsed() < Duration::from_secs(2));
        assert!(run(Path::new("/usr/bin/false"), &[], Duration::from_secs(5)).is_err());
        let echo = run(Path::new("/bin/echo"), &["hi"], Duration::from_secs(5));
        assert_eq!(echo.unwrap(), b"hi\n");
    }
}
