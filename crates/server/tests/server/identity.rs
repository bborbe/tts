//! The version row of 5.1, `/version`, and how the build script gets the values.

#[path = "../../build_git.rs"]
mod build_git;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use build_git::{files_that_change_with_a_commit, read, version, Source};
use serde_json::json;
use tts_server::identity::CURRENT;

use crate::support::Setup;

#[test]
fn the_page_and_the_api_name_the_version() {
    let server = Setup::new().start();
    let answer = server.get("/version");
    assert_eq!(answer.status, 200);
    assert_eq!(
        answer.json(),
        json!({
            "version": CURRENT.version, "commit": CURRENT.commit,
            "committed": CURRENT.committed,
        })
    );
    let row = format!(
        "<footer class=\"build-identity\">version <span class=\"bi-value\">{}</span> · \
         commit <span class=\"bi-value\">{}</span> · \
         committed <span class=\"bi-value\">{}</span></footer>",
        CURRENT.version, CURRENT.commit, CURRENT.committed
    );
    assert!(server.get("/").body.contains(&row));
}

/// Runs git without the settings of the user.
fn git(directory: &Path, arguments: &[&str]) {
    let output = Command::new("git")
        .args(arguments)
        .current_dir(directory)
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_AUTHOR_NAME", "a")
        .env("GIT_AUTHOR_EMAIL", "a@example.com")
        .env("GIT_COMMITTER_NAME", "a")
        .env("GIT_COMMITTER_EMAIL", "a@example.com")
        // 05:01:19 in UTC.
        .env("GIT_COMMITTER_DATE", "2026-12-22T06:01:19+01:00")
        .output()
        .unwrap();
    assert!(output.status.success(), "{arguments:?}: {output:?}");
}

fn commit(directory: &Path, content: &str) {
    fs::write(directory.join("file"), content).unwrap();
    git(directory, &["add", "file"]);
    git(directory, &["commit", "--quiet", "-m", content]);
}

fn unknown() -> Source {
    Source {
        commit: "unknown".into(),
        committed: "unknown".into(),
    }
}

#[test]
fn without_git_the_commit_is_unknown() {
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(read(dir.path()), unknown());
    assert!(files_that_change_with_a_commit(dir.path()).is_empty());

    git(dir.path(), &["init", "--quiet"]);
    assert_eq!(read(dir.path()), unknown(), "there is no commit yet");

    commit(dir.path(), "one");
    let archive = dir.path().join("unpacked");
    fs::create_dir(&archive).unwrap();
    assert_eq!(read(&archive), unknown(), "the repository is another one");
}

#[test]
fn a_commit_is_shown_with_its_time_and_changes() {
    let dir = tempfile::tempdir().unwrap();
    git(dir.path(), &["init", "--quiet"]);
    commit(dir.path(), "one");
    let clean = read(dir.path());
    assert_eq!(clean.commit.len(), 12);
    assert!(clean.commit.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_eq!(clean.committed, "2026-12-22T05:01:19Z");

    fs::write(dir.path().join("untracked"), "").unwrap();
    assert_eq!(read(dir.path()), clean);
    fs::write(dir.path().join("file"), "changed").unwrap();
    let dirty = format!("{}-dirty", clean.commit);
    assert_eq!(read(dir.path()).commit, dirty);
    git(dir.path(), &["add", "file"]);
    assert_eq!(read(dir.path()).commit, dirty);
}

#[test]
fn the_version_comes_from_the_release_or_the_tag() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    assert_eq!(version(root, None), None);
    git(root, &["init", "--quiet"]);
    commit(root, "one");
    git(root, &["tag", "other"]);
    assert_eq!(version(root, None), None);
    git(root, &["tag", "v0.2.0"]);
    assert_eq!(version(root, None).unwrap(), "0.2.0");
    assert_eq!(version(root, Some("")).unwrap(), "0.2.0");
    assert_eq!(version(root, Some("v0.3.0")).unwrap(), "0.3.0");
    assert_eq!(version(root, Some("0.3.0")).unwrap(), "0.3.0");
    commit(root, "two");
    let later = version(root, None).unwrap();
    assert!(later.starts_with("0.2.0-1-g"), "{later}");
}

/// The build script in a tiny project, so that cargo itself decides when it has to run.
struct Project {
    root: PathBuf,
}

impl Project {
    fn create(root: &Path) {
        let server = root.join("crates/server");
        fs::create_dir_all(server.join("src")).unwrap();
        for name in ["vendor", "web"] {
            fs::create_dir(root.join(name)).unwrap();
            fs::write(root.join(name).join("keep"), "").unwrap();
        }
        let manifest = "[package]\nname = \"probe\"\nedition = \"2021\"\n[workspace]\n";
        fs::write(server.join("Cargo.toml"), manifest).unwrap();
        fs::write(root.join("Cargo.lock"), "").unwrap();
        fs::write(root.join(".gitignore"), "target\n").unwrap();
        let names = ["TTS_BUILD_VERSION", "TTS_COMMIT", "TTS_COMMITTED"];
        let values = names.map(|name| format!("env!(\"{name}\")")).join(", ");
        let main = format!("fn main() {{ print!(\"{{}} {{}} {{}}\", {values}); }}");
        fs::write(server.join("src/main.rs"), main).unwrap();
        for name in ["build.rs", "build_git.rs"] {
            let source = Path::new(env!("CARGO_MANIFEST_DIR")).join(name);
            fs::copy(source, server.join(name)).unwrap();
        }
    }

    fn cargo(&self, command: &str) -> (String, String) {
        let output = Command::new(env!("CARGO"))
            .args([command, "--offline"])
            .current_dir(self.root.join("crates/server"))
            .env("CARGO_TARGET_DIR", self.root.join("target"))
            .env_remove("TTS_VERSION")
            .output()
            .unwrap();
        let text = |bytes: Vec<u8>| String::from_utf8(bytes).unwrap();
        let (stdout, stderr) = (text(output.stdout), text(output.stderr));
        assert!(output.status.success(), "{stderr}");
        (stdout, stderr)
    }

    /// Builds twice: the first build must notice the last change, the second has nothing to do.
    fn check(&self) {
        let source = read(&self.root);
        // The version in the manifest is the default of cargo.
        let version = version(&self.root, None).unwrap_or("0.0.0".into());
        let expected = format!("{version} {} {}", source.commit, source.committed);
        assert_eq!(self.cargo("run").0, expected);
        let log = self.cargo("build").1;
        assert!(!log.contains("Compiling"), "{log}");
    }
}

#[test]
fn cargo_repeats_the_build_only_after_a_change() {
    let dir = tempfile::tempdir().unwrap();
    let main = Project {
        root: dir.path().join("main"),
    };
    Project::create(&main.root);
    main.check();

    git(&main.root, &["init", "--quiet"]);
    git(&main.root, &["add", "."]);
    commit(&main.root, "one");
    // Cargo cannot see that a repository has appeared; an edit helps.
    fs::write(main.root.join("web/keep"), "edited").unwrap();
    assert!(read(&main.root).commit.ends_with("-dirty"));
    main.check();
    git(&main.root, &["commit", "--quiet", "-a", "-m", "two"]);
    assert!(!read(&main.root).commit.contains("dirty"));
    main.check();
    git(&main.root, &["reset", "--quiet", "--soft", "HEAD~"]);
    main.check();
    git(&main.root, &["reset", "--quiet", "--hard"]);
    main.check();

    git(&main.root, &["tag", "v1.2.3"]);
    main.check();

    // In a linked worktree, `.git` is a file.
    let linked = Project {
        root: dir.path().join("linked"),
    };
    let path = linked.root.to_str().unwrap();
    git(
        &main.root,
        &["worktree", "add", "--quiet", "-b", "other", path],
    );
    assert!(linked.root.join(".git").is_file());
    linked.check();
    commit(&linked.root, "three");
    assert_ne!(read(&linked.root), read(&main.root));
    linked.check();
}
