//! Asks git about the source. Part of the build script; the tests include it as well.

use std::path::{Path, PathBuf};
use std::process::Command;

const UNKNOWN: &str = "unknown";

/// Both are `unknown` if `root` is not the top of a git repository with a commit.
#[derive(Debug, PartialEq, Eq)]
pub struct Source {
    /// 12 characters, and `-dirty` if tracked files were changed.
    pub commit: String,
    /// Time of the commit in UTC, RFC 3339.
    pub committed: String,
}

pub fn read(root: &Path) -> Source {
    find(root).unwrap_or_else(|| Source {
        commit: UNKNOWN.into(),
        committed: UNKNOWN.into(),
    })
}

fn find(root: &Path) -> Option<Source> {
    check_top(root)?;
    let mut commit = git(root, &["rev-parse", "--verify", "HEAD"])?;
    commit.truncate(12);
    if !git(root, &["status", "--porcelain", "--untracked-files=no"])?.is_empty() {
        commit.push_str("-dirty");
    }
    let format = "--date=format-local:%Y-%m-%dT%H:%M:%SZ";
    let committed = git(root, &["show", "-s", "--format=%cd", format, "HEAD"])?;
    Some(Source { commit, committed })
}

/// Without the `v` of the tag: the given release, else what `git describe` says.
pub fn version(root: &Path, release: Option<&str>) -> Option<String> {
    let described = || {
        check_top(root)?;
        git(root, &["describe", "--tags", "--match", "v*"])
    };
    let release = release.map(str::trim).filter(|r| !r.is_empty());
    let name = release.map(str::to_owned).or_else(described)?;
    Some(name.strip_prefix('v').unwrap_or(&name).to_owned())
}

/// Files of git, also for a linked worktree, whose `.git` is a file that points elsewhere.
pub fn files_that_change_with_a_commit(root: &Path) -> Vec<PathBuf> {
    if check_top(root).is_none() {
        return Vec::new();
    }
    let mut names = vec!["HEAD".to_owned(), "index".into(), "logs/HEAD".into()];
    names.extend(["packed-refs".into(), "refs/tags".into()]);
    names.extend(git(root, &["symbolic-ref", "--quiet", "HEAD"]));
    names
        .iter()
        .filter_map(|name| git(root, &["rev-parse", "--git-path", name]))
        .map(|path| root.join(path))
        .filter(|path| path.exists())
        .collect()
}

/// A source archive that was unpacked inside of another repository does not belong to it.
fn check_top(root: &Path) -> Option<()> {
    let top = git(root, &["rev-parse", "--show-toplevel"])?;
    let is_top = Path::new(&top).canonicalize().ok()? == root.canonicalize().ok()?;
    is_top.then_some(())
}

fn git(root: &Path, arguments: &[&str]) -> Option<String> {
    let output = Command::new("git")
        // Otherwise `status` may write the index, and the next build would start again.
        .arg("--no-optional-locks")
        .args(arguments)
        .current_dir(root)
        // Set if the build was started by a git hook.
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .env("TZ", "UTC0")
        .output()
        .ok()?;
    let text = String::from_utf8(output.stdout).ok()?;
    output.status.success().then(|| text.trim_end().to_owned())
}
