//! The program file: started through a symbolic link, and replaced by an upgrade while it runs.

use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io;
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::fs::MetadataExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Carries `<pid>:<path of the link>` over the `exec` in [`Program::resolve`].
const MARKER: &str = "TTS_STARTED_AS";

/// Device and inode. Neither is reused while the program runs, even if its file is deleted.
type FileId = (u64, u64);

pub struct Program {
    /// As MLX sees it.
    path: PathBuf,
    /// What a restart would start; may be a link.
    started_as: PathBuf,
    running: FileId,
    /// A different file that the last check has found at `started_as`.
    candidate: Option<FileId>,
}

impl Program {
    /// Must be the first call in `main`.
    ///
    /// MLX looks for its kernels next to the path the program was started with and does not follow
    /// links. So if that path is a link, this function starts the program again under its real path,
    /// in the same process and with the same arguments, and does not return.
    pub fn resolve() -> io::Result<Self> {
        let current = std::path::absolute(env::current_exe()?)?;
        let real = current.canonicalize()?;
        let marker = env::var_os(MARKER);
        // Not for the programs that this one starts.
        env::remove_var(MARKER);
        // The process id proves that the marker is from this function and not inherited. There is no
        // second attempt, whatever the path looks like now.
        let started_as = marker.and_then(|m| read_marker(&m, std::process::id()));
        if started_as.is_none() && real != current {
            let mut arguments = env::args_os();
            let name = arguments.next().unwrap_or_else(|| real.clone().into());
            // Returns only if it fails.
            return Err(Command::new(&real)
                .arg0(name)
                .args(arguments)
                .env(MARKER, marker_for(std::process::id(), &current))
                .exec());
        }
        Ok(Self {
            running: file_id(&real)?,
            started_as: started_as.unwrap_or_else(|| current.clone()),
            path: current,
            candidate: None,
        })
    }

    /// For the log.
    pub fn describe(&self) -> String {
        let (path, link) = (self.path.display(), self.started_as.display());
        format!("program {path}, started as {link}")
    }

    /// True if a restart would start another file, and the last call has found the same one.
    ///
    /// A missing file does not count: nothing could be started in place of this process. The second
    /// look keeps a restart out of the middle of an installation, and lets a tool that signs the new
    /// file do so first.
    pub fn is_superseded(&mut self) -> bool {
        let found = file_id(&self.started_as)
            .ok()
            .filter(|id| *id != self.running);
        let is_stable = found.is_some() && found == self.candidate;
        self.candidate = found;
        is_stable
    }
}

/// Follows links.
fn file_id(path: &Path) -> io::Result<FileId> {
    let metadata = fs::metadata(path)?;
    Ok((metadata.dev(), metadata.ino()))
}

fn marker_for(pid: u32, path: &Path) -> OsString {
    let mut marker = OsString::from(format!("{pid}:"));
    marker.push(path);
    marker
}

fn read_marker(marker: &OsStr, pid: u32) -> Option<PathBuf> {
    let prefix = format!("{pid}:");
    let path = marker.as_bytes().strip_prefix(prefix.as_bytes())?;
    Some(OsString::from_vec(path.to_vec()).into())
}

#[cfg(test)]
mod tests {
    use super::{file_id, marker_for, read_marker, Program};
    use std::fs;
    use std::os::unix::fs::symlink;
    use std::path::Path;

    #[test]
    fn a_marker_counts_only_in_its_own_process() {
        let marker = marker_for(12, Path::new("/a:b/tts"));
        assert_eq!(read_marker(&marker, 12).unwrap(), Path::new("/a:b/tts"));
        assert_eq!(read_marker(&marker, 1), None);
        assert_eq!(read_marker(&marker, 123), None);
    }

    #[test]
    fn another_file_counts_at_the_second_look() {
        let dir = tempfile::tempdir().unwrap();
        let file = |name: &str| {
            let path = dir.path().join(name);
            fs::write(&path, name).unwrap();
            path
        };
        let (old, new) = (file("old"), file("new"));
        let link = dir.path().join("link");
        symlink(&old, &link).unwrap();
        let mut program = Program {
            path: old.clone(),
            started_as: link.clone(),
            running: file_id(&old).unwrap(),
            candidate: None,
        };
        let mut looks = |expected: [bool; 3]| {
            assert_eq!([(); 3].map(|()| program.is_superseded()), expected);
        };
        looks([false; 3]);
        fs::remove_file(&old).unwrap();
        looks([false; 3]);
        fs::remove_file(&link).unwrap();
        looks([false; 3]);
        symlink(&new, &link).unwrap();
        looks([false, true, true]);

        // Replaced again, as by a tool that signs the file: the count begins anew.
        fs::rename(file("signed"), &new).unwrap();
        looks([false, true, true]);
    }
}
