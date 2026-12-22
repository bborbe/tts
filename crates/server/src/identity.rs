//! Which version is running, and the web page that shows it.

use std::fmt;

use serde::Serialize;

const PAGE: &str = include_str!("../../../web/index.html");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Identity<'a> {
    pub version: &'a str,
    pub commit: &'a str,
    pub committed: &'a str,
}

/// This program, as `build.rs` found it.
pub const CURRENT: Identity<'static> = Identity {
    version: env!("CARGO_PKG_VERSION"),
    commit: env!("TTS_COMMIT"),
    committed: env!("TTS_COMMITTED"),
};

impl fmt::Display for Identity<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            version,
            commit,
            committed,
        } = self;
        write!(f, "tts {version} (commit {commit}, committed {committed})")
    }
}

impl Identity<'_> {
    /// The web page with the values filled in.
    pub fn page(&self) -> String {
        PAGE.replace("{{version}}", &escape(self.version))
            .replace("{{commit}}", &escape(self.commit))
            .replace("{{committed}}", &escape(self.committed))
    }
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

#[cfg(test)]
mod tests {
    use super::Identity;

    #[test]
    fn the_page_shows_escaped_values() {
        let page = Identity {
            version: "1.2.3",
            commit: "<b>&\"'",
            committed: "2026-12-22T05:01:19Z",
        }
        .page();
        let row = "version <span class=\"bi-value\">1.2.3</span> · \
                   commit <span class=\"bi-value\">&lt;b&gt;&amp;&quot;&#39;</span> · \
                   committed <span class=\"bi-value\">2026-12-22T05:01:19Z</span>";
        assert!(page.contains(row));
        assert!(!page.contains("{{"));
    }
}
