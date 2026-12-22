//! Turns the caller's text into the text that is synthesized.

/// Removes control characters and surplus whitespace and, if asked, replaces punctuation that makes
/// the model pause strangely by full stops.
pub fn prepare(text: &str, simplify_punctuation: bool) -> String {
    let visible: String = text
        .chars()
        .filter(|c| c.is_whitespace() || !c.is_control())
        .collect();
    let clean = visible.split_whitespace().collect::<Vec<_>>().join(" ");
    if simplify_punctuation {
        simplify(&clean)
    } else {
        clean
    }
}

/// True if there is nothing to pronounce.
pub fn is_empty(prepared: &str) -> bool {
    !prepared.chars().any(char::is_alphanumeric)
}

fn simplify(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if is_dash(c) {
            let end = i + chars[i..].iter().take_while(|c| is_dash(**c)).count();
            if separates_words(&chars, i, end) {
                add_stop(&mut out);
                out.push(' ');
                i = if chars[end] == ' ' { end + 1 } else { end };
            } else {
                out.extend(&chars[i..end]);
                i = end;
            }
            continue;
        }
        match c {
            ',' => {}
            ';' | ':' | '!' | '?' | '…' => add_stop(&mut out),
            '.' if out.ends_with('.') => {}
            // A removed comma or an added full stop can leave two spaces side by side.
            ' ' if out.ends_with(' ') || out.is_empty() => {}
            _ => out.push(c),
        }
        i += 1;
    }
    out.trim().to_owned()
}

/// Ends the sentence unless it has just ended or has not begun.
fn add_stop(out: &mut String) {
    out.truncate(out.trim_end().len());
    if !out.is_empty() && !out.ends_with('.') {
        out.push('.');
    }
}

fn is_dash(c: char) -> bool {
    matches!(c, '-' | '–' | '—' | '―')
}

/// Whether the run of dashes `chars[start..end]` stands between two words.
///
/// `—`, `–` and `--` count always, a single hyphen only between spaces, so `well-known` stays whole.
/// A `–` between digits is a range and stays, too.
fn separates_words(chars: &[char], start: usize, end: usize) -> bool {
    let (Some(before), Some(after)) = (chars[..start].last(), chars.get(end)) else {
        return false;
    };
    if *after == ' ' && end + 1 == chars.len() {
        return false;
    }
    match &chars[start..end] {
        ['-'] => *before == ' ' && *after == ' ',
        ['–'] => !(before.is_ascii_digit() && after.is_ascii_digit()),
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::{is_empty, prepare};

    #[test]
    fn cleans_whitespace_and_control_characters() {
        assert_eq!(prepare("  a\n\tb \u{7}c\u{0}  ", false), "a b c");
        assert_eq!(prepare("a, b: c", false), "a, b: c");
    }

    #[test]
    fn simplifies_punctuation() {
        for (input, expected) in [
            ("Yes, it works: now!", "Yes it works. now."),
            ("Really?! Yes…", "Really. Yes."),
            ("Wait... what?", "Wait. what."),
            (
                "one — two – three - four -- five",
                "one. two. three. four. five",
            ),
            ("one—two", "one. two"),
            (
                "well-known, 10–20 and -5 and 3.5",
                "well-known 10–20 and -5 and 3.5",
            ),
            ("Done. — Next", "Done. Next"),
            ("! Hello", "Hello"),
            ("a , b", "a b"),
            ("end —", "end —"),
            ("--- Hello ---", "--- Hello ---"),
        ] {
            assert_eq!(prepare(input, true), expected, "{input}");
        }
    }

    #[test]
    fn a_long_run_of_dashes_is_read_once() {
        let start = std::time::Instant::now();
        prepare(&format!("a {}", "-".repeat(300_000)), true);
        assert!(start.elapsed().as_secs() < 2, "{:?}", start.elapsed());
    }

    #[test]
    fn text_without_letters_or_digits_is_empty() {
        assert!(is_empty(&prepare(" ... ! \u{1} ", true)));
        assert!(is_empty(""));
        assert!(!is_empty(&prepare("ß", true)));
        assert!(!is_empty("7"));
    }
}
