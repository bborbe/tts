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
        if let Some(end) = dash_between_words(&chars, i) {
            add_stop(&mut out);
            out.push(' ');
            i = end;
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

/// If a dash that separates words starts at `start`, returns the index after it and its spaces.
///
/// `—`, `–` and `--` count always, a single hyphen only between spaces, so `well-known` stays whole.
/// A `–` between digits is a range and stays, too.
fn dash_between_words(chars: &[char], start: usize) -> Option<usize> {
    let is_dash = |c: char| matches!(c, '-' | '–' | '—' | '―');
    let mut end = start;
    while end < chars.len() && is_dash(chars[end]) {
        end += 1;
    }
    let before = *chars.get(start.checked_sub(1)?)?;
    let after = *chars.get(end)?;
    let dash = &chars[start..end];
    let separates = match dash {
        [] => false,
        ['-'] => before == ' ' && after == ' ',
        ['–'] => !(before.is_ascii_digit() && after.is_ascii_digit()),
        _ => true,
    };
    let next = if after == ' ' { end + 1 } else { end };
    (separates && next < chars.len()).then_some(next)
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
        ] {
            assert_eq!(prepare(input, true), expected, "{input}");
        }
    }

    #[test]
    fn text_without_letters_or_digits_is_empty() {
        assert!(is_empty(&prepare(" ... ! \u{1} ", true)));
        assert!(is_empty(""));
        assert!(!is_empty(&prepare("ß", true)));
        assert!(!is_empty("7"));
    }
}
