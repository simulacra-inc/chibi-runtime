//! A text without its fillers, as infer.py's without_fillers takes them out: the tokens that write one, and those that the
//! model spells in ordinary characters. A spelled one goes only where a filler's token could stand, and so ends in its own
//! 、: あの before a noun stays.

/// Where a filler token was, until the spelled ones are out.
const DROPPED: char = '\0';

/// The text of `shown`, what each token writes. A spelled filler goes at the start, and after a filler token, one of
/// `before` or another spelled one that goes.
pub fn without_fillers<'t>(shown: impl Iterator<Item = &'t str>, fillers: &[String], before: &str) -> String {
    let mut text = String::new();
    for s in shown {
        if fillers.iter().any(|f| f == s) { text.push(DROPPED) } else { text.push_str(s) }
    }
    let (mut out, mut rest, mut could) = (String::with_capacity(text.len()), text.as_str(), true);
    while let Some(c) = rest.chars().next() {
        let filler = fillers.iter().filter(|f| could && rest.starts_with(f.as_str())).map(String::len).max();
        if let Some(length) = filler {
            rest = &rest[length..];
            continue;
        }
        if c != DROPPED {
            out.push(c);
        }
        rest = &rest[c.len_utf8()..];
        could = c == DROPPED || before.contains(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const BEFORE: &str = "、。？！";

    fn fillers() -> [String; 3] {
        ["えー、", "あの、", "あのー、"].map(String::from)
    }

    #[test]
    fn a_spelled_filler_is_left_out_only_where_its_token_could_stand() {
        for (text, left) in [("あの、あのー、今日は、えー、晴れ。えー、", "今日は、晴れ。"), ("あの、本を読んだ", "本を読んだ"),
                             ("その本の、あの店で", "その本の、あの店で"), ("見たあの、店", "見たあの、店"), ("えー", "えー"), ("", "")] {
            // One character a token, so that no token writes a filler.
            assert_eq!(without_fillers(text.split_inclusive(|_| true), &fillers(), BEFORE), left);
        }
    }

    #[test]
    fn a_spelled_filler_is_left_out_after_a_filler_token() {
        for (shown, left) in [(&["今", "日", "は", "えー、", "え", "ー", "、", "晴", "れ"][..], "今日は晴れ"),
                              (&["は", "えー、", "あ", "の", "、", "えー、", "え", "ー", "、", "晴"], "は晴"),
                              (&["え", "ー", "あの、", "、", "晴"], "えー、晴"), (&["資", "料", "は", "え", "ー", "、"], "資料はえー、")] {
            assert_eq!(without_fillers(shown.iter().copied(), &fillers(), BEFORE), left);
        }
    }
}
