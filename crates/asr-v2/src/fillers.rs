//! A text without the fillers that the model spells in ordinary characters, as infer.py's without_fillers takes them out.
//! Only one that stands where a filler's token could, and so ends in its own 、, is a filler: あの before a noun stays.

/// What a filler's token can follow, besides nothing.
const BEFORE: [char; 4] = ['、', '。', '？', '！'];

pub fn without_spelled(text: &str, fillers: &[String]) -> String {
    let (mut out, mut rest, mut could) = (String::with_capacity(text.len()), text, true);
    while let Some(c) = rest.chars().next() {
        let filler = fillers.iter().filter(|f| could && rest.starts_with(f.as_str())).map(String::len).max();
        if let Some(length) = filler {
            rest = &rest[length..];
            continue;
        }
        out.push(c);
        rest = &rest[c.len_utf8()..];
        could = BEFORE.contains(&c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_spelled_filler_is_left_out_only_where_its_token_could_stand() {
        let fillers = ["えー、", "あの、", "あのー、"].map(String::from);
        for (text, left) in [("あの、あのー、今日は、えー、晴れ。えー、", "今日は、晴れ。"), ("あの、本を読んだ", "本を読んだ"),
                             ("その本の、あの店で", "その本の、あの店で"), ("見たあの、店", "見たあの、店"), ("えー", "えー"), ("", "")] {
            assert_eq!(without_spelled(text, &fillers), left);
        }
    }
}
