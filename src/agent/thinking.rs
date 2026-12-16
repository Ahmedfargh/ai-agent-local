/// Strips complete or unterminated `<think>...</think>` reasoning blocks from final text.
pub fn strip_think(raw: &str) -> String {
    let mut out = raw.to_string();
    while let Some(s) = out.find("<think>") {
        if let Some(rel_e) = out[s + 7..].find("</think>") {
            let e = s + 7 + rel_e + 8;
            out.replace_range(s..e, "");
        } else {
            out.truncate(s);
            break;
        }
    }
    if let Some(end) = out.rfind("</think>") {
        out = out[end + 8..].to_string();
    }
    out.trim().to_string()
}

/// Chunk-safe streaming filter that hides `<think>...</think>` blocks when `stream_reasoning` is off.
#[derive(Default)]
pub struct ThinkFilter {
    buf: String,
    in_think: bool,
}

impl ThinkFilter {
    pub fn push(&mut self, chunk: &str) -> (String, bool) {
        self.buf.push_str(chunk);
        let mut out = String::new();
        let mut entered = false;

        loop {
            if self.in_think {
                if let Some(end) = self.buf.find("</think>") {
                    self.buf.drain(..end + 8);
                    self.in_think = false;
                } else {
                    let keep = 7.min(self.buf.len());
                    let drain_to = self.buf.len() - keep;
                    if drain_to > 0 {
                        let safe = self.buf.floor_char_boundary(drain_to);
                        self.buf.drain(..safe);
                    }
                    break;
                }
            } else if let Some(start) = self.buf.find("<think>") {
                out.push_str(&self.buf[..start]);
                self.buf.drain(..start + 7);
                self.in_think = true;
                entered = true;
            } else {
                let keep = partial_tag_tail_len(&self.buf, "<think>");
                let emit_end = self.buf.len() - keep;
                if emit_end > 0 {
                    out.push_str(&self.buf[..emit_end]);
                    self.buf.drain(..emit_end);
                }
                break;
            }
        }

        (out, entered)
    }

    pub fn flush(&mut self) -> String {
        if self.in_think {
            self.buf.clear();
            String::new()
        } else {
            std::mem::take(&mut self.buf)
        }
    }
}

fn partial_tag_tail_len(s: &str, tag: &str) -> usize {
    let max = (tag.len() - 1).min(s.len());
    for len in (1..=max).rev() {
        if s.ends_with(&tag[..len]) {
            return len;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_and_strips_think_blocks_cleanly() {
        assert_eq!(
            strip_think("<think>secret plan</think>\n\nFinal answer"),
            "Final answer"
        );
        assert_eq!(strip_think("<think>unterminated reasoning"), "");

        let mut f = ThinkFilter::default();
        let (v1, e1) = f.push("Hi <thi");
        let (v2, e2) = f.push("nk>internal</thi");
        let (v3, e3) = f.push("nk> there!");
        let v4 = f.flush();
        assert_eq!(format!("{v1}{v2}{v3}{v4}"), "Hi  there!");
        assert!(!e1 && e2 && !e3);
    }
}
