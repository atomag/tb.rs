use super::{format_message, Message, Stage};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderMode {
    Lines,
    Terminal,
}

/// The host selects terminal control sequences. Files and notebooks use plain lines.
pub struct TextRenderer {
    mode: RenderMode,
    active: Option<String>,
    scratch: Vec<u8>,
}

impl TextRenderer {
    pub fn new(mode: RenderMode) -> Self {
        Self {
            mode,
            active: None,
            scratch: Vec::new(),
        }
    }

    pub fn set_mode(&mut self, mode: RenderMode, output: &mut Vec<u8>) {
        if mode != self.mode {
            self.finish(output);
            self.mode = mode;
        }
    }

    pub fn finish(&mut self, output: &mut Vec<u8>) {
        if self.active.take().is_some() {
            output.push(b'\n');
        }
    }

    pub fn text(&mut self, output: &mut Vec<u8>, text: &str) {
        self.finish(output);
        output.extend_from_slice(text.as_bytes());
    }

    pub fn progress(&mut self, output: &mut Vec<u8>, key: &str, text: &str, finished: bool) {
        if self.mode == RenderMode::Lines {
            self.text(output, text.trim_end_matches('\n'));
            output.push(b'\n');
            return;
        }
        if self.active.as_deref() != Some(key) {
            self.finish(output);
        }
        output.extend_from_slice(b"\r\x1b[2K");
        output.extend_from_slice(text.trim_end_matches('\n').as_bytes());
        if finished {
            output.push(b'\n');
            self.active = None;
        } else if self.active.is_none() {
            self.active = Some(key.to_owned());
        }
    }

    pub fn message(&mut self, output: &mut Vec<u8>, message: &Message) -> std::io::Result<()> {
        let mut scratch = std::mem::take(&mut self.scratch);
        scratch.clear();
        format_message(&mut scratch, message)?;
        let text = std::str::from_utf8(&scratch).expect("console formatting produces UTF-8");
        match message {
            Message::Record(record) if record.stage != Stage::Start => {
                self.progress(
                    output,
                    record.engine.label(),
                    text,
                    record.stage != Stage::Cycle,
                );
            }
            Message::Structured { stage, record, .. } => {
                self.progress(output, stage, text, record.stage != Stage::Cycle);
            }
            _ => self.text(output, text),
        }
        self.scratch = scratch;
        Ok(())
    }
}
