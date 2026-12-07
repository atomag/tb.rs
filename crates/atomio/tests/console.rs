use atomio::console::{Console, HostSink};
use atomio::console::{Engine, Message, Record, RenderMode, Stage, TextRenderer};
use std::sync::{Arc, Mutex};

#[test]
fn text_renderer_replaces_or_preserves_progress_by_mode() {
    // terminal replaces progress
    {
        let mut renderer = TextRenderer::new(RenderMode::Terminal);
        let mut bytes = Vec::new();
        for step in 1..=3 {
            renderer
                .message(
                    &mut bytes,
                    &Message::Record(Record::new(Engine::Qc, Stage::Cycle, step)),
                )
                .unwrap();
        }
        renderer
            .message(
                &mut bytes,
                &Message::Record(Record::new(Engine::Qc, Stage::Finish, 3)),
            )
            .unwrap();
        let text = String::from_utf8(bytes).unwrap();
        assert_eq!(text.matches("\r\x1b[2K").count(), 4);
        assert_eq!(text.matches('\n').count(), 1);
        assert!(text.ends_with("QC finish step=3\n"));
    }
    // lines preserve history
    {
        let mut renderer = TextRenderer::new(RenderMode::Lines);
        let mut bytes = Vec::new();
        for step in 1..=3 {
            renderer
                .message(
                    &mut bytes,
                    &Message::Record(Record::new(Engine::Qc, Stage::Cycle, step)),
                )
                .unwrap();
        }
        assert_eq!(
            String::from_utf8(bytes).unwrap(),
            "QC cycle step=1\nQC cycle step=2\nQC cycle step=3\n"
        );
    }
    // text preserves progress
    {
        let mut renderer = TextRenderer::new(RenderMode::Terminal);
        let mut bytes = Vec::new();
        renderer.progress(&mut bytes, "scf", "SCF 1", false);
        renderer.text(&mut bytes, "A warning\n");
        renderer.progress(&mut bytes, "scf", "SCF 2", false);
        renderer.progress(&mut bytes, "grid", "Grid 1", false);
        renderer.finish(&mut bytes);
        assert_eq!(
            String::from_utf8(bytes).unwrap(),
            "\r\x1b[2KSCF 1\nA warning\n\r\x1b[2KSCF 2\n\r\x1b[2KGrid 1\n"
        );
    }
    // redirect finishes terminal
    {
        let mut renderer = TextRenderer::new(RenderMode::Terminal);
        let mut bytes = Vec::new();
        renderer.progress(&mut bytes, "scf", "SCF 1", false);
        renderer.set_mode(RenderMode::Lines, &mut bytes);
        bytes.clear();
        renderer.progress(&mut bytes, "scf", "SCF 2", false);
        renderer.finish(&mut bytes);
        assert_eq!(bytes, b"SCF 2\n");
    }
}

#[test]
fn host_sink_writes_synchronously_and_recovers_after_failure() {
    // host writes synchronously
    {
        struct Capture(Arc<Mutex<Vec<u64>>>);
        impl HostSink for Capture {
            fn write_batch(&self, messages: &[Message]) -> atomio::Result<()> {
                for message in messages {
                    if let Message::Record(record) = message {
                        self.0.lock().unwrap().push(record.step);
                    }
                }
                Ok(())
            }
        }
        let steps = Arc::new(Mutex::new(Vec::new()));
        let console = Console::with_host_sink(Capture(steps.clone()));
        for step in 1..=3 {
            console
                .record(Record::new(Engine::Qc, Stage::Cycle, step))
                .unwrap();
            assert_eq!(steps.lock().unwrap().last(), Some(&step));
        }
        assert_eq!(console.statistics().written, 3);
        assert_eq!(console.statistics().pending_frames, 0);
    }
    // host recovers after a failed write
    {
        struct FailOnce(std::sync::atomic::AtomicBool);
        impl HostSink for FailOnce {
            fn write_batch(&self, _: &[Message]) -> atomio::Result<()> {
                if self.0.swap(false, std::sync::atomic::Ordering::Relaxed) {
                    return Err(std::io::Error::other("stream is closed").into());
                }
                Ok(())
            }
        }
        let console = Console::with_host_sink(FailOnce(std::sync::atomic::AtomicBool::new(true)));
        assert!(console.send(Message::Text("Old cell\n".into())).is_err());
        assert!(console.flush().is_err());
        assert!(console.statistics().failed);
        console.send(Message::Text("New cell\n".into())).unwrap();
        console.flush().unwrap();
        assert!(!console.statistics().failed);
        assert_eq!(console.statistics().written, 1);
    }
}
