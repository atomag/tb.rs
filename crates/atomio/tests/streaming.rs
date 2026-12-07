use atomio::{
    output::{Background, Overflow, Settings, Sink},
    results::{Array, Results},
    trajectory::{Frame, Writer},
    Structure,
};
use std::{
    sync::{mpsc, Arc, Mutex},
    time::Duration,
};

struct Blocked {
    entered: mpsc::Sender<()>,
    release: mpsc::Receiver<()>,
    values: Arc<Mutex<Vec<u64>>>,
}
impl Sink<u64> for Blocked {
    fn write_batch(&mut self, items: &[u64]) -> atomio::Result<()> {
        if self.values.lock().unwrap().is_empty() {
            self.entered.send(())?;
            self.release.recv()?;
        }
        self.values.lock().unwrap().extend_from_slice(items);
        Ok(())
    }
}

#[test]
fn overflow_policies_never_block_the_producer() {
    // saturation never waits
    {
        for (policy, queue_frames, queue_bytes) in [
            (Overflow::Error, 2, 1024),
            (Overflow::Skip, 2, 1024),
            (Overflow::Error, 128, 16),
            (Overflow::Skip, 128, 16),
        ] {
            let (entered, ready) = mpsc::channel();
            let (release, gate) = mpsc::channel();
            let values = Arc::new(Mutex::new(Vec::new()));
            let output = Arc::new(
                Background::new(
                    Blocked {
                        entered,
                        release: gate,
                        values: values.clone(),
                    },
                    Settings {
                        batch_frames: 1,
                        queue_frames,
                        queue_bytes,
                        overflow: policy,
                        ..Settings::default()
                    },
                )
                .unwrap(),
            );
            output.try_submit(1, 8).unwrap();
            ready.recv_timeout(Duration::from_secs(2)).unwrap();
            output.try_submit(2, 8).unwrap();
            let (tx, rx) = mpsc::channel();
            let producer = output.clone();
            let task = std::thread::spawn(move || {
                tx.send(producer.try_submit(3, 8).map_err(|e| e.to_string()))
                    .unwrap();
            });
            let result = rx.recv_timeout(Duration::from_secs(1));
            assert!(output.try_submit_required(4, 8).is_err());
            release.send(()).unwrap();
            task.join().unwrap();
            assert!(result.is_ok(), "producer waited for the blocked file sink");
            let result = result.unwrap();
            if policy == Overflow::Error {
                assert!(result.is_err());
            } else {
                assert_eq!(result.unwrap(), false);
            }
            let mut output = Arc::try_unwrap(output).ok().unwrap();
            output.close().unwrap();
            assert_eq!(*values.lock().unwrap(), [1, 2]);
            assert!(output.statistics().peak_pending_bytes <= 16);
        }
    }
    // latest is explicit
    {
        let (entered, ready) = mpsc::channel();
        let (release, gate) = mpsc::channel();
        let values = Arc::new(Mutex::new(Vec::new()));
        let mut output = Background::new(
            Blocked {
                entered,
                release: gate,
                values: values.clone(),
            },
            Settings {
                batch_frames: 1,
                queue_frames: 2,
                queue_bytes: 24,
                overflow: Overflow::Latest,
                ..Settings::default()
            },
        )
        .unwrap();
        output.try_submit(1, 8).unwrap();
        ready.recv_timeout(Duration::from_secs(2)).unwrap();
        output.try_submit(2, 8).unwrap();
        output.try_submit(3, 16).unwrap();
        release.send(()).unwrap();
        output.close().unwrap();
        assert_eq!(*values.lock().unwrap(), [1, 3]);
        assert_eq!(output.statistics().coalesced, 1);
        assert_eq!(output.statistics().pending_bytes, 0);
        assert_eq!(output.statistics().peak_pending_bytes, 24);
    }
}

struct BlockedFailure {
    entered: mpsc::Sender<()>,
    release: mpsc::Receiver<()>,
}
impl Sink<u64> for BlockedFailure {
    fn write_batch(&mut self, _: &[u64]) -> atomio::Result<()> {
        self.entered.send(())?;
        self.release.recv()?;
        Err(std::io::Error::other("disk failure").into())
    }
}

#[test]
fn failures_are_observed_and_release_queued_memory() {
    // failed batches release queued memory
    {
        let (entered, ready) = mpsc::channel();
        let (release, gate) = mpsc::channel();
        let mut output = Background::new(
            BlockedFailure {
                entered,
                release: gate,
            },
            Settings {
                batch_frames: 1,
                queue_frames: 4,
                ..Settings::default()
            },
        )
        .unwrap();
        output.try_submit(1, 8).unwrap();
        ready.recv_timeout(Duration::from_secs(2)).unwrap();
        output.try_submit(2, 8).unwrap();
        output.try_submit(3, 8).unwrap();
        assert_eq!(output.statistics().pending_bytes, 24);
        release.send(()).unwrap();
        assert!(output.close().is_err());
        assert_eq!(output.statistics().pending_bytes, 0);
        assert_eq!(output.statistics().pending_frames, 0);
    }
    // failures are observed
    {
        let mut output = Background::new(
            Failing,
            Settings {
                batch_frames: 1,
                ..Settings::default()
            },
        )
        .unwrap();
        output.try_submit(1, 8).unwrap();
        assert!(output.flush().is_err());
        assert!(output.close().is_err());
        assert!(output.statistics().failed);
        assert_eq!(output.statistics().pending_bytes, 0);
        assert_eq!(output.statistics().pending_frames, 0);
    }
}

struct Failing;
impl Sink<u64> for Failing {
    fn write_batch(&mut self, _: &[u64]) -> atomio::Result<()> {
        Err(std::io::Error::other("disk failure").into())
    }
}

fn frame(index: u64) -> Frame {
    let mut results = Results::new();
    results.insert(
        "energy".into(),
        Array {
            shape: vec![],
            values: vec![-(index as f64)],
            method: "fixture".into(),
        },
    );
    if index % 2 == 0 {
        results.insert(
            "forces".into(),
            Array {
                shape: vec![2, 3],
                values: vec![index as f64; 6],
                method: "negative_energy_gradient".into(),
            },
        );
    }
    Frame {
        structure: Structure {
            atomic_numbers: vec![1, 1],
            positions: vec![[index as f64, 0., 0.], [1.4, 0., 0.]],
            cell: None,
            periodic: [false; 3],
            charge: 0.,
            unpaired: 0,
        },
        results,
        metadata: serde_json::json!({"label":"constant"}),
        velocities: None,
        step: index,
        time_fs: Some(index as f64 * 0.5),
    }
}

#[test]
fn multidimensional_append() {
    let path = std::env::temp_dir().join(format!("atomio-stream-{}.h5", std::process::id()));
    let mut writer = Writer::create(&path, &frame(0)).unwrap();
    writer.write(&[frame(0), frame(1)]).unwrap();
    writer.close().unwrap();
    let first_size = std::fs::metadata(&path).unwrap().len();
    let mut writer = Writer::append(&path).unwrap();
    writer.write(&[frame(2), frame(3), frame(4)]).unwrap();
    writer.close().unwrap();
    let frames = atomio::trajectory::read(&path).unwrap();
    assert_eq!(frames.len(), 5);
    for (index, got) in frames.iter().enumerate() {
        assert_eq!(got.step, index as u64);
        assert_eq!(got.structure.positions[0][0], index as f64);
        assert_eq!(got.results.contains_key("forces"), index % 2 == 0);
    }
    let file = atomio::hdf5::File::open_streaming(&path).unwrap();
    assert_eq!(
        file.dataset("trajectory/positions")
            .unwrap()
            .shape()
            .unwrap(),
        [5, 2, 3]
    );
    assert_eq!(
        file.dataset("trajectory/results/forces/values")
            .unwrap()
            .shape()
            .unwrap(),
        [3, 2, 3]
    );
    assert_eq!(
        file.dataset("trajectory/results/forces/frame_index")
            .unwrap()
            .read_u64()
            .unwrap(),
        [0, 2, 4]
    );
    assert!(std::fs::metadata(&path).unwrap().len() > first_size);
    drop(file);
    std::fs::remove_file(path).unwrap();
}
