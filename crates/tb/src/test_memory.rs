//! Opt-in allocation-request accounting on the calling test thread.
//! Device allocations and allocator/driver residency are measured separately.
use std::cell::Cell;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Stats {
    pub allocated: usize,
    pub live_delta: isize,
    pub peak_delta: usize,
    pub plane_bytes: usize,
    pub plane_allocations: [usize; 32],
}

thread_local! {
    static ACTIVE: Cell<Option<Stats>> = const { Cell::new(None) };
}

pub(crate) fn allocation(bytes: usize) {
    let _ = ACTIVE.try_with(|slot| {
        if let Some(mut stats) = slot.get() {
            stats.allocated += bytes;
            stats.live_delta += bytes as isize;
            stats.peak_delta = stats.peak_delta.max(stats.live_delta.max(0) as usize);
            if stats.plane_bytes > 0 && bytes % stats.plane_bytes == 0 {
                let planes = bytes / stats.plane_bytes;
                if planes < stats.plane_allocations.len() {
                    stats.plane_allocations[planes] += 1;
                }
            }
            slot.set(Some(stats));
        }
    });
}

pub(crate) fn deallocation(bytes: usize) {
    let _ = ACTIVE.try_with(|slot| {
        if let Some(mut stats) = slot.get() {
            stats.live_delta -= bytes as isize;
            slot.set(Some(stats));
        }
    });
}

pub(crate) fn measure<R>(plane_bytes: usize, f: impl FnOnce() -> R) -> (Stats, R) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            ACTIVE.with(|slot| slot.set(None));
        }
    }
    ACTIVE.with(|slot| {
        assert!(slot.get().is_none(), "nested allocation measurement");
        slot.set(Some(Stats {
            plane_bytes,
            ..Stats::default()
        }));
    });
    let reset = Reset;
    let result = f();
    let stats = ACTIVE.with(|slot| slot.get().unwrap());
    drop(reset);
    (stats, result)
}

pub(crate) fn dimension() -> usize {
    std::env::var("TB_MEMORY_N").map_or(1024, |value| value.parse().expect("TB_MEMORY_N"))
}
