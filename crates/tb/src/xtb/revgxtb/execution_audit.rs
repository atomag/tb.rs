//! Test-only proof of the CPU/GPU execution boundary; no production overhead.
use std::cell::Cell;
thread_local! {static CALLS:Cell<[usize;3]>=const {Cell::new([0;3])};}
pub(super) fn record(index: usize) {
    CALLS.with(|cell| {
        let mut calls = cell.get();
        calls[index] += 1;
        cell.set(calls);
    });
}
pub(super) fn reset() {
    CALLS.with(|cell| cell.set([0; 3]));
}
pub(super) fn snapshot() -> [usize; 3] {
    CALLS.with(Cell::get)
}
