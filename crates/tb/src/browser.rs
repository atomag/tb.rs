//! Browser scheduling boundary for the synchronous chemistry driver.
//!
//! The host must bind `tb_browser.yield_now` with WebAssembly promise integration
//! and enter calculations with `WebAssembly.promising`. Only pending adapter or
//! GPU completion work suspends; numerical state remains owned by Rust.
use std::future::Future;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};

#[link(wasm_import_module = "tb_browser")]
unsafe extern "C" {
    fn yield_now();
}

pub(crate) fn yield_pending() {
    unsafe { yield_now() }
}

pub(crate) fn block_on<F: Future>(future: F) -> F::Output {
    struct BrowserWake;
    impl Wake for BrowserWake {
        fn wake(self: Arc<Self>) {}
    }
    let waker = Waker::from(Arc::new(BrowserWake));
    let mut context = Context::from_waker(&waker);
    let mut future = std::pin::pin!(future);
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(result) => return result,
            Poll::Pending => yield_pending(),
        }
    }
}
