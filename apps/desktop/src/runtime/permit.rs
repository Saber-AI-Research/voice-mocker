//! A cancelled GPU preparation or stream can outlive its UI ticket. Keep the
//! permit through decoder destruction, including a muted, parked session.
use anyhow::{Result, ensure};
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};
use voice_core::Stop;

static BUSY: AtomicBool = AtomicBool::new(false);

pub(super) struct ModelPermit(());
impl ModelPermit {
    pub(super) fn acquire(stop: &Stop) -> Result<Self> {
        let start = Instant::now();
        loop {
            ensure!(!stop.cancelled(), "已取消模型准备");
            if BUSY
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                return Ok(Self(()));
            }
            ensure!(
                start.elapsed() < Duration::from_secs(10),
                "上一会话仍在释放模型，请稍后重试"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}
impl Drop for ModelPermit {
    fn drop(&mut self) {
        BUSY.store(false, Ordering::Release);
    }
}

#[test]
fn pending_model_prepare_cancels_without_releasing_active_model() {
    let active = ModelPermit::acquire(&Stop::default()).unwrap();
    let stop = Stop::default();
    let cancel = stop.clone();
    let pending = std::thread::spawn(move || ModelPermit::acquire(&stop));
    std::thread::sleep(Duration::from_millis(25));
    cancel.cancel();
    assert!(pending.join().unwrap().is_err());
    assert!(BUSY.load(Ordering::Acquire));
    drop(active);
    assert!(ModelPermit::acquire(&Stop::default()).is_ok());
}
