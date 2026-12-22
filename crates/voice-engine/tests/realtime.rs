//! Counts only the measured worker thread. ORT CPU is not a realtime backend.
use anyhow::Result;
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    sync::{
        Arc,
        atomic::{AtomicU8, Ordering},
    },
    time::Duration,
};
use voice_core::Stop;
use voice_dsp::CROP;
use voice_engine::{BlockInput, BlockStats, Budget, Caps, Decoder, FRAME, Profile, Session};

thread_local! {static COUNT:Cell<Option<usize>>=const {Cell::new(None)};}
struct Counter;
#[global_allocator]
static ALLOCATOR: Counter = Counter;
// SAFETY: all allocations and frees are forwarded unchanged to System. The
// thread-local Cell is const-initialized and performs no allocation itself.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNT.with(|n| n.set(n.get().map(|v| v + 1)));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}
struct Delayed(Arc<AtomicU8>);
impl Decoder for Delayed {
    fn caps(&self) -> Caps {
        Caps {
            provider: "fake",
            profile: Profile::P120_60,
            realtime: true,
            adaptive_steps: true,
        }
    }
    fn reset(&mut self) {}
    fn block(
        &mut self,
        input: BlockInput<'_>,
        budget: Budget,
        out: &mut [f32; CROP],
    ) -> Result<BlockStats> {
        self.0.store(budget.steps, Ordering::Relaxed);
        if budget.deadline.is_some() && input.index < 3 {
            std::thread::sleep(Duration::from_millis(if input.index == 0 {
                130
            } else {
                80
            }));
        }
        out.fill(0.5);
        Ok(BlockStats {
            stage_us: Some([1, 2, 3, 4]),
        })
    }
}
#[test]
fn allocation_free_push_and_hysteresis() {
    let steps = Arc::new(AtomicU8::new(0));
    let mut s = Session::prepare(Delayed(steps.clone()), Stop::default());
    s.start_live(true).unwrap();
    let mut seen = [0; 28];
    let mut blocks = 0;
    COUNT.with(|n| n.set(Some(0)));
    for _ in 0..(12 + 27 * 6) {
        let y = s.push(&[0.125; FRAME]).unwrap();
        if !y.is_empty() {
            if blocks == 0 {
                assert!(y.iter().all(|&x| x == 0.));
            }
            seen[blocks] = steps.load(Ordering::Relaxed);
            blocks += 1;
        }
    }
    let allocations = COUNT.with(|n| n.replace(None).unwrap());
    assert_eq!(allocations, 0);
    assert_eq!(blocks, 28);
    assert_eq!(&seen[..3], &[10, 8, 6]);
    assert_eq!(&seen[3..11], &[4; 8]);
    assert_eq!(&seen[11..19], &[6; 8]);
    assert_eq!(&seen[19..27], &[8; 8]);
    assert_eq!(seen[27], 10);
    let schedule = s.schedule().unwrap();
    assert_eq!(schedule.downgrades, 3);
    assert!(schedule.overruns >= 1);
}
