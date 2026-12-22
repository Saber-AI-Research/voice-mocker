use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    f32::consts::TAU,
};
use voice_audio::{
    BlockObservation,
    effects::{EffectsConfig, LiveEffects},
};

thread_local! { static ALLOCS: Cell<Option<usize>> = const { Cell::new(None) }; }
struct Counter;
#[global_allocator]
static ALLOCATOR: Counter = Counter;
// SAFETY: delegate unchanged to System. The const thread-local counter does not allocate.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.with(|n| n.set(n.get().map(|v| v + 1)));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

const BOTH: EffectsConfig = EffectsConfig {
    denoise: true,
    natural: true,
};
fn obs() -> BlockObservation {
    BlockObservation {
        overran: false,
        steps: 4,
        inference_us: 8000,
        sola_us: 100,
    }
}
fn tone<const N: usize>(hz: f32, rate: f32) -> [f32; N] {
    std::array::from_fn(|i| 0.2 * (TAU * hz * i as f32 / rate).sin())
}

#[test]
fn four_modes_keep_decoder_cadence_and_only_touch_selected_stages() {
    let source = tone::<960>(150., 48000.);
    let wet = tone::<2626>(280., 22050.);
    for denoise in [false, true] {
        for natural in [false, true] {
            let mut chain = LiveEffects::new(EffectsConfig { denoise, natural });
            let mut calls = 0;
            for i in 1..=12 {
                let (out, stats) = chain
                    .push(&source, |input| {
                        calls += 1;
                        assert_eq!(input.len(), 960);
                        assert_eq!(input.as_ptr() == source.as_ptr(), !denoise);
                        if !denoise {
                            assert_eq!(input, source);
                        } else if i == 1 {
                            assert_eq!(&input[..480], &[0.; 480]);
                        }
                        Ok((if i < 12 { vec![] } else { wet.to_vec() }, obs()))
                    })
                    .unwrap();
                assert_eq!(stats.inference_us, 8000);
                if i < 12 {
                    assert!(out.is_empty());
                } else {
                    assert_eq!(out.len(), wet.len());
                    assert_eq!(out != wet, natural);
                }
            }
            assert_eq!(calls, 12);
            let (input, output) = chain.processing_time();
            if !denoise {
                assert!(input.is_zero());
            }
            if !natural {
                assert!(output.is_zero());
            }
        }
    }
}

#[test]
fn warmed_worker_does_not_allocate_for_effects() {
    let source = tone::<960>(200., 48000.);
    let wet = tone::<2646>(2900., 22050.);
    for config in [EffectsConfig::default(), BOTH] {
        ALLOCS.with(|n| n.set(Some(0)));
        let mut chain = LiveEffects::new(config);
        let setup = ALLOCS.with(|n| n.replace(Some(0)).unwrap());
        for _ in 0..12 {
            let out = chain.push(&source, |_| Ok((wet, obs()))).unwrap();
            std::hint::black_box(out);
        }
        let processing = ALLOCS.with(|n| n.replace(None).unwrap());
        if !config.denoise {
            assert_eq!(setup, 0);
        }
        assert_eq!(processing, 0);
    }
}

#[test]
fn denoise_suppresses_steady_noise_and_preserves_voiced_energy() {
    let mut chain = LiveEffects::new(BOTH);
    let mut rng = 7_u32;
    let mut energies = [0.; 2];
    for i in 0..100 {
        let mut frame = tone::<960>(350., 48000.);
        for sample in &mut frame {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            if i < 50 {
                *sample = 0.;
            }
            *sample += 0.04 * (2. * rng as f32 / u32::MAX as f32 - 1.);
        }
        chain
            .push(&frame, |clean| {
                if i % 50 >= 25 {
                    energies[i / 50] += clean.iter().map(|x| x * x).sum::<f32>();
                }
                Ok(([], obs()))
            })
            .unwrap();
    }
    let rms = energies.map(|v| (v / 24000_f32).sqrt());
    assert!(rms[0] < 0.01 && rms[1] > 0.04, "{rms:?}");
}

#[test]
fn natural_is_continuous_and_never_releases_old_audio_into_silence_or_a_restart() {
    let config = EffectsConfig {
        natural: true,
        ..Default::default()
    };
    let wet = tone::<5292>(1000., 22050.).map(|v| v * 8.);
    let process = |chain: &mut LiveEffects, samples: &[f32], overran| {
        chain
            .push(&[0.; 960], |_| {
                Ok((samples.to_vec(), BlockObservation { overran, ..obs() }))
            })
            .unwrap()
            .0
    };
    let mut chain = LiveEffects::new(config);
    let first = process(&mut chain, &wet[..2646], false);
    let mut joined = first.clone();
    assert!(process(&mut chain, &[], false).is_empty());
    joined.extend(process(&mut chain, &wet[2646..], false));
    assert_eq!(joined, process(&mut LiveEffects::new(config), &wet, false));
    assert!(joined.iter().all(|x| x.abs() <= 0.981));
    assert_eq!(process(&mut chain, &[0.; 2646], false), [0.; 2646]);
    assert_eq!(process(&mut chain, &wet[..2646], false), first);
    assert_eq!(process(&mut chain, &wet[..2646], true), wet[..2646]);
    assert_eq!(process(&mut chain, &wet[..2646], false), first);
}

#[test]
fn no_dry_fallback_after_invalid_samples_or_decoder_error() {
    let mut chain = LiveEffects::new(BOTH);
    for bad in [&[0.; 480][..], &[f32::NAN; 960][..]] {
        assert!(
            chain
                .push::<[f32; 0]>(bad, |_| panic!("invalid input reached decoder"))
                .is_err()
        );
    }
    assert!(
        chain
            .push(&[0.; 960], |_| Ok(([f32::INFINITY], obs())))
            .is_err()
    );
    assert!(
        chain
            .push::<[f32; 0]>(&[0.; 960], |_| anyhow::bail!("cancelled"))
            .is_err()
    );
}
