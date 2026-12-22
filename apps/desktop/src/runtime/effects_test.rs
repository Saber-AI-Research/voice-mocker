//! Real worker, scheduler, input decimator, SOLA and effect stages. Only the
//! voice decoder and devices are synthetic. No microphone or voice library.
use super::*;
use voice_dsp::CROP;
use voice_engine::{BlockInput, BlockStats, Budget, Caps, Profile};

struct ToneDecoder;

impl Decoder for ToneDecoder {
    fn caps(&self) -> Caps {
        Caps {
            provider: "synthetic-tone",
            profile: Profile::P120_60,
            adaptive_steps: false,
            realtime: true,
        }
    }

    fn block(
        &mut self,
        input: BlockInput<'_>,
        budget: Budget,
        out: &mut [f32; CROP],
    ) -> Result<BlockStats> {
        if budget.deadline.is_some() {
            ensure!(
                input.history.iter().any(|x| x.abs() > 1e-5),
                "missing live signal"
            );
        }
        for (i, sample) in out.iter_mut().enumerate() {
            *sample = 0.2 * (i as f32 * std::f32::consts::TAU * 400. / 22050.).sin();
        }
        Ok(BlockStats::default())
    }

    fn reset(&mut self) {}
}

#[test]
fn joint_stream_keeps_cadence_after_resume() -> Result<()> {
    run_stream(&[48000, 44100], 1)
}

#[test]
#[ignore = "60-second synthetic wall-clock run"]
fn joint_stream_one_minute() -> Result<()> {
    run_stream(&[48000], 60)
}

fn run_stream(rates: &[u32], seconds: usize) -> Result<()> {
    let mut session = TypedSession {
        inner: Session::prepare(ToneDecoder, Stop::default()),
        provider: "synthetic-tone",
        _permit: None,
    };
    session.inner.start_live(false)?;
    for &rate in rates {
        let stop = Stop::default();
        session.reset_for_resume(stop.clone(), RealtimeTier::Standard10)?;
        let input = generate_synthetic_harmonics(rate as usize * seconds, rate, 175.);
        let mut effects = LiveEffects::new(EffectsConfig {
            denoise: true,
            natural: true,
        });
        let (reason, report) =
            simulate_realtime_stream(&input, rate, rate, false, stop, Arc::default(), |frame| {
                effects.push(frame, |filtered| session.push_block(filtered))
            })?;
        session.cancel();
        let original = report.estimated_steady_e2e_ms.unwrap();
        let report = effects.finish(report);
        assert_eq!(report.estimated_steady_e2e_ms, Some(original + 10.));
        assert_eq!(reason, LiveStopReason::InputCompleted);
        let expected = seconds * 1000 / 120 - 1;
        assert_eq!(report.blocks_rendered, expected);
        assert_eq!(report.overrun_blocks, 0);
        assert_eq!(report.dropped_blocks, 0);
        assert!(report.first_output_before_input_end);
        let wet = report.total_output_samples - report.silent_output_samples;
        let expected_samples = expected as u64 * 120 * u64::from(rate) / 1000;
        assert!(wet.abs_diff(expected_samples) <= expected_samples / 50);
        let (denoise, natural) = effects.processing_time();
        assert!(!denoise.is_zero() && !natural.is_zero());
        println!(
            "rate={rate} seconds={seconds} wet_samples={wet} blocks={} first_non_silent_us={:?} underrun_frames={} drops={} overrun={} denoise={denoise:?} natural={natural:?}",
            report.blocks_rendered,
            report.first_non_silent_play_us,
            report.underrun_frames,
            report.dropped_blocks,
            report.overrun_blocks
        );
        if seconds == 60 {
            assert_eq!(report.underrun_frames, 0);
        }
    }
    Ok(())
}
