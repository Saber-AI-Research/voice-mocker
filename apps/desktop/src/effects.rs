use super::*;
use voice_audio::effects::EffectsConfig;

#[derive(Clone, Copy)]
pub(super) enum EffectAction {
    Denoise,
    Natural,
    Reset,
}

impl Studio {
    fn effects_locked(&self) -> bool {
        matches!(self.run_state, RunState::Preparing | RunState::Listening)
    }

    pub(super) fn change_effects(&mut self, action: EffectAction) -> Result<()> {
        ensure!(!self.effects_locked(), "请先静音或停止变声再调整音效");
        match action {
            EffectAction::Denoise => self.effects.denoise = !self.effects.denoise,
            EffectAction::Natural => self.effects.natural = !self.effects.natural,
            EffectAction::Reset => self.effects = EffectsConfig::default(),
        }
        Ok(())
    }

    pub(super) fn effect_controls(&self, cx: &Context<Self>) -> Div {
        let locked = self.effects_locked();
        let toggle = |id, label: &str, on, action| {
            let button = Self::button(
                cx,
                id,
                format!("{label} · {}", if on { "开" } else { "关" }),
                Command::Effect(action),
            )
            .small()
            .disabled(locked);
            if on { button.primary() } else { button }
        };
        stack()
            .child(
                row()
                    .child(div().text_xs().child("实时音效"))
                    .child(toggle(
                        "effect-denoise",
                        "输入降噪",
                        self.effects.denoise,
                        EffectAction::Denoise,
                    ))
                    .child(toggle(
                        "effect-natural",
                        "自然美声",
                        self.effects.natural,
                        EffectAction::Natural,
                    ))
                    .child(
                        Self::button(
                            cx,
                            "effect-reset",
                            "恢复试听基线",
                            Command::Effect(EffectAction::Reset),
                        )
                        .small()
                        .ghost()
                        .disabled(locked || self.effects == EffectsConfig::default()),
                    ),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(cx.theme().muted_foreground)
                    .child(if locked {
                        "静音或停止后可调整音效，恢复监听时生效。"
                    } else {
                        "降噪增加约 10 ms，可能削弱轻声。美声轻调音色和响度。重启应用后均关闭。"
                    }),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::{EffectAction, EffectsConfig, RunState, Settings, Studio, SystemAudioDriver};
    use gpui_kit::{AppContext, TestAppContext, base::Root, px, size, test::TestWindowExt};
    use std::sync::Arc;

    #[gpui_kit::test]
    fn effects_are_opt_in_and_locked_during_capture(cx: &mut TestAppContext) {
        let tmp = tempfile::tempdir().unwrap();
        let settings = Settings {
            library: Some(tmp.path().join("private")),
            ..Default::default()
        };
        cx.update(gpui_kit::init);
        let mut view = None;
        let window = cx.open_window(size(px(840.), px(1100.)), |win, cx| {
            let studio = cx.new(|cx| {
                Studio::with_driver(
                    settings.clone(),
                    Arc::new(SystemAudioDriver::new(settings.engine_config())),
                    false,
                    win,
                    cx,
                )
            });
            view = Some(studio.clone());
            Root::new(studio, win, cx)
        });
        let view = view.unwrap();
        cx.update_window(window.into(), |_, win, cx| {
            assert_eq!(view.read(cx).effects, EffectsConfig::default());
            for (id, denoise, natural) in [
                ("toggle-settings", false, false),
                ("effect-denoise", true, false),
                ("effect-natural", true, true),
                ("effect-denoise", false, true),
                ("effect-reset", false, false),
            ] {
                win.render_frame(cx);
                win.click(id, cx);
                assert_eq!(view.read(cx).effects, EffectsConfig { denoise, natural });
            }
            view.update(cx, |s, _| {
                for state in [RunState::Preparing, RunState::Listening] {
                    s.run_state = state;
                    assert!(s.change_effects(EffectAction::Natural).is_err());
                    assert_eq!(s.effects, EffectsConfig::default());
                }
                s.run_state = RunState::Muted;
                s.change_effects(EffectAction::Natural).unwrap();
                assert!(s.effects.natural);
                assert_eq!(s.run_state, RunState::Muted);
                assert!(s.active_stop.is_none());
            });
        })
        .unwrap();
    }
}
