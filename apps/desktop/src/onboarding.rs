use super::*;
use std::fs;

#[derive(Default, serde::Deserialize, serde::Serialize)]
#[serde(default)]
pub(super) struct Preferences {
    hide_headphone_tip: bool,
    usage_notice_seen: bool,
    tier: Option<CliTier>,
    pub(super) developer_mode: bool,
}

impl Preferences {
    pub(super) fn load(settings: &Settings) -> Self {
        settings
            .vault()
            .ok()
            .and_then(|dir| fs::read(dir.join("preferences.json")).ok())
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default()
    }

    fn save(&self, settings: &Settings) -> Result<()> {
        let dir = settings.vault()?;
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.recursive(true).create(&dir)?;
        ensure!(dir.symlink_metadata()?.is_dir(), "设置目录不可用");
        let file = tempfile::NamedTempFile::new_in(&dir)?;
        serde_json::to_writer(file.as_file(), self)?;
        file.persist(dir.join("preferences.json"))?;
        Ok(())
    }

    pub(super) fn selected_tier(&self, tiers: &[RealtimeTier]) -> Option<RealtimeTier> {
        self.tier
            .map(RealtimeTier::from)
            .filter(|t| tiers.contains(t))
            .or_else(|| {
                tiers
                    .iter()
                    .copied()
                    .find(|t| *t == RealtimeTier::LowLatency4)
            })
            .or_else(|| tiers.first().copied())
    }
}

/// Names arrive in system-default order. Never choose a virtual or ambiguous route.
pub(super) fn default_device(names: &[String], input: bool) -> Option<usize> {
    names
        .iter()
        .enumerate()
        .filter(|(_, name)| {
            !name.is_empty()
                && !is_virtual_device(name)
                && names.iter().filter(|n| n == name).count() == 1
        })
        .min_by_key(|(_, name)| !input && has_speaker_echo_risk(name))
        .map(|(i, _)| i)
}

const WELCOME_SECONDS: u64 = 10;

impl Studio {
    // Use GPUI's monotonic clock so delayed frames do not extend the deadline.
    fn start_welcome(&mut self, cx: &mut Context<Self>) {
        let clock = cx.background_executor().clone();
        let deadline = clock.now() + Duration::from_secs(WELCOME_SECONDS);
        self.welcome_seconds = WELCOME_SECONDS;
        self.welcome = Some(cx.spawn(async move |this, cx| {
            loop {
                let left = deadline.saturating_duration_since(clock.now());
                let seconds = left.as_secs() + u64::from(left.subsec_nanos() != 0);
                if this
                    .update(cx, |s, cx| {
                        s.welcome_seconds = seconds;
                        if seconds == 0 {
                            s.close_welcome(cx);
                        }
                        cx.notify();
                    })
                    .is_err()
                    || seconds == 0
                {
                    break;
                }
                clock.timer(left - Duration::from_secs(seconds - 1)).await;
            }
        }));
    }

    pub(super) fn usage_card(&self, welcome: bool, cx: &Context<Self>) -> Div {
        let line = |symbol: &'static str, text: &'static str| {
            div()
                .flex()
                .gap_3()
                .child(icon(symbol).size(px(18.)).text_color(cx.theme().primary))
                .child(
                    div()
                        .min_w_0()
                        .flex_1()
                        .whitespace_normal()
                        .text_sm()
                        .child(text),
                )
        };
        let mut panel = card(cx).p_5().gap_3()
            .child(row().gap_3().child(brand(32.)).child(
                div().text_base().font_weight(FontWeight::SEMIBOLD).child("音频授权与法律声明")
            ))
            .child(line("mic", "请使用自己的录音和声音。使用他人素材前，须获得\n声音本人和录音权利人的许可，并遵守授权范围。"))
            .child(line("scale", "禁止冒充他人、诈骗或侵犯隐私。发布变声内容时，\n请遵守当地法律和平台规则，按要求标明合成音频。"))
            .child(line("shield-check", "音频在本机处理。保存的音色含 5 秒参考音，可随时删除。\n选择「仅本次使用」不会将音色写入音色库。"));
        if welcome {
            if !self.preferences.hide_headphone_tip {
                panel = panel.child(line("headphones", "建议佩戴耳机并调低音量，避免外放啸叫。"));
            }
            panel = panel.child(
                row()
                    .pt_2()
                    .justify_between()
                    .child(
                        div()
                            .text_xs()
                            .text_color(cx.theme().muted_foreground)
                            .id("welcome-countdown")
                            .child(format!(
                                "{} 秒后自动关闭 · 可在音频设置中重读",
                                self.welcome_seconds
                            ))
                            .test_support(),
                    )
                    .child(
                        Self::button(cx, "close-welcome", "不再提醒", Command::CloseWelcome)
                            .primary(),
                    ),
            );
        }
        panel
    }

    pub(super) fn close_welcome(&mut self, cx: &mut Context<Self>) {
        if self.welcome.take().is_none() {
            return;
        }
        self.welcome_seconds = 0;
        self.preferences.usage_notice_seen = true;
        if let Err(err) = self.preferences.save(&self.settings) {
            self.set_notice(cx, format!("未能保存首次使用设置。{err}"), true);
        }
    }

    pub(super) fn remember_tier(&mut self, tier: RealtimeTier, cx: &mut Context<Self>) {
        self.preferences.tier = CliTier::value_variants()
            .iter()
            .copied()
            .find(|t| RealtimeTier::from(*t) == tier);
        if let Err(err) = self.preferences.save(&self.settings) {
            self.set_notice(cx, format!("已切换档位，但无法保存设置。{err}"), true);
        }
    }

    pub(super) fn set_developer_mode(&mut self, enabled: bool, cx: &mut Context<Self>) {
        self.preferences.developer_mode = enabled;
        if let Err(err) = self.preferences.save(&self.settings) {
            self.set_notice(cx, format!("开发者模式已切换，但无法保存设置。{err}"), true);
        }
        cx.notify();
    }

    /// Permission and device enumeration are independent of the live session. A late
    /// permission response can refresh the UI, but can never start audio capture.
    pub(super) fn setup_audio(&mut self, first: bool, window: &mut Window, cx: &mut Context<Self>) {
        if self.permission_wait.is_some() {
            return;
        }
        let status = self.driver.mic_permission();
        if matches!(status, Ok(MicPermission::NotDetermined)) {
            let stop = Stop::default();
            self.permission_wait = Some(stop.clone());
            let driver = self.driver.clone();
            let request = spawn_os_worker("vm-permission", cx, move || {
                driver.request_mic_permission(stop)
            });
            cx.spawn_in(window, async move |this, cx| {
                let result = request.await;
                let _ = this.update_in(cx, |s, _, cx| {
                    s.permission_wait = None;
                    s.finish_setup(result, first, cx);
                });
            })
            .detach();
        } else {
            self.finish_setup(status, first, cx);
        }
    }

    fn finish_setup(&mut self, status: Result<MicPermission>, first: bool, cx: &mut Context<Self>) {
        self.permission_hint = match status {
            Ok(MicPermission::Authorized) => None,
            Ok(status) => Some(status.recovery_guidance().to_owned()),
            Err(error) => Some(format!("无法检查麦克风权限。{error}")),
        };
        self.scan_devices_bg(!first, cx);
        if first && !self.preferences.usage_notice_seen {
            self.start_welcome(cx);
        }
        cx.notify();
    }
}
