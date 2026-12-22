use super::*;

const BLOCK_US: u64 = 120_000;

fn milliseconds(us: u64) -> Option<String> {
    (us != 0).then(|| format!("{:.1}", us as f64 / 1000.))
}

fn metric(
    cx: &App,
    id: &'static str,
    label: &'static str,
    value: Option<String>,
    unit: &'static str,
    warning: bool,
) -> impl IntoElement {
    let theme = cx.theme();
    let color = if value.is_none() {
        theme.muted_foreground
    } else if warning {
        theme.red
    } else {
        theme.foreground
    };
    let value = value.unwrap_or_else(|| "—".into());
    stack()
        .id(id)
        .role(Role::Group)
        .aria_label(format!("{label} {value} {unit}"))
        .flex_1()
        .min_w(px(126.))
        .rounded_lg()
        .bg(if warning {
            theme.red.alpha(0.10)
        } else {
            theme.muted
        })
        .px_3()
        .py_2()
        .gap_1()
        .text_xs()
        .text_color(theme.muted_foreground)
        .child(label)
        .child(
            row()
                .items_baseline()
                .gap_1()
                .child(
                    div()
                        .text_color(color)
                        .text_size(px(24.))
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(value),
                )
                .child(unit),
        )
        .test_support()
}

impl Studio {
    pub(super) fn diagnostics_panel(&self, cx: &App) -> impl IntoElement + use<> {
        let theme = cx.theme();
        // The worker retains its last counters after stopping. Only a rendered
        // block from the active session makes zero queue depths/counts meaningful.
        let t = &self.telemetry;
        let blocks = t.blocks_rendered.load(Ordering::Relaxed);
        let live = self.run_state == RunState::Listening && blocks > 0;
        let (status, accent) = match self.run_state {
            RunState::Listening if live => ("监听中", theme.green),
            RunState::Preparing | RunState::Listening => ("等待读数", theme.primary),
            RunState::Muted => ("已静音", theme.muted_foreground),
            RunState::Overloaded => ("过载停机", theme.red),
            RunState::DeviceLost => ("设备断开", theme.red),
            RunState::Failed => ("运行受阻", theme.red),
            RunState::MicOff => ("未运行", theme.muted_foreground),
        };
        let latency = |id, label, us| metric(cx, id, label, milliseconds(us), "ms", us >= BLOCK_US);
        let count = |id, label, n: u64| {
            metric(
                cx,
                id,
                label,
                live.then(|| n.to_string()),
                "块",
                live && n > 0,
            )
        };
        let queue =
            |id, label, ms: u32| metric(cx, id, label, live.then(|| ms.to_string()), "ms", false);
        let steps = t.active_steps.load(Ordering::Relaxed);
        let first = milliseconds(t.first_queued_us.load(Ordering::Relaxed)).filter(|_| live);
        let timing = |label: &str, value: Option<String>| {
            value.map_or_else(|| format!("{label} —"), |ms| format!("{label} {ms} ms"))
        };
        card(cx)
            .id("diagnostics-panel")
            .child(
                row().justify_between().child(
                    div().text_base().font_weight(FontWeight::SEMIBOLD).child("实时指标"),
                ).child(
                    div().rounded_full().px_2().py_1().text_xs()
                        .bg(accent.alpha(0.14)).text_color(theme.foreground).child(status),
                ),
            )
            .child(
                row().justify_between().text_xs()
                    .child(div().font_weight(FontWeight::SEMIBOLD).child("推理性能"))
                    .child(div().text_color(theme.muted_foreground).child("单块预算 120 ms · P95 取最近 32 块以内")),
            )
            .child(
                row().items_stretch()
                    .child(latency("metric-last", "最近推理", if live { t.last_infer_us.load(Ordering::Relaxed) } else { 0 }))
                    .child(latency("metric-p95", "推理 P95", if live { t.p95_infer_us.load(Ordering::Relaxed) } else { 0 }))
                    .child(metric(cx, "metric-steps", "当前步数", (live && steps > 0).then(|| steps.to_string()), "步", false))
                    .child(metric(cx, "metric-blocks", "已渲染", live.then(|| blocks.to_string()), "块", false)),
            )
            .child(div().text_xs().font_weight(FontWeight::SEMIBOLD).child("队列与稳定性"))
            .child(
                row().items_stretch()
                    .child(queue("metric-input", "输入待处理", t.input_queue_ms.load(Ordering::Relaxed)))
                    .child(queue("metric-output", "输出待播", t.output_queue_ms.load(Ordering::Relaxed)))
                    .child(count("metric-overruns", "超期静音", t.overrun_blocks.load(Ordering::Relaxed)))
                    .child(count("metric-dropped", "防积压丢块", t.dropped_blocks.load(Ordering::Relaxed))),
            )
            .child(
                stack().pt_3().border_t_1().border_color(theme.border)
                    .text_xs().text_color(theme.muted_foreground)
                    .child(row().child(div().text_color(theme.foreground).font_weight(FontWeight::SEMIBOLD).child("技术诊断")).child(self.driver.backend_summary()))
                    .child(row().gap_4()
                        .child(timing("首块入队", first))
                        .child(timing("最近模型准备", self.last_prepare_ms.map(|v| v.to_string())))
                        .child(timing("最近管线预热", self.last_warmup_ms.map(|v| v.to_string()))))
                    .child("前瞻 60 ms · 首块需 240 ms 输入 · 仅限耳机监听，未开放会议虚拟麦路由")
                    .when(cfg!(target_os = "windows"), |details| details.child(
                        "Windows CUDA 的 88 项同机张量对照仅覆盖标准 10 步。跨显卡输出存在混精累积差异，各档音质尚待真人听评确认。",
                    )),
            )
            .test_support()
    }
}
