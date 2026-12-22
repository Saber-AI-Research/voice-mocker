//! Product state shared by the native desktop and CLI. No built-in voices.
mod vault;
mod wav;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};
use vault::Vault;
pub use wav::{Clip, Recording, write_output};

/// Optional, encrypted alongside the selected clip. No plaintext sidecars.
#[derive(Serialize, Deserialize, zeroize::ZeroizeOnDrop)]
pub struct FeatureCache {
    pub binding: [u8; 32],
    pub digest: [u8; 32],
    pub data: Vec<u8>,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Voice {
    id: u64,
    name: String,
    monitor: u8,
    meeting: u8,
    clip: Arc<Clip>,
    #[serde(skip)]
    temporary: bool,
    #[serde(skip)]
    features: Option<Arc<FeatureCache>>,
}
impl Voice {
    pub fn id(&self) -> u64 {
        self.id
    }
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn saved(&self) -> bool {
        !self.temporary
    }
    pub fn levels(&self) -> (u8, u8) {
        (self.monitor, self.meeting)
    }
    pub fn features(&self) -> Option<&FeatureCache> {
        self.features.as_deref()
    }
    pub fn clip(&self) -> Arc<Clip> {
        self.clip.clone()
    }
}
#[derive(Default, Clone, Serialize, Deserialize)]
struct Snapshot {
    voices: Vec<Voice>,
    last: Option<u64>,
    devices: Option<(String, String)>,
}
impl Snapshot {
    fn available_name(&self, stem: &str) -> String {
        let cleaned: String = stem.chars().filter(|c| !c.is_control()).collect();
        let base = if cleaned.trim().is_empty() {
            "参考录音"
        } else {
            cleaned.trim()
        };
        for n in 1.. {
            let suffix = if n == 1 {
                String::new()
            } else {
                format!(" ({n})")
            };
            let prefix: String = base.chars().take(28 - suffix.len()).collect();
            let candidate = format!("{}{suffix}", prefix.trim_end());
            if !self
                .voices
                .iter()
                .any(|v| v.name.to_lowercase() == candidate.to_lowercase())
            {
                return candidate;
            }
        }
        unreachable!()
    }

    fn validate(&self) -> Result<()> {
        if let Some((mic, phones)) = &self.devices {
            ensure!(
                [mic, phones]
                    .iter()
                    .all(|d| !d.is_empty() && d.len() <= 512),
                "设备名称无效"
            );
        }
        ensure!(self.voices.len() <= 128, "最多 128 个音色");
        for (index, v) in self.voices.iter().enumerate() {
            ensure!(
                v.id != 0 && v.monitor <= 100 && v.meeting <= 100,
                "音色配置无效"
            );
            ensure!(
                !v.name.is_empty()
                    && v.name.trim() == v.name
                    && v.name.chars().count() <= 28
                    && !v.name.chars().any(char::is_control),
                "请填写 1–28 个字符的名称"
            );
            ensure!(
                !self.voices[..index]
                    .iter()
                    .any(|other| other.id == v.id
                        || other.name.to_lowercase() == v.name.to_lowercase()),
                "音色名称重复"
            );
            v.clip.validate()?;
        }
        ensure!(
            match self.last {
                Some(id) => self.voices.iter().any(|v| v.saved() && v.id == id),
                None => !self.voices.iter().any(Voice::saved),
            },
            "上次选择无效"
        );
        Ok(())
    }
}

/// A one-way cancellation flag. A subsequent start can never re-arm a stale callback.
#[derive(Clone, Default)]
pub struct Stop(Arc<AtomicBool>);
impl Stop {
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release)
    }
    pub fn cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}
#[derive(Default)]
pub struct Library {
    vault: Option<Vault>,
    state: Snapshot,
    selected: Option<u64>,
    active: Option<Stop>,
}
impl Drop for Library {
    fn drop(&mut self) {
        self.stop()
    }
}
impl Library {
    /// Default is memory-only. Opening a vault never opens audio devices.
    pub fn open(dir: &Path, password: &str) -> Result<Self> {
        let (vault, state) = Vault::open(dir, password)?;
        state.validate()?;
        Ok(Self {
            vault: Some(vault),
            selected: state.last,
            state,
            active: None,
        })
    }
    /// Unlock after a memory-only import without losing or persisting transient voices.
    pub fn unlock(&mut self, dir: &Path, password: &str) -> Result<()> {
        ensure!(!self.persistent(), "音色库已打开");
        self.stop();
        let mut opened = Self::open(dir, password)?;
        opened
            .state
            .voices
            .extend(self.state.voices.iter().cloned());
        opened.state.validate()?;
        opened.selected = self.selected.or(opened.selected);
        *self = opened;
        Ok(())
    }
    /// Separate from any existing passphrase-protected library.
    pub fn open_local(&mut self, root: &Path) -> Result<()> {
        let dir = root.join("local");
        ensure!(!root.is_symlink(), "不支持符号链接音色库");
        self.unlock(&dir, &vault::local_key(&dir)?)
    }

    pub fn available_name(&self, stem: &str) -> String {
        self.state.available_name(stem)
    }

    /// Import existing voices as a single commit, without changing the legacy vault.
    pub fn import_legacy(&mut self, root: &Path, password: &str) -> Result<()> {
        ensure!(root.join("voices.vmv").is_file(), "没有找到旧版音色库");
        let old = Self::open(root, password)?;
        ensure!(!old.state.voices.is_empty(), "旧版音色库为空");
        if !self.persistent() {
            self.open_local(root)?;
        }
        let mut next = self.state.clone();
        for mut voice in old.state.voices.iter().cloned() {
            if next.voices.iter().any(|v| v.id == voice.id) {
                continue;
            }
            voice.name = next.available_name(&voice.name);
            next.voices.push(voice);
        }
        self.commit(next, self.selected.or(old.selected), true)
    }

    pub fn persistent(&self) -> bool {
        self.vault.is_some()
    }
    pub fn search(&self, query: &str) -> impl Iterator<Item = &Voice> {
        let query = query.trim().to_lowercase();
        self.state
            .voices
            .iter()
            .filter(move |v| v.name.to_lowercase().contains(&query))
    }
    pub fn selected(&self) -> Option<&Voice> {
        self.state
            .voices
            .iter()
            .find(|v| Some(v.id) == self.selected)
    }
    pub fn current(&self) -> Result<&Voice> {
        self.selected()
            .context("请先导入本人或获授权的参考音，建议超过 5 秒、安静单人、无音乐")
    }
    pub fn stop(&mut self) {
        if let Some(stop) = self.active.take() {
            stop.cancel();
        }
    }
    pub fn begin(&mut self) -> Stop {
        self.stop();
        let token = Stop::default();
        self.active = Some(token.clone());
        token
    }
    // Commit encrypted state before publishing any change. Never serialize transient rows.
    fn commit(&mut self, mut next: Snapshot, selected: Option<u64>, persist: bool) -> Result<()> {
        if let Some(v) = next
            .voices
            .iter()
            .find(|v| Some(v.id) == selected && v.saved())
        {
            next.last = Some(v.id);
        } else if !next.voices.iter().any(|v| Some(v.id) == next.last) {
            next.last = next.voices.iter().find(|v| v.saved()).map(Voice::id);
        }
        next.validate()?;
        if persist {
            let mut disk = next.clone();
            disk.voices.retain(Voice::saved);
            self.vault
                .as_ref()
                .context("请先解锁本地库，或选择仅本次使用")?
                .save(&disk)?;
        }
        self.state = next;
        self.selected = selected;
        Ok(())
    }
    pub fn add(&mut self, name: &str, clip: Clip, save: bool) -> Result<u64> {
        self.stop();
        let mut next = self.state.clone();
        use chacha20poly1305::aead::{OsRng, rand_core::RngCore};
        let id = OsRng.next_u64();
        next.voices.push(Voice {
            id,
            name: name.trim().into(),
            clip: Arc::new(clip),
            monitor: 65,
            meeting: 85,
            temporary: !save,
            features: None,
        });
        self.commit(next, Some(id), save)?;
        Ok(id)
    }
    pub fn select(&mut self, id: u64) -> Result<()> {
        self.stop();
        let v = self
            .state
            .voices
            .iter()
            .find(|v| v.id == id)
            .context("音色不存在")?;
        self.commit(
            self.state.clone(),
            Some(id),
            v.saved() && self.state.last != Some(id),
        )
    }
    fn change(&mut self, f: impl FnOnce(&mut Voice)) -> Result<()> {
        let current = self.current()?;
        let mut next = self.state.clone();
        f(next.voices.iter_mut().find(|v| v.id == current.id).unwrap());
        self.commit(next, self.selected, current.saved())
    }
    pub fn rename(&mut self, name: &str) -> Result<()> {
        self.change(|v| v.name = name.trim().into())
    }
    pub fn replace(&mut self, clip: Clip) -> Result<()> {
        self.stop();
        self.change(|v| {
            v.clip = Arc::new(clip);
            v.features = None;
        })
    }
    pub fn cache_features(&mut self, features: FeatureCache) -> Result<()> {
        ensure!(self.current()?.saved(), "临时音色不允许持久化特征");
        ensure!(
            (1..=1_000_000).contains(&features.data.len()),
            "特征长度无效"
        );
        self.change(|v| v.features = Some(Arc::new(features)))
    }
    pub fn devices(&self) -> Option<(&str, &str)> {
        self.state
            .devices
            .as_ref()
            .map(|(m, p)| (m.as_str(), p.as_str()))
    }
    pub fn remember_devices(&mut self, mic: String, phones: String) -> Result<()> {
        let mut next = self.state.clone();
        next.devices = Some((mic, phones));
        self.commit(next, self.selected, true)
    }
    pub fn levels(&mut self, monitor: u8, meeting: u8) -> Result<()> {
        self.change(|v| {
            v.monitor = monitor;
            v.meeting = meeting
        })
    }
    pub fn delete(&mut self, confirmed_id: u64) -> Result<()> {
        self.stop();
        let v = self.current()?;
        ensure!(confirmed_id == v.id, "删除确认不匹配");
        let mut next = self.state.clone();
        next.voices.retain(|other| other.id != confirmed_id);
        // Closing a transient voice returns to the last saved choice without touching disk.
        let selected = next
            .last
            .filter(|&id| id != confirmed_id)
            .or_else(|| next.voices.first().map(Voice::id));
        self.commit(next, selected, v.saved())
    }
}
