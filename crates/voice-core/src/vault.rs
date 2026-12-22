use super::{FeatureCache, Snapshot};
use std::sync::Arc;
const FEATURES: &[u8] = b"VMFEATURE1";
use anyhow::{Context, Result, ensure};
use argon2::Argon2;
use chacha20poly1305::{
    KeyInit, XChaCha20Poly1305,
    aead::{AeadCore, AeadInPlace, OsRng, rand_core::RngCore},
};
use std::{
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
};
use zeroize::Zeroizing;

// Schema 1 fixes Argon2id v19 m=19456 KiB, t=2, p=1. Nonce changes on every commit.
const MAGIC: &[u8; 8] = b"VMVAULT1";
const LIMIT: u64 = 64 * 1024 * 1024;
pub(super) struct Vault {
    _lock: File,
    path: PathBuf,
    salt: [u8; 16],
    cipher: XChaCha20Poly1305,
}
/// Local desktop vault. The key lives in the same private account directory as
/// its data. This protects a copied .vmv file, not a copy of the whole directory.
pub(super) fn local_key(dir: &Path) -> Result<Zeroizing<String>> {
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.recursive(true).create(dir)?;
    let meta = dir.symlink_metadata()?;
    ensure!(meta.is_dir(), "音色目录不可用");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        ensure!(
            meta.permissions().mode() & 0o077 == 0,
            "请限制音色目录为仅当前用户可访问"
        );
    }
    let path = dir.join("library.key");
    if !path.try_exists()? {
        ensure!(
            !dir.join("voices.vmv").try_exists()?,
            "本机音色库密钥缺失，请从备份恢复"
        );
        let mut bytes = Zeroizing::new([0u8; 32]);
        OsRng
            .try_fill_bytes(&mut *bytes)
            .map_err(|_| anyhow::anyhow!("无法创建本机音色库"))?;
        let mut file = tempfile::NamedTempFile::new_in(dir)?;
        for byte in bytes.iter() {
            write!(file, "{byte:02x}")?;
        }
        file.as_file().sync_all()?;
        if let Err(error) = file.persist_noclobber(&path)
            && error.error.kind() != std::io::ErrorKind::AlreadyExists
        {
            return Err(error.error.into());
        }
    }
    let meta = path.symlink_metadata()?;
    ensure!(meta.is_file() && meta.len() == 64, "本机音色库密钥无效");
    let key = Zeroizing::new(fs::read_to_string(path)?);
    ensure!(
        key.bytes().all(|b| b.is_ascii_hexdigit()),
        "本机音色库密钥无效"
    );
    Ok(key)
}

impl Vault {
    pub fn open(dir: &Path, password: &str) -> Result<(Self, Snapshot)> {
        ensure!(password.chars().count() >= 10, "本地库口令至少 10 个字符");
        let builder = fs::DirBuilder::new();
        #[cfg(unix)]
        let builder = {
            use std::os::unix::fs::DirBuilderExt;
            let mut builder = builder;
            builder.mode(0o700);
            builder
        };
        if let Err(e) = builder.create(dir)
            && e.kind() != std::io::ErrorKind::AlreadyExists
        {
            return Err(e.into());
        }
        let meta = dir.symlink_metadata()?;
        ensure!(meta.is_dir(), "请选择独立的本地库目录，不使用符号链接");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            ensure!(
                meta.permissions().mode() & 0o077 == 0,
                "库目录应仅当前用户可访问 (0700)"
            );
        }
        let path = dir.join("voices.vmv");
        let lock_path = dir.join("vault.lock");
        ensure!(
            !path.is_symlink() && !lock_path.is_symlink(),
            "拒绝通过符号链接读写库"
        );
        let lock = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(lock_path)?;
        lock.try_lock()
            .context("音色库正被使用，请先关闭其他窗口")?;
        let mut salt = [0; 16];
        let mut data = Zeroizing::new(Vec::new());
        let exists = path.try_exists()?;
        if exists {
            let file = File::open(&path)?;
            ensure!(file.metadata()?.is_file(), "不是有效的音色库");
            file.take(LIMIT + 1).read_to_end(&mut data)?;
            ensure!(
                (64..=LIMIT as usize).contains(&data.len()) && &data[..8] == MAGIC,
                "库损坏或版本不兼容"
            );
            salt.copy_from_slice(&data[8..24]);
        } else {
            OsRng
                .try_fill_bytes(&mut salt)
                .map_err(|_| anyhow::anyhow!("无法生成随机盐"))?;
        }
        let mut key = Zeroizing::new([0u8; 32]);
        Argon2::default()
            .hash_password_into(password.as_bytes(), &salt, &mut *key)
            .map_err(|_| anyhow::anyhow!("无法派生密钥"))?;
        let cipher = XChaCha20Poly1305::new((&*key).into());
        let state = if exists {
            let (header, body) = data.split_at_mut(48);
            let (payload, tag) = body.split_at_mut(body.len() - 16);
            cipher
                .decrypt_in_place_detached(
                    header[24..].into(),
                    &header[..24],
                    payload,
                    (&*tag).into(),
                )
                .map_err(|_| anyhow::anyhow!("口令不正确或库已损坏，未覆盖文件"))?;
            let (mut snapshot, extra): (Snapshot, _) =
                postcard::take_from_bytes(payload).context("音色库格式无效")?;
            // A cache-free snapshot stays byte-compatible with the original VMVAULT1 format.
            if !extra.is_empty() {
                let extra = extra.strip_prefix(FEATURES).context("音色库含多余数据")?;
                let (rows, tail) =
                    postcard::take_from_bytes::<Vec<(u64, Arc<FeatureCache>)>>(extra)?;
                ensure!(
                    tail.is_empty() && rows.len() <= snapshot.voices.len(),
                    "特征表损坏"
                );
                for (id, cache) in rows {
                    let v = snapshot
                        .voices
                        .iter_mut()
                        .find(|v| v.id() == id)
                        .context("无对应音色")?;
                    ensure!(
                        v.features.is_none() && (1..=1_000_000).contains(&cache.data.len()),
                        "无效的特征缓存"
                    );
                    v.features = Some(cache);
                }
            }
            snapshot
        } else {
            Snapshot::default()
        };
        Ok((
            Self {
                _lock: lock,
                path,
                salt,
                cipher,
            },
            state,
        ))
    }
    pub fn save(&self, state: &Snapshot) -> Result<()> {
        let caches: Vec<_> = state
            .voices
            .iter()
            .filter_map(|v| v.features().map(|c| (v.id(), c)))
            .collect();
        let capacity = state
            .voices
            .iter()
            .map(|v| v.clip.samples().len() * 4 + 512)
            .sum::<usize>()
            + 1152
            + caches.iter().map(|(_, c)| c.data.len() + 96).sum::<usize>();
        ensure!(capacity <= LIMIT as usize, "库空间上限 64 MiB");
        // Allocate once, so no old plaintext buffers are freed during growth.
        let mut bytes = Zeroizing::new(vec![0; capacity]);
        let mut size = postcard::to_slice(state, &mut bytes)?.len();
        if !caches.is_empty() {
            bytes[size..size + FEATURES.len()].copy_from_slice(FEATURES);
            size += FEATURES.len();
            size += postcard::to_slice(&caches, &mut bytes[size..])?.len();
        }
        ensure!(size + 64 <= LIMIT as usize, "库空间上限 64 MiB");
        bytes.truncate(size);
        let mut header = [0; 24];
        header[..8].copy_from_slice(MAGIC);
        header[8..].copy_from_slice(&self.salt);
        let nonce = XChaCha20Poly1305::generate_nonce(&mut OsRng);
        let tag = self
            .cipher
            .encrypt_in_place_detached(&nonce, &header, &mut bytes)
            .map_err(|_| anyhow::anyhow!("加密失败"))?;
        let mut tmp = tempfile::NamedTempFile::new_in(self.path.parent().unwrap())?;
        for part in [&header[..], &nonce[..], &bytes[..], &tag[..]] {
            tmp.write_all(part)?;
        }
        tmp.as_file().sync_all()?;
        tmp.persist(&self.path).map_err(|e| e.error)?;
        Ok(())
    }
}
