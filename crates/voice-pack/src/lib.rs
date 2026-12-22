//! vm-pack/2. Payload offsets are relative to the first 64-byte boundary after JSON.
use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{collections::HashSet, fs::File, io::Read, path::Path};

#[derive(Deserialize, Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[serde(rename_all = "lowercase")]
pub enum Dtype {
    F16,
    F32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema: String,
    tensors: Vec<Entry>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    name: String,
    dtype: Dtype,
    shape: Vec<usize>,
    offset: usize,
    sha256: String,
}

pub struct Pack {
    map: Mmap,
    entries: Vec<Entry>,
    start: usize,
    digest: [u8; 32],
}
pub struct Tensor<'a> {
    pub shape: &'a [usize],
    pub little_endian: &'a [u8],
}
fn hex_digest(digest: &[u8]) -> String {
    use std::fmt::Write;
    let mut text = String::with_capacity(64);
    for byte in digest {
        write!(text, "{byte:02x}").expect("writing to String");
    }
    text
}
/// Hash complete model snapshots with the same target-specific SHA-256
/// implementation as individual tensors (ARM SHA-2 on Apple Silicon).
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex_digest(&Sha256::digest(bytes))
}
fn length(entry: &Entry) -> Result<usize> {
    ensure!(
        !entry.shape.is_empty() && !entry.shape.contains(&0),
        "invalid shape"
    );
    let width: usize = match entry.dtype {
        Dtype::F16 => 2,
        Dtype::F32 => 4,
    };
    entry
        .shape
        .iter()
        .try_fold(width, |n, &dim| n.checked_mul(dim))
        .context("tensor size overflow")
}
impl Pack {
    /// Snapshot an ordinary, potentially mutable user file. The checked bytes
    /// have no file backing, even if another process truncates the original.
    pub fn snapshot(path: &Path, pin: &str) -> Result<Self> {
        let (mut file, len) = Self::file(path)?;
        let mut bytes = memmap2::MmapMut::map_anon(len)?;
        file.read_exact(&mut bytes)?;
        ensure!(file.read(&mut [0])? == 0, "pack size changed");
        Self::validate(bytes.make_read_only()?, pin)
    }
    /// Open an immutable installed model with an independently supplied full-file pin.
    ///
    /// # Safety
    /// The file must not be changed or truncated by any process for the lifetime of the mapping.
    pub unsafe fn open(path: &Path, pin: &str) -> Result<Self> {
        let (file, _) = Self::file(path)?;
        // SAFETY: the caller guarantees an immutable backing file.
        Self::validate(unsafe { Mmap::map(&file)? }, pin)
    }
    fn file(path: &Path) -> Result<(File, usize)> {
        ensure!(
            path.symlink_metadata()?.is_file(),
            "expected a regular pack file"
        );
        let file = File::open(path)?;
        let metadata = file.metadata()?;
        ensure!(
            metadata.is_file() && (64..=2_000_000_000).contains(&metadata.len()),
            "invalid pack size"
        );
        Ok((file, metadata.len().try_into()?))
    }
    fn validate(map: Mmap, pin: &str) -> Result<Self> {
        ensure!(&map[..8] == b"VMPACK02", "bad pack version");
        let digest = Sha256::digest(&map[..]);
        ensure!(hex_digest(&digest) == pin, "pack SHA-256 mismatch");
        let len = usize::try_from(u64::from_le_bytes(map[8..16].try_into()?))?;
        ensure!(len <= 4 << 20, "manifest too large");
        let manifest: Manifest =
            serde_json::from_slice(map.get(16..16 + len).context("short manifest")?)?;
        ensure!(
            manifest.schema == "vm-pack/2" && !manifest.tensors.is_empty(),
            "invalid manifest"
        );
        let start = (16 + len).next_multiple_of(64);
        let mut end = 0usize;
        let mut names = HashSet::new();
        for e in &manifest.tensors {
            ensure!(
                !e.name.is_empty() && names.insert((&e.name, e.dtype)),
                "duplicate or empty name"
            );
            ensure!(
                e.offset == end.next_multiple_of(64),
                "invalid tensor alignment or overlap"
            );
            end = e
                .offset
                .checked_add(length(e)?)
                .context("tensor end overflow")?;
            let data = map
                .get(start..)
                .and_then(|p| p.get(e.offset..end))
                .context("short tensor")?;
            ensure!(
                sha256_hex(data) == e.sha256,
                "tensor SHA-256 mismatch: {}",
                e.name
            );
            let finite = match e.dtype {
                Dtype::F16 => data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .all(|v| u16::from_le_bytes(*v) & 0x7c00 != 0x7c00),
                Dtype::F32 => data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|v| f32::from_le_bytes(*v).is_finite()),
            };
            ensure!(finite, "non-finite tensor: {}", e.name);
        }
        ensure!(start + end == map.len(), "extra payload bytes");
        Ok(Self {
            map,
            entries: manifest.tensors,
            start,
            digest: digest.into(),
        })
    }
    /// Inspect the full precision layout, including entries unused by a backend.
    pub fn layout(&self) -> impl ExactSizeIterator<Item = (&str, &[usize], Dtype)> {
        self.entries
            .iter()
            .map(|e| (e.name.as_str(), e.shape.as_slice(), e.dtype))
    }
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }
    pub fn tensor(&self, name: &str, dtype: Dtype) -> Option<Tensor<'_>> {
        let e = self
            .entries
            .iter()
            .find(|e| e.name == name && e.dtype == dtype)?;
        let offset = self.start + e.offset;
        Some(Tensor {
            shape: &e.shape,
            little_endian: &self.map[offset..offset + length(e).ok()?],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, process::Command};
    fn hash(b: &[u8]) -> String {
        hex_digest(&Sha256::digest(b))
    }
    #[test]
    fn python_round_trip_and_corruption() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("test.vmpack");
        let output = Command::new(if cfg!(windows) { "python" } else { "python3" })
            .args(["-IB", "-S", "../../research/export/pack.py", "--fixture"])
            .arg(&path)
            .output()?;
        ensure!(output.status.success(), "fixture export failed");
        let bytes = fs::read(&path)?;
        let pin = String::from_utf8(output.stdout)?;
        let pack = unsafe { Pack::open(&path, pin.trim())? };
        let a = pack.tensor("test.weight", Dtype::F32).unwrap();
        assert_eq!(a.shape, [2, 2]);
        assert_eq!(
            a.little_endian,
            [1f32, -2., 0., 0.5].map(f32::to_le_bytes).as_flattened()
        );
        assert_eq!(
            pack.tensor("test.weight", Dtype::F16)
                .unwrap()
                .little_endian,
            [0, 60, 0, 192, 0, 0, 0, 56]
        );
        drop(pack);
        let snapshot = Pack::snapshot(&path, pin.trim())?;
        fs::write(&path, b"truncated")?;
        assert_eq!(
            snapshot.tensor("test.weight", Dtype::F32).unwrap().shape,
            [2, 2]
        );
        assert!(Pack::snapshot(&path, pin.trim()).is_err());
        fs::write(&path, &bytes)?;
        assert!(unsafe { Pack::open(&path, "wrong") }.is_err());
        let reject = |b: &[u8], reason: &str| -> Result<()> {
            fs::write(&path, b)?;
            let err = Pack::snapshot(&path, &hash(b))
                .err()
                .context("accepted bad pack")?;
            assert!(err.to_string().contains(reason), "{err}");
            Ok(())
        };
        let mut bad = bytes.clone();
        bad[7] = b'3';
        reject(&bad, "version")?;
        reject(&bytes[..bytes.len() - 1], "short tensor")?;
        let mut bad = bytes.clone();
        *bad.last_mut().unwrap() = 0x7c;
        reject(&bad, "tensor SHA")?;
        // Re-pin both levels so the non-finite checks must execute.
        for (offset, size, exponent) in [(72, 16, 0x7f), (8, 8, 0x7c)] {
            let mut bad = bytes.clone();
            let pos = bytes.len() - offset;
            let old = hash(&bad[pos..pos + size]);
            bad[pos + size - 1] = exponent;
            if size == 16 {
                bad[pos + size - 2] = 0x80;
            }
            let new = hash(&bad[pos..pos + size]);
            let at = bad.windows(64).position(|w| w == old.as_bytes()).unwrap();
            bad[at..at + 64].copy_from_slice(new.as_bytes());
            reject(&bad, "non-finite")?;
        }
        Ok(())
    }
}
