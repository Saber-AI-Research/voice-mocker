//! Reader retains a handle, not the entire recording. Only decode the selected interval.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    fs::{File, OpenOptions},
    io::{Read, Seek, SeekFrom},
    path::Path,
};
use zeroize::{ZeroizeOnDrop, Zeroizing};

#[derive(Serialize, Deserialize, ZeroizeOnDrop)]
pub struct Clip {
    rate: u32,
    samples: Vec<f32>,
}
impl Clip {
    pub fn rate(&self) -> u32 {
        self.rate
    }
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }
    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            (8000..=96000).contains(&self.rate) && self.samples.len() == 5 * self.rate as usize,
            "参考片段长度或采样率无效"
        );
        ensure!(
            self.samples.iter().all(|s| s.abs() <= 1.),
            "参考音包含无效样点"
        );
        ensure!(
            self.samples.iter().any(|s| s.abs() > 1e-5),
            "片段无声，请重选"
        );
        Ok(())
    }
}

pub struct Recording {
    file: File,
    data: u64,
    frames: u32,
    rate: u32,
    width: usize,
    channels: usize,
    float: bool,
}
fn u32le(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes[..4].try_into().unwrap())
}
fn u16le(bytes: &[u8]) -> u16 {
    u16::from_le_bytes(bytes[..2].try_into().unwrap())
}

impl Recording {
    pub fn open(path: &Path) -> Result<Self> {
        ensure!(path.is_file(), "请选择普通 WAV 文件");
        let mut file = File::open(path)?;
        let meta = file.metadata()?;
        ensure!(
            meta.is_file() && (44..=20 * 1024 * 1024).contains(&meta.len()),
            "请选择不超过 20 MiB 的有效 WAV 文件"
        );
        let mut header = [0; 12];
        file.read_exact(&mut header)?;
        // Bytes after the declared RIFF payload (tags appended by some editors) are ignored;
        // a declared size larger than the file means the recording was truncated.
        let end = u32le(&header[4..]) as u64 + 8;
        ensure!(
            &header[..4] == b"RIFF" && &header[8..] == b"WAVE" && end <= meta.len(),
            "WAV 文件损坏或被截断"
        );
        let (mut fmt, mut payload) = (None, None);
        let mut pos = 12;
        let mut chunks = 0;
        while pos + 8 <= end {
            chunks += 1;
            ensure!(chunks <= 4096, "WAV 数据块过多");
            file.seek(SeekFrom::Start(pos))?;
            let mut chunk = [0; 8];
            file.read_exact(&mut chunk)?;
            let len = u32le(&chunk[4..]) as u64;
            pos += 8;
            // The pad byte after an odd-sized final chunk is routinely omitted.
            ensure!(pos + len <= end, "WAV 块不完整");
            match &chunk[..4] {
                b"fmt " => {
                    ensure!(fmt.is_none() && len >= 16, "无效 WAV 格式");
                    let mut f = [0; 16];
                    file.read_exact(&mut f)?;
                    // Windows WAVE_FORMAT_EXTENSIBLE: accept the canonical PCM/IEEE GUID only.
                    if u16le(&f) == 0xfffe {
                        ensure!(len >= 40, "缺少 WAV 扩展格式");
                        let mut ext = [0u8; 24];
                        file.read_exact(&mut ext)?;
                        let valid = u16le(&ext[2..]);
                        ensure!(
                            u16le(&ext) == 22
                                && valid > 0
                                && valid <= u16le(&f[14..])
                                && ext[10..]
                                    == [0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71],
                            "无效 WAV 扩展子类型"
                        );
                        f[..2].copy_from_slice(&ext[8..10]);
                    }
                    fmt = Some(f);
                }
                b"data" => ensure!(payload.replace((pos, len)).is_none(), "多个 WAV 数据块"),
                _ => {}
            }
            pos += len + (len % 2);
        }
        let f = fmt.ok_or_else(|| anyhow::anyhow!("缺少 WAV 格式"))?;
        let (data, len) = payload.ok_or_else(|| anyhow::anyhow!("缺少 WAV 数据"))?;
        let format = u16le(&f);
        let bits = u16le(&f[14..]);
        let rate = u32le(&f[4..]);
        let channels = u16le(&f[2..]) as usize;
        ensure!(
            matches!((format, bits), (1, 16 | 24 | 32) | (3, 32))
                && (1..=2).contains(&channels)
                && (8000..=96000).contains(&rate),
            "需要单/双声道 8–96 kHz PCM 16/24/32 或 Float32 WAV"
        );
        let width = bits as usize / 8;
        let stride = width * channels;
        ensure!(
            u16le(&f[12..]) as usize == stride
                && u32le(&f[8..]) == rate * stride as u32
                && len % stride as u64 == 0,
            "无效 WAV 帧宽"
        );
        Ok(Self {
            file,
            data,
            frames: len as u32 / stride as u32,
            rate,
            width,
            channels,
            float: format == 3,
        })
    }
    pub fn rate(&self) -> u32 {
        self.rate
    }
    pub fn max_start_ms(&self) -> Result<u32> {
        ensure!(self.frames >= 5 * self.rate, "不足 5 秒，请选择更长的录音");
        Ok((self.frames as u64 * 1000 / self.rate as u64) as u32 - 5000)
    }
    pub fn select(&mut self, start_ms: u32, authorized: bool) -> Result<Clip> {
        ensure!(authorized, "请确认是本人或已获授权的录音");
        self.extract_clip(start_ms)
    }

    /// Extract the validated five-second clip. Rights notices are handled by the caller.
    pub fn extract_clip(&mut self, start_ms: u32) -> Result<Clip> {
        ensure!(start_ms <= self.max_start_ms()?, "片段超出录音范围");
        let start = (start_ms as u64 * self.rate as u64 + 500) / 1000;
        let samples = std::mem::take(&mut *self.read(start, 5 * self.rate)?);
        let clip = Clip {
            rate: self.rate,
            samples,
        };
        clip.validate()?;
        Ok(clip)
    }
    pub fn decode_input(&mut self) -> Result<Zeroizing<Vec<f32>>> {
        self.read(0, self.frames)
    }
    fn read(&mut self, start: u64, n: u32) -> Result<Zeroizing<Vec<f32>>> {
        let stride = self.width * self.channels;
        self.file
            .seek(SeekFrom::Start(self.data + start * stride as u64))?;
        let mut bytes = Zeroizing::new(vec![0; n as usize * stride]);
        self.file.read_exact(&mut bytes)?;
        let mut mono = Zeroizing::new(Vec::with_capacity(n as usize));
        for frame in bytes.chunks_exact(stride) {
            let mut sum = 0.;
            for sample in frame.chunks_exact(self.width) {
                let x = if self.float {
                    f32::from_bits(u32le(sample))
                } else {
                    let mut padded = [0; 4];
                    padded[4 - self.width..].copy_from_slice(sample);
                    i32::from_le_bytes(padded) as f32 / 2147483648.
                };
                ensure!(x.abs() <= 1., "音频含非有限或越界采样");
                sum += x;
            }
            mono.push(sum / self.channels as f32);
        }
        Ok(mono)
    }
}

/// Explicit file conversion only. Never overwrite the input or an existing file.
pub fn write_output(path: &Path, rate: u32, samples: &[f32]) -> Result<()> {
    let mut options = OpenOptions::new();
    options.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = options.open(path)?;
    let mut wav = hound::WavWriter::new(
        file,
        hound::WavSpec {
            channels: 1,
            sample_rate: rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )?;
    for &x in samples {
        wav.write_sample((x.clamp(-1., 1.) * 32767.).round() as i16)?;
    }
    wav.finalize()?;
    Ok(())
}
