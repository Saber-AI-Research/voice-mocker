"""Static FP32 vm-ort/2 reference. Export locally from independently verified inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torchaudio
from torchaudio.compliance import kaldi

from pack import fold
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ref'))
import probe


class Semantic(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.xlsr = net.xlsr

    def forward(self, normalized):
        return self.xlsr(normalized).last_hidden_state


class Regulate(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.reg = net.model.length_regulator

    def forward(self, x):
        return self.reg(x[:, 100:], torch.tensor([63]), n_quantizers=3)[0]


class Step(nn.Module):
    def __init__(self, net):
        super().__init__()
        assert not net.model.cfm.zero_prompt_speech_token
        self.dit = net.model.cfm.estimator

    def forward(self, z, t, style, mel, prompt, reg):
        def pair(x):
            return torch.cat([x, torch.zeros_like(x)])
        x = F.pad(z, (430, 0))
        return self.dit(torch.cat([x, x]), pair(F.pad(mel, (0, 63))), torch.tensor([493]),
                        torch.cat([t, t]), pair(style), pair(torch.cat([prompt, reg], 1)))


def basis(n):
    # Convolutional real DFT; no complex-valued tensors in ONNX.
    mat = np.fft.rfft(np.eye(n)).T
    return torch.from_numpy(np.concatenate([mat.real, mat.imag]).astype('f'))


class HiFT(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.v = net.vocoder
        assert self.v.istft_params['n_fft'] == 16 and self.v.istft_params['hop_len'] == 4
        win = self.v.stft_window
        self.forward_kernel = (basis(16) * win)[:, None]
        weights = torch.tensor([1.] + [2.] * 7 + [1.]).repeat(2) / 16
        self.inverse_kernel = self.forward_kernel * weights[:, None, None]
        self.envelope = F.conv_transpose1d(torch.ones(1, 1, 4033), win.square()[None, None], stride=4)[:, 0, 8:-8]

    def stft(self, s):
        bins = F.conv1d(F.pad(s[:, None], (8, 8), mode='reflect'), self.forward_kernel, stride=4)
        return bins.chunk(2, 1)

    def istft(self, mag, phase):
        mag = mag.clamp(max=100.)
        bins = torch.cat([mag * phase.cos(), mag * phase.sin()], 1)
        wave = F.conv_transpose1d(bins, self.inverse_kernel, stride=4)
        return wave[:, 0, 8:-8] / self.envelope

    def forward(self, mel, phase, excitation):
        v = self.v
        f0 = v.f0_predictor(mel)
        # CPU torch.cumsum accumulates in double then rounds each prefix to f32.
        f = v.f0_upsamp(f0[:, None])
        gen = v.m_source.l_sin_gen
        freq = torch.cat([f * i / gen.sampling_rate for i in range(1, 10)], 1)
        cycles = freq.double().cumsum(-1).float()
        theta = (cycles - cycles.floor()) * (2 * np.pi)
        uv = (f > gen.voiced_threshold).float()
        amp = uv * gen.noise_std + (1 - uv) * gen.sine_amp / 3
        waves = gen.sine_amp * torch.sin(theta + phase) * uv + amp * excitation
        source = v.m_source.l_tanh(v.m_source.l_linear(waves.transpose(1, 2))).transpose(1, 2)
        with patch.object(v, '_f02source', lambda _: source), patch.object(v, '_stft', self.stft), \
                patch.object(v, '_istft', self.istft):
            wave = v(mel, f0)
        return f0, source, wave, wave[:, -5292:-1323]


class Prepare(Semantic):
    def __init__(self, net):
        super().__init__(net)
        from modules.audio import mel_basis
        self.speaker = net.speaker
        self.reg = net.model.length_regulator
        # functional.resample(ref) constructs the sinc kernel in ref.dtype,
        # unlike transforms.Resample's default float64 -> float32 kernel.
        self.resample = torchaudio.transforms.Resample(16000, 22050, dtype=torch.float32)
        self.mel_bins = mel_basis['22050_8000_cpu']
        self.mel_kernel = basis(1024).double()
        self.mel_window = torch.hann_window(1024)
        self.mel_frames = torch.arange(430)[:, None] * 256 + torch.arange(1024)
        self.kaldi_bins = kaldi.get_mel_banks(80, 512, 16000., 20., 0., 100., -500., 1.)[0]
        self.kaldi_kernel = basis(512)
        self.window = torch.hann_window(400, periodic=False).pow(.85)
        self.frames = torch.arange(498)[:, None] * 160 + torch.arange(400)

    def forward(self, ref):
        # Kaldi defaults: snip_edges, dither=0, remove DC, preemphasis, Povey, power.
        x = ref[0, self.frames]
        x = x - x.mean(1, keepdim=True)
        x = (x - .97 * torch.cat([x[:, :1], x[:, :-1]], 1)) * self.window
        re, im = F.linear(F.pad(x, (0, 112)), self.kaldi_kernel).chunk(2, -1)
        energy = F.linear((re.square() + im.square())[:, :-1], self.kaldi_bins)
        feat = energy.clamp_min(torch.finfo(torch.float32).eps).log()
        # ONNX AveragePool ceil_mode includes the implicit right padding in
        # the denominator on ORT. PyTorch averages only valid tail samples.
        from modules.campplus.layers import CAMLayer
        def segments(_, x):
            return torch.cat([part.mean(-1, keepdim=True).expand_as(part)
                              for part in (x[..., :100], x[..., 100:200], x[..., 200:])], -1)
        with patch.object(CAMLayer, 'seg_pooling', segments):
            style = self.speaker((feat - feat.mean(0, keepdim=True))[None])
        wave = self.resample(ref)
        frames = F.pad(wave[:, None], (384, 384), mode='reflect')[:, 0, self.mel_frames]
        bins = F.linear((frames * self.mel_window).double(), self.mel_kernel).float().transpose(1, 2)
        re, im = bins.chunk(2, 1)
        mel = (self.mel_bins @ (re.square() + im.square() + 1e-9).sqrt()).clamp_min(1e-5).log()
        centered = ref - ref.mean()
        semantic = super().forward(centered * torch.rsqrt(centered.square().mean() + 1e-7))
        prompt = self.reg(semantic, torch.tensor([430]), n_quantizers=3)[0]
        return style, mel, prompt


@torch.no_grad()
def export(root, only):
    root.mkdir(exist_ok=True, parents=True)
    net = probe.load()
    # Fixed shapes consumed by voice-backend-ort. Never trace a personal recording.
    inputs = dict(reference=torch.zeros(1, 80000), t=torch.zeros(1),
                  noise=torch.zeros(1, 80, 63), style=torch.zeros(1, 192),
                  ref_mel=torch.zeros(1, 80, 430), prompt=torch.zeros(1, 430, 384),
                  regulator=torch.zeros(1, 63, 384), mel=torch.zeros(1, 80, 63),
                  phase=torch.zeros(1, 9, 1), excitation=torch.zeros(1, 9, 16128),
                  xlsr=torch.zeros(1, 136, 1024), normalized=torch.zeros(1, 43840))
    graphs = {
        'dit': (Step, 'noise t style ref_mel prompt regulator', 'velocity'),
        'hift': (HiFT, 'mel phase excitation', 'f0 source waveform crop'),
        'regulator': (Regulate, 'xlsr', 'regulator'),
        'xlsr': (Semantic, 'normalized', 'xlsr'),
        'prepare': (Prepare, 'reference', 'style ref_mel prompt'),
    }
    for name, (cls, args, outputs) in graphs.items():
        if only and name not in only:
            continue
        model = cls(net).eval()
        fold(model)
        print('export', name, flush=True)
        path = root / (name + '.onnx')
        torch.onnx.export(model, tuple(inputs[k] for k in args.split()), path,
                          input_names=args.split(), output_names=outputs.split(), opset_version=18,
                          dynamo=False, external_data=False)
        print(name, path.stat().st_size, flush=True)
    manifest = dict(schema='vm-ort/2', version='tiny-120-60-10-07-f32-v2', synthetic=False)
    for name in graphs:
        with (root / (name + '.onnx')).open('rb') as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(4 << 20), b''):
                digest.update(chunk)
            manifest[name + '_sha256'] = digest.hexdigest()
    data = (json.dumps(manifest, indent=2) + '\n').encode()
    (root / 'manifest.json').write_bytes(data)
    print(hashlib.sha256(data).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('--only', nargs='+')
    args = parser.parse_args()
    export(args.out, args.only)
