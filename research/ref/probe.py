"""Local CPU adapter for Seed-VC Tiny's upstream model API (GPL-3.0)."""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
SEED = ROOT / 'models/seed-vc'
WEIGHTS = ROOT / 'models/weights'
REVISION = '51383efd921027683c89e5348211d93ff12ac2a8'


def load():
    sys.path.insert(0, str(ROOT / 'scripts'))
    from models import prepare
    prepare(WEIGHTS)
    revision = subprocess.check_output(['git', '-C', SEED, 'rev-parse', 'HEAD'], text=True)
    if revision.strip() != REVISION or subprocess.check_output(['git', '-C', SEED, 'status', '--porcelain']):
        raise ValueError('Use an unmodified checkout of Seed-VC at ' + REVISION)
    sys.path.insert(0, str(SEED))
    import torch
    import yaml
    from transformers import Wav2Vec2Model
    from modules.audio import mel_spectrogram
    from modules.commons import build_model, load_checkpoint, recursive_munch
    from modules.campplus.DTDNN import CAMPPlus
    from modules.hifigan.generator import HiFTGenerator
    from modules.hifigan.f0_predictor import ConvRNNF0Predictor

    cfg = yaml.safe_load((WEIGHTS / 'config_dit_mel_seed_uvit_xlsr_tiny.yml').read_bytes())
    params = recursive_munch(cfg['model_params'])
    params.dit_type = 'DiT'
    model = build_model(params, stage='DiT')
    load_checkpoint(model, None, WEIGHTS / 'DiT_uvit_tat_xlsr_ema.pth')
    model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)
    speaker = CAMPPlus(feat_dim=80, embedding_size=192)
    hift = yaml.safe_load((SEED / 'configs/hifigan.yml').read_bytes())
    vocoder = HiFTGenerator(**hift['hift'], f0_predictor=ConvRNNF0Predictor(**hift['f0_predictor']))
    for module, file in [(speaker, 'campplus_cn_common.bin'), (vocoder, 'hift.pt')]:
        module.load_state_dict(torch.load(WEIGHTS / file, map_location='cpu', weights_only=True))
        module.eval()
    xlsr = Wav2Vec2Model.from_pretrained(WEIGHTS / 'xlsr', local_files_only=True).eval()
    xlsr.encoder.layers = xlsr.encoder.layers[:12]
    mel_spectrogram(torch.zeros(1, 110250), 1024, 80, 22050, 256, 1024, 0, 8000)
    return SimpleNamespace(model=model, speaker=speaker, vocoder=vocoder, xlsr=xlsr)
