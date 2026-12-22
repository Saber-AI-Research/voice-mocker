"""Stage only pinned desktop inference resources. Never install or execute a wheel."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile

MODEL = ('https://github.com/Saber-AI-Research/voice-mocker/releases/download/models-tiny-1/Voice-Mocker-Tiny-1.zip',
         'f6139c8208c3ecd628093ebeb221162473ef8d702cf036178792160e52be5738')
ORT_MAC = ('https://files.pythonhosted.org/packages/44/be/467b00f09061572f022ffd17e49e49e5a7a789056bad95b54dfd3bee73ff/onnxruntime-1.23.2-cp311-cp311-macosx_13_0_arm64.whl',
           '6f91d2c9b0965e86827a5ba01531d5b669770b01775b23199565d6c1f136616c')
ORT_WIN = ('https://files.pythonhosted.org/packages/4a/93/aba75358133b3a941d736816dd392f687e7eab77215a6e429879080b76b6/onnxruntime-1.23.2-cp313-cp313-win_amd64.whl',
           '1f9cc0a55349c584f083c1c076e611a7c35d5b867d5d6e6d6c823bf821978088')
CUBLAS = ('https://files.pythonhosted.org/packages/45/a1/a17fade6567c57452cfc8f967a40d1035bb9301db52f27808167fbb2be2f/nvidia_cublas_cu12-12.9.1.4-py3-none-win_amd64.whl',
          '1e5fee10662e6e52bd71dec533fbbd4971bb70a5f24f3bc3793e5c2e9dc640bf')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def extract(pin, entries):
    url, expected = pin
    cache = Path('target/bundle-inputs')
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / url.rsplit('/', 1)[1]
    if not archive.exists():
        part = archive.with_suffix('.part')
        subprocess.run(['curl', '-fsSL', '--retry', '3', '-o', str(part), url], check=True)
        if sha(part) != expected:
            raise ValueError(f'Invalid download: {archive.name}')
        part.replace(archive)
    elif sha(archive) != expected:
        raise ValueError(f'Invalid cached input: {archive.name}')
    with ZipFile(archive) as z:
        for member, dest in entries.items():
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as src, dest.open('xb') as out:
                shutil.copyfileobj(src, out, 1024 * 1024)


def stage(root, mac):
    contents = root / 'Voice Mocker.app/Contents' if mac else root
    resources = contents / 'Resources'
    notices = root / 'Notices'
    assets = ['mixed.vmpack', 'manifest.json', 'prepare.onnx']
    if not mac:
        assets.append('tiny.cubin')
    extract(MODEL, {name: resources / name for name in assets})
    manifest = json.loads((resources / 'manifest.json').read_bytes())
    if manifest['synthetic'] is not False or sha(resources / 'prepare.onnx') != manifest['prepare_sha256']:
        raise ValueError('Invalid reference encoder')
    shutil.copyfile('scripts/models.json', notices / 'models.json')
    runtime = 'libonnxruntime.1.23.2.dylib' if mac else 'onnxruntime.dll'
    extract(ORT_MAC if mac else ORT_WIN, {
        'onnxruntime/capi/' + runtime: (contents / 'Frameworks' if mac else resources) / runtime,
        'onnxruntime/LICENSE': notices / 'ORT.txt',
        'onnxruntime/ThirdPartyNotices.txt': notices / 'ORT-ThirdParty.txt',
    })
    if not mac:
        extract(CUBLAS, {
            'nvidia/cublas/bin/cublasLt64_12.dll': resources / 'cublasLt64_12.dll',
            'nvidia_cublas_cu12-12.9.1.4.dist-info/licenses/License.txt': notices / 'cuBLAS.txt',
        })
