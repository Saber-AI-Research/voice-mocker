"""Verify local files. Only --fetch downloads, never deserialize checkpoints here."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import urllib.request


def verify(path, expected):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError(f'SHA-256 mismatch for {path.name}')


def prepare(directory, fetch=False):
    for name, pin in json.loads(Path(__file__).with_suffix('.json').read_text()).items():
        path = directory / name
        if fetch and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                part = Path(tmp) / path.name
                with urllib.request.urlopen(pin['url'], timeout=90) as src, part.open('xb') as dst:
                    shutil.copyfileobj(src, dst)
                verify(part, pin['sha256'])
                path.hardlink_to(part)
        verify(path, pin['sha256'])
        print(name, 'OK')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch', action='store_true', help='Download missing inputs after reviewing MODELS.md')
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    prepare(args.directory, args.fetch)
