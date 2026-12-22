"""Build the desktop model bundles or the separate Linux CLI."""
from bundle import sha, stage
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile


def run(*args):
    subprocess.run(args, check=True)


def output(*args):
    return subprocess.check_output(args).decode('utf-8')


def notices(dest, package):
    # Resolve normal dependencies for this native executable, excluding tests.
    tree = output('cargo', 'tree', '--locked', '-p', package, '-e', 'normal',
                  '--prefix', 'none', '--no-dedupe', '--format', '{p}')
    selected = {tuple(line.split()[:2]) for line in tree.splitlines()}
    host = next(s.split()[1] for s in output('rustc', '-vV').splitlines() if s.startswith('host:'))
    meta = json.loads(output('cargo', 'metadata', '--locked', '--format-version', '1', '--filter-platform', host))
    target = dest / 'Notices'
    shutil.copytree('notices', target)
    for f in ['RNNoise-COPYING.txt', 'NNNOISELESS.md']:
        shutil.copyfile(Path('crates/voice-audio') / f, target / f)
    lines = []
    for dep in meta['packages']:
        name, version = dep['name'], dep['version']
        if not dep['source'] or (name, 'v' + version) not in selected:
            continue
        if not dep['license']:
            raise ValueError(name)
        root = Path(dep['manifest_path']).parent
        files = [p for p in root.iterdir() if p.is_file() and p.name.lower().startswith(
            ('license', 'licence', 'notice', 'copying', 'copyright', 'unlicense'))]
        if name == 'mlx-sys':
            files.append(root / 'src/mlx-c/LICENSE')
        if not files and 'Apache-2.0' not in dep['license'] and not name.startswith(
                ('objc2', 'objc-sys', 'block2', 'rust-i18n-', 'seahash', 'taffy')):
            raise ValueError(f'Review missing license text for {name}')
        for f in files:
            shutil.copyfile(f, target / f'{name}-{version}-{f.name}')
        lines.append(f"{name} {version}  {dep['license']}  https://crates.io/crates/{name}/{version}")
    if not any(s.startswith('nnnoiseless 0.5.2 ') for s in lines):
        raise ValueError('Check dependency inventory')
    if sys.platform == 'darwin':
        for root in sorted(Path(os.environ['VM_DEPS']).glob('*')):
            if root.is_dir() and root.name.startswith(('mlx-0.', 'gguf-tools-', 'json-3.', 'fmt-12.', 'metal-cpp')):
                license_file = next(p for p in root.iterdir() if p.name.startswith('LICENSE'))
                shutil.copyfile(license_file, target / (root.name + '.txt'))
    (target / 'dependencies.txt').write_text('\n'.join(sorted(lines)) + '\n', encoding='utf-8')


def build():
    mac = sys.platform == 'darwin'
    windows = sys.platform == 'win32'
    system = {('darwin', 'arm64'): 'macos-arm64', ('win32', 'amd64'): 'windows-x64',
              ('linux', 'x86_64'): 'linux-x64-cli'}[sys.platform, platform.machine().lower()]
    package = 'voice-mocker-desktop' if mac or windows else 'voice-mocker'
    version = tomllib.loads(Path('apps/desktop/Cargo.toml').read_text())['package']['version']
    desktop = mac or windows
    edition = 'full-' if desktop else ''
    name = f'Voice-Mocker-{version}-preview.2-{edition}{system}'
    exe = package + ('.exe' if windows else '')
    os.environ.setdefault('CARGO_PROFILE_RELEASE_STRIP', 'symbols')
    os.environ.setdefault('CARGO_PROFILE_RELEASE_OPT_LEVEL', '2')
    # Keep checkout and local registry paths out of panic messages in public builds.
    flags = os.environ.get('RUSTFLAGS', '').split()
    for source, label in [(Path.cwd(), 'voice-mocker'), (Path.home(), 'build')]:
        flags.append(f'--remap-path-prefix={source}={label}')
    os.environ['CARGO_ENCODED_RUSTFLAGS'] = '\x1f'.join(flags)
    run('cargo', 'build', '--release', '--locked', '-p', package)
    binary = Path(os.getenv('CARGO_TARGET_DIR', 'target')) / 'release' / exe
    out = Path('out').resolve()
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / name
        root.mkdir()
        for f in ['LICENSE', 'README.md', 'THIRD_PARTY.md', 'MODELS.md', 'CHANGELOG.md', 'BUILD.md', 'CONTRIBUTING.md']:
            shutil.copyfile(f, root / f)
        notices(root, package)
        relative = Path(exe)
        if mac:
            app = root / 'Voice Mocker.app'
            resources = app / 'Contents/Resources'
            resources.mkdir(parents=True)
            assets = Path('apps/desktop/resources/macos')
            shutil.copyfile(assets / 'Info.plist', app / 'Contents/Info.plist')
            shutil.copyfile(assets / 'VoiceMocker.icns', resources / 'VoiceMocker.icns')
            shutil.copyfile(Path(os.environ['MLX_RS_METAL_PATH']) / 'mlx.metallib', resources / 'mlx.metallib')
            relative = Path('Voice Mocker.app/Contents/MacOS') / exe
            (root / relative).parent.mkdir()
        shutil.copy2(binary, root / relative)
        if desktop:
            stage(root, mac)
        if mac:
            run('plutil', '-lint', app / 'Contents/Info.plist')
            run('codesign', '--force', '--sign', '-', '--timestamp=none', '--entitlements',
                assets / 'audio.entitlements', app)
        archive = out / (name + '.zip')
        files = sorted(p for p in root.rglob('*') if p.is_file())
        with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for f in files:
                z.write(f, f.relative_to(tmp))
        unpack = Path(tmp) / 'verify'
        if windows:
            with zipfile.ZipFile(archive) as z:
                z.extractall(unpack)
        else:
            run('unzip', '-qq', archive, '-d', unpack)
        for f in files:
            if sha(f) != sha(unpack / f.relative_to(tmp)):
                raise ValueError(f.name)
        if mac:
            run('codesign', '--verify', '--strict', unpack / name / app.name)
        actual = output(unpack / name / relative, '--version').strip()
        if actual != f'{package} {version}':
            raise ValueError(actual)
        if desktop:
            report = json.loads(output(unpack / name / relative, 'verify-bundle'))
            if report.get('verified') is not True:
                raise ValueError('Extracted model verification failed')
            print('Verified extracted model', report['pack_sha256'])
        digest = sha(archive)
        archive.with_suffix('.zip.sha256').write_bytes(f'{digest}  {archive.name}\n'.encode())
        print(actual, archive.name, digest)


if __name__ == '__main__':
    build()
