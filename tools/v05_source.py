"""Verify and expand the attached, unchanged KPX v05 distribution."""
from hashlib import sha256
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
import os
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ZIP = Path(os.environ.get('KPX_V05_ARCHIVE', ROOT / 'vendor' / 'KPX_HPD_Tester_calibration_campaign_v05.zip')).expanduser()
DIGEST = 'a97b4014cfc12092f124f6747d4b8a6fb0deac52b33c0672b26c6a5aae8585fa'
EXPECTED_ROOT = 'KPX_HPD_Tester-master'


def _require_archive():
    if not ZIP.is_file():
        raise FileNotFoundError(
            'Historical v05 archive is not bundled. Set KPX_V05_ARCHIVE to the original ZIP path.'
        )


def verify_code_tree(root):
    """Use exactly the shipped scientific and device code for physical acquisition."""
    _require_archive()
    if sha256(ZIP.read_bytes()).hexdigest() != DIGEST:
        raise ValueError('v05 distribution SHA-256 mismatch')
    root = Path(root)
    with zipfile.ZipFile(ZIP) as archive:
        for member in archive.infolist():
            path = PurePosixPath(member.filename).relative_to(EXPECTED_ROOT)
            if not member.is_dir() and path.suffix == '.py':
                local = root.joinpath(*path.parts)
                if not local.is_file() or local.read_bytes() != archive.read(member):
                    raise ValueError(f'v05 Python source differs from the shipped version: {path}')


def unpack(to):
    _require_archive()
    if sha256(ZIP.read_bytes()).hexdigest() != DIGEST:
        raise ValueError('v05 distribution SHA-256 mismatch')
    to = Path(to).resolve()
    target = to / EXPECTED_ROOT
    if target.exists():
        raise FileExistsError(target)
    to.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP) as archive:
        for member in archive.infolist():
            parts = PurePosixPath(member.filename).parts
            if (not parts or parts[0] != EXPECTED_ROOT or '..' in parts or '\\' in member.filename
                    or any(':' in p for p in parts) or (member.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError('unexpected v05 archive path')
        with TemporaryDirectory(dir=to) as work:
            archive.extractall(work)
            (Path(work) / EXPECTED_ROOT).rename(target)
    return target


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    print(unpack(parser.parse_args().destination))
