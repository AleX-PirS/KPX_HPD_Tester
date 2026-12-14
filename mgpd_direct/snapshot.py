"""Read v2.05 file images and complete captured configuration payloads."""
from hashlib import sha256
from pathlib import Path
import re

from .matrix import CFG_BYTES, MatrixSnapshot, PIXELS, WIN205_CFG_TRAILER, index, unpack_config

_HEADER = 'SILA MGPD CONFIGURATION FILE VERSION 2.00'
_ROW = re.compile(r'^\[\s*(\d+)\s+R\s*(\d+)\s+C\s*(\d+)\s*\]\s*(.*?)\s*$')
_HEX = re.compile(r'0x[0-9A-Fa-f]{8}\Z')
_DECIMAL = re.compile(r'[0-9]{1,3}\Z')


def import_stock_export(path):
    snapshot, _ = _stock_export(path, allow_gui_fields=False)
    return snapshot


def import_stock_payload(path):
    """Decode the payload of a captured stock SIZE 4100 matrix write."""
    path = Path(path)
    payload = path.read_bytes()
    logical, trailer = payload[:CFG_BYTES], payload[CFG_BYTES:]
    if len(logical) != CFG_BYTES or trailer != WIN205_CFG_TRAILER:
        raise ValueError('expected exactly 4100 bytes with the stock 0D 90 0D 90 trailer')
    payload_digest = sha256(payload).hexdigest()
    return MatrixSnapshot(unpack_config(logical),
        f'MGPDLab 2.05 SPI CFG payload {path.name}, SHA-256={payload_digest}, applied state unverified', False)


def _gui_pixel_word(column, columns):
    if len(columns) != 8 or not all(_DECIMAL.fullmatch(t) for t in columns):
        raise ValueError('invalid GUI field format')
    mask, test, shaping, delay, low, mid1, mid2, high = map(int, columns)
    if max(mask, test, delay) > 1 or max(low, mid1, mid2, high) > 15:
        raise ValueError('GUI field outside supported stock range')
    time_code = {50: 3, 150: 2, 250: 0}.get(shaping)
    if time_code is None:
        raise ValueError('unsupported GUI shaping time')
    if column >= 16:
        return (mask << 8) | (test << 10) | 0x800
    return (mask | (test << 1) | (time_code << 2) | (low << 4) | (mid1 << 8)
            | (mid2 << 12) | (high << 16) | (delay << 20))


def reconstruct_stock_export(path):
    """Reconstruct the exported GUI image; the result still needs proof of being applied."""
    return _stock_export(path, allow_gui_fields=True)


def _stock_export(path, *, allow_gui_fields):
    path = Path(path)
    raw = path.read_bytes()
    # Header, coordinates and hexadecimal words in this export are ASCII.
    lines = raw.decode('utf-8-sig',errors='replace').splitlines()
    if not lines or lines[0].strip() != _HEADER:
        raise ValueError('wrong stock configuration file header')
    words = {}
    derived = [0, 0]
    for line in lines:
        match = _ROW.fullmatch(line.strip())
        if match is None:
            continue
        nominal, row, col = map(int, match.groups()[:3])
        px = index(row,col)
        if nominal != px or px in words:
            raise ValueError(f'wrong or repeated matrix index at row {row}, column {col}')
        columns = match[4].split()
        if len(columns) == 9 and _HEX.fullmatch(columns[-1]):
            value = int(columns[-1], 16)
        elif allow_gui_fields:
            try:
                value = _gui_pixel_word(col, columns)
            except ValueError as error:
                raise ValueError(f'row {row}, column {col}: {error}') from error
            derived[col // 16] += 1
        else:
            raise ValueError(f'no complete raw override at row {row}, column {col}')
        words[px] = value
    if len(words) != PIXELS:
        raise ValueError(f'stock export has {len(words)} complete pixels, expected {PIXELS}')
    checksum = sha256(raw).hexdigest()
    snapshot = MatrixSnapshot(tuple(words[k] for k in range(PIXELS)),
        f'MGPDLab 2.05 GUI export {path.name}, SHA-256={checksum}, applied state unverified', False)
    return snapshot, dict(origin='STOCK_GUI_EXPORT', source_sha256=checksum,
                          derived_niisi=derived[0], derived_mifi=derived[1],
                          raw_override_count=PIXELS-sum(derived), applied_state_verified=False)
