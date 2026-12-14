"""Compatibility contract for the sealed scientific and hardware source trees."""

import hashlib
import json

from .settings import ROOT


def verify_release(*, science_only=False):
    manifest_path = ROOT / "calibration_campaign" / "release_v06.json"
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    if manifest["contract"] != "kpx-v06-direct-r04" or manifest["historical"] != ["v01","v02","v03","v04","v05"]:
        raise ValueError("Неизвестный контракт совместимости KPX")
    exclusions = {"calibration_campaign_config.py"}
    for section in ("science",) if science_only else ("science", "driver"):
        expected = manifest[section]
        if section == "science":
            actual = {p.relative_to(ROOT).as_posix() for p in (ROOT/"calibration_campaign").glob("*.py")}
            if not actual <= expected.keys():
                raise ValueError("В научном пакете появились файлы вне контракта v06")
        else:
            actual = {p.relative_to(ROOT).as_posix() for p in (ROOT/"mgpd_direct").glob("*.py")}
            if actual != {p for p in expected if p.startswith("mgpd_direct/")}:
                raise ValueError("Состав аппаратного пакета отличается от контракта v06")
        for name, digest in expected.items():
            path = ROOT / name
            if name in exclusions or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Файл отличается от контракта v06: {name}")
    return hashlib.sha256(raw).hexdigest()
