"""Compatibility contract for the sealed scientific and hardware source trees."""

import ast
import hashlib
import json

from .settings import ROOT


def profile_structure_hash(path):
    """Only literal standard values may be edited without resealing code."""
    tree=ast.parse(path.read_text(encoding="utf-8-sig"))
    for node in tree.body:
        names=[t.id for t in node.targets if isinstance(t,ast.Name)] if isinstance(node,ast.Assign) else [node.target.id] if isinstance(node,ast.AnnAssign) and isinstance(node.target,ast.Name) else []
        if path.name=="EO_cfg.py" and "DEFAULT_FIELD_VALUES" in names:
            if not isinstance(node.value,ast.Dict) or not all(isinstance(v,ast.Constant) and type(v.value) is int for v in node.value.values):
                raise ValueError("EO standard fields must be literal integers")
            node.value.values=[ast.Constant(0) for _ in node.value.values]
        if path.name=="EO_cfg.py" and "DAC_code_DL" in names:
            if not isinstance(node.value,ast.Constant) or type(node.value.value) is not int:
                raise ValueError("DL must be a literal integer")
            node.value=ast.Constant(0)
        if path.name=="pixel_matrix.py" and "PX_FIELDS" in names:
            for call in node.value.values:
                for kw in call.keywords:
                    if kw.arg=="default":
                        if not isinstance(kw.value,ast.Constant) or type(kw.value.value) is not int:
                            raise ValueError("Pixel defaults must be literal integers")
                        kw.value=ast.Constant(0)
    return hashlib.sha256(ast.dump(tree,include_attributes=False).encode()).hexdigest()


def verify_release(*, science_only=False, allow_user_profiles=False):
    manifest_path = ROOT / "calibration_campaign" / "release_v102.json"
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    if manifest["contract"] != "kpx-v102-direct-r04" or manifest["historical"] != ["v01","v02","v03","v04","v05"]:
        raise ValueError("Неизвестный контракт совместимости KPX")
    exclusions = {"calibration_campaign_config.py"}
    for section in ("science",) if science_only else ("science", "driver"):
        expected = manifest[section]
        if section == "science":
            actual = {p.relative_to(ROOT).as_posix() for p in (ROOT/"calibration_campaign").glob("*.py")}
            if not actual <= expected.keys():
                raise ValueError("В научном пакете появились файлы вне контракта V10.2")
        else:
            actual = {p.relative_to(ROOT).as_posix() for p in (ROOT/"mgpd_direct").glob("*.py")}
            actual |= {p.relative_to(ROOT).as_posix() for p in (ROOT/"kpx_v063").glob("*.py")}
            if actual != {p for p in expected if p.startswith(("mgpd_direct/","kpx_v063/"))}:
                raise ValueError("Состав аппаратного пакета отличается от контракта V10.2")
        for name, digest in expected.items():
            path = ROOT / name
            if allow_user_profiles and name in manifest.get("editable_profiles",{}):
                if (hashlib.sha256(path.read_bytes()).hexdigest() != digest
                        and profile_structure_hash(path) not in (manifest["editable_profiles"][name],
                            manifest.get("editable_profiles_python312", {}).get(name))):
                    raise ValueError(f"Only default values may be changed: {name}")
                continue
            if name in exclusions or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Файл отличается от контракта V10.2: {name}")
    # The signed release identifies the code used to construct campaign signatures.
    return hashlib.sha256(raw).hexdigest()
