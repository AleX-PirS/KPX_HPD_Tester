"""Offline products from an operator-stopped campaign or a verified export."""

from contextlib import contextmanager
import csv
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
import zipfile

from .settings import SCHEMA, SOFTWARE_VERSION
from .storage import fresh_id, read_json, sha256, write_json


@contextmanager
def archive_source(source):
    with tempfile.TemporaryDirectory(prefix="kpx-export-") as directory, zipfile.ZipFile(source) as archive:
        root = Path(directory)
        names = set()
        for member in archive.infolist():
            parts = PurePosixPath(member.filename)
            if (not parts.parts or parts.is_absolute() or ".." in parts.parts or "\\" in member.filename
                    or ":" in member.filename or stat.S_ISLNK(member.external_attr >> 16)
                    or member.filename in names):
                raise ValueError(f"Недопустимый путь в архиве: {member.filename}")
            if not member.is_dir():
                names.add(member.filename)
        archive.extractall(root)
        with (root/"manifests"/"files.csv").open(newline="", encoding="utf-8") as file:
            manifest = list(csv.DictReader(file))
        paths = {row["path"] for row in manifest}
        if len(paths) != len(manifest) or paths != names - {"manifests/files.csv"}:
            raise ValueError("Состав архива не совпадает с манифестом")
        for record in manifest:
            path = root/record["path"]
            if path.stat().st_size != int(record["bytes"]) or sha256(path) != record["sha256"]:
                raise ValueError(f"Ошибка проверки целостности архива: {record['path']}")
        yield root


def analyze_saved(source, results_root, settings, *, profiler=None):
    source = source.expanduser().resolve()
    if source.is_file():
        with archive_source(source) as extracted:
            return _analyze(extracted, results_root, settings, source, profiler)
    return _analyze(source, results_root, settings, source, profiler)


def _analyze(source, results_root, settings, origin, profiler):
    from .analysis import analyze

    meta = read_json(source/"metadata"/"campaign.json")
    if meta is None:
        raise FileNotFoundError(f"Нет metadata/campaign.json в {origin}")
    if meta.get("schema") != SCHEMA:
        raise ValueError("Версия формата SQLite кампании не поддерживается")
    if source.parent.name == "campaigns" and (source.parent.parent/"references").is_dir():
        reference_root = source.parent.parent
    else:
        reference_root = results_root
    identifier = str(meta["id"])
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,80}",identifier):
        raise ValueError("Некорректный идентификатор кампании")
    destination = results_root/"reanalysis"/(identifier+"-"+fresh_id())
    raw = source/"raw"/"campaign.sqlite"
    if not raw.is_file() and not origin.is_file():
        raise FileNotFoundError("Нет первичной базы raw/campaign.sqlite")
    if not raw.is_file():
        shutil.copytree(source, destination)
        status = "overview_only"
    else:
        shutil.copytree(source/"metadata", destination/"metadata")
        analyze(source, reference_root, settings, destination=destination,profiler=profiler)
        status = "recomputed"
    write_json(destination/"metadata"/"reanalysis.json",
               dict(source=str(origin), status=status, software_version=SOFTWARE_VERSION))
    return destination
