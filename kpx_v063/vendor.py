"""Start the selected Windows client without assuming a command-line CFG syntax."""

from pathlib import Path
import platform
import subprocess

from calibration_campaign.hardware_owner import physical_owner
from mgpd_direct.protocol import SafetyError


def executable(path):
    entry = Path(path).expanduser().resolve(strict=True)
    if entry.suffix.lower() != ".exe" or not entry.is_file():
        raise ValueError("Выберите исполняемый файл MGPDLab (.exe)")
    return entry


def process_identity(path):
    import psutil
    for process in psutil.process_iter(("pid", "exe", "name", "create_time")):
        info = process.info
        if info["exe"] and Path(info["exe"]) == path:
            return info["pid"], info["create_time"]
        if not info["exe"] and (info["name"] or "").casefold() == path.name.casefold():
            raise SafetyError("Не удалось проверить путь запущенного MGPDLab. Проверьте права доступа.")
    return None


def start_vendor(path):
    if platform.system() != "Windows" or not path:
        return None
    target = executable(path)
    from .session import check_vendor_closed
    with physical_owner():
        if existing := process_identity(target):
            return existing
        check_vendor_closed(target)
        process = subprocess.Popen([str(target)], cwd=str(target.parent), shell=False)
    return process.pid, None
