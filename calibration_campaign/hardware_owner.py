"""One local physical owner for KPX LEGACY, DIRECT and DIRECT acceptance."""

from contextlib import contextmanager
from pathlib import Path

from .storage import lock


@contextmanager
def physical_owner(*, legacy=False):
    directory = Path.home() / ".mgpd-direct-r02"
    with lock(directory / "kpx-physical-owner.lock"):
        if legacy and any(directory.glob("*.unverified.json")):
            raise RuntimeError("Зафиксировано неподтвержденное состояние DIRECT. Требуется восстановление стенда.")
        yield
