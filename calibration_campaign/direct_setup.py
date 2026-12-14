"""Serialized operator controls and a named acquisition profile."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

from mgpd_direct.kpx import Controls
from mgpd_direct.protocol import SpiClocks
from mgpd_direct.sequence_plan import ClockPlan, RunOptions
from .storage import write_json


@dataclass(frozen=True)
class DirectSetup:
    controls: Controls = Controls()
    options: RunOptions = RunOptions()

    @classmethod
    def load(cls, path):
        body = json.loads(Path(path).read_text(encoding="utf-8"))
        if body.pop("schema", None) != "kpx-v06-direct-setup" or set(body) != {"controls","options"}:
            raise ValueError("Неизвестный формат профиля KPX v06")
        options = body["options"]
        clocks = options.pop("clocks")
        sclk = SpiClocks(**clocks.pop("sclk"))
        return cls(Controls(**body["controls"]), RunOptions(clocks=ClockPlan(**clocks, sclk=sclk), **options))

    def save(self, path):
        write_json(Path(path), dict(schema="kpx-v06-direct-setup", **asdict(self)))
