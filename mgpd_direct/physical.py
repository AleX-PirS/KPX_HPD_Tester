"""The original r01 read-only entry point, with the r02 recovery latch."""
from contextlib import ExitStack
from dataclasses import dataclass
from ipaddress import IPv4Address
import json
from pathlib import Path
from threading import Lock

from .protocol import R01_VERSIONS, BagetTransport, SafetyError
from .registers import CHIP_ID, CHIP_ID_VALUE, ICR, OMR, STAND_OMR


_READ_ONLY = frozenset((
    b'STATUS\r\n', b'GET_PINS\r\n',
    b'SPI READ CMD 3 ADDR 64204 SIZE 4 FRQ 1 MHz\r\n',  # 0xFACC
    b'SPI READ CMD 3 ADDR 32 SIZE 6 FRQ 1 MHz\r\n',
    b'SPI READ CMD 3 ADDR 0 SIZE 4 FRQ 1 MHz\r\n',
))
_OWNER = Lock()


@dataclass(frozen=True)
class ReadOnlyProfile:
    ipv4: str
    server_version: str
    adapter_revision: int
    operator: str
    approval_reference: str
    stage: str
    competing_client_closed: bool
    campaign_finished: bool

    def validate(self):
        address = IPv4Address(self.ipv4)
        if address.is_unspecified or address.is_multicast or address.is_loopback or address.is_reserved:
            raise SafetyError('explicit unicast bench address required')
        if self.server_version not in R01_VERSIONS or type(self.adapter_revision) is not int or self.adapter_revision not in (0, 1):
            raise SafetyError('unverified server or adapter revision')
        if self.stage != 'READ_ONLY_AUTHORIZED' or self.competing_client_closed is not True or self.campaign_finished is not True:
            raise SafetyError('read-only acceptance conditions are incomplete')
        if not self.operator.strip() or not self.approval_reference.strip():
            raise SafetyError('read-only acceptance requires operator and approval reference')

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding='utf-8')))


class _ReadOnlyLink:
    def __init__(self, control, data):
        self.control, self.data = control, data

    def send(self, packet, timeout):
        if packet not in _READ_ONLY:
            raise SafetyError('this entry point permits identification reads only')
        self.control.settimeout(timeout)
        self.control.sendall(packet)

    def recv(self, size, timeout):
        self.control.settimeout(timeout)
        return self.control.recv(size)

    def close(self):
        self.control.close()
        self.data.close()


def identify(profile: ReadOnlyProfile, *, authorized=False):
    """Four kinds of passive reads. Operator must first release the bench."""
    if authorized is not True:
        raise SafetyError('explicit authorization flag required')
    profile.validate()
    from .acceptance import _bench_lease, _json_file, _open_pair
    from .engine import Journal

    state_root = Path.home() / '.mgpd-direct-r02'
    with _bench_lease(state_root, profile.ipv4) as marker:
        if marker.exists():
            raise SafetyError('use staged diagnose after an operator-verified recovery')
        identity = dict(stage='identify', ipv4=profile.ipv4, operator=profile.operator)
        _json_file(marker, {**identity, 'outcome': 'in_progress'})
        try:
            (state_root / f'{profile.ipv4}.receipt').unlink(missing_ok=True)
            with ExitStack() as stack:
                control, data = _open_pair(stack, profile.ipv4, Journal())
                transport = BagetTransport(_ReadOnlyLink(control, data))
                status = transport.status()
                if (status.version, status.adapter_revision, status.demo) != (
                    profile.server_version, profile.adapter_revision, False
                ):
                    raise SafetyError('STATUS differs from accepted profile')
                chip_id = transport.read_register(CHIP_ID)
                if chip_id != CHIP_ID_VALUE:
                    raise SafetyError('chip ID differs from C0FFEE02')
                omr = transport.read_register(OMR)
                if omr != STAND_OMR:
                    raise SafetyError(f'OMR differs from the r01 profile: {omr:#014x}')
                result = {'server': status.build, 'adapter_revision': status.adapter_revision,
                          'chip_id': f'{chip_id:08X}', 'omr': f'{omr:012X}',
                          'icr': f'{transport.read_register(ICR):08X}', 'pins': transport.pins()}
            marker.unlink()
            return result
        except BaseException as error:
            _json_file(marker, {**identity, 'outcome': 'recovery_required',
                                'error': str(error), 'error_type': type(error).__name__})
            raise
