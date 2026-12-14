"""Per-operation elapsed time and wire byte counts. All groups are named explicitly."""
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter


@dataclass
class Bucket:
    count: int = 0
    seconds: float = 0.
    sent_bytes: int = 0
    received_bytes: int = 0
    failures: int = 0


class OperationProfile:
    def __init__(self):
        self.operations = defaultdict(Bucket)

    def record(self, name, elapsed, sent=0, received=0, ok=True):
        entry = self.operations[name]
        entry.count += 1
        entry.seconds += elapsed
        entry.sent_bytes += sent
        entry.received_bytes += received
        entry.failures += int(not ok)

    @contextmanager
    def measure(self, name):
        start = perf_counter()
        success = False
        try:
            yield
            success = True
        finally:
            self.record(name, perf_counter()-start, ok=success)

    def exchange(self, line, elapsed, sent, received, ok):
        if line.startswith(b'SPI '):
            _, direction, _, opcode, _, address, _, _, _, _, _ = line.split()
            item = {b'0': 'ICR', b'32': 'OMR', b'4096': 'DCR', b'32768': 'KIPIX',
                    b'64204': 'CHIP_ID'}.get(address, 'KIPIX_BYTE')
            item = {b'120': 'CFG', b'85': 'FIFO_LOW', b'86': 'FIFO_MID', b'87': 'FIFO_HIGH'}.get(opcode, item)
            group = f'wire:SPI_{direction.decode()}_{item}'
        elif line.startswith(b'I2C '):
            group = 'wire:I2C_SIZE_' + line.split()[-1].decode()
        elif line.startswith(b'SET_PINS '):
            group = 'wire:' + line.split()[1].decode()
        else:
            group = 'wire:' + line.strip().decode('ascii')
        self.record(group, elapsed, sent, received, ok)

    def document(self, origin):
        return {'origin': origin, 'nested_intervals_not_additive': True,
                'operations': {name: vars(entry).copy() for name, entry in sorted(self.operations.items())}}
