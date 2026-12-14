"""r03 acceptance and measurement checks on isolated local socket pairs."""
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
import json
import re
import socket
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import TestCase
from unittest.mock import patch

from mgpd_direct.acceptance import BenchProfile
from mgpd_direct.commission import Commission
from mgpd_direct.fclk_analysis import analyze_bank
from mgpd_direct.matrix import Counter
from mgpd_direct.engine import PhysicalFrame
from mgpd_direct.protocol import BagetTransport, Opcode, SafetyError, SpiClocks, fclk_payloads
from mgpd_direct.sequence_plan import CANDIDATE_25_5, REFERENCE_CLOCKS, Point, SequencePlan, kipix_target

from test_physical_acceptance import DCR, OMR, MAP, WIRE_CFG, WIRE_COUNTERS, FragmentedControl, local_peer

KIPIX = bytes.fromhex('0380' * 16 + '56a3' + '0580' * 13)
_CHANGED_CFG = bytearray(WIRE_CFG)
_CHANGED_CFG[74] = _CHANGED_CFG[78] = 1
_CLOCK_25 = bytes.fromhex('03ff 1080 1180 1280 1380 1480 1580 1680 1780 b7c0 1a00 1b01 1c00 1d10 1e00'
                         '1f00 2000 2100 b1a0 100f 2ae4 2bf8 2c00 2d10 2e00 2ff0 30b7 3100 a500 03fe')
_SPI = re.compile(rb'SPI (READ|WRITE) CMD (\d+) ADDR (\d+) SIZE (\d+) FRQ (\d+) MHz\r\n')


class SequencePeer:
    def __init__(self, ctl, data, fault=''):
        self.ctl, self.data, self.fault = ctl, data, fault
        self.icr, self.ctrl, self.kipix = 0x01550200, 0, bytearray(KIPIX)
        self.pol, self.dcr = 0, DCR
        self.rx = []
        self.cfg = []
        self.shots = []
        self.i2c = []
        self.kipix_writes = []
        self.err = None

    def reply(self, body):
        for start in range(0, len(body), 107):
            self.ctl.sendall(body[start:start+107])

    def exact(self, count):
        body = bytearray()
        while len(body) < count:
            part = self.ctl.recv(min(103, count-len(body)))
            if not part:
                raise EOFError('request body incomplete')
            body.extend(part)
        return bytes(body)

    def serve(self):
        try:
            while True:
                h = bytearray()
                while not h.endswith(b'\r\n'):
                    octet = self.ctl.recv(1)
                    if not octet:
                        return
                    h.extend(octet)
                line = bytes(h)
                self.rx.append(line)
                if line == b'STATUS\r\n':
                    self.reply(b'STATUS\nFIRMWARE VERSION: v2.00 2026.07.30 17:30\nDEMO MODE: OFF\nADAPTER BOARD: PRESENT V.01\r\n')
                elif line == b'GET_PINS\r\n':
                    self.reply(f'GET_PINS BP=1 VD=1 VA=1 SS=1 PCB=1 SHTR=0 CTRL={self.ctrl} POL={self.pol}\r\n'.encode())
                elif line in (b'SET_PINS CTRL 0\r\n', b'SET_PINS CTRL 1 F=100 W=5000\r\n'):
                    self.ctrl = int(line.startswith(b'SET_PINS CTRL 1'))
                    self.reply(line)
                elif line in (b'SET_PINS POLARITY 0\r\n',b'SET_PINS POLARITY 1\r\n'):
                    assert self.icr == 0x01550200
                    self.pol = int(line.split()[-1])
                    self.reply(line)
                elif line.startswith(b'SET_PINS SHUTTER 1 TIME '):
                    assert self.icr == 0x01550200
                    self.shots.append((self.ctrl, bytes(self.kipix)))
                    self.icr = 0x04400200
                    self.reply(line)
                elif line.startswith(b'I2C WRITE ADDR 96 SIZE '):
                    self.i2c.append(self.exact(int(line.split()[-1])))
                    if self.fault == 'group_nack' and len(self.i2c[-1]) > 2:
                        self.reply(line[:-2] + b' I2C TRANSFER FAILURE socket read\r\n')
                        continue
                    self.reply(line)
                else:
                    command = _SPI.fullmatch(line)
                    assert command is not None, line
                    direction, op, address, count, hz = command.groups()
                    if direction == b'READ':
                        body = self._read(int(op), int(address))
                        assert len(body) == int(count)
                        self.reply(line+body)
                    else:
                        body = self.exact(int(count))
                        if self._write(int(op), int(address), body) is False:
                            return
                        self.reply(line)
        except (BrokenPipeError, ConnectionResetError) as error:
            if not self.fault:
                self.err = error
        except BaseException as error:
            self.err = error
        finally:
            self.ctl.close()
            self.data.close()

    def _read(self, opcode, address):
        if opcode in (85, 86, 87):
            assert self.icr >> 24 == 5
            if opcode == 87:
                self.icr = 0x01550200
            return WIRE_COUNTERS[opcode-85]
        return {0: self.icr.to_bytes(4, 'little'), 32: bytes([OMR[0] | (self.pol << 4)]) + OMR[1:], 4096: self.dcr,
                32768: bytes(self.kipix), 64204: bytes.fromhex('02 ee ff c0')}[address]

    def _write(self, opcode, address, data):
        if opcode == 120:
            assert data in (WIRE_CFG, _CHANGED_CFG) and address == 4660
            self.cfg.append(data)
            self.icr = 0x17950000
        elif opcode == 18:
            assert address in (0x8020, 0x8021, 0x803C)
            self.kipix_writes.append((address, data[0]))
            if address != 0x803C:
                self.kipix[address-0x8000] = data[0]
            if self.fault == 'drop_dac':
                return False
        elif address == 0:
            self.icr = {0x01550201: 0x07550000, 0x07550000: 0x07550000, 0x07550100: 0x07550000,
                        0x17550000: 0x17550000, 0x37950000: 0x0B550000, 0x0B550200: 0x01550200,
                        0x44400200: 0x05400200, 0x01550200: 0x01550000,
                        0x01550400: 0x0B550000}[int.from_bytes(data, 'little')]
        elif address == 4096:
            assert self.icr >> 24 == 7
            assert data[:3] == self.dcr[:3] and data[4:] == self.dcr[4:]
            assert (data[3] ^ self.dcr[3]) & 0xC0 == 0
            self.dcr = data
        else:
            assert data == OMR and address == 32


@contextmanager
def sequence_peer(fault=''):
    a,b = socket.socketpair()
    c,d = socket.socketpair()
    peer = SequencePeer(b,d,fault)
    thread = Thread(target=peer.serve, daemon=True)
    thread.start()
    try:
        with patch('socket.create_connection', side_effect=[FragmentedControl(a), c]):
            yield peer
    finally:
        a.close()
        c.close()
        thread.join(timeout=3)
        if peer.err or thread.is_alive():
            raise AssertionError(peer.err or 'synthetic local peer did not finish')


class SequencePlanTests(TestCase):
    def test_num_bit_masks_and_kipix_preservation(self):
        point = Point('matrix', num=((0,16,'CMPD_TR',3),))
        self.assertEqual(MAP.words[16] ^ point.matrix(MAP).words[16], 3 << 12)
        updated = kipix_target(KIPIX, {'DAC_CMP_D': 0x349})
        self.assertEqual(updated[:32], KIPIX[:32])
        self.assertEqual(updated[32:34], b'\x49\xb3')
        self.assertEqual(updated[34:], KIPIX[34:])
        for name,value in [('DAC_CMP_BIAS_LSB',350), ('DAC_CMP_VB5',700), ('DAC_CMP_D',1024)]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                Point(name, dac={name: value})
        for num in [(0,15,'CMPD_TR',16), (0,16,'GAIN',16), (0,16,'CMPD_TR',32)]:
            with self.subTest(num=num), self.assertRaises(ValueError):
                Point('bad',num=(num,))
        self.assertEqual(SequencePlan((point,), nominal_bias_lsb=300).dacs(point), {'DAC_CMP_BIAS_LSB':300})

    def test_stock_25_bank_and_contiguous_i2c_budget(self):
        self.assertEqual(b''.join(fclk_payloads(25)), _CLOCK_25)
        for mhz in (5,25,100):
            original = fclk_payloads(mhz)
            groups = fclk_payloads(mhz, grouped=True)
            self.assertEqual(len(original),30)
            self.assertEqual(len(groups),9)
            self.assertEqual(tuple(bytes((p[0]+i, value)) for p in groups for i,value in enumerate(p[1:])), original)
            self.assertEqual((groups[0],groups[4],groups[-1]), (b'\x03\xff', b'\xb1\xa0', b'\x03\xfe'))
        self.assertAlmostEqual(analyze_bank(25)['calculated_mhz_at_25mhz'],25,places=2)

    def test_frequency_per_transaction_and_kind(self):
        class Echo:
            def send(self, packet, timeout):
                self.sent = packet
                header, _, _ = packet.partition(b'\r\n')
                self.response = header + b'\r\n'
                fields = header.split()
                if fields[1] == b'READ':
                    self.response += bytes(int(fields[7]))

            def recv(self, size, timeout):
                return self.response

        link = Echo()
        transport = BagetTransport(link, sclk=SpiClocks(2, 3, 5))
        transport.spi_read(Opcode.READ_BYTE, 0x8020, 1)
        self.assertTrue(link.sent.endswith(b'FRQ 2 MHz\r\n'))
        transport.spi_write(Opcode.WRITE_MATRIX_CFG, 4660, WIRE_CFG)
        self.assertIn(b'FRQ 3 MHz\r\n', link.sent)
        transport.spi_read(Counter.HIGH, 4660, 2048)
        self.assertTrue(link.sent.endswith(b'FRQ 5 MHz\r\n'))
        transport.spi_read(Counter.HIGH, 4660, 2048, sclk_mhz=7)
        self.assertTrue(link.sent.endswith(b'FRQ 7 MHz\r\n'))
        with self.assertRaises(ValueError):
            transport.spi_read(Counter.HIGH, 4660, 2048, sclk_mhz=0)

    def test_fast_flags_independent_and_default_off(self):
        point = Point('standard')
        default = SequencePlan((point,))
        self.assertEqual(default.clocks, REFERENCE_CLOCKS)
        self.assertEqual(default.capabilities, {'sequence'})
        for flag in ('skip_reload','omit_500ms','omit_50ms','hold_fclk','group_i2c'):
            plan = replace(default, mode='DIRECT_FAST', **{flag:True})
            self.assertEqual(plan.capabilities, {'sequence', f'fast:{flag}'})
        candidate = replace(default, clocks=CANDIDATE_25_5)
        self.assertEqual(candidate.capabilities, {'sequence', f'clock:{CANDIDATE_25_5.digest}'})


class CommissionTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.owner = self.root/'owner'
        self.note = self.root/'simulated-evidence.txt'
        self.note.write_text('TEST FIXTURE ONLY. NO HARDWARE ACCEPTANCE.\n', encoding='ascii')
        bench = BenchProfile('192.0.2.15', '2.00', 1, '', 'test fixture', 'test only', True, True, 'test handoff',
                          shutter_idle=0, dcr_hex=DCR.hex(), snapshot_evidence='test stock payload',
                          niisi_policy='v05_zero_confirmed', icr_and_trailer_reference='test ICR',
                          reset_preserves_init=False, config_enable_before_cfg=True, config_enable_after_cfg=True,
                          fclk_reference='test FCLK', stimulus_reference='test CTRL')
        template = self.root/'bench.template.json'
        template.write_text(json.dumps(asdict(bench)),encoding='utf-8')
        self.work = Commission.initialize(self.root/'work', template)
        raw = self.root/'fixture.payload'
        raw.write_bytes(WIRE_CFG)
        self.work.import_matrix(raw, 'payload')

    def approve(self):
        return self.work.review(self.note, decision='pass', reference='unit-test simulation only')

    def start(self, stage, plan=None, **extra):
        return self.work.run(stage, authorize=stage, plan_path=plan, state_root=self.owner, **extra)

    def baseline(self):
        for stage in ('diagnose','configure','clock','background','signal'):
            with local_peer():
                self.start(stage)
            self.approve()
        with sequence_peer() as peer:
            result = self.start('baseline')
        self.assertFalse(peer.cfg)
        self.assertFalse(peer.i2c)
        self.assertEqual(result['kipix_hex'], KIPIX.hex())
        self.approve()

    def plan(self, plan):
        path = self.root/'plan.json'
        path.write_text(json.dumps(asdict(plan)),encoding='utf-8')
        return path

    def grant(self, key, codes=()):
        return self.work.grant(key, self.note, reference='local simulated test', attest_measured=True, codes=codes)

    def test_never_dials_before_earlier_review_or_explicit_authorization(self):
        with patch('socket.create_connection') as dial:
            with self.assertRaises(SafetyError):
                self.work.run('diagnose',authorize='',state_root=self.owner)
            with self.assertRaises(SafetyError):
                self.start('configure')
            dial.assert_not_called()
        with local_peer():
            self.start('diagnose')
        self.assertEqual(self.work.status()['next'],['review'])
        with patch('socket.create_connection') as dial:
            with self.assertRaises(SafetyError):
                self.start('configure')
            dial.assert_not_called()
        self.approve()
        self.assertEqual(self.work.profile('configure')['snapshot_sha256'],MAP.digest)

    def test_import_gui_and_compare_payload_rejects_mismatched_images(self):
        bench = self.work.settings
        path = self.root/'stock.cfg'
        path.write_text('SILA MGPD CONFIGURATION FILE VERSION 2.00\n' + ''.join(
            f'[{i} R{i//32} C{i%32}] 0 0 150 0 0 0 0 0 0x{value:08x}\n' for i,value in enumerate(MAP.words)))
        different = self.root/'different.payload'
        different.write_bytes(_CHANGED_CFG)
        work = Commission.initialize(self.root/'verify-import',bench)
        with self.assertRaisesRegex(SafetyError,'word differences'):
            work.import_matrix(path, 'gui', compare_payload=different)
        report = work.import_matrix(path, 'gui', compare_payload=self.root/'fixture.payload')
        self.assertEqual(report['pixels'],1024)
        self.assertEqual(report['raw_override_count'],1024)
        self.assertFalse(report['applied_state_verified'])

    def test_trial_and_sequence_campaign_with_masked_dac_and_num(self):
        self.baseline()
        trial = self.plan(SequencePlan((Point('dac', dac={'DAC_CMP_D':0x349}),)))
        with sequence_peer() as peer:
            result = self.start('trial', trial, trial_note=self.note)
        self.assertEqual(result['qualification'],'dac:DAC_CMP_D')
        self.assertEqual(peer.kipix_writes,[(0x8020,0x49),(0x8021,0xB3),(0x8020,0x56),(0x8021,0xA3)])
        self.assertEqual(peer.shots[0][1][32:34],b'\x49\xb3')
        self.assertEqual(bytes(peer.kipix),KIPIX)
        self.approve()
        trial = self.plan(SequencePlan((Point('sequence-1'),Point('sequence-2'))))
        with sequence_peer():
            self.start('trial',trial,trial_note=self.note)
        self.approve()
        self.grant('num:CMPD_TR',(3,))
        untested = self.plan(SequencePlan((Point('unapproved-code', dac={'DAC_CMP_D':0x34A}),)))
        with patch('socket.create_connection') as dial, self.assertRaisesRegex(SafetyError,'unapproved code coverage'):
            self.start('campaign',untested)
        dial.assert_not_called()
        plan = self.plan(SequencePlan((Point('one', dac={'DAC_CMP_D':0x349}, num=((0,16,'CMPD_TR',3),)),
                                      Point('two', stimulus=True))))
        with sequence_peer() as peer:
            result = self.start('campaign',plan)
        self.assertEqual(peer.cfg, [_CHANGED_CFG, WIRE_CFG])
        self.assertEqual([x[0] for x in peer.shots],[0,1])
        self.assertEqual(len(result['completed_points']),2)
        self.assertEqual(len({p['attempt_id'] for p in result['completed_points']}),2)
        attempt = self.work._attempts()[-1]
        for point in result['completed_points']:
            self.assertEqual(PhysicalFrame.load(attempt/(point['attempt_id']+'.frame')).buffers, WIRE_COUNTERS)

    def test_candidate_clocks_and_each_optimization_need_admission(self):
        self.baseline()
        trial = self.plan(SequencePlan((Point('a'),Point('b'))))
        with sequence_peer():
            self.start('trial',trial,trial_note=self.note)
        self.approve()
        plan = SequencePlan((Point('a'), Point('b')), clocks=CANDIDATE_25_5, mode='DIRECT_FAST',
                            skip_reload=True, omit_500ms=True, omit_50ms=True, hold_fclk=True, group_i2c=True)
        path = self.plan(plan)
        with patch('socket.create_connection') as dial:
            with self.assertRaisesRegex(SafetyError,'unapproved capabilities'):
                self.start('campaign',path)
            dial.assert_not_called()
        for feature in plan.capabilities - {'sequence'}:
            self.grant(feature)
        with sequence_peer() as peer:
            self.start('campaign',path)
        self.assertEqual(len(peer.cfg),1)
        self.assertEqual(len(peer.shots),2)
        self.assertEqual(len(peer.i2c),18)
        self.assertEqual(peer.i2c[:9],list(fclk_payloads(25,grouped=True)))
        self.assertIn(b'SPI READ CMD 85 ADDR 4660 SIZE 2048 FRQ 5 MHz\r\n',peer.rx)
        self.assertNotIn(b'GOODBYE\r\n',peer.rx)
        self.approve()
        split = replace(REFERENCE_CLOCKS, exposure=25, sclk=SpiClocks(2, 3, 5))
        self.grant(f'clock:{split.digest}')
        path = self.plan(SequencePlan((Point('split'),), clocks=split))
        with sequence_peer() as peer:
            self.start('campaign',path)
        self.assertEqual(peer.i2c, [packet for mhz in (5,25,5,100) for packet in fclk_payloads(mhz)])
        self.assertIn(b'SPI WRITE CMD 120 ADDR 4660 SIZE 4100 FRQ 3 MHz\r\n',peer.rx)
        self.assertIn(b'SPI READ CMD 3 ADDR 4096 SIZE 14 FRQ 2 MHz\r\n',peer.rx)

    def test_grouped_i2c_short_read_stops_before_shutter(self):
        self.baseline()
        path = self.plan(SequencePlan((Point('proof-1'),Point('proof-2'))))
        with sequence_peer():
            self.start('trial',path,trial_note=self.note)
        self.approve()
        self.grant('fast:group_i2c')
        path = self.plan(SequencePlan((Point('group'),), mode='DIRECT_FAST', group_i2c=True))
        with sequence_peer(fault='group_nack') as peer, self.assertRaisesRegex(RuntimeError,'I2C TRANSFER FAILURE'):
            self.start('campaign',path)
        self.assertEqual(len(peer.i2c),2)
        self.assertFalse(peer.shots)
        self.assertTrue(self.work.status()['recovery_required'])

    def test_failure_after_dac_write_latches_and_does_not_restore(self):
        self.baseline()
        path = self.plan(SequencePlan((Point('dac',dac={'DAC_CMP_D':0x349}),)))
        with sequence_peer(fault='drop_dac') as peer, self.assertRaises((OSError, EOFError)):
            self.start('trial',path,trial_note=self.note)
        self.assertEqual(peer.kipix_writes,[(0x8020,0x49)])
        self.assertFalse(peer.shots)
        self.assertEqual(self.work.status()['next'],['diagnose'])
        self.assertTrue(self.work.status()['recovery_required'])
        with patch('socket.create_connection') as dial, self.assertRaises(SafetyError):
            self.start('diagnose')
        dial.assert_not_called()
