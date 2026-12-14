"""Autonomous verification through real local byte streams, without TCP connections."""
from contextlib import contextmanager, ExitStack
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import TestCase
from unittest.mock import patch

from mgpd_direct.acceptance import BenchProfile, SocketLink, Stage, _open_pair, run_stage
from mgpd_direct.engine import Journal, PhysicalFrame
from mgpd_direct.fclk_analysis import analyze_bank
from mgpd_direct.matrix import MatrixSnapshot
from mgpd_direct.protocol import ProtocolError, SafetyError
from mgpd_direct.snapshot import import_stock_payload, reconstruct_stock_export
from mgpd_direct.stock_compat import stock_icr_word
from mgpd_direct.registers import Action, Status


DCR = bytes.fromhex('10 17 1e 00 33 00 ae 02 28 02 d7 01 66 01')
OMR = bytes.fromhex('40 00 00 00 08 00')
CLOCK_5 = bytes.fromhex(
    '03ff 1080 1180 1280 1380 1480 1580 1680 1780 b7c0 1a00 1b01 1c00 1d10 1e00'
    '1f00 2000 2100 b1a0 100f 2a42 2b36 2c00 2d58 2e00 2ff3 3060 3100 a500 03fe')
CLOCK_100 = bytes.fromhex(
    '03ff 1080 1180 1280 1380 1480 1580 1680 1780 b792 1ae5 1b02 1c00 1d0d 1eff'
    '1fff 2042 2102 b1a0 104f 2a00 2b01 2c00 2d02 2e00 2f00 3000 3100 a500 03fe')
MAP = MatrixSnapshot(tuple(0x80000000 if i==16 else 1 if i==1023 else 0 for i in range(1024)),
                     'socketpair fixture, no real ASIC source', False)
WIRE_CFG = bytes(2) + b'\x01' + bytes(4092) + b'\x80\x0d\x90\x0d\x90'
WIRE_COUNTERS = (bytes(2047) + b'\x01', b'\x80' + bytes(2047), b'\x00\x00\x80' + bytes(2045))


class FragmentedControl:
    def __init__(self, sock):
        self.sock, self.index = sock, 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.sock.close()

    def __getattr__(self, name):
        return getattr(self.sock, name)

    def recv(self, size):
        window = (1, 2, 63, 317)[self.index % 4]
        self.index += 1
        return self.sock.recv(min(size, window))


class StockPeer:
    """Independent literal v2.00 wire cases and synthetic ASIC status values."""
    def __init__(self, ctl, data, fault='', retain_init=False, enable_readbacks=(True, True)):
        self.ctl, self.data, self.fault = ctl, data, fault
        self.retain_init = retain_init
        self.enable_readbacks = enable_readbacks
        self.icr = 0x01550200
        self.received = []
        self.failure = None
        self.shots = 0
        self.cfg = None
        self.ctrl = 0
        self.clock = bytearray()

    def reply(self, body):
        for offset in range(0, len(body), 97):
            self.ctl.sendall(body[offset:offset+97])

    def exact(self, count):
        payload = bytearray()
        while len(payload) < count:
            chunk = self.ctl.recv(min(17, count-len(payload)))
            if not chunk:
                raise EOFError('request body incomplete')
            payload.extend(chunk)
        return bytes(payload)

    def serve(self):
        try:
            self._serve()
        except (BrokenPipeError, ConnectionResetError):
            if not self.fault:
                self.failure = 'unexpected terminated fixture connection'
        except BaseException as error:
            self.failure = error
        finally:
            self.ctl.close()
            self.data.close()

    def _serve(self):
        while True:
            header = bytearray()
            while not header.endswith(b'\r\n'):
                byte = self.ctl.recv(1)
                if not byte:
                    return
                header += byte
            line = bytes(header)
            if self.fault == 'data_close' and line == b'STATUS\r\n':
                self.data.close()
                self.reply(line)
                return
            if line == b'STATUS\r\n':
                self.reply(b'STATUS\nFIRMWARE VERSION: v2.00 2026.07.30 17:30\n'
                           b'DEMO MODE: OFF\nADAPTER BOARD: PRESENT V.01\r\n')
                continue
            if line == b'GET_PINS\r\n':
                bp = 0 if self.fault == 'pins_changed' else 1
                self.reply(f'GET_PINS BP={bp} VD=1 VA=1 SS=1 PCB=1 SHTR=0 CTRL={self.ctrl} POL=0\r\n'.encode())
                continue
            fields = line.rstrip().split()
            payload = b''
            if fields[0] == b'SPI' and fields[1] == b'READ':
                cmd, addr, size = map(int,(fields[3],fields[5],fields[7]))
                if cmd in (85,86,87):
                    assert addr == 4660 and size == 2048 and self.icr >> 24 == 5
                    if self.fault == 'counter_partial':
                        self.reply(line + WIRE_COUNTERS[cmd-85][:201])
                        return
                    payload = WIRE_COUNTERS[cmd-85]
                    if cmd == 87:
                        self.icr = 0x01550200
                else:
                    payload = {0: self.icr.to_bytes(4,'little'), 32: OMR, 4096: DCR,
                               64204: bytes.fromhex('02 ee ff c0')}[addr]
                assert len(payload) == size
                self.reply(line + payload)
                continue
            if fields[0] == b'SPI' and fields[1] == b'WRITE':
                cmd, addr, size = map(int,(fields[3],fields[5],fields[7]))
                if cmd == 120 and self.fault == 'partial_host_spi':
                    self.received.append((line, self.exact(211)))
                    return
                payload = self.exact(size)
                if addr == 0:
                    actions = {0x01550201: 0x07550200 if self.retain_init else 0x07550000,
                               0x07550200: 0x07550000, 0x07550000: 0x07550000,
                               0x07550100: 0x07550000,
                               0x17550000: 0x17550000 if self.enable_readbacks[0] else 0x07550000,
                               0x37950000: 0x0b550000, 0x27950000: 0x0b550000,
                               0x0b550200: 0x01550200,
                               0x44400200: 0x05400200}
                    self.icr = actions[int.from_bytes(payload, 'little')]
                elif addr == 4096:
                    assert payload == DCR
                elif addr == 32:
                    assert payload == OMR
                else:
                    assert cmd == 120 and addr == 4660 and payload == WIRE_CFG
                    self.icr = 0x17950000 if self.enable_readbacks[1] else 0x07950000
                    self.cfg = payload
            elif line == b'I2C WRITE ADDR 96 SIZE 2\r\n':
                if self.fault == 'i2c_partial':
                    self.received.append((line, self.exact(1)))
                    self.reply(line[:-2] + b' I2C TRANSFER FAILURE socket read\r\n')
                    while self.ctl.recv(8192):
                        pass
                    return
                payload = self.exact(2)
                if self.fault == 'i2c_nack':
                    self.received.append((line, payload))
                    self.reply(line[:-2] + b' I2C TRANSFER FAILURE\r\n')
                    while self.ctl.recv(8192):
                        pass
                    return
                self.clock.extend(payload)
                assert (CLOCK_5 + CLOCK_100).startswith(self.clock)
            elif line == b'SET_PINS CTRL 0\r\n':
                self.ctrl = 0
            elif line == b'SET_PINS CTRL 1 F=100 W=5000\r\n':
                self.ctrl = 1
                if self.fault == 'ctrl_ack_lost':
                    self.received.append((line, b''))
                    return
            elif line == b'SET_PINS SHUTTER 1 TIME 10000000\r\n':
                self.shots += 1
                self.icr = 0x04400200
                self.received.append((line, b''))
                if self.fault == 'shutter_ack_lost':
                    return
                self.reply(line)
                continue
            else:
                raise AssertionError(f'not an authorized stock request: {line!r}')
            self.received.append((line, payload))
            self.reply(line)


@contextmanager
def local_peer(**options):
    c1,c2 = socket.socketpair()
    d1,d2 = socket.socketpair()
    peer = StockPeer(c2,d2,**options)
    thread = Thread(target=peer.serve, daemon=True)
    thread.start()
    try:
        # Even with socketpair the actual CLI networking code is exercised through
        # create_connection. The test runner forbids outbound connections.
        with patch('socket.create_connection',side_effect=[FragmentedControl(c1),d1]) as call:
            yield peer,call
    finally:
        c1.close()
        d1.close()
        thread.join(timeout=3)
        if thread.is_alive() or peer.failure:
            raise AssertionError(peer.failure or 'socketpair peer thread did not finish')


class AcceptanceTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.profile = BenchProfile('192.0.2.12','2.00',1,'diagnose','fixture','ref',True,True,'handoff')

    def stage(self, stage, *, prior=None, fault='', retain_init=False, enable_readbacks=(True, True), changes=None):
        stage = Stage(stage)
        extra = {}
        if prior is not None:
            extra.update(previous_sha256=sha256(prior.read_bytes()).hexdigest(), snapshot_sha256=MAP.digest,
                         niisi_policy='v05_zero_confirmed', snapshot_evidence='fixture map',
                         icr_and_trailer_reference='fixture ICR', shutter_idle=0, dcr_hex=DCR.hex(),
                         reset_preserves_init=retain_init, config_enable_before_cfg=enable_readbacks[0],
                         config_enable_after_cfg=enable_readbacks[1], fclk_reference='fixture clock',
                         stimulus_reference='fixture PWM', previous_post_close_reference='fixture idle')
        if changes:
            extra.update(changes)
        profile = replace(self.profile, operation=stage.value, **extra)
        output = self.root/(stage.value + (f'_{fault}' if fault else ''))
        with local_peer(fault=fault, retain_init=retain_init, enable_readbacks=enable_readbacks) as (peer, dial):
            result = run_stage(profile,stage,stage.value,output,snapshot=MAP if prior else None,
                               previous=prior,state_root=self.root/'owner')
        self.assertEqual([x.args[0][1] for x in dial.call_args_list],[7756,7757])
        return output/'result.json', result, peer

    def test_complete_primary_acceptance_chain(self):
        diag, _, d = self.stage('diagnose')
        self.assertEqual(d.received,[])
        config, _, c = self.stage('configure',prior=diag)
        self.assertEqual(c.cfg,WIRE_CFG)
        self.assertEqual(c.shots,0)
        self.assertEqual([n for n,_ in c.received[:2]],
                         [b'SPI WRITE CMD 2 ADDR 0 SIZE 4 FRQ 1 MHz\r\n',
                          b'SPI WRITE CMD 2 ADDR 4096 SIZE 14 FRQ 1 MHz\r\n'])
        self.assertEqual([int.from_bytes(p,'little') for h,p in c.received if h.startswith(b'SPI WRITE CMD 2 ADDR 0 ')],
                         [0x01550201,0x07550000,0x07550100,0x17550000,0x37950000,0x0b550200])
        clock, result, k = self.stage('clock',prior=config)
        self.assertEqual(k.clock,CLOCK_5+CLOCK_100)
        self.assertIsNone(result['fclk_measured_mhz'])
        self.assertTrue(all(b'I2C WRITE' in n for n,_ in k.received))
        bg,_,b = self.stage('background',prior=clock)
        self.assertEqual(b.shots,1)
        self.assertEqual(b.clock,CLOCK_5+CLOCK_100)
        frame, = (self.root/'background').glob('*.frame')
        loaded = PhysicalFrame.load(frame)
        self.assertEqual(loaded.buffers,WIRE_COUNTERS)
        self.assertEqual(loaded.metadata['origin'],'BAGET_DIRECT')
        self.assertIsNone(loaded.metadata['pwm_hardware_edges'])
        _,_,signal = self.stage('signal',prior=bg)
        self.assertIn((b'SET_PINS CTRL 1 F=100 W=5000\r\n',b''),signal.received)
        self.assertEqual(signal.ctrl,0)
        self.assertFalse(any(b'GOODBYE' in line for p in (c,b,signal) for line,_ in p.received))

    def test_reset_init_branch_matches_confirmed_word(self):
        diag,_,_ = self.stage('diagnose')
        _,_,p = self.stage('configure',prior=diag,retain_init=True)
        words = [int.from_bytes(b,'little') for line,b in p.received if b'ADDR 0 ' in line]
        self.assertEqual(words[1],0x07550200)

    def test_self_clearing_config_enable_preserves_observed_stock_or(self):
        diag, _, _ = self.stage('diagnose')
        _, _, peer = self.stage('configure', prior=diag, enable_readbacks=(True, False))
        words = [int.from_bytes(b, 'little') for line, b in peer.received if b'ADDR 0 ' in line]
        self.assertIn(0x27950000, words)
        self.assertNotIn(0x37950000, words)

    def test_default_and_wrong_receipt_rejected_before_socket(self):
        with patch('socket.create_connection') as dial:
            with self.assertRaises(SafetyError):
                run_stage(self.profile,Stage.DIAGNOSE,None,self.root/'unset',state_root=self.root/'owner')
            dial.assert_not_called()
        receipt,_,_ = self.stage('diagnose')
        with self.assertRaisesRegex(SafetyError,'previous receipt'):
            self.stage('configure',prior=receipt,changes={'previous_sha256':'0'*64})
        with self.assertRaisesRegex(SafetyError,'post-close'):
            self.stage('configure', prior=receipt, changes={'previous_post_close_reference': ''})

    def test_pin_mismatch_blocks_every_write(self):
        diag, _, _ = self.stage('diagnose')
        with self.assertRaisesRegex(SafetyError, 'GPIO.*BP'):
            self.stage('configure', prior=diag, fault='pins_changed')
        evidence = self.root/'configure_pins_changed'
        sent = [json.loads(row) for row in (evidence/'wire.jsonl').read_text().splitlines()]
        self.assertFalse(any(b'SPI WRITE ' in bytes.fromhex(row['hex']) for row in sent
                             if row['direction'] == 'tx_attempt'))

    def test_pwm_ack_loss_does_not_attempt_ctrl_stop_or_shutter(self):
        diag, _, _ = self.stage('diagnose')
        config, _, _ = self.stage('configure', prior=diag)
        clock, _, _ = self.stage('clock', prior=config)
        bg, _, _ = self.stage('background', prior=clock)
        with self.assertRaises((OSError, EOFError)):
            self.stage('signal', prior=bg, fault='ctrl_ack_lost')
        evidence = self.root/'signal_ctrl_ack_lost'
        result = json.loads((evidence/'result.json').read_text())
        self.assertEqual(result['outcome'], 'recovery_required')
        self.assertFalse(result['shutter_may_have_started'])
        rows = [json.loads(row) for row in (evidence/'wire.jsonl').read_text().splitlines()]
        self.assertEqual([bytes.fromhex(row['hex']) for row in rows if row['direction'] == 'tx_attempt'][-1],
                         b'SET_PINS CTRL 1 F=100 W=5000\r\n')

    def test_partial_outgoing_spi_leaves_recovery_latch(self):
        diag,_,_ = self.stage('diagnose')
        with self.assertRaises((OSError, EOFError)):
            self.stage('configure',prior=diag,fault='partial_host_spi')
        doc=json.loads((self.root/'configure_partial_host_spi'/'result.json').read_text())
        self.assertEqual(doc['outcome'],'recovery_required')
        self.assertFalse(doc['shutter_may_have_started'])
        with self.assertRaisesRegex(SafetyError,'operator-verified diagnosis'):
            self.stage('configure',prior=diag)
        checked,_,_ = self.stage('diagnose',fault='recovered',changes={'recovery_reference':'fixture cleared',
                                                                    'shutter_idle':0})
        self.assertTrue(checked.exists())
        with self.assertRaisesRegex(SafetyError,'latest completed'):
            self.stage('configure',prior=diag)

    def test_i2c_short_read_nack_and_partial_miso_never_replay(self):
        for scenario, may_have_shot in [('i2c_partial',False),('i2c_nack',False),('counter_partial',True),
                                         ('shutter_ack_lost',True)]:
            with self.subTest(scenario=scenario), TemporaryDirectory() as tmp:
                self.root=Path(tmp)
                diag,_,_ = self.stage('diagnose')
                config,_,_ = self.stage('configure',prior=diag)
                clock,_,_ = self.stage('clock',prior=config)
                with self.assertRaises((OSError,EOFError,ProtocolError)):
                    self.stage('background',prior=clock,fault=scenario)
                out = self.root/f'background_{scenario}'
                doc=json.loads((out/'result.json').read_text())
                self.assertEqual(doc['shutter_may_have_started'],may_have_shot)
                if scenario.startswith('i2c'):
                    self.assertIn('I2C TRANSFER FAILURE',doc['error'])
                self.assertFalse(list(out.glob('*.frame')))
                wire = [json.loads(row) for row in (out/'wire.jsonl').read_text().splitlines()]
                sent = [bytes.fromhex(x['hex']) for x in wire if x['direction']=='tx_attempt']
                self.assertEqual(sum(cmd.startswith(b'SET_PINS SHUTTER') for cmd in sent),int(may_have_shot))
                self.assertNotIn(b'GOODBYE\r\n',sent)

    def test_data_close_and_incomplete_second_channel(self):
        with self.assertRaises((OSError, EOFError, ProtocolError)):
            self.stage('diagnose',fault='data_close')
        self.assertTrue(list((self.root/'owner').glob('*.unverified.json')))
        ctl, other = socket.socketpair()
        with ctl, other:
            with patch('socket.create_connection',side_effect=[ctl, TimeoutError('data')]) as dial:
                with self.assertRaises(TimeoutError), ExitStack() as stack:
                    _open_pair(stack,'192.0.2.12',Journal())
            self.assertEqual(dial.call_count,2)

    def test_write_guard_blocks_power_crw_burst_and_unapproved_lengths(self):
        c1,c2=socket.socketpair()
        d1,d2=socket.socketpair()
        with c1,c2,d1,d2:
            link=SocketLink(c1,d1,Stage.CONFIGURE,MAP,DCR,Journal())
            prohibited=(b'GOODBYE\r\n',b'SET_PINS POWER 0\r\n',b'CRW STOP\r\n',
                        b'TEST_PULSE GET\r\n',b'GIS\r\n',
                        b'SPI WRITE CMD 120 ADDR 4660 SIZE 4096 FRQ 1 MHz\r\n'+bytes(4096),
                        b'I2C WRITE ADDR 96 SIZE 2\r\n\x03\xff',
                        b'SET_PINS SHUTTER 1 TIME 10000000\r\n')
            for write_permitted in (False,True):
                link.write_permitted = write_permitted
                for packet in prohibited:
                    with self.assertRaises(SafetyError):
                        link.send(packet,1)

    def test_stock_icr_does_not_copy_unknown_rwac_bits(self):
        self.assertEqual(stock_icr_word(Status(0x17950000),Action.CONFIG_APPLY,retained_config_enable=True),0x37950000)
        with self.assertRaises(SafetyError):
            stock_icr_word(Status(0x87550000),Action.CONFIG_ENABLE)


class SnapshotAndClockTests(TestCase):
    def test_captured_stock_payload_deinterleaves_without_using_gui_defaults(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'stock.payload'
            path.write_bytes(WIRE_CFG)
            image = import_stock_payload(path)
            self.assertEqual(image.words, MAP.words)
            self.assertIn(sha256(WIRE_CFG).hexdigest(), image.source)
            path.write_bytes(WIRE_CFG[:-1] + b'\x00')
            with self.assertRaisesRegex(ValueError, '4100 bytes'):
                import_stock_payload(path)

    def test_full_mixed_gui_export_uses_exact_niisi_mifi_and_override(self):
        with TemporaryDirectory() as tmp:
            inp=Path(tmp)/'stock.cfg'
            rows = ['SILA MGPD CONFIGURATION FILE VERSION 2.00']
            for i in range(1024):
                base=f'[{i} R{i//32} C{i%32}] 1 1 50 1 4 5 6 7'
                rows.append(base+' 0x89abcdef' if i==15 else base)
            inp.write_text('\n'.join(rows))
            snapshot,report=reconstruct_stock_export(inp)
            self.assertEqual(snapshot.words[0],0x17654f)
            self.assertEqual(snapshot.words[15],0x89abcdef)
            self.assertEqual(snapshot.words[16],0xd00)
            self.assertEqual(report['derived_niisi'],511)
            self.assertEqual(report['derived_mifi'],512)
            self.assertFalse(report['applied_state_verified'])
            inp.write_text('\n'.join(rows[:-1]))
            with self.assertRaisesRegex(ValueError,'1023 complete'):
                reconstruct_stock_export(inp)

    def test_grouping_keeps_control_sequence_and_exact_scl_budget(self):
        for mhz in (5,100):
            view=analyze_bank(mhz)
            self.assertEqual(view['original_transactions'],30)
            self.assertEqual(view['hypothetical_transactions'],9)
            self.assertEqual(view['original_scl_edges'],810)
            self.assertEqual(view['hypothetical_scl_edges'],432)
            self.assertEqual(view['hypothetical_groups'][0],'03 ff')
            self.assertEqual(view['hypothetical_groups'][4],'b1 a0')
            self.assertEqual(view['hypothetical_groups'][-1],'03 fe')
            self.assertAlmostEqual(view['calculated_mhz_at_25mhz']/mhz,1,places=4)
            self.assertFalse(view['live_grouping_enabled'])
