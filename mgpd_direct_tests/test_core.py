import json
from pathlib import Path
import random
import socket
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from mgpd_direct.engine import Journal, MeasurementEngine, Mode, PhysicalFrame, SessionState
from mgpd_direct.matrix import (Counter, MatrixSnapshot, decode_lfsr, index, lfsr_sequence,
                                pack_config, pack_counter, pixel_fields, unpack_config, unpack_counter, update_mifi)
from mgpd_direct.physical import ReadOnlyProfile, _ReadOnlyLink, identify
from mgpd_direct.protocol import BagetTransport, Opcode, ProtocolError, SafetyError
from mgpd_direct.pwm_v201 import ideal_burst_report
from mgpd_direct.registers import Action, ICR, OMR_FIELDS, State, Status, dac_bytes, dac_fields
from mgpd_direct.simulator import MemoryLink, Simulator, fixture_snapshot
from mgpd_direct.snapshot import import_stock_export


FIXTURE = Path(__file__).resolve().parents[1] / 'fixtures' / 'matrix_one_hot.json'


class MatrixTests(TestCase):
    def test_config_ones_from_register_and_diagram(self):
        for row, col, bit, position, mask in json.loads(FIXTURE.read_text())['configuration']:
            with self.subTest(row=row, col=col, bit=bit):
                words = [0] * 1024
                wire = bytearray(4096)
                words[index(row, col)] = 1 << bit
                wire[position] = mask
                self.assertEqual(pack_config(words), bytes(wire))
                self.assertEqual(unpack_config(wire), tuple(words))

    def test_counter_ones_from_decoder_and_diagram(self):
        for row, col, bit, position, mask in json.loads(FIXTURE.read_text())['counter']:
            with self.subTest(row=row, col=col, bit=bit):
                words = [0] * 1024
                wire = bytearray(2048)
                words[index(row, col)] = 1 << bit
                wire[position] = mask
                self.assertEqual(pack_counter(words), bytes(wire))
                self.assertEqual(unpack_counter(wire), tuple(words))

    def test_win205_counter_formula_for_every_coordinate(self):
        rng = random.Random(971)
        wire = rng.randbytes(2048)
        expected = []
        for r in range(32):
            for c in range(32):
                value = 0
                for b in range(16):
                    j = 32 * (16 * (r + 1) - b) - 1 - c
                    value |= ((wire[j // 8] >> (7 - j % 8)) & 1) << b
                expected.append(value)
        self.assertEqual(unpack_counter(wire), tuple(expected))

    def test_asymmetric_mixed_planes(self):
        cfg = [0] * 1024
        cfg[0], cfg[7], cfg[8], cfg[31], cfg[32] = 0x80000001, 0xC0000000, 0x80000000, 0x40000000, 0x80000000
        expected_cfg = {0:0x81, 1:1, 4:0x80, 7:0x80, 124:1, 128:1}
        self.assertEqual({i:b for i,b in enumerate(pack_config(cfg)) if b}, expected_cfg)
        counts = [0] * 1024
        counts[0], counts[31], counts[32] = 0x8001, 0x4000, 0x10
        self.assertEqual({i:b for i,b in enumerate(pack_counter(counts)) if b}, {3:1,4:128,63:1,111:1})

    def test_random_roundtrip(self):
        rnd = random.Random(123)
        for width, pack, unpack in ((16, pack_counter, unpack_counter), (32, pack_config, unpack_config)):
            for _ in range(4):
                fixture = tuple(rnd.getrandbits(width) for _ in range(1024))
                self.assertEqual(unpack(pack(fixture)), fixture)

    def test_pixel_boundary_and_foreign_update_refused(self):
        snapshot = fixture_snapshot()
        updated = snapshot.update_owned({(0, 16): update_mifi(0, GAIN=4, CMPB_TR=31, TST_EN=1)})
        self.assertTrue(updated.preserves_other_half(snapshot))
        self.assertEqual(pixel_fields(updated.words[16], 16)['CMPB_TR'], 31)
        self.assertNotIn('CMPB_TR', pixel_fields(updated.words[15], 15))
        for p in ((0, 15), (True, 16), (0, 32), (32, 16)):
            with self.assertRaises(ValueError):
                updated.update_owned({p:0})

    def test_import_cardinalities_and_hash(self):
        snapshot = fixture_snapshot()
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / 'snapshot.json'
            doc = snapshot.document()
            p.write_text(json.dumps(doc))
            self.assertEqual(MatrixSnapshot.from_json(p), snapshot)
            for key, bad in [('chip_id', 'C0FFEE01'), ('sha256_words_le','bad'), ('words',[0]*512)]:
                with self.subTest(key=key):
                    p.write_text(json.dumps({**doc, key: bad}))
                    with self.assertRaises(ValueError):
                        MatrixSnapshot.from_json(p)

    def test_counter_bounds(self):
        for bad in (b'', bytes(2047), bytes(2049), bytes(4096)):
            with self.assertRaises(ValueError):
                unpack_counter(bad)
        with self.assertRaises(ValueError):
            pack_config([0] * 512)

    def test_lfsr_zero_reserved_and_saturation(self):
        table = lfsr_sequence()
        self.assertEqual(len(set(table)),65535)
        for raw,count in ((0xffff,0),(0xfffe,1),(0xfffc,2),(0xfff8,3),(0,None),(0x7fff,65534)):
            self.assertEqual(decode_lfsr(raw),(count,count == 65534))


class ProtocolTests(TestCase):
    def build(self, **opts):
        return BagetTransport(MemoryLink(Simulator(fixture_snapshot()), **opts))

    def test_status_multiline_and_get_pins(self):
        for chunks in ((1,), (2,1,7,5), (8192,)):
            wire = self.build(chunks=chunks)
            self.assertEqual(wire.status().build,'v2.00 2026.07.30 17:30')
            self.assertEqual(wire.status().adapter_revision,1)
            self.assertEqual(wire.pins()['PCB'],1)

    def test_echo_then_binary_coalesced_or_fragmented(self):
        for chunks in ((1,), (2,1,3,13), (8192,)):
            wire = self.build(chunks=chunks)
            data = wire.spi_read(Opcode.READ_ARRAY,0xFACC,4)
            self.assertEqual(data,bytes.fromhex('02 ee ff c0'))
            self.assertEqual(wire.link.commands,[b'SPI READ CMD 3 ADDR 64204 SIZE 4 FRQ 1 MHz'])

    def test_control_stream_binary_embedded_delimiters(self):
        for chunks in ((1,), (3,9,2), (8192,)):
            wire = self.build(chunks=chunks)
            wire.link.simulator.kipix[0:4] = b'\r\n\x00\xff'
            self.assertEqual(wire.spi_read(Opcode.READ_ARRAY,0x8000,4),b'\r\n\x00\xff')
            self.assertEqual(wire.status().version,'2.00')

    def test_bad_reply_ends_generation(self):
        for failure, exc in [('bad_echo',ProtocolError),('short',EOFError),('surplus',ProtocolError),
                             ('disconnect',EOFError),('timeout',TimeoutError)]:
            with self.subTest(failure=failure):
                wire = self.build(faults=[(b'SPI READ',failure)])
                with self.assertRaises(exc):
                    wire.spi_read(Opcode.READ_ARRAY,0xFACC,4)
                self.assertTrue(wire.closed)
                with self.assertRaises(ProtocolError):
                    wire.pins()

    def test_invalid_operation_cannot_transmit(self):
        wire = self.build()
        for call in (lambda: wire.spi_read(Opcode.READ_BYTE,0,2),
                     lambda: wire.spi_read(Counter.LOW,0x1234,2049),
                     lambda: wire.spi_write(Opcode.WRITE_MATRIX_CFG,0x1234,bytes(4100)),
                     lambda: wire.spi_read(Opcode.READ_ARRAY,0x0030,4),
                     lambda: wire.shutter(10001),lambda: wire.set_fclk(125)):
            with self.assertRaises((ValueError,SafetyError)):
                call()
        self.assertFalse(wire.link.commands)

    def test_v201_pulse_estimate_is_opt_in_and_signed(self):
        plain = self.build()
        plain.status()
        with self.assertRaises(SafetyError):
            plain.test_pulse_estimate()
        self.assertEqual(plain.link.commands, [b'STATUS'])
        peer = Simulator(fixture_snapshot(), firmware='2.01')
        peer.fclk = 5
        wire = BagetTransport(MemoryLink(peer, chunks=(2, 1, 5)), clock=peer.clock.monotonic)
        with self.assertRaises(SafetyError):
            wire.test_pulse_estimate()
        wire.status()
        wire.ctrl(True)
        wire.shutter(10_000)
        self.assertIsNone(wire.test_pulse_estimate())
        peer.clock.sleep(.010)
        self.assertIsNone(wire.test_pulse_estimate())
        peer.clock.sleep(.000020)
        self.assertEqual(wire.test_pulse_estimate(), 1000)
        self.assertNotIn(b'WITH_CTRL_BURST', b'\n'.join(wire.link.commands))

    def test_v201_burst_suffix_does_not_arm_ctrl(self):
        line = b'SET_PINS SHUTTER 1 TIME 10000000 WITH_CTRL_BURST\r\n'
        peer = Simulator(fixture_snapshot(), firmware='2.01')
        peer.fclk = 5
        self.assertEqual(peer.handle(line), line)
        self.assertFalse(peer.active_exposure.stimulus)
        peer.clock.sleep(.010)
        self.assertEqual(peer.handle(b'TEST_PULSE GET\r\n'), b'TEST_PULSE GET 0\r\n')

    def test_v201_timing_does_not_claim_hardware_counts(self):
        result = ideal_burst_report(1000)
        self.assertEqual(result['timed_shutter_arg_ns'], 10_000_000)
        self.assertEqual(result['ideal_shutter_ns'], 10_020_000)
        self.assertEqual(result['ideal_estimated_periods'], 1000)
        self.assertFalse(result['server_accepts_explicit_period_count'])
        self.assertIsNone(result['server_reported_estimate'])
        self.assertIsNone(result['hardware_confirmed_periods'])

    def test_unknown_command_has_server_suffix(self):
        wire = self.build()
        peer = wire.link.simulator
        self.assertEqual(peer.handle(b'NO_SUCH_COMMAND\r\n'),b'NO_SUCH_COMMAND... - UNSUPPORTED COMMAND\r\n')
        with self.assertRaises(ProtocolError):
            wire._exchange(b'NO_SUCH_COMMAND\r\n')

    def test_absolute_deadline_with_incomplete_fragments(self):
        class Drip:
            def send(self,*args): pass
            def recv(self,*args):
                clock.sleep(.11)
                return b'x'
            def close(self): pass
        clock = Simulator(fixture_snapshot()).clock
        wire = BagetTransport(Drip(),timeout=.3,clock=clock.monotonic)
        with self.assertRaises(TimeoutError):
            wire.status()
        self.assertTrue(wire.closed)
        self.assertLess(clock.monotonic(),.4)

    def test_offline_audit_rejects_network(self):
        with socket.socket() as sock:
            with self.assertRaisesRegex(PermissionError,'offline'):
                sock.connect(('127.0.0.1',7756))

    def test_physical_read_policy_refuses_write_before_send(self):
        with patch('socket.create_connection') as connect, patch('socket.socket') as pretend:
            link = _ReadOnlyLink(pretend.return_value,pretend.return_value)
            for raw in (b'STATUS\r\nextra',b'SPI READ CMD 85 ADDR 4660 SIZE 2048 FRQ 1 MHz\r\n',
                        b'SPI WRITE CMD 2 ADDR 0 SIZE 4 FRQ 1 MHz\r\n'+bytes(4),b'SET_PINS CTRL 0\r\n',
                        b'TEST_PULSE GET\r\n'):
                with self.assertRaises(SafetyError):
                    link.send(raw,1.)
            profile = ReadOnlyProfile('192.0.2.1','2.00',1,'operator','ticket','READ_ONLY_AUTHORIZED',True,True)
            with self.assertRaises(SafetyError):
                identify(profile)
            connect.assert_not_called()
            pretend.return_value.sendall.assert_not_called()

    def test_read_only_probe_socket_order_and_whitelist(self):
        peer = Simulator(fixture_snapshot())
        class End:
            def __init__(self): self.replies = bytearray(); self.sent = []
            def __enter__(self): return self
            def __exit__(self, *_): self.close()
            def close(self): pass
            def settimeout(self, _): pass
            def sendall(self, cmd):
                self.sent.append(cmd)
                self.replies.extend(peer.handle(cmd))
            def recv(self, n):
                chunk = bytes(self.replies[:n]); del self.replies[:n]; return chunk
        control, data = End(), End()
        profile = ReadOnlyProfile('192.0.2.2','2.00',1,'operator','ticket','READ_ONLY_AUTHORIZED',True,True)
        with patch('socket.create_connection',side_effect=[control,data]) as connect:
            result = identify(profile, authorized=True)
        self.assertEqual(result['chip_id'],'C0FFEE02')
        self.assertEqual([x.args[0][1] for x in connect.call_args_list],[7756,7757])
        self.assertEqual(len(control.sent),5)
        self.assertFalse(data.sent)


class EngineTests(TestCase):
    def test_register_fragments_mask_and_w1c(self):
        self.assertEqual(dac_fields(0xbc,0xa3),(700,3))
        self.assertEqual(dac_bytes(1023,0xa3),b'\xff\xb3')
        self.assertEqual(OMR_FIELDS['mode_read'].decode(0x000800000040),2)
        with self.assertRaises(ValueError):
            OMR_FIELDS['polarity_pin'].apply(0,1)
        self.assertEqual(Action.INIT_FINISH.word(),bytes.fromhex('00020000'))
        self.assertFalse(Status(0x04400000).permits(Action.CONFIG_APPLY))
        self.assertFalse(Status(0x07400000).permits(Action.CONFIG_APPLY))
        self.assertTrue(Status(0x07950000).permits(Action.CONFIG_APPLY))
        self.assertTrue(Status(0x07150000).permits(Action.CONFIG_APPLY))
        self.assertTrue(Status(0x01550200).idle_ready)
        self.assertFalse(Status(0x01550000).idle_ready)

    def test_full_frames_preserve_snapshots_and_timings(self):
        snapshot = fixture_snapshot()
        observed = []
        for mode in (Mode.DIRECT_COMPAT,Mode.DIRECT_FAST):
            simulator = Simulator(snapshot,source=lambda _: tuple(tuple(((p*7+i+9)&0xffff) for p in range(1024)) for i in range(3)))
            engine = MeasurementEngine(mode,snapshot=snapshot,simulator=simulator).connect()
            f,g = engine.acquire(),engine.acquire()
            self.assertEqual(f.buffers,g.buffers)
            self.assertNotEqual(f.metadata['attempt_id'],g.metadata['attempt_id'])
            self.assertIsNone(g.metadata['plc_frame_id'])
            self.assertEqual(g.raw(Counter.HIGH,31,31), 1023*7 + 11)
            self.assertEqual(g.raw(Counter.MID,0,15), 115)
            self.assertEqual(g.raw(Counter.LOW,0,16), 121)
            self.assertTrue(MatrixSnapshot(simulator.matrix,snapshot.source,True).preserves_other_half(snapshot))
            self.assertEqual(simulator.configurations,2 if mode is Mode.DIRECT_COMPAT else 1)
            self.assertEqual(simulator.fsm_resets,2 if mode is Mode.DIRECT_COMPAT else 0)
            self.assertEqual(simulator.exposures,2)
            self.assertEqual(simulator.fclk,100)
            self.assertFalse(simulator.ctrl_on)
            self.assertFalse(simulator.banks)
            self.assertEqual(g.metadata['config_uploaded'],mode is Mode.DIRECT_COMPAT)
            self.assertAlmostEqual(g.metadata['virtual_seconds'],.572 if mode is Mode.DIRECT_COMPAT else .015)
            observed.append(f.buffers)
        self.assertEqual(observed[0],observed[1])

    def test_version_gate_wrong_chip_wrong_mode_and_v201(self):
        snapshot = fixture_snapshot()
        for opts in ({'chip_id':0xc0ffee01},{'omr':0x840},{'firmware':'9.99'},{'firmware':'1.09'}):
            session = MeasurementEngine(snapshot=snapshot,simulator=Simulator(snapshot,**opts))
            with self.assertRaises(SafetyError):
                session.connect()
            self.assertEqual(session.state,SessionState.FAULT)
            self.assertFalse(any(b'SPI WRITE' in line for line in session.link.commands))
        session = MeasurementEngine(snapshot=snapshot,simulator=Simulator(snapshot,firmware='2.01')).connect()
        self.assertEqual(session.acquire().metadata['firmware'],'v2.01 2026.09.08 10:02')

    def test_full_flag_is_not_whole_status_constant(self):
        snapshot = fixture_snapshot()
        engine = MeasurementEngine(snapshot=snapshot,simulator=Simulator(snapshot,config_full_flag=False)).connect()
        self.assertTrue(engine.acquire().metadata['config_uploaded'])

    def test_pending_fifo_at_start_prevents_stale_frame(self):
        snapshot = fixture_snapshot()
        simulator = Simulator(snapshot)
        simulator.state = State.RDOUT_WAIT
        simulator.banks = {85:b'a',86:b'b',87:b'c'}
        e = MeasurementEngine(snapshot=snapshot,simulator=simulator)
        with self.assertRaises(TimeoutError):
            e.connect()
        self.assertEqual(simulator.exposures,0)
        self.assertIsNone(e.last_frame)

    def test_dma_or_asic_failure_faults_each_critical_phase(self):
        failures = [(b'I2C WRITE', 'bad_echo', 'prepare_exposure'),
                    (b'SPI WRITE CMD 120', 'disconnect', 'configure_matrix'),
                    (b'SET_PINS SHUTTER', 'timeout', 'shutter_dispatched'),
                    (b'SPI READ CMD 85 ', 'short', 'readout'),
                    (b'SPI READ CMD 86 ', 'surplus', 'readout'),
                    (b'SPI READ CMD 87 ', 'disconnect', 'readout'),
                    (b'SET_PINS CTRL 0', 'timeout', 'readout')]
        for prefix,fault,stage in failures:
            with self.subTest(stage=stage,fault=fault):
                e = MeasurementEngine(link_options={'faults':[(prefix,fault)]}).connect()
                with self.assertRaises((OSError, EOFError, ProtocolError)):
                    e.acquire(stimulus=True)
                self.assertEqual(e.journal.events[-1]['failed_phase'],stage)
                self.assertEqual(e.state,SessionState.FAULT)
                self.assertIsNone(e.last_frame)
                with self.assertRaises(SafetyError):
                    e.acquire()
                with self.assertRaises(SafetyError):
                    e.connect()
                self.assertLessEqual(e.simulator.exposures,1)

    def test_stalled_new_shutter_and_new_session_generation(self):
        old = MeasurementEngine().connect()
        old.simulator.stuck = True
        with self.assertRaises(TimeoutError):
            old.acquire()
        self.assertEqual(old.simulator.exposures,1)
        self.assertEqual(old.journal.events[-1]['failed_phase'],'wait_new_exposure')
        new = MeasurementEngine().connect()
        frame = new.acquire()
        self.assertNotEqual(old.generation,new.generation)
        self.assertNotEqual(old.last_attempt,frame.metadata['attempt_id'])

    def test_changed_fast_config_is_uploaded_at_unchanged_clock_policy(self):
        engine = MeasurementEngine('DIRECT_FAST').connect()
        a = engine.acquire()
        engine.stage({(31,31):0xf8a59c44})
        b = engine.acquire()
        self.assertNotEqual(a.metadata['configuration_sha256'],b.metadata['configuration_sha256'])
        self.assertEqual(engine.simulator.matrix[1023],0xf8a59c44)
        self.assertTrue(b.metadata['config_uploaded'])
        self.assertEqual(engine.simulator.fsm_resets,0)
        self.assertEqual(len([s for s in engine.link.commands if s.startswith(b'I2C ')]),120)

    def test_analog_fields_and_prohibited_updates(self):
        engine = MeasurementEngine().connect()
        original = engine.simulator.kipix[:]
        with self.assertRaises(SafetyError):
            engine.write_kipix_byte(0x8038,255)
        with self.assertRaises(SafetyError):
            engine.program_dac('DAC_CMP_VB5',100,trim=0)
        with self.assertRaises(SafetyError):
            engine.program_dac('DAC_CMP_BIAS_LSB',321,trim=3)
        with self.assertRaises(SafetyError):
            engine.write_kipix_byte(0x8015,0xff)
        engine.program_dac('DAC_CMP_B',1023)
        engine.activate_kipix_offline()
        self.assertEqual(engine.simulator.kipix[0x1c:0x1e],b'\xff\x33')
        self.assertEqual(engine.simulator.kipix[:0x1c],original[:0x1c])
        self.assertEqual(engine.simulator.kipix[0x1e:],original[0x1e:])
        engine.clear_counters()
        self.assertEqual(engine.simulator.state, State.SHUTTER_WAIT)
        self.assertEqual(engine.simulator.exposures,0)

    def test_raw_output_journal_preserves_integrity_and_attempt(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            e = MeasurementEngine(raw_directory=path,journal=Journal(path/'attempts.jsonl')).connect()
            frame = e.acquire()
            entries = [json.loads(line) for line in (path/'attempts.jsonl').read_text().splitlines()]
            self.assertEqual(entries[-1]['phase'],'frame_complete')
            self.assertEqual(entries[-1]['attempt_id'],frame.metadata['attempt_id'])
            raw, = path.glob('*.frame')
            self.assertEqual(PhysicalFrame.load(raw),frame)
            b = raw.read_bytes()
            raw.write_bytes(b[:-1]+bytes([b[-1]^1]))
            with self.assertRaisesRegex(ValueError,'integrity'):
                PhysicalFrame.load(raw)
            with self.assertRaises(FileExistsError):
                frame.save(path)
            self.assertTrue(raw.exists())

    def test_icr_full_word_copy_rejected_by_independent_peer(self):
        e = MeasurementEngine().connect()
        unsafe = e.transport.read_register(ICR) | int(Action.CONFIG_ENABLE)
        with self.assertRaises(ProtocolError):
            e.transport.spi_write(Opcode.WRITE_ARRAY,0,unsafe.to_bytes(4,'little'))


class StockExportTests(TestCase):
    def test_import_only_explicit_full_config_words(self):
        snapshot = fixture_snapshot()
        text = 'SILA MGPD CONFIGURATION FILE VERSION 2.00\r\n'
        rows = [f'[{n:4} R{n//32:2} C{n%32:2}] 0 0 150 0 4 5 6 7 0x{v:08x}'
                for n,v in enumerate(snapshot.words)]
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/'stock.cfg'
            p.write_text(text+'\n'.join(rows))
            parsed = import_stock_export(p)
            self.assertEqual(parsed.words,snapshot.words)
            self.assertFalse(parsed.synthetic)
            p.write_text(text+'\n'.join(rows[:15]+[rows[15][:-11]]+rows[16:]))
            with self.assertRaisesRegex(ValueError,'row 0, column 15'):
                import_stock_export(p)
            p.write_text(text+'\n'.join(rows[:-1]))
            with self.assertRaisesRegex(ValueError,'1023 complete pixels'):
                import_stock_export(p)
            p.write_text(text+'\n'.join(rows+[rows[-1]]))
            with self.assertRaisesRegex(ValueError,'repeated'):
                import_stock_export(p)
