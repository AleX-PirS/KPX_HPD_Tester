import socket
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from calibration_campaign.backend import Frame, Stand, INVALID_DECODE, RAW_PRESENT, READ_ERROR, SATURATED, VALID
from calibration_campaign.settings import Limits, Settings, SPECS, prepare
from calibration_campaign.storage import Store
from calibration_campaign.preflight import base_pixels
from comparator_characterization.hardware import MGPDMeasurementBackend, ShotExecutionResult
from comparator_characterization.injection import build_injection_groups
from comparator_characterization.models import NoiseScanSettings
from lfsr_decoder import LFSRDecoder
from mgpd import MGPDClient


class OptimizeTests(TestCase):
    def test_selected_stream_exhausts_all_lfsr_states(self):
        decoder = LFSRDecoder(16)
        raw_words = np.arange(65536,dtype=np.uint64)
        coordinates = tuple((j%32,j//32) for j in range(len(raw_words)+1))
        count_ref = np.array([decoder.decode(n,direction="left") or 0 for n in raw_words], dtype="<u2")
        valid = raw_words != 0
        flags_ref = np.where(valid,RAW_PRESENT|VALID,RAW_PRESENT|INVALID_DECODE).astype("u1")
        flags_ref[count_ref==65534] |= SATURATED
        result = ShotExecutionResult(None,None,None,None,"native",{})
        native = object.__new__(MGPDMeasurementBackend)
        native._decoder = decoder
        native.settings = NoiseScanSettings(decode_lfsr=True,lfsr_direction="left",
                                             counter_mode_bits=16)
        native.prepare_readout = Mock(return_value=(coordinates,result))
        stand = object.__new__(Stand)
        stand.native,stand.profiler,stand.ops = native,None,{}
        for key,shift in (("CMP_B",32),("CMP_C",16),("CMP_D",0)):
            # Use two distinguishable non-selected counters and a reserved upper word.
            streamed = ((int(raw) << shift) | (0xDEAD << 48) |
                        sum(0x2357 << bit for bit in (0,16,32) if bit!=shift)
                        for raw in raw_words)
            native.client = SimpleNamespace(connection_generation=3,
                get_pixel_word=lambda *a, **k: next(streamed,None))
            request = SimpleNamespace(n_injections=None,shutter_duration_s=.01)
            frame = stand._read_selected(coordinates,request,SPECS[key])
            np.testing.assert_array_equal(frame.raw[:-1],raw_words)
            np.testing.assert_array_equal(frame.count[:-1],count_ref)
            np.testing.assert_array_equal(frame.flags[:-1],flags_ref)
            self.assertEqual(frame.flags[-1],READ_ERROR)

    def test_readout_rejects_mixed_generations(self):
        result = ShotExecutionResult(None,None,None,None,"native",{})
        native = Mock()
        native._decode_counter.return_value = (4,True,False)
        pixels = ((16,0),(17,0))
        native.prepare_readout.return_value = (pixels,result)
        native.client.connection_generation = 1

        def word(row,col,*,retry_safe,discard_on_malformed):
            self.assertFalse(retry_safe)
            self.assertTrue(discard_on_malformed)
            if col == 17:
                native.client.connection_generation = 2
            return 0x1234

        native.client.get_pixel_word.side_effect = word
        stand = Stand(native,{"masked":[]},Settings(),Limits(pixels=pixels),compact=True)
        with self.assertRaisesRegex(ConnectionError,"поколение TCP"):
            stand._read_selected(pixels,SimpleNamespace(n_injections=None,shutter_duration_s=.01),
                                 SPECS["CMP_D"])
        self.assertEqual(stand.lost_frame["get_pixel_requests"],2)

    def test_get_shot_and_readout_have_no_hidden_repeats(self):
        for command in ("shot","pixel"):
            wire = Mock()
            wire.recv.side_effect = socket.timeout("no ack")
            client = MGPDClient(auto_retry_commands=False)
            client._socket,client._connected = wire,True
            with self.assertRaises(TimeoutError):
                if command=="shot":
                    client.get_shot()
                else:
                    client.get_pixel_word(1,16,retry_safe=False)
            self.assertEqual(wire.sendall.call_count,1)
            self.assertFalse(client.connected)

    def test_malformed_pixel_reply_does_not_create_valid_word(self):
        for reply in (b"0x12GG\r\n",b"1234_5678",b"+0123",b"1\r\n9\r\n"):
            client = MGPDClient(auto_retry_commands=False)
            client._socket = Mock()
            client._socket.recv.return_value = reply
            client._connected = True
            self.assertIsNone(client.get_pixel_word(1,16))

    def test_tile_images_equal_for_all_16_transitions(self):
        options, limits = Settings(), Limits()
        prep = prepare(options,limits)
        pixels = limits.pixels
        std = base_pixels(prep["config"])
        gains = dict.fromkeys(pixels,limits.gain)
        images, records = [], []
        for differential in (False,True):
            client = Mock()
            native = MGPDMeasurementBackend(client,base_pixel_configs=std,counter_key="low",
                noise_settings=NoiseScanSettings(),shot_executor=Mock())
            native.differential_tiles = differential
            staged, physical = {}, {}
            counts, trace = [], []
            def set_pixels(words,**kwargs):
                staged.update(words)
                counts.append(len(words))
            def commit():
                physical.update(staged)
                trace.append(physical.copy())
                return True
            staged.update({(row,col):word for (col,row),word in native.snapshot_pixel_configs(pixels).items()})
            native.matrix = Mock()
            native.matrix.set_pixels.side_effect = set_pixels
            native.matrix.write_to_chip.side_effect = commit
            for phase in build_injection_groups(pixels,limits.tile_pattern):
                native.program_scurve_pixel_configuration(pixels,gain_map=gains,
                    active_injection_pixels=phase.active_pixels)
            native.program_noise_pixel_configuration(pixels)
            images.append(trace)
            records.append(counts)
        self.assertEqual(images[0],images[1])
        self.assertEqual(len(images[0]),17)
        self.assertEqual(records[0][1:16],[512]*15)
        self.assertEqual(records[1][1:16],[64]*15)

    def test_transaction_rejects_duplicate_and_preserves_original(self):
        frame = Frame(np.array([2],"<u2"),np.array([3],"<u2"),np.array([VALID],"u1"),{})
        with Store(":memory:") as store:
            store.scan("scan",{})
            store.take("scan",0,0,1,lambda:frame,"emulator")
            with self.assertRaises(Exception):
                store.take("scan",0,0,1,lambda:frame,"emulator")
            self.assertEqual(store.frame("scan",0,0).raw[0],3)
            self.assertEqual([row[3] for row in store.attempt_rows()],["complete","failed"])
