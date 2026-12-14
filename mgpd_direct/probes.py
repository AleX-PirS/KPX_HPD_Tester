"""Four-frame, one-feature commissioning trials with no production admission."""
from dataclasses import asdict, replace
from time import perf_counter

from .matrix import COUNTERS, decode_lfsr
from .protocol import SpiClocks
from .sequence_plan import CANDIDATE_25_5, OPTIMIZATIONS, REFERENCE_CLOCKS, RunOptions

FEATURES = ('25_5', 'sclk_5', *OPTIMIZATIONS)


def probe_options(feature):
    if feature == '25_5':
        return RunOptions(clocks=CANDIDATE_25_5)
    if feature == 'sclk_5':
        return RunOptions(clocks=replace(REFERENCE_CLOCKS, sclk=SpiClocks(5, 5, 5)))
    if feature in OPTIMIZATIONS:
        return RunOptions(mode='DIRECT_FAST', **{feature: True})
    raise ValueError(f'unknown trial feature: {feature}')


def drive_probe(feature, *, known_signal=False):
    candidate = probe_options(feature)
    reference = RunOptions()
    cap, = candidate.capabilities - {'sequence'}

    def compare(engine, _):
        driven = tuple(i for i, word in enumerate(engine.snapshot.words)
                       if i % 32 >= 16 and (word & 0x500) == 0x500)
        if known_signal and not driven:
            raise ValueError('known response needs enabled MIFI TST_EN pixels in the accepted snapshot')
        rows = []
        for name, options in (('reference', reference), ('candidate', candidate)):
            engine.switch_options(options)
            if name == 'candidate':
                # Force initial CFG for the candidate arm. Only its second frame can reuse it.
                engine.installed_digest = None
            for i in range(2):
                engine.point = f'{name}_{i+1}'
                start = perf_counter()
                expected = engine.expected_kipix
                engine.apply_kipix(expected=expected, target=expected)
                signal = known_signal and i == 1
                frame = engine.acquire(stimulus=signal)
                elapsed = perf_counter()-start
                flags = {}
                for channel, words in zip(COUNTERS, frame.words):
                    pixels = tuple(word for i, word in enumerate(words) if i % 32 >= 16
                                   and engine.snapshot.words[i] & (1 << 8))
                    flags[channel.name] = dict(raw_pixels=len(pixels), undecodable=sum(word == 0 for word in pixels),
                        saturated=sum(decode_lfsr(word)[1] for word in pixels))
                positive = sum(0 < (decode_lfsr(words[j])[0] or 0) < 65534
                               for words in frame.words for j in driven) if signal else None
                rows.append(dict(arm=name, shot=i+1, clocks=asdict(options.clocks), stimulus=signal,
                    positive_signal_words=positive,
                    attempt_id=frame.metadata['attempt_id'], fifo_sha256=frame.metadata['buffer_sha256'],
                    cfg_uploaded=frame.metadata['config_uploaded'], client_elapsed_s=elapsed, counters=flags))
        engine.restore(engine.snapshot, expected=engine.expected_kipix, baseline=engine.expected_kipix)
        engine.switch_options(reference)
        return dict(probe=dict(feature=feature, capability=cap, frames=rows,
                               known_signal=known_signal, positive_in_both_arms=all(
                                   any(row["arm"] == arm and (row["positive_signal_words"] or 0)>0 for row in rows)
                                   for arm in ("reference","candidate")),
                               status='commands_completed_measurements_require_operator_review'))
    return compare
