"""Provenance and acquisition of one committed group of counter observations."""

from enum import IntEnum
from time import perf_counter

import numpy as np

from .pipeline import Operation
from .reference import assess_frame
from .backend import Frame, VALID
from .settings import SPECS


class Origin(IntEnum):
    NOT_MEASURED = 0
    MEASURED = 1
    MEASURED_ZERO = 2
    INFERRED_ZERO = 3
    SKIPPED_REPEAT = 4
    OUTSIDE_RANGE = 5
    INVALID = 6
    UNAVAILABLE = 7


def read_slots(details,length):
    encoded = details.get("read_mask")
    if encoded is None:
        return np.arange(length,dtype=np.intp)
    mask=np.unpackbits(np.frombuffer(bytes.fromhex(encoded),dtype=np.uint8),bitorder="little",count=length)
    return np.flatnonzero(mask)


def read_mask(slots,length):
    if len(slots)==length:
        return {}
    mask=np.zeros(length,dtype=np.uint8)
    mask[slots]=1
    return {"read_mask":np.packbits(mask,bitorder="little").tobytes().hex()}


class SignalFIFOReuse:
    """Scoped broker: no cross-invocation, cross-generation or cross-repeat reuse."""
    def __init__(self, store, backend):
        self.store,self.backend=store,backend
        self.candidates={}
        self.generation=None
        self.fingerprints={}
        self.incompatible=set()

    def remember(self,key,positions,frame):
        generation=frame.details.get("connection_generation")
        if not generation or not frame.details.get("configuration_sha256") or not frame.details.get("kipix_sha256"):
            return
        if generation!=self.generation:
            self.candidates.clear()
            self.fingerprints.clear()
            self.incompatible.clear()
            self.generation=generation
        if frame.details.get("adapter_recovery_events"):
            self.candidates.clear()
        fp=tuple(frame.details.get(k) for k in ("configuration_sha256","kipix_sha256","exposure_command_us",
                 "stimulus","counter","nominal_injections"))
        old=self.fingerprints.setdefault(key[1:],fp)
        if old!=fp:
            self.incompatible.add(key[1:])
            self.candidates.pop(key[1:],None)
        if key[1:] not in self.incompatible and frame.details.get("stimulus") is True:
            if self.store.retained_frame(key) is not None:
                self.candidates.setdefault(key[1:],[]).append((key,set(positions)))

    def query(self,key,positions):
        # Owner confirmation is software-only and preserves operator stop and
        # uncertain-session handling; it does not dispatch transport commands.
        if key[1:] not in self.candidates:
            return None
        guard=getattr(self.backend,"reuse_generation",None)
        if guard is None or self.generation is None or guard()!=self.generation:
            self.candidates.clear()
            return None
        wanted=set(positions)
        for source,used in self.candidates.get(key[1:],()):
            if used & wanted:
                continue
            available,retained=self.store.retained_frame(source)
            if retained.details.get("connection_generation")!=self.generation:
                continue
            lookup={p:i for i,p in enumerate(available)}
            if not wanted<=lookup.keys():
                continue
            indices=[lookup[p] for p in positions]
            if not np.all(retained.flags[indices]&VALID):
                continue
            frame=Frame(retained.count[indices],retained.raw[indices],retained.flags[indices],retained.details)
            used.update(wanted)
            return source,frame
        return None


class FrameLedger:
    """Save once per accepted (scan, G, repeat); keep partial attempts separately."""

    def __init__(self, scanner, name, mode, trim, grid, pixels, *, role, repeats=2,
                 amplitude=None, signal=False, tile=(), policy="adaptive_nonzero", extra=None, reuse=None):
        self.scanner,self.name,self.mode = scanner,name,mode
        self.store=scanner.store
        self.backend=scanner.backend
        self.trim=tuple(int(k) for k in trim)
        self.pixels=tuple(pixels)
        self.grid=tuple(int(g) for g in grid)
        self.upper=scanner.prepared["upper"][mode[0]]
        self.amplitude,self.signal,self.tile=amplitude,signal,tuple(tile)
        self.doc=dict(mode=mode,trim=self.trim,pixel_indices=[scanner.index[p] for p in pixels],
                      grid=self.grid,repeats=repeats,upper=self.upper,window=SPECS[mode[0]].name,
                      amplitude=amplitude,signal=signal,tile=tile,settle=None,source=self.backend.kind,
                      measurement_kernel="v04",role=role,repeat_policy=policy,**(extra or {}))
        if scanner.joint_trims is not None:
            self.doc["joint_trims"]=scanner.joint_trims
        self.store.scan(name,self.doc)
        self.saved=self.store.present(name)
        self.partial=self.store.partial_counts(name)
        self.actual_frames=self.actual_reads=self.invalid_slots=0
        self.logical_frames=self.reused_frames=0
        self.reuse=reuse
        self.replay=self.backend.kind=="replay"
        self.last_stamp=perf_counter()

    def read(self, g, repeat, slots, *, reason):
        slots=np.asarray(slots,dtype=np.intp)
        if not len(slots):
            return None
        positions=tuple(self.pixels[i] for i in slots)
        selection=read_mask(slots,len(self.pixels))
        operation=Operation(self.name,self.mode,self.upper,self.trim,g,positions,repeat,
                            self.amplitude,self.signal,self.tile,reason=reason,
                            campaign=self.scanner.campaign_id)
        if (g,repeat) in self.saved:
            frame=self.store.frame(self.name,g,repeat)
            if not np.array_equal(read_slots(frame.details,len(self.pixels)),slots):
                raise RuntimeError(f"Маска прежней операции отличается: {self.name} G={g} R={repeat}")
            reused=frame.details.get("observation_source")=="retained_fifo"
            self.actual_frames+=int(not reused)
            self.reused_frames+=int(reused)
            self.logical_frames+=1
            self.actual_reads+=len(positions)
            return frame

        def measure():
            opts=dict(amplitude=operation.amplitude,signal=operation.signal,tile=operation.tile)
            if self.scanner.joint_trims is not None:
                opts["joint_trims"]=self.scanner.joint_trims
            if self.replay:
                opts["repeat"]=operation.repeat
            return self.backend.acquire(operation.mode,operation.upper,operation.trim,operation.code,
                                        operation.pixels,**opts)

        def evidence(frame):
            status=assess_frame(frame)
            if self.replay and "observation_origin" in frame.details:
                origins=np.asarray(frame.details["observation_origin"])
                known=np.isin(origins,(Origin.MEASURED,Origin.MEASURED_ZERO,Origin.INFERRED_ZERO))
                if known.all():
                    status["reference_frame_status"]="positive" if status["reference_positive_pixels"] else "zero"
            decision=("recorded" if repeat else "not_planned" if self.doc["repeats"]==1 else
                      "intentionally_skipped" if self.doc["repeat_policy"]=="adaptive_nonzero"
                      and status["reference_frame_status"]=="zero" else "required")
            return dict(selection,**status,reference_second=decision,reason=operation.reason)

        if self.reuse is not None:
            candidate=self.reuse.query((self.name,g,repeat),positions)
            if candidate is not None:
                source,frame=candidate
                frame=self.store.save_reused(self.name,g,repeat,source,frame,evidence(frame))
                self.saved.add((g,repeat))
                self.logical_frames+=1
                self.reused_frames+=1
                self.actual_reads+=len(positions)
                return frame
        old=self.partial.get((g,repeat),0)
        attempts=1 if self.replay else self.scanner.settings.frame_retry_limit+1
        for _ in range(old,attempts):
            frame=self.store.take(self.name,g,repeat,len(slots),measure,self.backend.kind,
                                  assess=evidence,reject_incomplete=not self.replay)
            if frame.details["reference_frame_status"]!="incomplete" or self.replay:
                self.saved.add((g,repeat))
                self.actual_frames+=1
                self.logical_frames+=1
                if self.reuse is not None:
                    self.reuse.remember((self.name,g,repeat),positions,frame)
                self.actual_reads+=len(positions)
                return frame
            self.partial[g,repeat]=self.partial.get((g,repeat),0)+1
        self.invalid_slots+=len(slots)
        return None
