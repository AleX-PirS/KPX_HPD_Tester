"""One acquisition owner and bounded independent numerical work."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock
from time import perf_counter


@dataclass(frozen=True)
class Operation:
    scan: str
    mode: tuple
    upper: int
    trim: tuple
    code: int
    pixels: tuple
    repeat: int
    amplitude: int | None = None
    signal: bool = False
    tile: tuple = ()
    settle: float | None = None
    reason: str = "planned_point"
    campaign: str | None = None


class Pipeline:
    def __init__(self, backend, worker, workers):
        self.backend = backend
        self.kind = backend.kind
        self.worker = worker
        self.pool = ThreadPoolExecutor(max_workers=workers,thread_name_prefix="kpx-compute")
        self.capacity = workers*2
        self.pending = {}
        self.clock_lock=Lock()
        self.stamp=perf_counter()
        self.owner_active=False
        self.workers_active=0
        self.worker_wall_s=0.
        self.overlapped_s=0.
        self.compute_s = 0.
        self.compute_wait_s = 0.
        self.hardware_s = 0.
        self.peak_pending = 0
        self.jobs = 0

    def clock(self, *, owner=None, worker_delta=0):
        with self.clock_lock:
            now=perf_counter()
            if self.workers_active:
                dt=now-self.stamp
                self.worker_wall_s+=dt
                self.overlapped_s+=dt*self.owner_active
            self.stamp=now
            if owner is not None:
                self.owner_active=owner
            self.workers_active+=worker_delta
            return now

    def acquire(self, *args, **kwargs):
        start=self.clock(owner=True)
        try:
            return self.worker.submit(self.backend.acquire,*args,**kwargs).result()
        finally:
            self.hardware_s+=self.clock(owner=False)-start

    def reuse_generation(self):
        guard=getattr(self.backend,"reuse_generation",None)
        return self.worker.submit(guard).result() if guard is not None else None

    def configure_csa(self, *args):
        return self.worker.submit(self.backend.configure_csa,*args).result()

    def work(self, version, call, *args):
        if len(self.pending) >= self.capacity:
            return False
        if version in self.pending:
            raise ValueError(f"Вычисление уже запланировано: {version}")

        def timed():
            start=self.clock(worker_delta=1)
            try:
                value=call(*args)
            finally:
                elapsed=self.clock(worker_delta=-1)-start
            return value,elapsed

        self.pending[version] = self.pool.submit(timed)
        self.jobs += 1
        self.peak_pending = max(self.peak_pending,len(self.pending))
        return True

    def collect(self, version):
        future=self.pending.pop(version)
        start=perf_counter()
        try:
            result,elapsed=future.result()
            self.compute_s+=elapsed
            return result
        finally:
            self.compute_wait_s+=perf_counter()-start

    def close(self):
        self.pool.shutdown(wait=True,cancel_futures=True)

    def metrics(self):
        self.clock()
        return dict(hardware_s=self.hardware_s,worker_cpu_elapsed_sum_s=self.compute_s,
                    worker_wall_union_s=self.worker_wall_s,hardware_overlap_s=self.overlapped_s,
                    compute_wait_s=self.compute_wait_s,jobs=self.jobs,peak_pending=self.peak_pending)


@contextmanager
def pipeline(context, enabled, workers):
    if not enabled:
        with context as backend:
            yield backend
        return
    with ThreadPoolExecutor(max_workers=1,thread_name_prefix="kpx-hardware") as owner:
        backend=owner.submit(context.__enter__).result()
        controller=Pipeline(backend,owner,workers)
        try:
            yield controller
        except BaseException as error:
            if not owner.submit(context.__exit__,type(error),error,error.__traceback__).result():
                raise
        else:
            owner.submit(context.__exit__,None,None,None).result()
        finally:
            controller.close()
