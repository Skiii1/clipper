"""Worker de la cola: ejecuta handlers en un pool de hilos con límites por tipo.

FFmpeg y CTranslate2 liberan el GIL, así que los hilos dan paralelismo real en
render/transcripción. Límites por defecto:
- transcribe: 1 (el modelo Whisper es pesado en RAM/VRAM)
- render: ``CLIPPER_RENDER_WORKERS``
- ingest: 3 (un directo ocupa uno durante horas y sus tramos necesitan otro libre), publish: 2, detect: 1
"""

from __future__ import annotations

import os
import socket
import threading
import time
import traceback
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from clipper.config import Settings, get_settings
from clipper.errors import ClipperError, JobCancelled
from clipper.logs import get_logger
from clipper.queue import jobs as q
from clipper.storage.db import session_scope

log = get_logger(__name__)

CANCEL_CHECK_S = 3.0  # cada cuánto mira un job largo si lo han cancelado


@dataclass
class JobContext:
    job_id: int
    job_type: str
    attempt: int
    settings: Settings
    _last_beat: float = 0.0
    _last_check: float = 0.0

    def event(self, message: str, level: str = "info") -> None:
        with session_scope() as s:
            q.add_event(s, self.job_id, level, message)

    def heartbeat(self) -> None:
        """Renueva ``locked_at`` (para que ``requeue_stale`` no robe un job largo que sigue vivo) y
        lanza ``JobCancelled`` si el usuario lo ha detenido. Barato: llamarlo tan a menudo como se quiera."""
        now = time.monotonic()
        if now - self._last_check < CANCEL_CHECK_S:
            return
        self._last_check = now
        with session_scope() as s:
            if q.is_cancelled(s, self.job_id):
                raise JobCancelled("detenido por el usuario")
            if now - self._last_beat >= 60:
                self._last_beat = now
                q.touch(s, self.job_id)


Handler = Callable[[JobContext, dict[str, Any]], None]


class Worker:
    def __init__(
        self,
        handlers: dict[str, Handler],
        *,
        settings: Settings | None = None,
        limits: dict[str, int] | None = None,
        worker_id: str | None = None,
        on_final_failure: Callable[[str, dict[str, Any], str], None] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.handlers = handlers
        self.on_final_failure = on_final_failure
        self.limits = limits or {
            "ingest": 3,
            "transcribe": 1,
            "detect": 1,
            "render": self.settings.effective_render_workers,
            "publish": 2,
        }
        self.worker_id = worker_id or f"{socket.gethostname()}-{os.getpid()}"
        self._running: dict[str, int] = dict.fromkeys(self.limits, 0)
        self._lock = threading.Lock()
        self._futures: set[Future[None]] = set()
        self._pool = ThreadPoolExecutor(max_workers=sum(self.limits.values()), thread_name_prefix="job")

    # --- Bucle principal -------------------------------------------------------------
    def run_forever(self, stop: threading.Event | None = None) -> None:
        stop = stop or threading.Event()
        log.info("worker.start", worker=self.worker_id, limits=self.limits)
        with session_scope() as s:
            recovered = q.requeue_stale(s, self.settings.worker_stale_after_s)
        if recovered:
            log.warning("worker.recovered_stale_jobs", count=recovered)
        try:
            while not stop.is_set():
                if not self._dispatch_available():
                    stop.wait(self.settings.worker_poll_interval_s)
        finally:
            self.shutdown()

    def run_until_idle(self, video_id: str | None = None, poll_s: float = 0.5) -> None:
        """Procesa jobs hasta que no quede nada pendiente (para ``clipper pipeline --wait``)."""
        while True:
            dispatched = self._dispatch_available()
            with self._lock:
                busy = bool(self._futures)
            with session_scope() as s:
                pending = q.pending_count(s, video_id)
            if not dispatched and not busy and pending == 0:
                break
            if not dispatched:
                # Puede haber jobs en backoff: esperamos a que venza su run_after.
                time.sleep(poll_s)
        self.shutdown()

    def shutdown(self) -> None:
        self._pool.shutdown(wait=True)

    # --- Internos --------------------------------------------------------------------
    def _free_types(self) -> list[str]:
        with self._lock:
            return [t for t, lim in self.limits.items() if self._running.get(t, 0) < lim and t in self.handlers]

    def _dispatch_available(self) -> bool:
        dispatched = False
        while True:
            free = self._free_types()
            if not free:
                return dispatched
            with session_scope() as s:
                job = q.claim_next(s, self.worker_id, free)
                if job is None:
                    return dispatched
                job_id, job_type, payload, attempt = job.id, job.type, dict(job.payload), job.attempts
            with self._lock:
                self._running[job_type] = self._running.get(job_type, 0) + 1
            future = self._pool.submit(self._execute, job_id, job_type, payload, attempt)
            with self._lock:
                self._futures.add(future)
            future.add_done_callback(lambda f, t=job_type: self._done(f, t))
            dispatched = True

    def _done(self, future: Future[None], job_type: str) -> None:
        with self._lock:
            self._running[job_type] -= 1
            self._futures.discard(future)

    def _execute(self, job_id: int, job_type: str, payload: dict[str, Any], attempt: int) -> None:
        ctx = JobContext(job_id=job_id, job_type=job_type, attempt=attempt, settings=self.settings)
        started = time.monotonic()
        log.info("job.start", job_id=job_id, type=job_type, attempt=attempt, payload=payload)
        try:
            self.handlers[job_type](ctx, payload)
        except Exception as exc:  # noqa: BLE001 - la cola debe capturar todo
            with session_scope() as s:
                cancelled = q.is_cancelled(s, job_id)
            if cancelled or isinstance(exc, JobCancelled):
                log.info("job.cancelled", job_id=job_id, type=job_type)
                with session_scope() as s:
                    q.mark_failed(s, job_id, "detenido por el usuario", retryable=False)
                return
            retryable = exc.retryable if isinstance(exc, ClipperError) else True
            message = f"{type(exc).__name__}: {exc}"
            log.error(
                "job.failed",
                job_id=job_id,
                type=job_type,
                attempt=attempt,
                retryable=retryable,
                error=message,
                trace=traceback.format_exc(limit=5),
            )
            with session_scope() as s:
                job = q.mark_failed(s, job_id, message, retryable=retryable)
                final = job is not None and job.status == "failed"
            if final and self.on_final_failure is not None:
                try:
                    self.on_final_failure(job_type, payload, message)
                except Exception:  # noqa: BLE001
                    log.exception("job.failure_hook_error", job_id=job_id)
            return
        with session_scope() as s:
            q.mark_succeeded(s, job_id)
        log.info("job.done", job_id=job_id, type=job_type, seconds=round(time.monotonic() - started, 2))
