"""Cola de trabajos persistente en base de datos.

- ``claim_next`` usa un UPDATE condicional (``WHERE status='queued'``): solo un worker gana
  cada job, tanto en SQLite como en Postgres, sin SQL específico de motor.
- Reintentos con backoff exponencial (10s, 20s, 40s... máx. 10 min).
- Los errores marcados ``retryable=False`` fallan directamente.
- ``cancel_jobs`` marca jobs como ``cancelled``: los encolados ya no se reclaman y los que están
  corriendo se paran en su siguiente latido (``JobContext.heartbeat``). Un job cancelado nunca vuelve
  a ``succeeded``/``queued`` aunque su handler termine o falle después.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from clipper.config import get_settings
from clipper.storage.db import Job, JobEvent, utcnow

JOB_TYPES = ("ingest", "transcribe", "detect", "render", "publish")
ACTIVE_STATUSES = ("queued", "running")


def enqueue(
    session: Session,
    job_type: str,
    payload: dict[str, Any],
    *,
    video_id: str | None = None,
    clip_id: str | None = None,
    max_attempts: int | None = None,
) -> Job:
    if job_type not in JOB_TYPES:
        raise ValueError(f"Tipo de job desconocido: {job_type}")
    job = Job(
        type=job_type,
        payload=payload,
        status="queued",
        max_attempts=max_attempts or get_settings().job_max_attempts,
        run_after=utcnow(),
        video_id=video_id,
        clip_id=clip_id,
    )
    session.add(job)
    session.flush()
    add_event(session, job.id, "info", f"encolado ({job_type})")
    return job


def add_event(session: Session, job_id: int, level: str, message: str) -> None:
    session.add(JobEvent(job_id=job_id, level=level, message=message[:4000]))


def claim_next(session: Session, worker_id: str, types: list[str] | None = None) -> Job | None:
    """Reclama el siguiente job listo. Devuelve None si no hay ninguno."""
    now = utcnow()
    query = (
        select(Job.id)
        .where(Job.status == "queued", Job.run_after <= now)
        .order_by(Job.run_after, Job.id)
        .limit(10)
    )
    if types is not None:
        if not types:
            return None
        query = query.where(Job.type.in_(types))
    for job_id in session.scalars(query).all():
        result = session.execute(
            update(Job)
            .where(Job.id == job_id, Job.status == "queued")
            .values(
                status="running",
                locked_by=worker_id,
                locked_at=now,
                attempts=Job.attempts + 1,
                updated_at=now,
            )
        )
        if result.rowcount == 1:  # type: ignore[attr-defined]
            session.commit()
            job = session.get(Job, job_id)
            if job is not None:
                session.refresh(job)
            return job
    session.commit()
    return None


def mark_succeeded(session: Session, job_id: int) -> None:
    job = session.get(Job, job_id)
    if job is None or job.status == "cancelled":
        return
    job.status = "succeeded"
    job.locked_by = None
    job.last_error = None
    add_event(session, job_id, "info", "completado")


def touch(session: Session, job_id: int) -> None:
    """Latido de un job en curso."""
    session.execute(update(Job).where(Job.id == job_id, Job.status == "running").values(locked_at=utcnow()))


def backoff_seconds(attempt: int) -> int:
    return int(min(600, 10 * 2 ** max(attempt - 1, 0)))


def mark_failed(session: Session, job_id: int, error: str, *, retryable: bool = True) -> Job | None:
    job = session.get(Job, job_id)
    if job is None:
        return None
    if job.status == "cancelled":  # se paró a petición del usuario: ni reintento ni fallo
        job.locked_by = None
        return job
    job.last_error = error[:8000]
    job.locked_by = None
    if retryable and job.attempts < job.max_attempts:
        delay = backoff_seconds(job.attempts)
        job.status = "queued"
        job.run_after = utcnow() + timedelta(seconds=delay)
        add_event(
            session, job_id, "warning", f"intento {job.attempts}/{job.max_attempts} falló; reintento en {delay}s: {error}"
        )
    else:
        job.status = "failed"
        add_event(session, job_id, "error", f"fallo definitivo tras {job.attempts} intento(s): {error}")
    return job


def retry_job(session: Session, job_id: int) -> Job | None:
    job = session.get(Job, job_id)
    if job is None or job.status not in {"failed", "succeeded", "cancelled"}:
        return job
    job.status = "queued"
    job.attempts = 0
    job.run_after = utcnow()
    add_event(session, job_id, "info", "reintento manual")
    return job


def cancel_jobs(session: Session, video_ids: list[str] | None = None) -> int:
    """Cancela los jobs encolados o en curso (de esos vídeos, o todos). Devuelve cuántos."""
    query = select(Job).where(Job.status.in_(ACTIVE_STATUSES))
    if video_ids is not None:
        if not video_ids:
            return 0
        query = query.where(Job.video_id.in_(video_ids))
    jobs = session.scalars(query).all()
    for job in jobs:
        note = "cancelado; se detiene en cuanto pueda" if job.status == "running" else "cancelado"
        job.status = "cancelled"
        job.locked_by = None
        add_event(session, job.id, "warning", note)
    return len(jobs)


def is_cancelled(session: Session, job_id: int) -> bool:
    return session.scalar(select(Job.status).where(Job.id == job_id)) == "cancelled"


def requeue_stale(session: Session, older_than_s: int) -> int:
    """Recupera jobs 'running' de un worker que murió (crash, reinicio del contenedor)."""
    limit = utcnow() - timedelta(seconds=older_than_s)
    stale = session.scalars(select(Job).where(Job.status == "running", Job.locked_at < limit)).all()
    for job in stale:
        mark_failed(session, job.id, "job abandonado (worker caído o timeout)", retryable=True)
    return len(stale)


def pending_count(session: Session, video_id: str | None = None) -> int:
    query = select(Job.id).where(Job.status.in_(ACTIVE_STATUSES))
    if video_id:
        query = query.where(Job.video_id == video_id)
    return len(session.scalars(query).all())
