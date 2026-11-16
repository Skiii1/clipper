import threading
from datetime import timedelta

from clipper.queue import jobs as q
from clipper.queue.worker import Worker
from clipper.storage.db import Job, session_scope, utcnow


def test_enqueue_claim_succeed(settings) -> None:
    with session_scope() as s:
        job_id = q.enqueue(s, "detect", {"video_id": "v1"}, video_id="v1").id
    with session_scope() as s:
        job = q.claim_next(s, "w1")
        assert job is not None and job.id == job_id and job.status == "running" and job.attempts == 1
        assert q.claim_next(s, "w2") is None
        q.mark_succeeded(s, job_id)
    with session_scope() as s:
        assert s.get(Job, job_id).status == "succeeded"


def test_retry_with_backoff_then_fail(settings) -> None:
    with session_scope() as s:
        job_id = q.enqueue(s, "render", {}, max_attempts=2).id
    with session_scope() as s:
        q.claim_next(s, "w")
        job = q.mark_failed(s, job_id, "boom")
        assert job.status == "queued" and job.run_after > utcnow() + timedelta(seconds=5)
        # no se puede reclamar hasta que venza el backoff
        assert q.claim_next(s, "w") is None
        job.run_after = utcnow() - timedelta(seconds=1)
    with session_scope() as s:
        q.claim_next(s, "w")
        job = q.mark_failed(s, job_id, "boom otra vez")
        assert job.status == "failed" and job.attempts == 2
        assert [e.level for e in job.events][-1] == "error"


def test_non_retryable_fails_immediately(settings) -> None:
    with session_scope() as s:
        job_id = q.enqueue(s, "ingest", {}, max_attempts=5).id
        q.claim_next(s, "w")
        assert q.mark_failed(s, job_id, "drm", retryable=False).status == "failed"


def test_concurrent_claims_are_exclusive(settings) -> None:
    with session_scope() as s:
        for _ in range(20):
            q.enqueue(s, "publish", {})
    claimed: list[int] = []
    lock = threading.Lock()

    def grab(name: str) -> None:
        while True:
            with session_scope() as s:
                job = q.claim_next(s, name)
                if job is None:
                    return
                with lock:
                    claimed.append(job.id)

    threads = [threading.Thread(target=grab, args=(f"w{i}",)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(claimed) == 20 and len(set(claimed)) == 20


def test_worker_runs_handlers_and_records_failures(settings) -> None:
    calls: list[str] = []
    failures: list[tuple[str, str]] = []

    def ok(ctx, payload):
        calls.append(payload["name"])

    def bad(ctx, payload):
        from clipper.errors import NonRetryableError

        raise NonRetryableError("no se puede")

    with session_scope() as s:
        q.enqueue(s, "detect", {"name": "a"}, video_id="v")
        q.enqueue(s, "detect", {"name": "b"}, video_id="v")
        bad_id = q.enqueue(s, "render", {"clip_id": "c"}, video_id="v").id

    worker = Worker({"detect": ok, "render": bad}, settings=settings,
                    on_final_failure=lambda t, p, e: failures.append((t, e)))
    worker.run_until_idle("v", poll_s=0.05)
    assert sorted(calls) == ["a", "b"]
    assert failures and failures[0][0] == "render"
    with session_scope() as s:
        assert s.get(Job, bad_id).status == "failed"


def test_requeue_stale(settings) -> None:
    with session_scope() as s:
        job_id = q.enqueue(s, "render", {}).id
        q.claim_next(s, "w")
        s.get(Job, job_id).locked_at = utcnow() - timedelta(hours=10)
    with session_scope() as s:
        assert q.requeue_stale(s, 3600) == 1
        assert s.get(Job, job_id).status == "queued"
