"""Grabación de directos con la API Python de streamlink.

El flujo se lee por bloques de 1 MiB y se le pasa a FFmpeg por una tubería. FFmpeg lo guarda con el
*segment muxer* en ``-c copy`` (misma calidad que el original, sin recodificar), cortando en un
fotograma clave cada ``chunk_minutes``. Cada tramo terminado se entrega a ``on_chunk`` mientras la
grabación sigue, para que el resto del pipeline (transcribir, detectar, renderizar, publicar) avance
durante el directo en vez de esperar a que acabe.

Sin ``chunk_minutes``/``on_chunk`` se graba un único archivo, como antes.
Usar solo con canales propios o con permiso explícito del creador.
"""

from __future__ import annotations

import contextlib
import csv
import subprocess
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from clipper.errors import IngestError
from clipper.ingest.base import IngestResult, detect_platform
from clipper.logs import get_logger
from clipper.utils.ffmpeg import ffmpeg_bin
from clipper.utils.files import new_id

log = get_logger(__name__)

CHUNK = 1024 * 1024
LIST_POLL_S = 5.0


class Readable(Protocol):
    def read(self, size: int) -> bytes: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class LiveChunk:
    index: int  # 0, 1, 2... dentro de esta grabación
    path: Path
    start_s: float  # posición del tramo dentro de la grabación
    end_s: float

    @property
    def duration(self) -> float:
        return self.end_s - self.start_s


ChunkFn = Callable[[LiveChunk], None]


class SegmentedRecorder:
    """Escribe un flujo MPEG-TS/HLS en tramos MP4 (``-c copy``) y avisa de cada tramo cerrado."""

    def __init__(
        self,
        dest_dir: Path,
        stem: str,
        *,
        segment_s: float,
        on_chunk: ChunkFn | None = None,
        heartbeat: Callable[[], None] | None = None,
    ) -> None:
        self.dest_dir = dest_dir
        self.stem = stem
        self.segment_s = segment_s
        self.on_chunk = on_chunk
        self.heartbeat = heartbeat
        self.list_path = dest_dir / f"{stem}.segments.csv"
        self.chunks: list[LiveChunk] = []
        self.written = 0
        self._seen = 0
        # Los tramos se entregan en otro hilo: el bucle de lectura no puede pararse (streamlink
        # solo guarda unos segundos en su buffer y se perderían segmentos del directo).
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-chunk")
        self._futures: list[Future[None]] = []
        self._errors: list[BaseException] = []
        self._lock = threading.Lock()

    def _ffmpeg_cmd(self) -> list[str]:
        return [
            ffmpeg_bin(), "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
            "-i", "pipe:0",
            "-dn", "-sn",  # los metadatos ID3/datos del HLS no caben en MP4
            "-c", "copy",
            "-f", "segment",
            "-segment_time", f"{self.segment_s:.3f}",
            "-reset_timestamps", "1",
            "-segment_format", "mp4",
            "-segment_list", str(self.list_path),
            "-segment_list_type", "csv",
            str(self.dest_dir / f"{self.stem}.%03d.mp4"),
        ]

    def record(self, fd: Readable, *, deadline: float) -> list[LiveChunk]:
        self.dest_dir.mkdir(parents=True, exist_ok=True)
        self.list_path.unlink(missing_ok=True)
        err_path = self.dest_dir / f"{self.stem}.ffmpeg.log"
        # stderr a un archivo y no a una tubería: si nadie la lee y FFmpeg escribe mucho, se bloquearía.
        err_fh = err_path.open("wb")
        proc = subprocess.Popen(self._ffmpeg_cmd(), stdin=subprocess.PIPE, stderr=err_fh)
        assert proc.stdin is not None
        failure: BaseException | None = None
        try:
            last_poll = last_log = time.monotonic()
            while time.monotonic() < deadline:
                data = fd.read(CHUNK)
                if not data:
                    break
                try:
                    proc.stdin.write(data)
                except OSError as exc:  # FFmpeg murió: se informa abajo con su stderr
                    failure = exc
                    break
                self.written += len(data)
                now = time.monotonic()
                if self.heartbeat is not None:
                    self.heartbeat()
                if now - last_poll >= LIST_POLL_S:
                    last_poll = now
                    self._collect()
                if now - last_log > 60:
                    last_log = now
                    log.info("ingest.live.progress", megabytes=round(self.written / CHUNK, 1), chunks=self._seen)
        except BaseException as exc:  # corte de red, Ctrl+C...: se cierran los tramos ya grabados
            failure = exc
        finally:
            fd.close()
            with contextlib.suppress(OSError):
                proc.stdin.close()
            code = proc.wait()
            err_fh.close()
            stderr = err_path.read_text(encoding="utf-8", errors="replace").strip()
            err_path.unlink(missing_ok=True)
            self._collect()  # al cerrar stdin FFmpeg termina el último tramo y lo apunta en la lista
            self._pool.shutdown(wait=True)

        if self._errors:
            raise self._errors[0]
        if failure is not None:
            if isinstance(failure, OSError) and code != 0:
                raise IngestError(f"FFmpeg dejó de aceptar el directo (código {code}): {stderr[-1500:]}")
            raise failure
        if code != 0 and not self.chunks:
            raise IngestError(f"FFmpeg falló al grabar el directo (código {code}): {stderr[-1500:]}")
        return self.chunks

    def _collect(self) -> None:
        """Lee la lista de tramos que FFmpeg va cerrando y entrega los nuevos."""
        if not self.list_path.exists():
            return
        with self.list_path.open(newline="", encoding="utf-8") as fh:
            rows = [r for r in csv.reader(fh) if len(r) >= 3]
        for name, start, end in (r[:3] for r in rows[self._seen:]):
            chunk = LiveChunk(index=self._seen, path=self.dest_dir / name, start_s=float(start), end_s=float(end))
            self._seen += 1
            self.chunks.append(chunk)
            log.info("ingest.live.chunk", index=chunk.index, path=str(chunk.path), seconds=round(chunk.duration))
            if self.on_chunk is not None:
                self._futures.append(self._pool.submit(self._deliver, chunk))

    def _deliver(self, chunk: LiveChunk) -> None:
        assert self.on_chunk is not None
        try:
            self.on_chunk(chunk)
        except BaseException as exc:  # noqa: BLE001 - se re-lanza al terminar la grabación
            log.exception("ingest.live.chunk_error", index=chunk.index)
            with self._lock:
                self._errors.append(exc)


def _open_stream(url: str) -> Readable:
    from streamlink import Streamlink
    from streamlink.exceptions import NoPluginError, PluginError, StreamError

    session = Streamlink()
    # Varios segmentos HLS en paralelo: si la red da un tirón, se recupera sin perder trozos del directo.
    session.set_option("stream-segment-threads", 3)
    try:
        streams = session.streams(url)
    except NoPluginError as exc:
        raise IngestError(f"streamlink no soporta esta URL: {url}", retryable=False) from exc
    except PluginError as exc:
        raise IngestError(f"streamlink: {exc}") from exc
    if not streams:
        raise IngestError("El canal no está en directo o no hay streams disponibles.", retryable=False)
    stream = streams.get("best") or next(iter(streams.values()))
    try:
        return stream.open()
    except StreamError as exc:
        raise IngestError(f"No se pudo abrir el stream: {exc}") from exc


def record_live(
    url: str,
    dest_dir: Path,
    video_id: str,
    *,
    max_minutes: int,
    chunk_minutes: float = 0,
    on_chunk: ChunkFn | None = None,
    heartbeat: Callable[[], None] | None = None,
) -> IngestResult:
    """Graba el directo. Con ``chunk_minutes`` y ``on_chunk`` entrega tramos mientras graba."""
    chunked = chunk_minutes > 0 and on_chunk is not None
    # Sin tramos, un único segmento más largo que la grabación máxima.
    segment_s = chunk_minutes * 60 if chunked else (max_minutes + 60) * 60
    # Token por intento: un reintento no pisa los tramos que ya están en el pipeline.
    stem = f"{video_id}.live.{new_id()[:6]}"
    started = time.strftime("%Y-%m-%d %H:%M")

    fd = _open_stream(url)
    log.info("ingest.live.start", url=url, max_minutes=max_minutes, chunk_minutes=chunk_minutes if chunked else 0)
    recorder = SegmentedRecorder(dest_dir, stem, segment_s=segment_s, on_chunk=on_chunk if chunked else None,
                                 heartbeat=heartbeat)
    chunks = recorder.record(fd, deadline=time.monotonic() + max_minutes * 60)
    recorder.list_path.unlink(missing_ok=True)
    if recorder.written == 0 or not chunks:
        raise IngestError("No se recibieron datos del directo.")

    title = f"Directo {started}"
    duration = chunks[-1].end_s
    log.info("ingest.live.done", chunks=len(chunks), megabytes=round(recorder.written / CHUNK, 1),
             minutes=round(duration / 60, 1))
    if chunked:
        return IngestResult(path=dest_dir, platform=detect_platform(url), title=title, duration=duration,
                            is_live_recording=True, extra={"chunks": len(chunks)})
    out_path = dest_dir / f"{video_id}.mp4"
    out_path.unlink(missing_ok=True)
    chunks[0].path.replace(out_path)
    return IngestResult(path=out_path, platform=detect_platform(url), title=title, duration=duration,
                        is_live_recording=True)
