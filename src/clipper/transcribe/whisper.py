"""Transcripción con faster-whisper (CTranslate2) y timestamps por palabra.

Decisiones:
- Se transcribe el WAV 16 kHz mono ya extraído (no se decodifica el vídeo dos veces).
- ``word_timestamps=True`` para subtítulos karaoke; ``vad_filter`` reduce alucinaciones en silencios.
- ``condition_on_previous_text=False`` evita bucles de repetición en directos largos.
- El modelo se cachea por proceso (cargarlo cuesta segundos y cientos de MB).
- ``regions``: en streams largos solo se transcriben las zonas calientes (``detect.hotspots``).
- Cada bloque transcrito se guarda en ``cache_dir``: si el job se reintenta, retoma donde iba.
"""

from __future__ import annotations

import json
import os
import threading
import time
import wave
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from clipper.config import Settings, get_settings
from clipper.errors import TranscriptionError
from clipper.logs import get_logger
from clipper.models import Segment, Transcript, Word

log = get_logger(__name__)

ProgressFn = Callable[[float, float], None]  # (segundos hechos, segundos totales)


class Transcriber(Protocol):
    def transcribe(
        self,
        audio_path: Path,
        *,
        regions: list[tuple[float, float]] | None = None,
        progress: ProgressFn | None = None,
        cache_dir: Path | None = None,
    ) -> Transcript: ...


_MODEL_CACHE: dict[tuple[str, str, str, int], Any] = {}
_MODEL_LOCK = threading.Lock()

SAMPLE_RATE = 16000
CHUNK_S = 20 * 60  # bloques de 20 min: ~77 MB en float32, independiente de la duración del VOD
CUT_SEARCH_S = 15  # el corte entre bloques se hace en el punto más silencioso de los últimos 15 s


def iter_wav_chunks(
    path: Path,
    chunk_s: int = CHUNK_S,
    search_s: int = CUT_SEARCH_S,
    *,
    start_s: float = 0.0,
    end_s: float | None = None,
) -> Iterator[tuple[float, np.ndarray]]:
    """Itera (offset_s, audio float32) sobre un WAV PCM16 mono 16 kHz, cortando en silencios.

    ``start_s``/``end_s`` limitan la lectura a un tramo (zonas calientes).

    Leemos el WAV nosotros (en vez de dejar que faster-whisper lo decodifique con PyAV) para:
    1) no cargar horas de audio en RAM, 2) no depender de la API de PyAV, que cambia entre versiones.
    """
    with wave.open(str(path), "rb") as wf:
        if (wf.getframerate(), wf.getnchannels(), wf.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise TranscriptionError(
                f"{path} debe ser WAV PCM16 mono {SAMPLE_RATE} Hz (usa utils.ffmpeg.extract_audio_wav)",
                retryable=False,
            )
        total = wf.getnframes()
        if end_s is not None:
            total = min(total, int(round(end_s * SAMPLE_RATE)))
        pos = max(0, int(round(start_s * SAMPLE_RATE)))
        while pos < total:
            want = min(chunk_s * SAMPLE_RATE, total - pos)
            wf.setpos(pos)
            data = np.frombuffer(wf.readframes(want), dtype="<i2")
            if not data.size:
                break
            if pos + data.size < total and data.size > search_s * SAMPLE_RATE:
                frame = SAMPLE_RATE // 10
                tail = data[-search_s * SAMPLE_RATE :].astype(np.float32)
                n = tail.size // frame
                rms = np.sqrt(np.mean(tail[: n * frame].reshape(n, frame) ** 2, axis=1))
                cut = data.size - tail.size + int(np.argmin(rms)) * frame + frame // 2
                data = data[:cut]
            yield pos / SAMPLE_RATE, data.astype(np.float32) / 32768.0
            pos += data.size


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import ctranslate2

        return "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


def resolve_model_size(model: str, device: str, cpu_count: int | None = None) -> str:
    """``auto``: medium con GPU; en CPU, base (<8 núcleos lógicos) o small.

    Medido en un Celeron N4500 (2 núcleos, int8, beam 1): tiny ≈ x5 tiempo real, base ≈ x2,
    small por debajo del tiempo real: en portátiles modestos solo base/tiny son viables.
    """
    if model != "auto":
        return model
    if device == "cuda":
        return "medium"
    cores = cpu_count if cpu_count is not None else (os.cpu_count() or 2)
    return "small" if cores >= 8 else "base"


def _resolve_compute_type(compute_type: str, device: str) -> str:
    if compute_type != "auto":
        return compute_type
    return "float16" if device == "cuda" else "int8"


class FasterWhisperTranscriber:
    def __init__(
        self,
        model_size: str,
        *,
        device: str = "auto",
        compute_type: str = "auto",
        language: str | None = None,
        beam_size: int = 5,
        vad: bool = True,
        cpu_threads: int = 0,
    ) -> None:
        self.model_size = model_size
        self.device = _resolve_device(device)
        self.compute_type = _resolve_compute_type(compute_type, self.device)
        self.language = language
        self.beam_size = beam_size
        self.vad = vad
        self.cpu_threads = cpu_threads

    @classmethod
    def from_settings(cls, settings: Settings) -> FasterWhisperTranscriber:
        device = _resolve_device(settings.whisper_device)
        return cls(
            resolve_model_size(settings.whisper_model, device),
            device=device,
            compute_type=settings.whisper_compute_type,
            language=settings.whisper_language,
            beam_size=settings.whisper_beam_size or (5 if device == "cuda" else 1),
            vad=settings.whisper_vad,
            cpu_threads=settings.effective_cpu_threads,
        )

    def _model(self) -> Any:
        key = (self.model_size, self.device, self.compute_type, self.cpu_threads)
        with _MODEL_LOCK:
            if key not in _MODEL_CACHE:
                from faster_whisper import WhisperModel

                log.info("whisper.load_model", model=self.model_size, device=self.device,
                         compute=self.compute_type, threads=self.cpu_threads)
                _MODEL_CACHE[key] = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                    cpu_threads=self.cpu_threads,
                )
            return _MODEL_CACHE[key]

    def _transcribe_chunk(
        self, model: Any, audio: np.ndarray, offset: float, language: str | None
    ) -> tuple[list[Segment], str | None]:
        segments_iter, info = model.transcribe(
            audio,
            language=language,
            word_timestamps=True,
            vad_filter=self.vad,
            beam_size=self.beam_size,
            condition_on_previous_text=False,
        )
        out: list[Segment] = []
        for seg in segments_iter:  # generador: la transcripción ocurre al iterar
            words = [
                Word(
                    start=round(offset + float(w.start), 3),
                    end=round(offset + float(w.end), 3),
                    text=w.word.strip(),
                    prob=float(w.probability),
                )
                for w in (seg.words or [])
                if w.word.strip()
            ]
            out.append(
                Segment(
                    start=round(offset + float(seg.start), 3),
                    end=round(offset + float(seg.end), 3),
                    text=seg.text.strip(),
                    words=words,
                )
            )
        # Mismo idioma en todos los bloques (el autodetectado en el primero).
        return out, language or info.language

    def transcribe(
        self,
        audio_path: Path,
        *,
        regions: list[tuple[float, float]] | None = None,
        progress: ProgressFn | None = None,
        cache_dir: Path | None = None,
    ) -> Transcript:
        if not audio_path.is_file():
            raise TranscriptionError(f"No existe el audio {audio_path}", retryable=False)
        with wave.open(str(audio_path), "rb") as wf:
            total_s = wf.getnframes() / float(wf.getframerate() or SAMPLE_RATE)
        spans = [(max(0.0, a), min(total_s, b)) for a, b in regions] if regions else [(0.0, total_s)]
        spans = [(a, b) for a, b in spans if b > a]
        work_s = sum(b - a for a, b in spans) or 1.0
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)

        model = None  # se carga solo si hay algo que no esté en caché
        started = time.monotonic()
        language = self.language
        segments: list[Segment] = []
        done_s = 0.0
        resumed = 0
        try:
            for span_start, span_end in spans:
                for offset, audio in iter_wav_chunks(audio_path, start_s=span_start, end_s=span_end):
                    chunk_s = audio.size / SAMPLE_RATE
                    cache_file = cache_dir / f"{offset:.3f}_{chunk_s:.3f}.json" if cache_dir else None
                    if cache_file is not None and cache_file.exists():
                        cached = json.loads(cache_file.read_text(encoding="utf-8"))
                        chunk_segments = [Segment.model_validate(x) for x in cached["segments"]]
                        language = language or cached.get("language")
                        resumed += 1
                    else:
                        if model is None:
                            model = self._model()
                        chunk_segments, language = self._transcribe_chunk(model, audio, offset, language)
                        if cache_file is not None:
                            tmp = cache_file.with_suffix(".tmp")
                            payload = {"language": language, "segments": [x.model_dump() for x in chunk_segments]}
                            tmp.write_text(json.dumps(payload), encoding="utf-8")
                            tmp.replace(cache_file)
                    segments.extend(chunk_segments)
                    done_s += chunk_s
                    log.info("whisper.progress", percent=round(100 * done_s / work_s, 1), done_s=round(done_s),
                             total_s=round(work_s), elapsed_s=round(time.monotonic() - started))
                    if progress is not None:
                        progress(done_s, work_s)
        except TranscriptionError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise TranscriptionError(f"faster-whisper falló: {exc}") from exc

        transcript = Transcript(
            language=language,
            duration=round(total_s, 3),
            segments=segments,
            regions=[(round(a, 3), round(b, 3)) for a, b in spans] if regions else None,
        )
        elapsed = time.monotonic() - started
        log.info(
            "whisper.done",
            language=language,
            segments=len(segments),
            words=sum(len(s.words) for s in segments),
            audio_s=round(total_s, 1),
            transcribed_s=round(work_s, 1),
            resumed_chunks=resumed,
            elapsed_s=round(elapsed, 1),
            speed=f"x{work_s / max(elapsed, 1e-6):.1f}",
        )
        return transcript


def get_transcriber(settings: Settings | None = None) -> Transcriber:
    return FasterWhisperTranscriber.from_settings(settings or get_settings())


def to_srt(transcript: Transcript) -> str:
    def ts(t: float) -> str:
        ms = int(round(t * 1000))
        h, ms = divmod(ms, 3_600_000)
        m, ms = divmod(ms, 60_000)
        s, ms = divmod(ms, 1000)
        return f"{h:02}:{m:02}:{s:02},{ms:03}"

    lines = []
    for i, seg in enumerate(transcript.segments, 1):
        lines.append(f"{i}\n{ts(seg.start)} --> {ts(seg.end)}\n{seg.text}\n")
    return "\n".join(lines)
