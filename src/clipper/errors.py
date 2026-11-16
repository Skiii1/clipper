"""Jerarquía de errores. ``retryable`` decide si la cola reintenta el job."""

from __future__ import annotations


class ClipperError(Exception):
    retryable: bool = True

    def __init__(self, message: str, *, retryable: bool | None = None) -> None:
        super().__init__(message)
        if retryable is not None:
            self.retryable = retryable


class NonRetryableError(ClipperError):
    retryable = False


class JobCancelled(NonRetryableError):
    """El usuario detuvo el job (botón Detener / ``clipper stop``)."""


class ConfigError(NonRetryableError):
    pass


class IngestError(ClipperError):
    pass


class TranscriptionError(ClipperError):
    pass


class DetectionError(ClipperError):
    pass


class RenderError(ClipperError):
    pass


class PublishError(ClipperError):
    pass


class FFmpegNotFoundError(NonRetryableError):
    pass


class FFmpegError(RenderError):
    pass
