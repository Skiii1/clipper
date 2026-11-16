"""Generación de un VOD sintético para pruebas (sin descargar contenido de terceros).

Vídeo: patrón de test de FFmpeg 1920x1080. Audio: voz TTS si hay un motor disponible
(espeak-ng en Linux/Docker, SAPI en Windows); si no, tonos (sin subtítulos posibles).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from clipper.utils.ffmpeg import run_ffmpeg
from clipper.utils.files import temp_dir

SCRIPT_ES = (
    "Hola a todos, bienvenidos al directo de hoy. Vamos a probar el sistema de clips automáticos. "
    "Primero un rato tranquilo explicando la configuración, nada especial por aquí. "
    "Seguimos hablando del plan para esta tarde y de lo que vamos a jugar. "
    "¡No puede ser! ¡Qué locura! ¡Madre mía, increíble, lo hemos conseguido! "
    "Jajaja, de verdad, no me lo creo, ha sido brutal. ¡Vamos! ¡Clip, clip, clip! "
    "Bueno, volvemos a la calma. Gracias por estar aquí y nos vemos en el siguiente directo."
)


def _tts_espeak(text: str, wav: Path) -> bool:
    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    if not exe:
        return False
    proc = subprocess.run([exe, "-v", "es", "-s", "150", "-w", str(wav), text], capture_output=True, check=False)
    return proc.returncode == 0 and wav.exists()


def _tts_sapi(text: str, wav: Path) -> bool:
    if sys.platform != "win32":
        return False
    safe = text.replace("'", "''")
    script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$v = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like 'es*' } | Select-Object -First 1; "
        "if ($v) { $s.SelectVoice($v.VoiceInfo.Name) }; "
        "$s.Rate = 0; "
        f"$s.SetOutputToWaveFile('{wav}'); $s.Speak('{safe}'); $s.Dispose()"
    )
    proc = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, check=False)
    return proc.returncode == 0 and wav.exists() and wav.stat().st_size > 1000


def make_sample_vod(
    out: Path, *, seconds: int = 75, text: str = SCRIPT_ES, tts: bool = True
) -> tuple[Path, bool]:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with temp_dir("sample_") as td:
        speech = td / "speech.wav"
        has_speech = tts and (_tts_espeak(text, speech) or _tts_sapi(text, speech))
        video_in = ["-f", "lavfi", "-i", f"testsrc2=size=1920x1080:rate=30:duration={seconds}"]
        if has_speech:
            # Voz + un pico de ruido en la parte "emocionante" para la señal de energía.
            audio_in = ["-i", str(speech), "-f", "lavfi", "-i", f"anoisesrc=d={seconds}:a=0.02"]
            graph = "[1:a]apad,aresample=48000[v];[2:a]aresample=48000[n];[v][n]amix=inputs=2:duration=longest[a]"
            maps = ["-map", "0:v", "-map", "[a]"]
        else:
            audio_in = ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
            graph = "[1:a]aresample=48000[a]"
            maps = ["-map", "0:v", "-map", "[a]"]
        run_ffmpeg([
            *video_in, *audio_in,
            "-filter_complex", graph, *maps,
            "-t", str(seconds),
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            str(out),
        ])
    return out, has_speech
