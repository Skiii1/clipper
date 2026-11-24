"""Fuente de los subtítulos: si la de la plantilla no está instalada, una que sí lo esté.

En Docker/Linux fontconfig ya sustituye por una parecida y las plantillas usan DejaVu Sans (instalada
en la imagen). En Windows sin Docker DejaVu no suele estar y libass acabaría eligiendo cualquiera, así
que se cambia por una fuente de sistema conocida.
"""

from __future__ import annotations

import sys
from functools import lru_cache

from clipper.logs import get_logger

log = get_logger(__name__)

FALLBACKS = {"win32": ("Arial", "Segoe UI", "Verdana"), "darwin": ("Helvetica", "Arial")}


@lru_cache(maxsize=1)
def _windows_font_names() -> frozenset[str]:
    """Nombres de familia registrados en Windows (todo el sistema y solo el usuario)."""
    import winreg

    names: set[str] = set()
    key_path = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts"
    for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        try:
            with winreg.OpenKey(hive, key_path) as key:
                i = 0
                while True:
                    try:
                        value_name = winreg.EnumValue(key, i)[0]
                    except OSError:
                        break
                    i += 1
                    # "Arial Bold (TrueType)" / "Cambria & Cambria Math (TrueType)"
                    base = value_name.split(" (")[0]
                    for part in base.split(" & "):
                        names.add(part.strip().lower())
        except OSError:
            continue
    return frozenset(names)


def font_installed(name: str) -> bool | None:
    """True/False en Windows; None donde no se puede saber barato (fontconfig ya hace de fallback)."""
    if sys.platform != "win32":
        return None
    wanted = name.strip().lower()
    return any(n == wanted or n.startswith(wanted + " ") for n in _windows_font_names())


@lru_cache(maxsize=32)
def resolve_font(name: str) -> str:
    if font_installed(name) is not False:
        return name
    for candidate in FALLBACKS.get(sys.platform, ()):
        if font_installed(candidate):
            log.info("render.font_fallback", wanted=name, using=candidate)
            return candidate
    return name
