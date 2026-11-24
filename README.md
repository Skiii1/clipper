# Clipper

Herramienta local para automatizar el clipping de directos y VODs:

**ingesta → transcripción → detección de momentos → corte → reencuadre 9:16 → subtítulos karaoke → aprobación humana → publicación**

Todo corre en tu máquina (CLI + panel web en `127.0.0.1`), con cola de trabajos persistente, reintentos y logs estructurados.

> ⚖️ **Uso previsto:** contenido propio o con permiso explícito del creador. No hay bypass de DRM, ni cookies, ni scraping agresivo. Lee la sección [Riesgos legales y técnicos](#riesgos-legales-y-técnicos).

---

## Índice

1. [Arquitectura](#arquitectura)
2. [Árbol del proyecto](#árbol-del-proyecto)
3. [Instalación](#instalación)
4. [Configuración](#configuración)
5. [Uso: CLI](#uso-cli)
6. [Panel web](#panel-web)
7. [Módulos: decisiones y cómo validarlos](#módulos-decisiones-y-cómo-validarlos)
8. [Publicación: estado real de cada API](#publicación-estado-real-de-cada-api)
9. [Plan de pruebas](#plan-de-pruebas)
10. [Riesgos legales y técnicos](#riesgos-legales-y-técnicos)
11. [Limitaciones conocidas y siguientes pasos](#limitaciones-conocidas-y-siguientes-pasos)

---

## Arquitectura

```
             ┌──────────── CLI (typer) ────────────┐      ┌──── Panel web (FastAPI, 127.0.0.1) ────┐
             │ ingest · transcribe · detect ·      │      │ lanzar pipeline · revisar/aprobar ·    │
             │ render · upload · pipeline · worker │      │ re-renderizar · jobs y errores         │
             └───────────────┬─────────────────────┘      └───────────────────┬────────────────────┘
                             │  encola / ejecuta etapas                       │
                             ▼                                                ▼
                 ┌──────────────────────── Cola (tabla jobs) ─────────────────────────┐
                 │ estados queued/running/succeeded/failed · reintentos con backoff   │
                 │ claim atómico (UPDATE condicional) · recuperación de jobs colgados │
                 └───────────────┬────────────────────────────────────────────────────┘
                                 │ Worker (pool de hilos con límites por tipo de job)
   ┌──────────┐   ┌────────────┐   ┌───────────┐   ┌──────────────────┐   ┌─────────────────────┐
   │ ingest   │──▶│ transcribe │──▶│ detect    │──▶│ render (N jobs   │──▶│ publish (1 job por  │
   │ yt-dlp / │   │ faster-    │   │ heurística│   │ en paralelo)     │   │ plataforma)         │
   │ streamlink│  │ whisper    │   │ + LLM opc.│   │ FFmpeg + libass  │   │ YouTube/TikTok/IG/  │
   │ / local  │   │ (palabras) │   │ JSON valid│   │                  │   │ simulado            │
   └──────────┘   └────────────┘   └───────────┘   └──────────────────┘   └─────────────────────┘
        │               │                │                  │                       │
        ▼               ▼                ▼                  ▼                       ▼
   data/videos     data/transcripts  data/moments      data/clips            data/published (simulado)
   data/audio (WAV 16 kHz)                              (+ miniaturas)

   Estado y metadatos: SQLite (WAL) por defecto · Postgres cambiando CLIPPER_DATABASE_URL
```

**Principios de diseño**

- **Etapas idempotentes y desacopladas.** Cada etapa lee/escribe ficheros en `data/` y su estado en la BD. Se pueden ejecutar sueltas (CLI) o encadenadas (cola).
- **FFmpeg primero.** Corte, reencuadre, subtítulos y normalización de audio se hacen en **una sola pasada** de FFmpeg por clip. MoviePy no se usa: no aportaba nada y es mucho más lento.
- **Nada de vídeo en memoria.** Descargas y grabaciones a disco por bloques, el audio se lee por bloques, y los renders usan temporales que se mueven de forma atómica al terminar.
- **El LLM es opcional y nunca bloquea.** Si falla o no está configurado, se usan las heurísticas.
- **Publicar es opt-in.** Por defecto `CLIPPER_PUBLISH_DRY_RUN=true` y `CLIPPER_REQUIRE_APPROVAL=true`: nada sale de tu máquina sin que lo apruebes.

## Árbol del proyecto

```
clipper/
├── pyproject.toml              # dependencias y entry point `clipper`
├── Dockerfile                  # python:3.11-slim + ffmpeg (libass) + fuentes
├── docker-compose.yml          # servicios web + worker (+ postgres opcional)
├── docker-compose.gpu.yml      # override NVIDIA (CUDA para Whisper, NVENC para render)
├── .env.example
├── templates/                  # plantillas de render (YAML)
│   ├── default.yaml            #   fondo desenfocado + karaoke
│   ├── center_crop.yaml        #   recorte central + palabra a palabra
│   └── split_facecam.yaml      #   facecam arriba + juego abajo
├── fonts/                      # fuentes propias opcionales (se instalan en la imagen)
├── src/clipper/
│   ├── config.py               # Settings (pydantic-settings, prefijo CLIPPER_)
│   ├── logs.py                 # logging estructurado JSON / clave=valor
│   ├── errors.py               # errores con flag `retryable`
│   ├── models.py               # Word, Segment, Transcript, Moment (contrato JSON)
│   ├── pipeline.py             # etapas + handlers de cola + encadenado
│   ├── cli.py                  # comandos typer
│   ├── samples.py              # VOD sintético con voz TTS para pruebas
│   ├── ingest/                 # yt-dlp (VOD), streamlink (directo), local
│   ├── transcribe/             # faster-whisper con timestamps por palabra
│   ├── detect/                 # señales de audio, heurísticas, re-ranking LLM
│   ├── render/                 # plantillas, filtergraph de reencuadre, ASS karaoke, render
│   ├── publish/                # interfaz Publisher + YouTube, TikTok, Instagram, dry-run
│   ├── queue/                  # cola en BD + worker con límites por tipo
│   ├── storage/                # modelos SQLAlchemy (videos, clips, publications, jobs)
│   ├── utils/                  # wrapper FFmpeg/PyAV, temporales
│   └── web/                    # FastAPI + plantillas Jinja2 (sin build de frontend)
└── tests/                      # unitarios + integración (FFmpeg real) + slow (Whisper real)
```

## Instalación

### Opción A: Docker (recomendada)

Requisitos: Docker Desktop (en Windows con WSL2).

```bash
cp .env.example .env
docker compose up --build -d
```

Abre <http://127.0.0.1:8000>. El puerto solo se publica en `127.0.0.1`, no en tu red.

Probar el pipeline de punta a punta con un vídeo sintético (no descarga nada de terceros):

```bash
docker compose run --rm worker make-sample /data/samples/sample_vod.mp4
```

```bash
docker compose run --rm worker pipeline /data/samples/sample_vod.mp4 --clips 2 --no-llm
```

Con GPU NVIDIA (no probado en la máquina de desarrollo; requiere NVIDIA Container Toolkit):

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d
```

### Opción B: local (Python 3.11+)

```bash
python -m venv .venv
```

```bash
.venv\Scripts\pip install -e ".[dev]"
```

(En Linux/macOS: `.venv/bin/pip`). El extra `dev` incluye `imageio-ffmpeg`, un FFmpeg empaquetado **con libass**, por si no tienes FFmpeg en el PATH. En producción usa el FFmpeg del sistema o `CLIPPER_FFMPEG_BIN`.

```bash
.venv\Scripts\clipper make-sample
```

```bash
.venv\Scripts\clipper --plain-logs pipeline data/samples/sample_vod.mp4 --clips 2 --no-llm
```

```bash
.venv\Scripts\clipper web --with-worker
```

En Windows también puedes hacer doble clic en **`iniciar.bat`**: arranca el panel con el worker y abre el navegador (si ya estaba en marcha, solo abre el navegador). Para que arranque solo al iniciar sesión:

```powershell
powershell -ExecutionPolicy Bypass -File inicio-automatico.ps1
```

(`-Quitar` lo desactiva). Crea un acceso directo en tu carpeta *Inicio*; no necesita administrador.

> Fuentes: si la de la plantilla (`DejaVu Sans`) no está instalada en Windows, los subtítulos usan `Arial` automáticamente (o `Segoe UI`/`Verdana`).

## Configuración

Todo por variables de entorno o `.env` (ver [`.env.example`](.env.example)). Las más importantes:

| Variable | Por defecto | Qué hace |
|---|---|---|
| `CLIPPER_WHISPER_MODEL` | `auto` | `auto` = `medium` con GPU; en CPU `base` (<8 núcleos) o `small`. También `tiny`…`large-v3` |
| `CLIPPER_WHISPER_BEAM_SIZE` | `0` (auto) | 5 con GPU, 1 en CPU |
| `CLIPPER_TRANSCRIBE_MODE` | `auto` | `hotspots` = solo zonas calientes; `auto` lo activa si el audio dura más de 45 min |
| `CLIPPER_HOTSPOT_BUDGET_S` | `2400` | segundos de audio a transcribir en modo hotspots |
| `CLIPPER_INGEST_MODE` | `auto` | `sections` = solo audio + tramo de vídeo de cada clip; `auto` lo activa en VODs remotos de más de 30 min |
| `CLIPPER_WHISPER_LANGUAGE` | `es` | vacío/`auto` = autodetección |
| `CLIPPER_DETECT_MIN_CLIP_S` / `MAX_CLIP_S` | `20` / `60` | duración de los clips |
| `CLIPPER_DETECT_TARGET_CLIPS` | `5` | clips por vídeo |
| `CLIPPER_DETECT_KEYWORDS` | lista en español | palabras clave (coma), sin distinguir acentos |
| `CLIPPER_LLM_PROVIDER` | `none` | `anthropic` para re-ranking con Claude |
| `CLIPPER_LLM_MODEL` | `claude-opus-5-5` | modelo de Claude |
| `CLIPPER_RENDER_TEMPLATE` | `default` | plantilla en `templates/` |
| `CLIPPER_SUBTITLES` | `true` | subtítulos karaoke. Se puede cambiar por vídeo (`--no-subtitles` o el desplegable del panel) y por clip (botón "Quitar/Poner subtítulos" en la revisión, o `clipper render <id> --no-subtitles`) |
| `CLIPPER_RENDER_WORKERS` | `0` (auto) | renders en paralelo; auto = 1 por cada 4 núcleos |
| `CLIPPER_VIDEO_ENCODER` | `libx264` | `h264_nvenc` (NVIDIA), `h264_qsv` (Intel Quick Sync) o `auto` (prueba la GPU y, si no funciona, libx264). En una Intel UHD, QSV apenas es más rápido que x264 `veryfast` pero libera CPU |
| `CLIPPER_REQUIRE_APPROVAL` | `true` | los clips quedan en `pending_approval`; `false` = se publican solos al renderizarse |
| `CLIPPER_INGEST_LIVE_CHUNK_MINUTES` | `30` | directos: cada N min el tramo grabado sigue el pipeline completo mientras se graba el resto; `0` = procesar al final |
| `CLIPPER_PUBLISH_DRY_RUN` | `true` | simula toda publicación (manifiesto JSON en `data/published/`) |
| `CLIPPER_PUBLISH_PLATFORMS` | vacío | `youtube,tiktok,instagram` |
| `CLIPPER_DATABASE_URL` | SQLite en `data/` | p. ej. `postgresql+psycopg://user:pass@host/db` |

Las credenciales **solo** viven en `.env` (ignorado por git) o en `data/secrets/` (tokens OAuth, también ignorado). El código no contiene ninguna.

### Plantillas de render

Las plantillas son YAML en `templates/` y se validan con Pydantic. Ejemplo para facecam + juego:

```yaml
layout:
  kind: split                       # center_crop | blur_background | split
  split:
    facecam: { x: 0.0, y: 0.0, w: 0.25, h: 0.30 }   # coordenadas relativas del original
    content: { x: 0.125, y: 0.0, w: 0.75, h: 1.0 }
    facecam_height: 640
subtitles:
  mode: karaoke                     # karaoke | word | line
  font: DejaVu Sans
  font_size: 72
  highlight_color: "#FFD400"
  margin_v: 900
```

## Uso: CLI

```text
clipper ingest <url|ruta> [--live-minutes N]     # descarga/graba y extrae audio -> VIDEO_ID
clipper transcribe <VIDEO_ID>                    # faster-whisper, timestamps por palabra
clipper detect <VIDEO_ID> [--clips N] [--no-llm] # momentos -> data/moments/<id>.json + clips en BD
clipper render <VIDEO_ID|CLIP_ID> [--template T] # MP4 1080x1920 subtitulados
clipper approve <CLIP_ID> [-p youtube]           # aprueba y encola publicación
clipper reject <CLIP_ID>
clipper upload <CLIP_ID> -p youtube -p tiktok    # publica ya (simulado si dry-run/sin credenciales)
clipper pipeline <url|ruta> [--clips N] [-p ...] [--no-wait]   # todo el flujo
clipper worker                                   # worker de larga duración
clipper status [VIDEO_ID] · clipper jobs [--status failed] · clipper retry <JOB_ID>
clipper stop <VIDEO_ID>                          # "ya tengo suficientes clips": cancela sus tareas y para la descarga/grabación (botón Detener en el panel)
clipper stop --all                                # cancela todas las tareas pendientes (botón en /jobs)
clipper web [--with-worker]                      # panel en http://127.0.0.1:8000
clipper auth youtube | clipper auth tiktok --redirect-uri ...
clipper make-sample [ruta] [--seconds 75]        # VOD sintético con voz para pruebas
```

Ejemplos:

```bash
clipper pipeline "https://www.twitch.tv/videos/123456789" --clips 6 -p youtube
```

```bash
clipper pipeline "https://www.twitch.tv/tu_canal" --live-minutes 120 --no-wait
```

```bash
clipper render v1a2b3c4d5e6 --template split_facecam
```

Añade `--plain-logs` para logs legibles en consola y `-v` para DEBUG. Por defecto los logs son JSON por línea (aptos para Loki/ELK).

## Panel web

`clipper web` (o el servicio `web` de Docker) sirve en `127.0.0.1:8000`:

- **Vídeos:** lanzar el pipeline con una URL o ruta, ver el estado y los errores. Al pegar la URL se consulta la duración (sin descargar) y se muestra **cuánto tardará** con cada modo de transcripción, con aviso si «Completa» va a tardar mucho más que «Automática». Las velocidades se miden en tu equipo y tu conexión tras cada transcripción/descarga (`data/stats.json`), así que la estimación se afina sola.
- **Vídeo:** progreso en vivo con tiempo restante (descarga y transcripción), **cambio del modo de transcripción a mitad** (si aún descarga, se aplica al terminar sin cancelarla; si ya transcribe, se relanza y reaprovecha lo transcrito), reproductor de cada clip, puntuación y motivo, re-render con otra plantilla, jobs con errores y botón de reintento.
- **Misma URL otra vez:** si ya se descargó y el audio sigue en disco, se reutiliza en lugar de bajarla de nuevo.
- **Revisión:** cola de clips `pending_approval`, con título y hashtags editables, selección de plataformas y botones aprobar/rechazar.
- **Jobs:** todos los jobs, sus eventos y reintentos.
- **API JSON:** `/api/videos`, `/api/videos/{id}`, `/api/jobs`, `/api/estimate?source=…&clips=N`, `/healthz`, y documentación OpenAPI en `/api/docs`.

No tiene login: está pensado para uso local. Los POST con un `Origin` distinto se rechazan, así que una web externa no puede aprobar clips enviando formularios a tu localhost. **No lo expongas a internet.**

## Módulos: decisiones y cómo validarlos

### 1. Ingest (`src/clipper/ingest/`)

- **VODs:** API Python de **yt-dlp** con `bv*[height<=1080]+ba` remuxeado a MP4. Nunca se activa `allow_unplayable_formats` (DRM) ni se pasan cookies. Los errores del tipo "privado", "solo miembros" o "DRM" se marcan como **no reintentables**.
- **Directos:** API Python de **streamlink** (3 segmentos HLS en paralelo) → tubería → FFmpeg `-c copy` con el *segment muxer*, hasta que acaba el directo o `--live-minutes`. Un directo no se puede bajar más rápido de lo que dura, así que lo que se acorta es la espera: cada `CLIPPER_INGEST_LIVE_CHUNK_MINUTES` FFmpeg cierra un tramo MP4 (cortado en un fotograma clave, **sin recodificar: misma calidad**) y se crea un vídeo hijo (`Directo … · tramo N`) que se transcribe, detecta, renderiza y publica mientras sigue la grabación. Al terminar el directo solo falta procesar el último tramo. Los tramos no se solapan (no hay clips duplicados), así que un momento que caiga justo en un corte puede quedar partido. `clipper ingest --live-minutes` sin pipeline graba un único MP4 como antes. Si yt-dlp detecta que una URL está en directo, se desvía automáticamente a streamlink.
- **Archivo local:** se referencia sin copiar.
- **Plataformas:** YouTube y Twitch son estables en yt-dlp. **Kick: best effort** (se instala `curl_cffi` para la *impersonation* que pide su extractor). Kick sirve audio y vídeo juntos en HLS, así que en modo `sections` se baja la calidad más baja (160p, ~230 kbit/s ≈ 1 GB para 9 h) en lugar de solo el audio. No tiene API oficial de VODs y su extractor se rompe con frecuencia; si falla, descarga el VOD por tu cuenta y pásalo como archivo local.
- **Siempre** se extrae un WAV mono de 16 kHz, que comparten Whisper y el análisis de energía.

```bash
clipper --plain-logs ingest data/samples/sample_vod.mp4
```

Valida que `data/audio/<id>.wav` existe y que `clipper status <id>` muestra `ingested`.

### 2. Transcribe (`src/clipper/transcribe/`)

- **faster-whisper** con `word_timestamps=True`, `vad_filter=True` (menos alucinaciones en silencios) y `condition_on_previous_text=False` (evita bucles de repetición en directos largos).
- Dispositivo `auto`: CUDA si existe, si no CPU con `int8`. El modelo se cachea por proceso y la cola limita a 1 transcripción simultánea.
- Salida: `data/transcripts/<id>.json` (segmentos y palabras).

```bash
clipper transcribe <VIDEO_ID>
```

Abre el JSON y comprueba que `segments[*].words[*].start/end` son crecientes y coherentes con el audio.

### 3. Detect (`src/clipper/detect/`)

1. **Candidatas:** ventanas alineadas a segmentos de Whisper (no corta frases), entre `MIN` y `MAX` segundos.
2. **Rasgos** (calculados en O(1) por ventana con sumas prefijas): energía de audio (z-score robusto, p90), ritmo de habla relativo, palabras clave (sin acentos), exclamaciones y preguntas, risas (`jaja`, `xd`…), gancho en los primeros 4 s y penalización por silencio.
3. **Selección:** score ponderado en [0, 1] y supresión de no-máximos (solape ≤ 25 %).
4. **LLM opcional (Claude):** recibe solo las 15 mejores candidatas con su texto. Se usa *structured outputs* (`output_config.format` con JSON Schema estricto), se re-valida con Pydantic y se recorta a los límites del candidato ± 5 s y a la duración permitida. Tiene activado por defecto el fallback server-side ante rechazos del modelo (`fallbacks="default"`, desactivable con `CLIPPER_LLM_FALLBACKS=false`). Ante cualquier error, vuelve a las heurísticas.

Contrato de salida (`data/moments/<id>.json`, validado por `clipper.models.Moment`):

```json
{
  "video_id": "v1a2b3c4d5e6",
  "source": "heuristic",
  "moments": [
    { "start": 41.2, "end": 72.9, "score": 0.83,
      "reason": "pico de volumen/emoción en el audio; palabras clave: no puede ser, locura; risas",
      "title": "¡No puede ser! ¡Qué locura!",
      "hashtags": ["#shorts", "#clips", "#stream", "#nopuedeser"] }
  ]
}
```

```bash
clipper detect <VIDEO_ID> --clips 5 --no-llm
```

Revisa el JSON; las puntuaciones y los motivos deberían corresponder a las partes "movidas" del vídeo.

### 4. Render (`src/clipper/render/`)

- **Una pasada de FFmpeg** por clip: `-ss` antes de `-i` (rápido y preciso al recodificar), filtergraph de reencuadre, `ass=` (libass), audio original (o `loudnorm` a −14 LUFS si la plantilla lo pide), H.264 `yuv420p` y `+faststart`.
- **Reencuadre:** `center_crop`, `blur_background` (el fondo se desenfoca a ¼ de resolución, que es barato) y `split` (dos recortes apilados).
- **Subtítulos ASS:** `karaoke` (línea visible con la palabra actual resaltada y un pequeño "pop"), `word` (una palabra cada vez) y `line`. Las líneas se agrupan por número de palabras, caracteres, pausas y fin de frase.
- FFmpeg se ejecuta con `cwd` en el temporal y el `.ass` con ruta relativa, así se evita el infierno de escapar `C:\` dentro de filtergraphs en Windows.
- Si FFmpeg no tiene libass, el clip sale sin subtítulos y se registra un aviso.

```bash
clipper render <VIDEO_ID>
```

Comprueba que `data/clips/<video>/<clip>.mp4` mide 1080x1920 y que se oye y ve bien en el panel o en el móvil.

### 5. Publish (`src/clipper/publish/`)

- Interfaz `Publisher` (`is_configured()` y `publish(PublishRequest) -> PublishResult`).
- El registro devuelve un `DryRunPublisher` si `PUBLISH_DRY_RUN=true` **o** si faltan credenciales. En ese caso la publicación queda como `simulated` en la BD y con un manifiesto JSON en `data/published/<plataforma>/<clip>.json`.
- Es idempotente: no se re-publica algo que ya está `published` en la misma plataforma.

```bash
clipper upload <CLIP_ID> -p youtube
```

Con dry-run verás `"status": "simulated"` y el manifiesto JSON.

### 6. Cola (`src/clipper/queue/`)

- La tabla `jobs` registra tipo, payload JSON, estado, intentos, `run_after`, `last_error` y una lista de eventos (`job_events`), que el panel muestra.
- **Claim atómico** con `UPDATE ... WHERE status='queued'`. Funciona igual en SQLite y Postgres, sin SQL específico.
- **Reintentos** con backoff de 10 s, 20 s, 40 s… hasta 10 min. Los errores no reintentables fallan directamente.
- **Recuperación:** al arrancar, los jobs `running` de un worker caído vuelven a la cola.
- **Paralelismo seguro:** límites por tipo (transcribe 1, render `RENDER_WORKERS`, ingest 2, publish 2). FFmpeg y CTranslate2 liberan el GIL, así que los hilos dan paralelismo real.

## Publicación: estado real de cada API

Revisado en noviembre de 2026 contra la documentación oficial. **Verifícalo antes de producción: estas políticas cambian.**

| Plataforma | Implementación | Requisitos y límites relevantes |
|---|---|---|
| **YouTube** | Data API v3 `videos.insert`, subida reanudable y OAuth de escritorio (`clipper auth youtube`) | Proyecto de Google Cloud con la API habilitada. Los vídeos subidos desde **proyectos no verificados** (creados después del 28/07/2020) quedan **privados** hasta pasar la auditoría. El coste en cuota de `videos.insert` no está claro: las fuentes discrepan, así que consulta la tabla de cuotas o la consola. |
| **TikTok** | Content Posting API, Direct Post con `FILE_UPLOAD`: `creator_info/query` → `video/init` → `PUT` por trozos → `status/fetch` | App aprobada con el scope `video.publish`. **Las apps sin auditar solo publican en privado (`SELF_ONLY`).** `init` admite 6 peticiones/min por token. Trozos de 5–64 MB (el último hasta 128 MB). Los refresh tokens rotan en cada uso. Las directrices de UX exigen que el usuario vea los ajustes antes de publicar; el panel de aprobación cubre parte, pero revísalo para la auditoría. |
| **Instagram** | Graph API (Facebook Login): contenedor `REELS` resumable, subida a `rupload.facebook.com`, sondeo de `status_code` y `media_publish` | Cuenta profesional; permisos `instagram_basic` + `instagram_content_publish` (+ `pages_read_engagement`); revisión de la app por Meta. La subida resumable requiere Facebook Login for Business. El límite por API en 24 h aparece como 100 y 50 en secciones distintas de la documentación: consulta `GET /{ig-user-id}/content_publishing_limit`. |

Lo que **no** he podido verificar y debes comprobar con tu app real:

- Los parámetros exactos del *refresh* de TikTok (algunas páginas incluyen `client_secret` y otras no).
- La versión vigente de la Graph API (`CLIPPER_INSTAGRAM_GRAPH_VERSION=v24.0` por defecto).
- Si tu FFmpeg Docker trae NVENC.

Fuentes: [TikTok Direct Post](https://developers.tiktok.com/doc/content-posting-api-reference-direct-post) · [TikTok Media Transfer](https://developers.tiktok.com/doc/content-posting-api-media-transfer-guide) · [TikTok Creator Info](https://developers.tiktok.com/doc/content-posting-api-reference-query-creator-info) · [TikTok Post Status](https://developers.tiktok.com/doc/content-posting-api-reference-get-video-status) · [TikTok tokens](https://developers.tiktok.com/doc/oauth-user-access-token-management) · [Instagram Content Publishing](https://developers.facebook.com/docs/instagram-platform/content-publishing) · [YouTube videos.insert](https://developers.google.com/youtube/v3/docs/videos/insert)

Para activar la publicación real:

1. Crea las credenciales de cada plataforma y ponlas en `.env` (y ejecuta `clipper auth youtube` y/o `clipper auth tiktok --redirect-uri <la registrada en tu app>`).
2. `CLIPPER_PUBLISH_DRY_RUN=false` y `CLIPPER_PUBLISH_PLATFORMS=youtube`.
3. Mantén `CLIPPER_REQUIRE_APPROVAL=true` al menos al principio.

## Plan de pruebas

```bash
.venv\Scripts\python -m pytest
```

```bash
.venv\Scripts\python -m pytest -m slow
```

En Docker: `docker compose run --rm --entrypoint pytest worker -q`.

| Nivel | Qué cubre | Archivo |
|---|---|---|
| Unitario | Validación de `Moment` (rangos, score, hashtags, título) | `tests/test_models.py` |
| Unitario | ASS: colores BGR, tiempos, agrupación, modos karaoke/word/line, escape | `tests/test_subtitles.py` |
| Unitario | Heurísticas: límites de duración, la zona "hype" gana, efecto de la energía, no solapes, fallback sin voz; post-procesado del LLM (ids inválidos, recortes) | `tests/test_heuristics.py` |
| Unitario | Cola: claim, backoff, fallo definitivo, no reintentables, **claims concurrentes exclusivos**, worker + hook de fallo, recuperación de jobs colgados | `tests/test_queue.py` |
| Unitario | Plantillas YAML, filtergraphs, argumentos de FFmpeg con/sin audio y subtítulos, NVENC | `tests/test_reframe_and_templates.py` |
| Unitario | Publicación: dry-run por defecto, fallback sin credenciales, plan de trozos de TikTok y **flujo TikTok completo con `httpx.MockTransport`**, privacidad no permitida | `tests/test_publish.py` |
| Integración | VOD sintético → pipeline completo con FFmpeg real → clips **1080x1920 con audio y miniatura** en BD (`pending_approval`) → aprobación → publicación **simulada** → panel web sirve el clip; CSRF bloqueado | `tests/test_integration.py` |
| Integración | Directos: tramos entregados **mientras graba**, copia exacta (misma resolución), MP4 único sin tramos; directo simulado → 2 vídeos hijo → clips **publicados sin aprobación** (simulado) | `tests/test_live.py` |
| Integración lenta | Igual, pero con voz TTS real y **faster-whisper `tiny`** | `tests/test_integration.py::test_pipeline_with_real_whisper` |

**Pruebas manuales recomendadas antes de usarlo con tus VODs:**

1. Un VOD tuyo de unos 30 min con `--no-llm`: revisa si los 5 clips tienen sentido.
2. El mismo con `CLIPPER_LLM_PROVIDER=anthropic`: compara la calidad de títulos y selección.
3. Ajusta `split_facecam.yaml` a la posición real de tu facecam.
4. Publicación real en YouTube con `privacy=private` antes de pasar a `public`.

## Riesgos legales y técnicos

| Riesgo | Mitigación |
|---|---|
| Descargar o reutilizar contenido sin permiso (copyright, ToS de Twitch/YouTube/Kick) | Diseñado para contenido **propio o con permiso explícito y por escrito**. Sin cookies ni credenciales en la ingesta, solo contenido público. Guarda la prueba del permiso. |
| DRM / contenido protegido | Nunca se habilita `allow_unplayable_formats`; los errores de DRM no se reintentan. No hay ni habrá bypass. |
| Scraping agresivo y bloqueos | yt-dlp con reintentos moderados, `CLIPPER_INGEST_RATE_LIMIT` opcional y una sola descarga por vídeo. Sin paralelismo masivo de ingestas. |
| Música con copyright en los clips (Content ID, silenciados, strikes) | La revisión humana está activada por defecto. Recorta o descarta los clips con música de fondo protegida. |
| Publicar algo indebido automáticamente (insultos, datos personales en pantalla, spoilers) | `REQUIRE_APPROVAL=true` y `PUBLISH_DRY_RUN=true` por defecto, títulos editables antes de publicar. |
| Spam / incumplir políticas de automatización de las plataformas | APIs oficiales y OAuth, sin automatizar navegadores. Respeta los límites (TikTok 6 init/min, límite de publicaciones de IG) y no publiques en masa. |
| Credenciales filtradas | Solo en `.env` y `data/secrets/` (ignorados por git y `.dockerignore`). `SecretStr` evita que salgan en logs. El panel solo escucha en 127.0.0.1. |
| Privacidad: transcripciones y datos de terceros (chat, invitados) | Todo se procesa en local. El LLM solo recibe el texto de los candidatos si lo activas; avisa a los invitados si sus intervenciones se publican. |
| Cambios en APIs/extractores (Kick, Graph API, yt-dlp) | Actualiza `yt-dlp` a menudo. Las integraciones están aisladas tras `Publisher`/`ingest`, con errores claros y sin reintentar lo que no es reintentable. |
| Recursos: VODs de 8 h, disco y RAM | Streaming a disco, WAV de 16 kHz (unos 115 MB/h), 1 transcripción simultánea y limpieza de temporales. Vigila el espacio de `data/videos`. |
| Alucinaciones de Whisper / LLM | VAD, `condition_on_previous_text=False`, JSON con esquema y re-validación, recorte a candidatos reales y fallback heurístico. |

## Streams largos (3-8 h)

Con los valores por defecto, un VOD remoto de más de 30-45 min pasa por un camino optimizado:

1. **Ingesta solo de audio** (`CLIPPER_INGEST_MODE=auto` → `sections`): se baja el audio (~300 MB para 6 h) en vez del vídeo 1080p (varios GB). El audio comprimido se borra tras extraer el WAV.
2. **Zonas calientes** (`CLIPPER_TRANSCRIBE_MODE=auto` → `hotspots`): se mide la energía del audio entero (segundos) contra una línea base local de 10 min y se transcriben solo las ~13 zonas de 3 min más activas (40 min en total). Las ventanas candidatas nunca cruzan huecos sin transcribir.
3. **Reanudación:** cada bloque transcrito se guarda en `data/transcripts/<id>.parts/`; si el job se cae y se reintenta, continúa donde iba. El job envía un latido para que no se considere abandonado.
4. **Tramos de vídeo por clip:** al renderizar, yt-dlp baja solo `[inicio-8 s, fin+8 s]` con `download_ranges`. El desfase real del corte se mide correlando su audio con el WAV completo (precisión de milisegundos), así que los subtítulos van sincronizados sin recodificar el tramo.

Tiempos medidos en un Celeron N4500 (2 núcleos, 4 GB RAM, sin GPU): Whisper `base` int8 con beam 1 transcribe ~2 veces más rápido que el tiempo real; `tiny`, ~5 veces; `small` va por debajo del tiempo real. Con 40 min de zonas calientes, la transcripción de un stream de 6 h baja de unas 3 h (modo completo con `base`) a ~20 min.

Si prefieres no perder ningún momento tranquilo pero gracioso, usa `--transcribe-mode full` (o el desplegable del panel): es exhaustivo pero mucho más lento. Para más velocidad a costa de precisión, `CLIPPER_WHISPER_MODEL=tiny`.

```bash
clipper pipeline "https://www.twitch.tv/videos/123456789" --clips 5 --no-llm
clipper pipeline "https://www.youtube.com/watch?v=XXXX" --transcribe-mode full --ingest-mode full
```

## Limitaciones conocidas y siguientes pasos

- **Seguimiento de caras** (reencuadre dinámico con MediaPipe/OpenCV): no incluido en la primera versión. Ahora mismo los layouts son fijos.
- **Chat de Twitch/YouTube** como señal: el detector está preparado para más señales, pero no descarga el chat. Sería la mejor señal para elegir zonas calientes en streams largos.
- **Zonas calientes por energía:** un momento gracioso pero tranquilo puede quedar fuera de las zonas transcritas; para esos casos, `--transcribe-mode full`.
- **Esquema de BD**: se crea con `create_all`. Para evolucionarlo en producción con Postgres, añade Alembic.
- **Kick**: depende del extractor de yt-dlp/streamlink; no hay API oficial.
- **GPU**: el override de compose y `h264_nvenc` están implementados pero **no se han probado** (la máquina de desarrollo no tiene GPU NVIDIA).
- **Docker**: el `Dockerfile` y `docker-compose.yml` no se han construido en la máquina de desarrollo (no tiene Docker); el código sí se ha probado en local con Python 3.14 y FFmpeg 9 empaquetado.
