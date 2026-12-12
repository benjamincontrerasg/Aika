# Aika (AV-RVC)

Asistente de voz con actitud: graba tu voz en el navegador → transcribe con Groq Whisper →
responde con Anthropic Claude (con function calling para clima y abrir apps) →
genera voz con ElevenLabs → (opcional) le cambia la voz con RVC.

## Instalación

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

pip install -r requirements.txt
```

Aika requiere Python 3.10 o superior y [ffmpeg](https://ffmpeg.org/download.html) instalado y disponible en el PATH.

## Configuración

```bash
cp .env.example .env
```

Completa `ANTHROPIC_API_KEY`, `GROQ_API_KEY` y `ELEVENLABS_API_KEY` (obligatorias) y
`WEATHER_API_KEY` (opcional, solo si quieres la función de clima). Todas las opciones
de `.env.example` están comentadas.

### Seguridad

- **API Key**: Si configuras `API_KEY` en tu `.env`, todos los requests a `/audio` y
  `/text` requerirán el header `X-API-Key`. La UI inyecta la clave automáticamente.
  Si lo dejas vacío, la auth se desactiva (uso local sin fricción).
  > **Nota Importante:** En `recorder.html`, la API Key se inyecta en un `<meta name="api-key">` para que el frontend pueda usarla. Esto sirve para frenar bots automatizados de forma básica, pero es visible en el código fuente. No es una barrera real si expones este servicio en una red pública de internet.
- **Rate Limiting**: `RATE_LIMIT` controla cuántos requests por IP se permiten en
  `/audio` y `/text` (default: `10/minute`). Configurable con formato de `flask-limiter`.

### Modelos y versiones

- **LLM_MODEL**: El valor predeterminado es `claude-sonnet-5`, un ID de modelo válido de Anthropic. Puedes cambiarlo en `.env`; revisa la documentación de Anthropic al actualizarlo.

### TTS con Kokoro (voz local)

Por defecto Aika usa ElevenLabs (requiere API key). Kokoro genera la voz localmente y evita enviar el texto a ElevenLabs. La escucha continua incluye localmente ONNX Runtime, el modelo Silero y los archivos del VAD, así que esa función no depende de jsDelivr. Aika sigue necesitando internet para Groq y Anthropic. Puedes usar [Kokoro TTS](https://github.com/hexgrad/kokoro):

1. Instala las dependencias:
   ```bash
   pip install kokoro soundfile
   ```
2. Instala [espeak-ng](https://github.com/espeak-ng/espeak-ng/releases):
   - **Windows**: descarga `espeak-ng-X64.msi` de la página de releases, instálalo,
     y agrega `C:\Program Files\eSpeak NG` al `PATH` del sistema.
   - **Linux**: `sudo apt-get install espeak-ng`
   - **Mac**: `brew install espeak-ng`
3. En tu `.env`, configura:
   ```
   TTS_PROVIDER=kokoro
   ```
4. **Primera ejecución**: Kokoro descargará automáticamente el modelo (~80 MB) desde
   Hugging Face. Las ejecuciones siguientes usan la caché local.

Voces disponibles para español (`KOKORO_LANG=e`):
| Voz        | Género    | Notas                    |
|------------|-----------|--------------------------|
| `ef_dora`  | Femenina  | **Default** — recomendada |
| `em_alex`  | Masculina |                          |
| `em_santa` | Masculina |                          |

Para cambiar la voz o velocidad:
```
KOKORO_VOICE=em_alex
KOKORO_SPEED=1.2
```

### Conversión de voz con RVC (opcional)

Por defecto `USE_RVC=false`: el asistente responde directo con la voz de
ElevenLabs, sin pasar por RVC. Esto funciona en cualquier sistema operativo
sin instalar nada extra.

Si quieres el efecto de voz de Aika con RVC:

1. Instala [RVC WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)
   (solo probado en Windows).
2. Coloca tu modelo entrenado (`.pth` + `.index`) en `assets/weights/` dentro de esa carpeta.
3. En tu `.env`, pon `USE_RVC=true` y ajusta `RVC_PATH`, `RVC_MODEL_FILENAME`,
   `RVC_DEVICE` (`cpu` o `cuda:0` si tienes GPU) según tu instalación.

## Correr el servidor

```bash
python app.py
```

Abre `http://127.0.0.1:5000`. Puedes:
- **Mantener** presionado el botón del micrófono para grabar (push-to-talk)
- **Cambiar a modo toggle** haciendo click en el texto debajo de los controles
- Usar la **barra espaciadora** como atajo para grabar/parar
- Escribir en el campo de texto y presionar Enter o "Enviar"

## Características

- 🎙️ Grabación de voz con visualizador de audio en tiempo real
- 💬 Chat con historial persistente (SQLite) por sesión de navegador
- 🌤️ Consulta de clima (con WeatherAPI)
- 💻 Abrir apps del escritorio (Steam, Terraria, tModLoader, Brave, VSCode, etc.)
- 🔒 Autenticación por API Key y rate limiting configurables
- 🎨 Interfaz con identidad visual de Aika (minimal dark con actitud)
- ♿ Accesibilidad: aria-labels, modo toggle, atajo de teclado
- 🧹 Auto-limpieza de archivos de audio temporales

## Compartir el proyecto

No comprimas manualmente la carpeta de trabajo: puede incluir `.env` con claves, `chat_history.db` con conversaciones, `dist/` con otra copia de `.env`, o archivos de compilación pesados.

Usa `export_source.bat` para crear `Aika_source.zip` desde los archivos confirmados en Git. El exportador comprueba que no haya secretos ni artefactos sensibles rastreados antes de crear el archivo. El `.env`, la base de datos, `build/`, `dist/`, `venv/`, los logs y los WAV temporales deben permanecer fuera del ZIP.

## Rendimiento y desarrollo

Con `USE_RVC=false`, `/audio` y `/text` envían el texto cuando termina el LLM y luego transmiten el audio por frases; el navegador empieza a reproducir cada WAV mientras Aika genera los siguientes. Con RVC activo se conserva el procesamiento de la respuesta completa para mantener el contexto de conversión.

La suite de regresión existente está en `tests.py`.
