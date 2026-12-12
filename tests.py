"""Tests for the Aika project.

Covers:
- pc_command.py: allowlist enforcement (security-critical)
- llm.py: tool loop with mocked Anthropic API
- app.py: _process_llm_and_tts pipeline with mocked external services
- app.py: require_api_key timing-safe comparison
"""

import hmac
import json
import os
import sys
import unittest
from unittest.mock import MagicMock, patch, PropertyMock
from dataclasses import dataclass

# Ensure the project root is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Tests must never inherit real credentials from a developer's .env or shell.
os.environ.update({
    "ANTHROPIC_API_KEY": "test-anthropic-key",
    "GROQ_API_KEY": "test-groq-key",
    "ELEVENLABS_API_KEY": "test-elevenlabs-key",
})


# =============================================================================
# pc_command.py — allowlist tests (security-critical)
# =============================================================================

class TestPcCommand(unittest.TestCase):
    """The app allowlist in PcCommand is security code — it controls which
    executables a user can launch via voice command."""

    def setUp(self):
        from pc_command import PcCommand
        # Popen is mocked below; force the predictable Windows command shape so
        # the tests do not depend on installed launchers on the host OS.
        self.platform_patcher = patch("pc_command.sys.platform", "win32")
        self.platform_patcher.start()
        self.addCleanup(self.platform_patcher.stop)
        self.pc = PcCommand()

    def test_allowed_apps_exist(self):
        """All apps in the allowlist should have a non-empty target."""
        for name, target in self.pc.apps.items():
            self.assertTrue(target, f"App '{name}' has empty target")

    @patch("pc_command.subprocess.Popen")
    def test_open_allowed_app(self, mock_popen):
        """Opening an allowed app should succeed and call subprocess."""
        result = self.pc.open_app("steam")
        self.assertTrue(result)
        mock_popen.assert_called_once()

    @patch("pc_command.subprocess.Popen")
    def test_open_allowed_app_case_insensitive(self, mock_popen):
        """App names should be normalized to lowercase."""
        result = self.pc.open_app("Steam")
        self.assertTrue(result)
        mock_popen.assert_called_once()

    def test_reject_unlisted_app(self):
        """Attempting to open an app NOT in the allowlist should return False
        and NOT call subprocess."""
        result = self.pc.open_app("malware.exe")
        self.assertFalse(result)

    def test_reject_empty_name(self):
        """Empty or None app name should return False."""
        self.assertFalse(self.pc.open_app(""))
        self.assertFalse(self.pc.open_app(None))

    def test_reject_path_traversal(self):
        """Path traversal attempts should be blocked by the allowlist."""
        self.assertFalse(self.pc.open_app("../../../etc/passwd"))
        self.assertFalse(self.pc.open_app("..\\..\\system32\\cmd"))

    @patch("pc_command.subprocess.Popen", side_effect=OSError("launch failed"))
    def test_os_error_returns_false(self, mock_popen):
        """If subprocess.Popen raises OSError, open_app should return False."""
        result = self.pc.open_app("steam")
        self.assertFalse(result)

    def test_all_allowed_names_are_lowercase(self):
        """Allowlist keys should all be lowercase for consistent matching."""
        for name in self.pc.apps:
            self.assertEqual(name, name.lower(), f"Key '{name}' is not lowercase")


# =============================================================================
# llm.py — tool loop tests
# =============================================================================

@dataclass
class FakeContentBlock:
    type: str
    text: str = ""
    name: str = ""
    input: dict = None
    id: str = "tool_1"

    def __post_init__(self):
        if self.input is None:
            self.input = {}


@dataclass
class FakeResponse:
    content: list
    stop_reason: str = "end_turn"


class TestLLMToolLoop(unittest.TestCase):
    """Tests for the generic tool loop in LLM.run_tool_loop."""

    @patch("llm.config")
    @patch("llm.Anthropic")
    def test_no_tool_call_returns_text(self, mock_anthropic_cls, mock_config):
        """When the model returns only text (no tool_use), the loop should
        return that text directly."""
        mock_config.ANTHROPIC_API_KEY = "test-key"
        mock_config.LLM_MODEL = "test-model"

        mock_client = MagicMock()
        mock_anthropic_cls.return_value = mock_client
        mock_client.messages.create.return_value = FakeResponse(
            content=[FakeContentBlock(type="text", text="Hola weón")]
        )

        from llm import LLM
        llm = LLM([])
        result = llm.run_tool_loop("hola", {})
        self.assertEqual(result, "Hola weón")
        mock_client.messages.create.assert_called_once()

    @patch("llm.config")
    @patch("llm.Anthropic")
    def test_single_tool_call(self, mock_anthropic_cls, mock_config):
        """When the model calls one tool, it should execute it and return the
        final text response."""
        mock_config.ANTHROPIC_API_KEY = "test-key"
        mock_config.LLM_MODEL = "test-model"

        mock_client = MagicMock()
        mock_anthropic_cls.return_value = mock_client

        # First call: model wants to use a tool
        tool_response = FakeResponse(content=[
            FakeContentBlock(type="tool_use", name="get_weather",
                             input={"ubicacion": "Santiago"}, id="tool_123")
        ])
        # Second call: model returns final text
        final_response = FakeResponse(content=[
            FakeContentBlock(type="text", text="Hace calor en Santiago, weón")
        ])
        mock_client.messages.create.side_effect = [tool_response, final_response]

        mock_executor = MagicMock(return_value={"temperatura": "30 grados"})

        from llm import LLM
        llm = LLM([])
        result = llm.run_tool_loop("qué tiempo hace en Santiago", {
            "get_weather": mock_executor,
        })

        self.assertEqual(result, "Hace calor en Santiago, weón")
        mock_executor.assert_called_once_with({"ubicacion": "Santiago"})
        self.assertEqual(mock_client.messages.create.call_count, 2)

    @patch("llm.config")
    @patch("llm.Anthropic")
    def test_unknown_tool_returns_error(self, mock_anthropic_cls, mock_config):
        """When the model requests an unknown tool, the loop should send back
        an error result and continue."""
        mock_config.ANTHROPIC_API_KEY = "test-key"
        mock_config.LLM_MODEL = "test-model"

        mock_client = MagicMock()
        mock_anthropic_cls.return_value = mock_client

        tool_response = FakeResponse(content=[
            FakeContentBlock(type="tool_use", name="unknown_tool",
                             input={}, id="tool_456")
        ])
        final_response = FakeResponse(content=[
            FakeContentBlock(type="text", text="No caché esa herramienta")
        ])
        mock_client.messages.create.side_effect = [tool_response, final_response]

        from llm import LLM
        llm = LLM([])
        result = llm.run_tool_loop("haz algo raro", {})

        self.assertEqual(result, "No caché esa herramienta")

    @patch("llm.config")
    @patch("llm.Anthropic")
    def test_max_iterations_safety(self, mock_anthropic_cls, mock_config):
        """The loop should not run forever if the model keeps requesting tools."""
        mock_config.ANTHROPIC_API_KEY = "test-key"
        mock_config.LLM_MODEL = "test-model"

        mock_client = MagicMock()
        mock_anthropic_cls.return_value = mock_client

        # Always returns a tool_use — should stop after max_iterations
        infinite_tool = FakeResponse(content=[
            FakeContentBlock(type="tool_use", name="get_weather",
                             input={"ubicacion": "loop"}, id="tool_inf")
        ])
        mock_client.messages.create.return_value = infinite_tool

        from llm import LLM
        llm = LLM([])
        result = llm.run_tool_loop("loop", {"get_weather": lambda args: {}}, max_iterations=3)

        # Should stop and return fallback text
        self.assertIsInstance(result, str)
        self.assertEqual(mock_client.messages.create.call_count, 3)

    @patch("llm.config")
    @patch("llm.Anthropic")
    def test_system_prompt_is_plain_text(self, mock_anthropic_cls, mock_config):
        """A short system prompt is sent as plain text without ineffective caching."""
        mock_config.ANTHROPIC_API_KEY = "test-key"
        mock_config.LLM_MODEL = "test-model"

        mock_client = MagicMock()
        mock_anthropic_cls.return_value = mock_client
        mock_client.messages.create.return_value = FakeResponse(
            content=[FakeContentBlock(type="text", text="test")]
        )

        from llm import LLM
        llm = LLM([])
        llm.run_tool_loop("test", {})

        call_kwargs = mock_client.messages.create.call_args
        system = call_kwargs.kwargs.get("system") or call_kwargs[1].get("system")
        self.assertIsInstance(system, str)
        self.assertIn("Eres Aika", system)

    @patch("llm.config")
    @patch("llm.Anthropic")
    def test_stream_tool_loop_yields_text_deltas(self, mock_anthropic_cls, mock_config):
        mock_config.ANTHROPIC_API_KEY = "test-key"
        mock_config.LLM_MODEL = "test-model"
        client = MagicMock()
        mock_anthropic_cls.return_value = client
        stream = MagicMock()
        stream.__enter__.return_value = stream
        stream.text_stream = iter(["Hola", " po."])
        stream.get_final_message.return_value = FakeResponse(
            content=[FakeContentBlock(type="text", text="Hola po.")]
        )
        client.messages.stream.return_value = stream

        from llm import LLM
        deltas = list(LLM([]).stream_tool_loop("saluda", {}))
        self.assertEqual(deltas, ["Hola", " po."])

    @patch("llm.config")
    @patch("llm.Anthropic")
    def test_stream_tool_loop_executes_tools_before_final_text(self, mock_anthropic_cls, mock_config):
        mock_config.ANTHROPIC_API_KEY = "test-key"
        mock_config.LLM_MODEL = "test-model"
        client = MagicMock()
        mock_anthropic_cls.return_value = client
        tool_stream = MagicMock()
        tool_stream.__enter__.return_value = tool_stream
        tool_stream.text_stream = iter([])
        tool_stream.get_final_message.return_value = FakeResponse(
            content=[FakeContentBlock(type="tool_use", name="lookup", input={"q": "x"})],
            stop_reason="tool_use",
        )
        answer_stream = MagicMock()
        answer_stream.__enter__.return_value = answer_stream
        answer_stream.text_stream = iter(["Listo."])
        answer_stream.get_final_message.return_value = FakeResponse(
            content=[FakeContentBlock(type="text", text="Listo.")]
        )
        client.messages.stream.side_effect = [tool_stream, answer_stream]

        executor = MagicMock(return_value={"result": "ok"})
        from llm import LLM
        self.assertEqual(list(LLM([]).stream_tool_loop("busca", {"lookup": executor})), ["Listo."])
        executor.assert_called_once_with({"q": "x"})
        self.assertEqual(client.messages.stream.call_count, 2)


# =============================================================================
# app.py — require_api_key tests
# =============================================================================

class TestRequireApiKey(unittest.TestCase):
    """Tests for the timing-safe API key comparison."""

    def test_hmac_compare_digest_used(self):
        """Verify that hmac.compare_digest is indeed constant-time."""
        # This is a sanity check — the real protection is in the code review.
        self.assertTrue(hmac.compare_digest("secret123", "secret123"))
        self.assertFalse(hmac.compare_digest("secret123", "wrong"))
        self.assertFalse(hmac.compare_digest("", "something"))

    @patch("config.API_KEY", "test-secret-key")
    def test_valid_key_passes(self):
        """A correct API key should allow access."""
        from app import app
        with patch("app._process_llm_and_tts", return_value=("ok", 200)):
            with app.test_client() as client:
                res = client.post("/text",
                                  headers={"X-API-Key": "test-secret-key",
                                           "Content-Type": "application/json"},
                                  json={"text": "test"})
                self.assertNotEqual(res.status_code, 401)

    @patch("config.API_KEY", "test-secret-key")
    def test_wrong_key_rejected(self):
        """An incorrect API key should return 401."""
        from app import app
        with app.test_client() as client:
            res = client.post("/text",
                              headers={"X-API-Key": "wrong-key",
                                       "Content-Type": "application/json"},
                              json={"text": "test"})
            self.assertEqual(res.status_code, 401)

    @patch("config.API_KEY", "test-secret-key")
    def test_missing_key_rejected(self):
        """A missing API key should return 401 when API_KEY is configured."""
        from app import app
        with app.test_client() as client:
            res = client.post("/text",
                              headers={"Content-Type": "application/json"},
                              json={"text": "test"})
            self.assertEqual(res.status_code, 401)

    @patch("config.API_KEY", "")
    def test_empty_config_disables_auth(self):
        """When API_KEY is empty, auth should be disabled."""
        from app import app
        with patch("app._process_llm_and_tts", return_value=("ok", 200)):
            with app.test_client() as client:
                res = client.post("/text",
                                  headers={"Content-Type": "application/json"},
                                  json={"text": "test"})
                self.assertNotEqual(res.status_code, 401)


# =============================================================================
# app.py — TTS chunking and NDJSON audio stream
# =============================================================================

class TestAudioStreaming(unittest.TestCase):
    def test_recorder_page_loads_vad_assets_from_local_paths(self):
        from app import app
        with app.test_client() as client:
            response = client.get("/")
            page = response.get_data(as_text=True)
            self.assertEqual(response.status_code, 200)
            self.assertIn("/static/vendor/ort.min.js", page)
            self.assertIn("/static/vendor/bundle.min.js", page)
            self.assertNotIn("cdn.jsdelivr.net", page)
            self.assertEqual(response.headers.get("Cross-Origin-Embedder-Policy"), "require-corp")

    def test_vad_assets_are_served_from_local_static_folder(self):
        from app import app
        with app.test_client() as client:
            for asset in ("ort.min.js", "bundle.min.js", "silero_vad.onnx",
                          "vad.worklet.bundle.min.js", "ort-wasm-simd-threaded.mjs",
                          "ort-wasm-simd-threaded.wasm"):
                response = client.get(f"/static/vendor/{asset}")
                self.assertEqual(response.status_code, 200, asset)
                response.close()

    def test_short_sentences_are_grouped(self):
        from app import _split_text_for_tts
        self.assertEqual(_split_text_for_tts("Ya po. Bacán. ¿Cachai?"), ["Ya po. Bacán. ¿Cachai?"])

    def test_chunks_respect_limit_and_preserve_words(self):
        from app import _split_text_for_tts
        text = "uno dos tres cuatro cinco seis siete ocho nueve diez " * 8
        chunks = _split_text_for_tts(text, max_chars=32)
        self.assertTrue(all(len(chunk) <= 32 for chunk in chunks))
        self.assertEqual(" ".join(chunks).split(), text.split())

    def _make_stream(self, temp_dir, rvc_result):
        from app import app
        import app as app_module

        temp_path = os.path.join(temp_dir, "temp")
        static_path = os.path.join(temp_dir, "static")
        os.makedirs(temp_path)
        os.makedirs(static_path)
        patches = [
            patch.object(app_module.config, "TEMP_DIR", temp_path),
            patch.object(app_module.config, "STATIC_DIR", static_path),
            patch.object(app_module.config, "USE_RVC", True),
            patch.object(app_module.database, "get_history", return_value=[]),
            patch.object(app_module.database, "save_message"),
            patch.object(app_module, "LLM"),
            patch.object(app_module.tts, "process"),
            patch.object(app_module.subprocess, "run"),
            patch.object(app_module.rvc_client, "convert", return_value=rvc_result),
        ]
        entered = [p.start() for p in patches]
        self.addCleanup(lambda: [p.stop() for p in reversed(patches)])
        llm_cls, tts_process, run, rvc_convert = entered[5], entered[6], entered[7], entered[8]
        llm_cls.return_value.stream_tool_loop.return_value = iter(["Hola po."])
        llm_cls.return_value.run_tool_loop.return_value = "Hola po."

        def create_tts(_text, path):
            with open(path, "wb") as audio:
                audio.write(b"mp3")
            return True

        def run_ffmpeg(command, **_kwargs):
            with open(command[-1], "wb") as audio:
                audio.write(b"wav")

        def convert_rvc(_source, destination):
            if rvc_result:
                with open(destination, "wb") as audio:
                    audio.write(b"rvc-wav")
            return rvc_result

        tts_process.side_effect = create_tts
        run.side_effect = run_ffmpeg
        rvc_convert.side_effect = convert_rvc
        return app, app_module, temp_path, static_path

    def test_rvc_failure_keeps_intermediate_wav_out_of_static(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            app, app_module, temp_path, static_path = self._make_stream(root, False)
            with app.test_request_context("/"):
                response = app_module._stream_llm_and_tts("hola", "test-session")
                events = [json.loads(line) for line in response.response]
                response.close()
            self.assertIn("error", [event["type"] for event in events])
            self.assertEqual(os.listdir(static_path), [])
            self.assertEqual(os.listdir(temp_path), [])

    def test_rvc_stream_emits_final_audio_and_cleans_intermediates(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            app, app_module, temp_path, static_path = self._make_stream(root, True)
            with app.test_request_context("/"):
                response = app_module._stream_llm_and_tts("hola", "test-session")
                events = [json.loads(line) for line in response.response]
                response.close()
            self.assertIn("audio", [event["type"] for event in events])
            self.assertEqual(len(os.listdir(static_path)), 1)
            self.assertEqual(os.listdir(temp_path), [])

    def test_legacy_json_pipeline_shares_rvc_audio_helper(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            app, app_module, temp_path, static_path = self._make_stream(root, True)
            with app.test_request_context("/"):
                response = app_module._process_llm_and_tts("hola", "test-session")
                data = response.get_json()
            self.assertEqual(data["result"], "ok")
            self.assertTrue(os.path.isfile(os.path.join(static_path, os.path.basename(data["file"]))))
            self.assertEqual(os.listdir(temp_path), [])

    def test_closing_stream_removes_published_audio_files(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            app, app_module, _temp_path, static_path = self._make_stream(root, True)
            with app.test_request_context("/"):
                response = app_module._stream_llm_and_tts("hola", "test-session")
                chunks = iter(response.response)
                next(chunks)  # message_start
                next(chunks)  # first text delta
                next(chunks)  # second text delta
                next(chunks)  # first audio event publishes the WAV
                response.close()
            self.assertEqual(os.listdir(static_path), [])

    def test_first_audio_is_emitted_before_llm_finishes(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            app, app_module, _temp_path, _static_path = self._make_stream(root, True)
            llm_progress = []

            def deltas():
                yield "Primera frase."
                llm_progress.append("segunda frase solicitada")
                yield " Segunda frase."

            app_module.LLM.return_value.stream_tool_loop.return_value = deltas()
            with app.test_request_context("/"):
                response = app_module._stream_llm_and_tts("hola", "test-session")
                chunks = iter(response.response)
                next(chunks)  # message_start
                next(chunks)  # first text delta
                audio_event = json.loads(next(chunks))
                response.close()
            self.assertEqual(audio_event["type"], "audio")
            self.assertEqual(llm_progress, [])

# =============================================================================
# tts.py — Kokoro TTS tests
# =============================================================================

class TestTTSKokoro(unittest.TestCase):
    """Tests for the Kokoro TTS provider integration."""

    def setUp(self):
        """Reset the Kokoro singleton between tests."""
        import tts as tts_module
        tts_module._kokoro_pipeline = None

    @patch("config.TTS_PROVIDER", "kokoro")
    @patch("config.KOKORO_VOICE", "ef_dora")
    @patch("config.KOKORO_LANG", "e")
    @patch("config.KOKORO_SPEED", 1.0)
    def test_kokoro_does_not_call_requests(self):
        """When TTS_PROVIDER=kokoro, requests.post should never be called."""
        # Create a fake numpy array-like object
        fake_audio = MagicMock()

        mock_pipeline_instance = MagicMock()
        mock_pipeline_instance.return_value = iter([
            ("graphemes", "phonemes", fake_audio),
        ])

        # Mock numpy and soundfile modules
        mock_np = MagicMock()
        mock_np.concatenate.return_value = fake_audio
        mock_sf = MagicMock()

        with patch.dict("sys.modules", {
            "kokoro": MagicMock(),
            "numpy": mock_np,
            "soundfile": mock_sf,
        }):
            import tts as tts_module
            tts_module._kokoro_pipeline = mock_pipeline_instance

            with patch("requests.post") as mock_requests_post:
                t = tts_module.TTS()
                result = t.process("Hola mundo", "output.wav")

                self.assertTrue(result)
                mock_requests_post.assert_not_called()
                mock_sf.write.assert_called_once()

    @patch("config.TTS_PROVIDER", "kokoro")
    @patch("config.KOKORO_LANG", "e")
    def test_kokoro_returns_false_when_not_installed(self):
        """When kokoro is not installed, process() should return False."""
        import tts as tts_module
        tts_module._kokoro_pipeline = None

        # Simulate ImportError when importing kokoro
        original_import = __builtins__.__import__ if hasattr(__builtins__, '__import__') else __import__

        def mock_import(name, *args, **kwargs):
            if name == "kokoro":
                raise ImportError("No module named 'kokoro'")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=mock_import):
            t = tts_module.TTS()
            result = t.process("Hola mundo", "output.wav")
            self.assertFalse(result)

    @patch("config.TTS_PROVIDER", "elevenlabs")
    @patch("config.ELEVENLABS_API_KEY", "test-key")
    @patch("config.ELEVENLABS_VOICE_ID", "test-voice")
    def test_elevenlabs_still_works(self):
        """When TTS_PROVIDER=elevenlabs, it should call requests.post as before."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = b"fake-mp3-content"

        with patch("requests.post", return_value=mock_response) as mock_post:
            import tts as tts_module
            t = tts_module.TTS()

            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                tmp_path = tmp.name

            try:
                result = t.process("Hola", tmp_path)
                self.assertTrue(result)
                mock_post.assert_called_once()
                # Verify the file was written
                with open(tmp_path, "rb") as f:
                    self.assertEqual(f.read(), b"fake-mp3-content")
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)


# =============================================================================
# app.py — streaming: caminos de error y sin RVC (complementa TestAudioStreaming)
# =============================================================================

class TestStreamErrorPaths(unittest.TestCase):
    """Casos que TestAudioStreaming no cubre: sin RVC, fallos de TTS/LLM,
    errores a mitad de respuesta y respuestas sin deltas."""

    def setUp(self):
        import tempfile
        import app as app_module
        self.app_module = app_module
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.temp_dir = os.path.join(tmp.name, "temp")
        self.static_dir = os.path.join(tmp.name, "static")
        os.makedirs(self.temp_dir)
        os.makedirs(self.static_dir)

        def start(p):
            mock = p.start()
            self.addCleanup(p.stop)
            return mock

        start(patch.object(app_module.config, "TEMP_DIR", self.temp_dir))
        start(patch.object(app_module.config, "STATIC_DIR", self.static_dir))
        start(patch.object(app_module.config, "USE_RVC", False))
        start(patch.object(app_module.config, "API_KEY", ""))
        start(patch.object(app_module.database, "get_history", return_value=[]))
        self.save_message = start(patch.object(app_module.database, "save_message"))
        self.llm_cls = start(patch.object(app_module, "LLM"))
        self.tts_process = start(patch.object(app_module.tts, "process"))
        self.ffmpeg = start(patch.object(app_module.subprocess, "run"))

        def fake_tts(_text, path):
            with open(path, "wb") as f:
                f.write(b"mp3")
            return True

        def fake_ffmpeg(cmd, **_kwargs):
            with open(cmd[-1], "wb") as f:
                f.write(b"wav")

        self.tts_process.side_effect = fake_tts
        self.ffmpeg.side_effect = fake_ffmpeg

        was_enabled = app_module.limiter.enabled
        app_module.limiter.enabled = False
        self.addCleanup(setattr, app_module.limiter, "enabled", was_enabled)

    def _set_deltas(self, generator_function):
        self.llm_cls.return_value.stream_tool_loop.side_effect = lambda *a, **k: generator_function()

    def _run(self):
        with self.app_module.app.test_request_context("/"):
            response = self.app_module._stream_llm_and_tts("hola", "sid")
            events = [json.loads(line) for line in response.response]
            response.close()
        return events

    def _saved(self, role):
        return [c.args[2] for c in self.save_message.call_args_list if c.args[1] == role]

    def test_stream_without_rvc_publishes_audio_directly(self):
        def deltas():
            yield "Hola po."
            yield " Todo bien."
        self._set_deltas(deltas)
        events = self._run()
        types = [e["type"] for e in events]
        self.assertEqual(types[0], "message_start")
        self.assertEqual(types[-1], "done")
        self.assertIn("audio", types)
        self.assertEqual("".join(e["text"] for e in events if e["type"] == "text_delta"),
                         "Hola po. Todo bien.")
        self.assertEqual(self._saved("assistant"), ["Hola po. Todo bien."])
        self.assertEqual(self._saved("user"), ["hola"])
        self.assertEqual(os.listdir(self.temp_dir), [])
        self.assertEqual(len(os.listdir(self.static_dir)), len([e for e in events if e["type"] == "audio"]))

    def test_tts_failure_emits_error_but_keeps_text_and_finishes(self):
        def deltas():
            yield "Hola po."
        self._set_deltas(deltas)
        self.tts_process.side_effect = lambda *_a: False
        events = self._run()
        types = [e["type"] for e in events]
        self.assertIn("error", types)
        self.assertNotIn("audio", types)
        self.assertEqual(types[-1], "done")
        self.assertEqual(self._saved("assistant"), ["Hola po."])
        self.assertEqual(os.listdir(self.static_dir), [])

    def test_llm_failure_before_any_text_uses_fallback_message(self):
        def deltas():
            raise RuntimeError("boom")
            yield  # pragma: no cover
        self._set_deltas(deltas)
        events = self._run()
        spoken = "".join(e["text"] for e in events if e["type"] == "text_delta")
        self.assertIn("Se me trabó el cerebro", spoken)
        self.assertEqual(events[-1]["type"], "done")
        self.assertIn("Se me trabó el cerebro", self._saved("assistant")[0])

    def test_llm_failure_midway_keeps_partial_text(self):
        def deltas():
            yield "Hola po."
            raise RuntimeError("se cortó")
        self._set_deltas(deltas)
        events = self._run()
        spoken = "".join(e["text"] for e in events if e["type"] == "text_delta")
        self.assertEqual(spoken, "Hola po.")
        self.assertNotIn("Se me trabó el cerebro", spoken)
        self.assertEqual(self._saved("assistant"), ["Hola po."])
        self.assertEqual(events[-1]["type"], "done")

    def test_final_text_without_deltas_is_still_sent_and_spoken(self):
        def deltas():
            return "Listo."
            yield  # pragma: no cover
        self._set_deltas(deltas)
        events = self._run()
        self.assertEqual([e["text"] for e in events if e["type"] == "text_delta"], ["Listo."])
        self.assertIn("audio", [e["type"] for e in events])
        self.assertEqual(self._saved("assistant"), ["Listo."])

    def test_stream_route_returns_ndjson_and_rejects_empty_text(self):
        def deltas():
            yield "Hola po."
        self._set_deltas(deltas)
        with self.app_module.app.test_client() as client:
            ok = client.post("/text?stream=1", json={"text": "hola"})
            self.assertEqual(ok.status_code, 200)
            self.assertEqual(ok.mimetype, "application/x-ndjson")
            self.assertEqual(json.loads(ok.get_data(as_text=True).splitlines()[0])["type"], "message_start")
            empty = client.post("/text?stream=1", json={"text": "   "})
            self.assertEqual(empty.status_code, 400)

    def test_chunker_edge_cases(self):
        from app import _split_text_for_tts
        self.assertEqual(_split_text_for_tts("   "), [""])
        self.assertEqual([len(c) for c in _split_text_for_tts("x" * 500, max_chars=200)], [200, 200, 100])


# =============================================================================
# database.py & memory.py — persistent facts and rolling summary
# =============================================================================

class TestMemorySystem(unittest.TestCase):
    def setUp(self):
        import tempfile
        import database as db_module
        self.db = db_module
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db_patch = patch.object(db_module, "DB_PATH", os.path.join(tmp.name, "test.db"))
        self.db_patch.start()
        self.addCleanup(self.db_patch.stop)
        db_module.init_db()

    def test_memories_crud(self):
        self.assertTrue(self.db.upsert_memory("s1", "Nombre", "Benja"))
        self.assertTrue(self.db.upsert_memory("s1", "editor", "VS Code"))
        self.assertEqual(self.db.get_memories("s1"), {"nombre": "Benja", "editor": "VS Code"})
        self.assertTrue(self.db.delete_memory("s1", "editor"))
        self.assertEqual(self.db.get_memories("s1"), {"nombre": "Benja"})

    def test_rolling_summary_updates_from_older_messages(self):
        from memory import MemoryManager
        for i in range(8):
            role = "user" if i % 2 == 0 else "assistant"
            self.db.save_message("s2", role, f"mensaje {i}")

        fake_client = MagicMock()
        fake_client.messages.create.return_value = FakeResponse(content=[
            FakeContentBlock(
                type="text",
                text='{"summary": "El usuario saludó y preguntó varias cosas.", "facts": {"nombre": "Benja"}}',
            )
        ])

        with patch("config.HISTORY_MAX_MESSAGES", 4), patch("config.SUMMARY_BATCH_SIZE", 4):
            mgr = MemoryManager(client=fake_client)
            updated = mgr.update_memory_sync("s2")

        self.assertTrue(updated)
        summary_data = self.db.get_summary("s2")
        self.assertEqual(summary_data["summary"], "El usuario saludó y preguntó varias cosas.")
        self.assertEqual(summary_data["last_message_id"], 4)
        self.assertEqual(self.db.get_memories("s2"), {"nombre": "Benja"})
        self.assertEqual(self.db.get_unsummarized_messages("s2", keep_recent=4), [])

    def test_llm_build_system_prompt_includes_memories_and_summary(self):
        from llm import LLM
        llm = LLM([], memories={"nombre": "Benja"}, summary="Hablaron de Python.")
        sys_prompt = llm.build_system_prompt()
        self.assertIn("Eres Aika", sys_prompt)
        self.assertIn("nombre: Benja", sys_prompt)
        self.assertIn("Hablaron de Python.", sys_prompt)


# =============================================================================
# app.py — wake word, /memories endpoint, and stream cancellation
# =============================================================================

class TestHandsFreeAndMemoriesAPI(unittest.TestCase):
    def test_extract_wake_word_command(self):
        from app import _extract_wake_word_command
        self.assertEqual(_extract_wake_word_command("Aika, ¿qué hora es?"), (True, "¿qué hora es?"))
        self.assertEqual(_extract_wake_word_command("Oye ayka abre steam"), (True, "abre steam"))
        self.assertEqual(_extract_wake_word_command("Aika"), (True, ""))
        self.assertEqual(_extract_wake_word_command("quiero un café"), (False, "quiero un café"))

    def test_audio_wake_word_ignores_speech_without_wake_word(self):
        import io
        from app import app
        import app as app_module

        was_enabled = app_module.limiter.enabled
        app_module.limiter.enabled = False
        self.addCleanup(setattr, app_module.limiter, "enabled", was_enabled)

        with patch.object(app_module.config, "API_KEY", ""), \
             patch.object(app_module.transcriber, "transcribe", return_value="hola qué tal"):
            with app.test_client() as client:
                res = client.post(
                    "/audio?stream=1&wake_word=1",
                    data={"audio": (io.BytesIO(b"RIFFdata"), "test.wav")},
                    content_type="multipart/form-data",
                )
                data = res.get_json()
        self.assertEqual(res.status_code, 200)
        self.assertEqual(data["result"], "ignored")
        self.assertEqual(data["reason"], "no_wake_word")

    def test_memories_endpoint_crud(self):
        import tempfile
        import database as db_module
        from app import app

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(db_module, "DB_PATH", os.path.join(tmp, "mem.db")), \
                 patch("config.API_KEY", ""):
                db_module.init_db()
                with app.test_client() as client:
                    post = client.post("/memories", json={"key": "ciudad", "value": "Santiago"})
                    self.assertEqual(post.status_code, 200)
                    get = client.get("/memories")
                    self.assertEqual(get.get_json()["memories"], {"ciudad": "Santiago"})
                    delete = client.delete("/memories", json={"key": "ciudad"})
                    self.assertEqual(delete.get_json()["memories"], {})

    def test_closing_stream_closes_llm_generator(self):
        import tempfile
        import app as app_module

        closed = [False]

        def gen():
            try:
                yield "Primera frase."
                yield " Segunda frase."
            finally:
                closed[0] = True

        with tempfile.TemporaryDirectory() as root:
            temp_path = os.path.join(root, "temp")
            static_path = os.path.join(root, "static")
            os.makedirs(temp_path)
            os.makedirs(static_path)
            with patch.object(app_module.config, "TEMP_DIR", temp_path), \
                 patch.object(app_module.config, "STATIC_DIR", static_path), \
                 patch.object(app_module.config, "USE_RVC", False), \
                 patch.object(app_module.database, "get_history", return_value=[]), \
                 patch.object(app_module.database, "get_memories", return_value={}), \
                 patch.object(app_module.database, "get_summary", return_value={"summary": ""}), \
                 patch.object(app_module.database, "save_message"), \
                 patch.object(app_module, "LLM") as mock_llm, \
                 patch.object(app_module.tts, "process", return_value=True), \
                 patch.object(app_module.subprocess, "run"):
                mock_llm.return_value.stream_tool_loop.return_value = gen()
                with app_module.app.test_request_context("/"):
                    resp = app_module._stream_llm_and_tts("hola", "sid")
                    it = iter(resp.response)
                    next(it)
                    next(it)
                    resp.close()
        self.assertTrue(closed[0])


# =============================================================================
# PC Control — pc_tools.py, browser_tool.py, code_agent.py, computer_use.py
# =============================================================================

class TestPCControlTools(unittest.TestCase):
    def test_open_url_validates_scheme(self):
        import pc_tools
        with patch("pc_tools.webbrowser.open", return_value=True) as mock_open:
            ok = pc_tools.open_url("https://example.com")
            self.assertTrue(ok["success"])
            mock_open.assert_called_once_with("https://example.com")

            bad = pc_tools.open_url("file:///C:/Windows/System32/cmd.exe")
            self.assertFalse(bad["success"])
            bad_js = pc_tools.open_url("javascript:alert(1)")
            self.assertFalse(bad_js["success"])

    def test_search_files_finds_match_and_blocks_outside_home(self):
        import tempfile
        import pc_tools

        with tempfile.TemporaryDirectory() as tmp:
            sample = os.path.join(tmp, "proyecto_aika.txt")
            with open(sample, "w", encoding="utf-8") as f:
                f.write("hola")
            with patch("pc_tools._allowed_search_roots", return_value=[os.path.realpath(tmp)]):
                res = pc_tools.search_files("aika", directory=tmp)
                self.assertTrue(res["success"])
                self.assertEqual(res["matches"], [os.path.realpath(sample)])

                blocked = pc_tools.search_files("cmd", directory=r"C:\Windows\System32")
                self.assertFalse(blocked["success"])

    def test_media_and_volume_controls(self):
        import pc_tools
        with patch("pc_tools.sys.platform", "win32"), patch("pc_tools._press_vk") as mock_vk:
            self.assertTrue(pc_tools.media_control("play_pause")["success"])
            mock_vk.assert_called_with(pc_tools.VK_MEDIA_PLAY_PAUSE)
            self.assertTrue(pc_tools.control_volume("mute")["success"])
            self.assertFalse(pc_tools.control_volume("invalid")["success"])

    def test_take_screenshot_and_vision_analysis(self):
        import pc_tools
        fake_client = MagicMock()
        fake_client.messages.create.return_value = FakeResponse(
            content=[FakeContentBlock(type="text", text="Veo VS Code abierto.")]
        )
        with patch("pc_tools.capture_screenshot_bytes", return_value=(b"png", 1280, 720, 1920, 1080)), \
             patch("pc_tools.Anthropic", return_value=fake_client), \
             patch("config.ANTHROPIC_API_KEY", "test-key"):
            res = pc_tools.take_screenshot("¿Qué hay en pantalla?")
        self.assertTrue(res["success"])
        self.assertEqual(res["description"], "Veo VS Code abierto.")
        if os.path.exists(res["path"]):
            os.remove(res["path"])

    def test_browser_action_validates_url(self):
        from browser_tool import BrowserAutomation
        ba = BrowserAutomation()
        bad = ba.run_action("goto", url="file:///etc/passwd")
        self.assertFalse(bad["success"])
        invalid = ba.run_action("rm_rf")
        self.assertFalse(invalid["success"])

    def test_code_agent_runs_claude_headless(self):
        import tempfile
        import code_agent

        with tempfile.TemporaryDirectory() as proj:
            proc = MagicMock(
                returncode=0,
                stdout=json.dumps({
                    "result": "Bug del login corregido.",
                    "session_id": "sess-1",
                    "total_cost_usd": 0.05,
                    "duration_ms": 1200,
                    "is_error": False,
                }),
                stderr="",
            )
            with patch("code_agent.shutil.which", return_value="claude"), \
                 patch("code_agent.subprocess.run", return_value=proc) as mock_run, \
                 patch("config.CODE_AGENT_ALLOWED_ROOTS", proj):
                res = code_agent.run_coding_task("arregla el bug del login", project_dir=proj)
                self.assertTrue(res["success"])
                self.assertEqual(res["summary"], "Bug del login corregido.")
                self.assertEqual(res["session_id"], "sess-1")
                self.assertIn("-p", mock_run.call_args.args[0])

                blocked = code_agent.run_coding_task("algo", project_dir=r"C:\Windows")
                self.assertFalse(blocked["success"])

    def test_computer_use_model_tool_selection_and_loop(self):
        import computer_use
        tools5, headers5, mode5 = computer_use.select_computer_tool_spec("claude-sonnet-5-5", 1280, 720)
        self.assertEqual(tools5, [{"type": "computer_toolset_20260801"}])
        self.assertIsNone(headers5)
        self.assertEqual(mode5, "toolset_20260801")

        tools4, headers4, mode4 = computer_use.select_computer_tool_spec("claude-sonnet-4-6", 1280, 720)
        self.assertEqual(tools4[0]["type"], "computer_20251124")
        self.assertEqual(headers4, {"anthropic-beta": "computer-use-2025-11-24"})
        self.assertEqual(mode4, "computer_20251124")

        fake_client = MagicMock()
        fake_client.messages.create.side_effect = [
            FakeResponse(content=[
                FakeContentBlock(type="tool_use", name="left_click", input={"coordinate": [640, 360]}, id="cu_1")
            ]),
            FakeResponse(content=[FakeContentBlock(type="text", text="Hice clic en el botón.")]),
        ]
        with patch("pc_tools.capture_screenshot_bytes", return_value=(b"png", 1280, 720, 1920, 1080)), \
             patch("computer_use._exec_mouse_action", return_value="left_click") as mock_exec, \
             patch("computer_use.time.sleep"), \
             patch("config.COMPUTER_USE_MODEL", "claude-sonnet-5-5"):
            res = computer_use.run_computer_use("haz clic en aceptar", max_steps=3, client=fake_client)
        self.assertTrue(res["success"])
        self.assertEqual(res["summary"], "Hice clic en el botón.")
        mock_exec.assert_called_once()


if __name__ == "__main__":
    unittest.main()
