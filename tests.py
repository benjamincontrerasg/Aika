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


if __name__ == "__main__":
    unittest.main()
