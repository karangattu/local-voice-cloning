from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

import src.cloner as module
from src.api import app
from src.cli import main as cli_main
from src.cli import parse_args


@pytest.fixture
def reference(tmp_path):
    path = tmp_path / "reference.wav"
    sf.write(path, np.full(44100, 0.1, dtype=np.float32), 44100)
    return path


def test_zonos3_is_default_engine():
    assert module.DEFAULT_ENGINE == "zonos3"
    assert module.ENGINE_NAME == "ZONOS3-Mini"
    cloner = module.LocalVoiceCloner()
    assert cloner.engine == "zonos3"
    assert cloner.engine_name == "ZONOS3-Mini"
    assert cloner.model_id == module.ZONOS3_MODEL_ID == "mlx-community/ZONOS3-Mini"
    assert cloner.sample_rate == 44100
    assert cloner.device == "mlx"
    assert cloner._tts_loader is module._load_tts_model


def test_zonos3_generation_contract(reference):
    calls = []

    class Model:
        sample_rate = 44100

        def generate(self, **kwargs):
            calls.append(kwargs)
            assert Path(kwargs["ref_audio"]).exists()
            yield SimpleNamespace(
                audio=np.full(4410, 0.1, dtype=np.float32),
                sample_rate=44100,
            )

    def unavailable_stt(_):
        raise AssertionError("ZONOS3-Mini should not invoke Whisper STT")

    cloner = module.LocalVoiceCloner(tts_loader=lambda _: Model(), stt_loader=unavailable_stt)
    assert not cloner.model_loaded
    result = cloner.clone_voice(reference, "First\nSecond", speed=1.2)
    assert result.sample_rate == 44100
    assert len(result.audio) == 8820 + round(44100 * 0.4)
    assert result.matched_voice == "ZONOS3-Mini · high fidelity"
    assert calls[0]["text"] == "First."
    assert calls[0]["speed"] == 1.2
    assert calls[0]["text_normalization"] is False
    assert not Path(calls[0]["ref_audio"]).exists()


def test_zonos3_respects_normalize_text_flag(reference):
    calls = []

    class Model:
        sample_rate = 44100

        def generate(self, **kwargs):
            calls.append(kwargs)
            yield SimpleNamespace(audio=np.ones(4410, dtype=np.float32), sample_rate=44100)

    cloner = module.LocalVoiceCloner(tts_loader=lambda _: Model())
    cloner.clone_voice(reference, "It costs $5", normalize_text=False)
    cloner.clone_voice(reference, "Café 5", normalize_text=True)

    assert calls[0]["text"] == "It costs $5."
    assert calls[0]["text_normalization"] is False
    assert calls[1]["text"] == "Café 5."
    assert calls[1]["text_normalization"] is True


def test_zonos3_native_speed_skips_time_stretch(reference, monkeypatch):
    monkeypatch.setattr(
        module,
        "time_stretch",
        lambda *a, **k: pytest.fail("ZONOS3-Mini handles speed natively"),
    )

    class Model:
        sample_rate = 44100

        def generate(self, **kwargs):
            assert kwargs["speed"] == 1.25
            yield SimpleNamespace(audio=np.full(4410, 0.1, dtype=np.float32), sample_rate=44100)

    cloner = module.LocalVoiceCloner(tts_loader=lambda _: Model())
    result = cloner.clone_voice(reference, "Hello", speed=1.25)
    assert result.sample_rate == 44100


def test_api_defaults_to_zonos3(reference, monkeypatch):
    from src import api

    received = []

    def factory(quality, engine):
        received.append((quality, engine))
        return SimpleNamespace(
            model_id=module.ZONOS3_MODEL_ID,
            model_loaded=True,
            warmup=lambda include_transcriber=False: {"tts": 0.2},
            clone_voice=lambda **kwargs: module.SynthesisResult(
                np.zeros(4410, dtype=np.float32), 44100, 0.1, "ZONOS3-Mini"
            ),
        )

    monkeypatch.setattr(api, "get_shared_cloner", factory)
    client = TestClient(app)

    synth = client.post(
        "/synthesize",
        files={"reference_audio": ("ref.wav", reference.read_bytes())},
        data={"text": "Hello"},
    )
    assert synth.status_code == 200
    assert synth.content[:4] == b"RIFF"
    assert synth.headers["x-sample-rate"] == "44100"

    warm = client.post("/warmup")
    assert warm.status_code == 200
    assert warm.json()["engine"] == "zonos3"
    assert received == [("high", "zonos3"), ("high", "zonos3")]


def test_cli_defaults_to_zonos3(mocker):
    args = parse_args(["-r", "ref.wav", "-t", "Hi"])
    assert args.engine == "zonos3"

    cloner = mocker.patch("src.cli.LocalVoiceCloner")
    cloner.return_value.warmup.return_value = {"tts": 0.3}
    cloner.return_value.model_id = module.ZONOS3_MODEL_ID
    mocker.patch("sys.argv", ["cli.py", "--warmup"])
    cli_main()
    cloner.assert_called_once_with(quality="high", engine="zonos3")
    cloner.return_value.warmup.assert_called_once_with(include_transcriber=False)


def test_ui_selects_zonos3_by_default():
    from app import app_ui

    rendered = str(app_ui)
    assert "ZONOS3-Mini" in rendered
    assert '<option value="zonos3" selected="">' in rendered
