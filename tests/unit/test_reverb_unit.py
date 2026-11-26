from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

import src.cloner as module
from src.api import app
from src.cli import parse_args


@pytest.fixture
def reference(tmp_path):
    path = tmp_path / "reference.wav"
    sf.write(path, np.full(24000, 0.1, dtype=np.float32), 24000)
    return path


@pytest.mark.parametrize(("quality", "steps"), [("high", 32), ("fast", 16)])
def test_reverb_generation_contract(reference, quality, steps):
    calls = []

    class Model:
        sample_rate = 24000

        def generate(self, **kwargs):
            calls.append(kwargs)
            assert Path(kwargs["ref_audio"]).exists()
            yield SimpleNamespace(audio=np.full(2400, 0.1, dtype=np.float32), sample_rate=24000)

    cloner = module.LocalVoiceCloner(
        engine="reverb", quality=quality, tts_loader=lambda _: Model()
    )
    assert cloner.model_id == module.REVERB_MODEL_ID == "nativ-community/Reverb-TTS"
    assert cloner.sample_rate == 24000
    assert cloner.device == "mlx"
    assert cloner.engine_name == "Reverb-TTS"
    assert not cloner.model_loaded

    result = cloner.clone_voice(
        reference,
        "First\nSecond",
        reference_text="Reference",
        language="Polish",
        speed=1.2,
    )
    assert result.sample_rate == 24000
    assert len(result.audio) == 4800 + 9600
    assert result.matched_voice.startswith("Reverb-TTS")
    assert calls[0]["ref_text"] == "Reference"
    assert calls[0]["lang_code"] == "pl"
    assert calls[0]["language"] == "pl"
    assert calls[0]["num_steps"] == steps
    assert calls[0]["speed"] == 1.2
    assert calls[0]["ref_audio_max_duration_s"] == module.MAX_REFERENCE_SECONDS + 1.0
    assert not Path(calls[0]["ref_audio"]).exists()


def test_reverb_auto_transcription_and_empty_output(reference):
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        return iter([])

    cloner = module.LocalVoiceCloner(
        engine="reverb",
        tts_loader=lambda _: SimpleNamespace(generate=generate, sample_rate=24000),
        stt_loader=lambda _: SimpleNamespace(generate=lambda *a, **k: SimpleNamespace(text="Words")),
    )
    with pytest.raises(RuntimeError, match="no audio"):
        cloner.clone_voice(reference, "Hello")
    assert calls[0]["ref_text"] == "Words"
    assert calls[0]["lang_code"] == "None"
    assert not Path(calls[0]["ref_audio"]).exists()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("auto", "None"),
        ("English", "en"),
        ("en", "en"),
        ("German", "de"),
        ("French", "fr"),
        ("Spanish", "es"),
        ("Italian", "it"),
        ("Polish", "pl"),
        ("pt", "pt"),
    ],
)
def test_reverb_language_resolution(raw, expected):
    assert module.resolve_reverb_language(raw) == expected


def test_reverb_rejects_unsupported_language(reference):
    cloner = module.LocalVoiceCloner(
        engine="reverb",
        tts_loader=lambda _: SimpleNamespace(sample_rate=24000),
    )
    with pytest.raises(ValueError, match="Unsupported Reverb-TTS language"):
        cloner.clone_voice(reference, "Hello", reference_text="Hi", language="Japanese")


def test_api_routes_reverb_and_validates_languages(reference, monkeypatch):
    from src import api

    received = []

    def factory(quality, engine):
        received.append((quality, engine))
        return SimpleNamespace(
            model_id=module.REVERB_MODEL_ID,
            model_loaded=True,
            warmup=lambda include_transcriber=False: {"tts": 0.2, "transcribe": 0.1}
            if include_transcriber
            else {"tts": 0.2},
            clone_voice=lambda **kwargs: module.SynthesisResult(
                np.zeros(2400, dtype=np.float32), 24000, 0.1, "Reverb-TTS"
            ),
        )

    monkeypatch.setattr(api, "get_shared_cloner", factory)
    client = TestClient(app)

    response = client.post(
        "/synthesize",
        files={"reference_audio": ("ref.wav", reference.read_bytes())},
        data={"text": "Hello", "engine": "reverb", "language": "Spanish"},
    )
    assert response.status_code == 200
    assert response.content[:4] == b"RIFF"

    bad = client.post(
        "/synthesize",
        files={"reference_audio": ("ref.wav", reference.read_bytes())},
        data={"text": "Hello", "engine": "reverb", "language": "Hindi"},
    )
    assert bad.status_code == 422
    assert "Unsupported Reverb-TTS language" in bad.json()["detail"]

    warm = client.post("/warmup", data={"engine": "reverb", "quality": "fast"})
    assert warm.status_code == 200
    assert "transcribe" in warm.json()["stages"]
    assert received == [("high", "reverb"), ("fast", "reverb")]


def test_cli_reverb_option():
    args = parse_args(["-r", "ref.wav", "-t", "Hi", "--engine", "reverb", "--language", "Polish"])
    assert args.engine == "reverb"
    assert args.language == "Polish"

    with pytest.raises(SystemExit):
        parse_args(["-r", "ref.wav", "-t", "Hi", "--engine", "reverb", "--language", "Japanese"])


def test_ui_has_reverb_engine_and_language_controls():
    from app import app_ui

    rendered = str(app_ui)
    assert "Reverb-TTS" in rendered
    assert "reverb_language" in rendered
