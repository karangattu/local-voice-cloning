from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

import app as app_module
from app import (
    MAX_RECORDING_SECONDS,
    RECORDING_PROMPT,
    RECORDING_TEMPLATES,
    VOICE_SAMPLES_DIR,
    app,
    app_ui,
    server,
)
from src.cloner import LocalVoiceCloner


def test_app_initialization():
    assert app is not None
    assert callable(server)


def test_selected_listening_room_ui_contains_the_core_workflow():
    rendered = str(app_ui)

    for copy in (
        "Sona — Local Voice Studio",
        "Private session",
        "Choose a voice",
        "Write your script",
        "Create audio",
        "Listen and download",
        "ZONOS3-Mini",
        "Reverb-TTS",
        "Qwen3-TTS 1.7B",
        "Output language",
    ):
        assert copy in rendered


def test_ui_contains_new_reference_modes():
    rendered = str(app_ui)
    for copy in (
        "Record",
        "Upload",
        "Saved voices",
        "Voice name",
        "recording_prompt_display",
        "record_template",
    ):
        assert copy in rendered


def test_recording_prompt_is_defined_and_nonempty():
    assert isinstance(RECORDING_PROMPT, str)
    assert len(RECORDING_PROMPT) > 100
    for phrase in (
        "my natural speaking voice",
        "quick brown fox",
        "How vexingly quick daft zebras jump",
        "Did it capture the real me",
    ):
        assert phrase in RECORDING_PROMPT


def test_recording_templates_defined_and_contain_conversational():
    assert "standard" in RECORDING_TEMPLATES
    assert "conversational" in RECORDING_TEMPLATES
    assert RECORDING_TEMPLATES["standard"] == RECORDING_PROMPT
    conversational = RECORDING_TEMPLATES["conversational"]
    assert "Hi, I’m [name]." in conversational
    assert "Today is a beautiful day, and I’m feeling pretty good." in conversational
    assert (
        "Can you believe it? I have three things to finish, then I’m heading home."
        in conversational
    )


def test_recording_ui_stops_after_maximum_duration():
    rendered = str(app_ui)

    assert MAX_RECORDING_SECONDS == 30
    assert f'data-max-duration="{MAX_RECORDING_SECONDS}"' in rendered
    assert "maxDurationTimerId = setTimeout" in rendered
    assert "Maximum recording length reached. Processing..." in rendered
    assert "setStatus('Saved as ' + name + '.wav')" not in rendered


def test_voice_samples_dir_is_a_path_and_exists():
    assert isinstance(VOICE_SAMPLES_DIR, Path)
    assert VOICE_SAMPLES_DIR.exists()
    assert VOICE_SAMPLES_DIR.is_dir()


def test_saved_voice_path_only_allows_existing_voice_samples(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "VOICE_SAMPLES_DIR", tmp_path)
    (tmp_path / "saved.wav").write_bytes(b"wav")

    assert app_module._saved_voice_path("saved") == tmp_path / "saved.wav"
    assert app_module._saved_voice_path("missing") is None
    assert app_module._saved_voice_path("../outside") is None


def test_ui_contains_reference_transcript_section():
    rendered = str(app_ui)
    assert "reference_transcript_section" in rendered


def test_ui_does_not_contain_old_override():
    rendered = str(app_ui)
    assert "ref_text_override" not in rendered


def test_clone_voice_with_user_edited_transcript(tmp_path):
    sr = 24000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    ref_path = tmp_path / "ref.wav"
    sf.write(str(ref_path), (0.2 * np.sin(2 * np.pi * 200 * t)).astype(np.float32), sr)

    tts_calls = []

    class MockTTS:
        sample_rate = sr

        def generate(self, **kwargs):
            tts_calls.append(kwargs)
            yield SimpleNamespace(
                audio=np.zeros(sr, dtype=np.float32),
                sample_rate=sr,
            )

    cloner = LocalVoiceCloner(engine="qwen", tts_loader=lambda _id: MockTTS())
    user_edited_text = "This is a corrected reference sentence."

    cloner.clone_voice(
        reference_audio_path=ref_path,
        text="Hello world",
        reference_text=user_edited_text,
    )

    assert len(tts_calls) == 1
    assert tts_calls[0]["ref_text"] == user_edited_text


def test_resolve_reference_transcript_states():
    assert app_module.resolve_reference_transcript("", {}, set()) == ("", "idle", False)
    assert app_module.resolve_reference_transcript("ref_a", {"ref_a": "Text A"}, set()) == (
        "Text A",
        "ready",
        False,
    )
    assert app_module.resolve_reference_transcript("ref_b", {}, {"ref_b"}) == (
        "",
        "transcribing",
        False,
    )
    assert app_module.resolve_reference_transcript("ref_c", {}, set()) == ("", "transcribing", True)


def test_user_corrections_persist_across_voice_switches():
    cache = {}
    pending = set()

    cache, pending, is_current, resolved, err = app_module.apply_transcription_result(
        ref_id="ref_a",
        transcript="I like bears",
        error=None,
        current_ref_id="ref_a",
        cache=cache,
        pending=pending,
    )
    assert is_current is True
    assert resolved == "I like bears"
    assert err is None

    cache = app_module.record_user_transcript_edit(
        ref_id="ref_a",
        edited_text="I like birds",
        cache=cache,
    )
    assert cache["ref_a"] == "I like birds"

    text_b, status_b, should_run_b = app_module.resolve_reference_transcript(
        ref_id="ref_b",
        cache=cache,
        pending=pending,
    )
    assert text_b == ""
    assert status_b == "transcribing"
    assert should_run_b is True

    text_a, status_a, should_run_a = app_module.resolve_reference_transcript(
        ref_id="ref_a",
        cache=cache,
        pending=pending,
    )
    assert text_a == "I like birds"
    assert status_a == "ready"
    assert should_run_a is False


def test_transcription_completion_does_not_leak_to_switched_reference():
    cache = {}
    pending = {"ref_a", "ref_b"}

    cache, pending, is_current, resolved, err = app_module.apply_transcription_result(
        ref_id="ref_a",
        transcript="Transcript of voice A",
        error=None,
        current_ref_id="ref_b",
        cache=cache,
        pending=pending,
    )

    assert is_current is False
    assert resolved == "Transcript of voice A"
    assert err is None
    assert "ref_a" not in pending
    assert "ref_b" in pending
    assert cache["ref_a"] == "Transcript of voice A"
    assert "ref_b" not in cache

    text_b, status_b, should_run_b = app_module.resolve_reference_transcript(
        ref_id="ref_b",
        cache=cache,
        pending=pending,
    )
    assert text_b == ""
    assert status_b == "transcribing"
    assert should_run_b is False


def test_transcription_failure_does_not_leak_or_trap_active_reference():
    cache = {}
    pending = {"ref_a", "ref_b"}

    cache, pending, is_current, resolved, err = app_module.apply_transcription_result(
        ref_id="ref_a",
        transcript=None,
        error="Whisper decoding error",
        current_ref_id="ref_b",
        cache=cache,
        pending=pending,
    )

    assert is_current is False
    assert resolved == ""
    assert err == "Whisper decoding error"
    assert "ref_a" not in pending
    assert "ref_b" in pending

    text_b, status_b, should_run_b = app_module.resolve_reference_transcript(
        ref_id="ref_b",
        cache=cache,
        pending=pending,
    )
    assert text_b == ""
    assert status_b == "transcribing"
    assert should_run_b is False

    text_a, status_a, should_run_a = app_module.resolve_reference_transcript(
        ref_id="ref_a",
        cache=cache,
        pending=pending,
    )
    assert text_a == ""
    assert status_a == "transcribing"
    assert should_run_a is True


def test_overwritten_audio_path_invalidates_old_transcript_cache(tmp_path):
    wav_file = tmp_path / "karan.wav"
    wav_file.write_bytes(b"initial audio recording")

    id_1 = app_module.get_reference_id(wav_file)
    cache = {id_1: "Transcript of first speech"}
    pending = set()

    text_1, status_1, should_run_1 = app_module.resolve_reference_transcript(
        ref_id=id_1,
        cache=cache,
        pending=pending,
    )
    assert text_1 == "Transcript of first speech"
    assert status_1 == "ready"
    assert should_run_1 is False

    import time

    time.sleep(0.01)
    wav_file.write_bytes(b"completely different speech content with different size")

    id_2 = app_module.get_reference_id(wav_file)
    assert id_1 != id_2

    text_2, status_2, should_run_2 = app_module.resolve_reference_transcript(
        ref_id=id_2,
        cache=cache,
        pending=pending,
    )
    assert text_2 == ""
    assert status_2 == "transcribing"
    assert should_run_2 is True


def test_estimate_speech_duration_seconds():
    assert app_module.estimate_speech_duration_seconds("") == 0.0
    assert app_module.estimate_speech_duration_seconds("   ") == 0.0
    words_24 = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty twenty-one twenty-two twenty-three twenty-four"
    assert round(app_module.estimate_speech_duration_seconds(words_24), 1) == 10.0


def test_ui_contains_vu_meter_and_progress_track():
    rendered = str(app_ui)
    assert "record-vu-meter" in rendered
    assert "vu-bar" in rendered
    assert "record-progress-track" in rendered
    assert "record-progress-fill" in rendered


def test_ui_contains_keyboard_shortcut_listener():
    rendered = str(app_ui)
    assert "sonaCopyTranscript" in rendered
    assert "sonaUseAsScript" in rendered
    assert "sonaSetSpeed" in rendered
    assert "kbd-shortcut" in rendered
    assert "⌘↵" in rendered


def test_configure_shiny_port_randomizes_default_port():
    cfg = SimpleNamespace(port=8000, host="127.0.0.1")
    new_port = app_module._configure_shiny_port(config=cfg, argv=["app.py"], environ={})
    assert isinstance(new_port, int)
    assert new_port != 8000
    assert cfg.port == new_port


def test_configure_shiny_port_preserves_explicit_cli_args():
    for flag in ["--port", "-p"]:
        cfg = SimpleNamespace(port=8000, host="127.0.0.1")
        assert (
            app_module._configure_shiny_port(
                config=cfg, argv=["shiny", "run", flag, "8080", "app.py"]
            )
            is None
        )
        assert cfg.port == 8000

    for flag_val in ["--port=8080", "-p=8080"]:
        cfg = SimpleNamespace(port=8000, host="127.0.0.1")
        assert (
            app_module._configure_shiny_port(config=cfg, argv=["shiny", "run", flag_val, "app.py"])
            is None
        )
        assert cfg.port == 8000


def test_configure_shiny_port_respects_env_var():
    cfg = SimpleNamespace(port=8000, host="127.0.0.1")
    res = app_module._configure_shiny_port(config=cfg, argv=["app.py"], environ={"PORT": "9090"})
    assert res == 9090
    assert cfg.port == 9090

    cfg2 = SimpleNamespace(port=8000, host="127.0.0.1")
    res2 = app_module._configure_shiny_port(
        config=cfg2, argv=["app.py"], environ={"SHINY_PORT": "9095"}
    )
    assert res2 == 9095
    assert cfg2.port == 9095


def test_configure_shiny_port_leaves_non_default_ports():
    cfg = SimpleNamespace(port=54321, host="127.0.0.1")
    assert app_module._configure_shiny_port(config=cfg, argv=["app.py"], environ={}) is None
    assert cfg.port == 54321


def test_main_runs_with_random_port_by_default(monkeypatch):
    run_calls = []

    def mock_run_app(app_target, **kwargs):
        run_calls.append((app_target, kwargs))

    import shiny

    monkeypatch.setattr(shiny, "run_app", mock_run_app)
    monkeypatch.setattr("sys.argv", ["app.py"])

    app_module.main()
    assert len(run_calls) == 1
    assert run_calls[0][0] == "app:app"
    assert run_calls[0][1]["port"] == 0


def test_main_forwards_explicit_port(monkeypatch):
    run_calls = []

    def mock_run_app(app_target, **kwargs):
        run_calls.append((app_target, kwargs))

    import shiny

    monkeypatch.setattr(shiny, "run_app", mock_run_app)
    monkeypatch.setattr("sys.argv", ["app.py", "--port", "9876"])

    app_module.main()
    assert len(run_calls) == 1
    assert run_calls[0][1]["port"] == 9876


def test_waveform_matches_full_audio_summary(tmp_path):
    rng = np.random.default_rng(42)
    samples = rng.uniform(-0.9, 0.9, (140003, 2)).astype(np.float32)
    path = tmp_path / "stereo.wav"
    sf.write(path, samples, 24000, subtype="FLOAT")

    peaks, duration = app_module.audio_waveform(path, bins=2)

    expected = [float(np.abs(chunk).max()) for chunk in np.array_split(samples, 2)]
    assert peaks == expected
    assert duration == len(samples) / 24000


def test_waveform_handles_short_and_silent_audio(tmp_path):
    path = tmp_path / "short.wav"
    sf.write(path, np.zeros(3, dtype=np.float32), 24000)
    peaks, duration = app_module.audio_waveform(path)
    assert peaks == [0.0] * 100
    assert duration == 3 / 24000


def test_audio_response_supports_playback_ranges_and_downloads(tmp_path):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    path = tmp_path / "sample.wav"
    sf.write(path, np.zeros(240, dtype=np.float32), 24000)
    web_app = Starlette(
        routes=[
            Route("/audio", lambda request: app_module.audio_file_response(path)),
            Route("/download", lambda request: app_module.audio_file_response(path, "voice.wav")),
        ]
    )
    with TestClient(web_app) as client:
        response = client.get("/audio", headers={"Range": "bytes=0-43"})
        assert response.status_code == 206
        assert response.content == path.read_bytes()[:44]
        assert response.headers["cache-control"] == "private, no-store"
        download = client.get("/download")
        assert download.content == path.read_bytes()
        assert 'attachment; filename="voice.wav"' == download.headers["content-disposition"]


def test_script_validation_limits_and_whitespace():
    assert app_module.script_validation_message(" \n ")
    assert app_module.script_validation_message("a" * 5000) == ""
    assert app_module.script_validation_message("a" * 5001) == "Shorten your script by 1 character."


def test_uploaded_audio_preserves_mime_type_without_filename_extension(tmp_path):
    upload = tmp_path / "upload"
    upload.write_bytes(b"audio")
    response = app_module.audio_file_response(upload, media_type="audio/mpeg")
    assert response.media_type == "audio/mpeg"


def test_record_tab_has_slot_for_deleting_the_current_take():
    rendered = str(app_ui)
    assert 'id="recorded_take_actions"' in rendered


def test_ui_contains_import_and_export_controls():
    rendered = str(app_ui)
    assert "import_voice_files" in rendered
    assert "Import voices" in rendered


def test_create_voices_zip(tmp_path):
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    (voices_dir / "voice_a.wav").write_bytes(b"RIFFdummywav1")
    (voices_dir / "voice_b.wav").write_bytes(b"RIFFdummywav2")
    (voices_dir / "other.txt").write_bytes(b"not a wav")

    out_zip = tmp_path / "export.zip"
    result = app_module.create_voices_zip(out_zip, voices_dir=voices_dir)
    assert result == out_zip
    assert out_zip.exists()

    import zipfile

    with zipfile.ZipFile(out_zip, "r") as zf:
        names = zf.namelist()
        assert "voice_a.wav" in names
        assert "voice_b.wav" in names
        assert "other.txt" not in names


def test_create_voices_zip_subset(tmp_path):
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    (voices_dir / "voice_a.wav").write_bytes(b"RIFFdummywav1")
    (voices_dir / "voice_b.wav").write_bytes(b"RIFFdummywav2")

    out_zip = tmp_path / "export_sub.zip"
    app_module.create_voices_zip(out_zip, voice_names=["voice_a"], voices_dir=voices_dir)

    import zipfile

    with zipfile.ZipFile(out_zip, "r") as zf:
        assert zf.namelist() == ["voice_a.wav"]


def test_import_voice_file_audio(tmp_path):
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    sample_wav = tmp_path / "input.wav"
    sr = 24000
    sf.write(str(sample_wav), np.zeros(2400, dtype=np.float32), sr)

    imported = app_module.import_voice_file(
        sample_wav, "My Friend's Voice.wav", voices_dir=voices_dir
    )
    assert imported == ["my-friends-voice"]
    target = voices_dir / "my-friends-voice.wav"
    assert target.exists()
    info = sf.info(str(target))
    assert info.samplerate == 24000


def test_import_voice_file_zip(tmp_path):
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()

    source_wav1 = tmp_path / "voice1.wav"
    source_wav2 = tmp_path / "voice2.wav"
    sr = 24000
    sf.write(str(source_wav1), np.zeros(2400, dtype=np.float32), sr)
    sf.write(str(source_wav2), np.zeros(2400, dtype=np.float32), sr)

    zip_path = tmp_path / "archive.zip"
    import zipfile

    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(source_wav1, arcname="Alice Voice.wav")
        zf.write(source_wav2, arcname="folder/Bob Voice.wav")
        zf.writestr("notes.txt", "some notes")

    imported = app_module.import_voice_file(zip_path, "archive.zip", voices_dir=voices_dir)
    assert sorted(imported) == ["alice-voice", "bob-voice"]
    assert (voices_dir / "alice-voice.wav").exists()
    assert (voices_dir / "bob-voice.wav").exists()
    assert not (voices_dir / "notes.txt").exists()


def test_import_voice_file_zip_slip_prevention(tmp_path):
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()

    source_wav = tmp_path / "malicious.wav"
    sf.write(str(source_wav), np.zeros(2400, dtype=np.float32), 24000)

    zip_path = tmp_path / "slip.zip"
    import zipfile

    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(source_wav, arcname="../../evil.wav")

    imported = app_module.import_voice_file(zip_path, "slip.zip", voices_dir=voices_dir)
    assert imported == ["evil"]
    assert (voices_dir / "evil.wav").exists()
    assert not (tmp_path / "evil.wav").exists()


def test_import_voice_file_invalid_file(tmp_path):
    import pytest

    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()

    bad_file = tmp_path / "corrupt.wav"
    bad_file.write_bytes(b"not an audio file")

    with pytest.raises((OSError, RuntimeError, ValueError)):
        app_module.import_voice_file(bad_file, "corrupt.wav", voices_dir=voices_dir)


def test_import_voice_file_invalid_zip(tmp_path):
    import pytest

    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()

    bad_zip = tmp_path / "fake.zip"
    bad_zip.write_bytes(b"not a zip")

    with pytest.raises(ValueError, match="not a valid zip archive"):
        app_module.import_voice_file(bad_zip, "fake.zip", voices_dir=voices_dir)


def test_import_voice_file_empty_zip(tmp_path):
    import zipfile

    import pytest

    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()

    empty_zip = tmp_path / "empty.zip"
    with zipfile.ZipFile(empty_zip, "w") as zf:
        zf.writestr("readme.txt", "nothing here")

    with pytest.raises(ValueError, match="No valid voice audio files found"):
        app_module.import_voice_file(empty_zip, "empty.zip", voices_dir=voices_dir)


def test_export_responses_with_test_client(tmp_path):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    v_path = voices_dir / "demo.wav"
    sf.write(str(v_path), np.zeros(2400, dtype=np.float32), 24000)

    zip_path = tmp_path / "saved_voices.zip"
    app_module.create_voices_zip(zip_path, voices_dir=voices_dir)

    web_app = Starlette(
        routes=[
            Route("/export-voice", lambda req: app_module.audio_file_response(v_path, "demo.wav")),
            Route(
                "/export-all",
                lambda req: app_module.FileResponse(
                    zip_path,
                    media_type="application/zip",
                    filename="saved_voices.zip",
                    content_disposition_type="attachment",
                ),
            ),
        ]
    )
    with TestClient(web_app) as client:
        res_voice = client.get("/export-voice")
        assert res_voice.status_code == 200
        assert 'attachment; filename="demo.wav"' == res_voice.headers["content-disposition"]

        res_zip = client.get("/export-all")
        assert res_zip.status_code == 200
        assert 'attachment; filename="saved_voices.zip"' == res_zip.headers["content-disposition"]
        assert res_zip.headers["content-type"] == "application/zip"


def test_voice_metadata_save_and_load(tmp_path):
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    meta = app_module._load_voice_metadata("custom_voice", voices_dir=voices_dir)
    assert meta == {}

    app_module._save_voice_metadata(
        "custom_voice",
        {"transcript": "Hello world", "engine": "qwen"},
        voices_dir=voices_dir,
    )
    loaded = app_module._load_voice_metadata("custom_voice", voices_dir=voices_dir)
    assert loaded["transcript"] == "Hello world"
    assert loaded["engine"] == "qwen"


def test_rename_voice_profile(tmp_path):
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    wav_path = voices_dir / "old_voice.wav"
    wav_path.write_bytes(b"dummy wav data")
    app_module._save_voice_metadata(
        "old_voice",
        {"transcript": "Sample transcript"},
        voices_dir=voices_dir,
    )

    result_name = app_module._rename_voice_profile("old_voice", "new_voice", voices_dir=voices_dir)
    assert result_name == "new_voice"
    assert not (voices_dir / "old_voice.wav").exists()
    assert not (voices_dir / "old_voice.json").exists()
    assert (voices_dir / "new_voice.wav").exists()
    assert (voices_dir / "new_voice.json").exists()

    meta = app_module._load_voice_metadata("new_voice", voices_dir=voices_dir)
    assert meta["transcript"] == "Sample transcript"


def test_rename_voice_profile_validation(tmp_path):
    import pytest

    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    (voices_dir / "v1.wav").write_bytes(b"data")
    (voices_dir / "v2.wav").write_bytes(b"data")

    with pytest.raises(FileExistsError, match="already exists"):
        app_module._rename_voice_profile("v1", "v2", voices_dir=voices_dir)

    with pytest.raises(FileNotFoundError, match="not found"):
        app_module._rename_voice_profile("nonexistent", "v3", voices_dir=voices_dir)

    with pytest.raises(ValueError, match="Invalid voice name"):
        app_module._rename_voice_profile("v1", "???", voices_dir=voices_dir)


def test_script_presets_defined():
    assert len(app_module.SCRIPT_PRESETS) >= 6
    assert "custom" in app_module.SCRIPT_PRESETS
    assert "default" in app_module.SCRIPT_PRESETS
    assert "narration" in app_module.SCRIPT_PRESETS
    for key in app_module.SCRIPT_PRESETS:
        if key != "custom":
            assert key in app_module.SCRIPT_PRESET_TEXTS
            assert len(app_module.SCRIPT_PRESET_TEXTS[key]) > 20


def test_ui_contains_new_features():
    rendered = str(app_ui)
    assert "synthesis_speed" in rendered
    assert "script_preset" in rendered
    assert "btn_unload_models" in rendered
    assert "Free RAM" in rendered
    assert "mic-device-select" in rendered
    assert "record-take-preview" in rendered
    assert "session_history_ui" in rendered
    assert "ab_comparison_ui" in rendered


def test_resolve_reference_transcript_uses_sidecar_metadata(tmp_path):
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    sample = voices_dir / "karan.wav"
    sf.write(str(sample), np.zeros(2400, dtype=np.float32), 24000)
    app_module._save_voice_metadata(
        "karan",
        {"transcript": "Sidecar cached transcript"},
        voices_dir=voices_dir,
    )

    transcript, status, should_transcribe = app_module.resolve_reference_transcript(
        app_module.get_reference_id(sample),
        cache={},
        pending=set(),
        voice_name="karan",
        voices_dir=voices_dir,
    )
    assert transcript == "Sidecar cached transcript"
    assert status == "ready"
    assert should_transcribe is False


def test_record_user_transcript_edit_updates_sidecar(tmp_path):
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    sample = voices_dir / "actor.wav"
    sf.write(str(sample), np.zeros(2400, dtype=np.float32), 24000)

    updated_cache = app_module.record_user_transcript_edit(
        "actor_ref_id",
        "Edited manual text",
        cache={},
        voice_name="actor",
        voices_dir=voices_dir,
    )
    assert updated_cache["actor_ref_id"] == "Edited manual text"
    meta = app_module._load_voice_metadata("actor", voices_dir=voices_dir)
    assert meta["transcript"] == "Edited manual text"


def test_background_transcript_does_not_overwrite_another_voice(tmp_path):
    app_module._save_voice_metadata("bob", {"transcript": "Bob's words"}, tmp_path)
    app_module.apply_transcription_result(
        "alice_ref",
        "Alice's words",
        None,
        "bob_ref",
        {},
        {"alice_ref"},
        voice_name="bob",
        voices_dir=tmp_path,
    )
    assert app_module._load_voice_metadata("bob", tmp_path)["transcript"] == "Bob's words"


def test_replaced_voice_does_not_reuse_sidecar_transcript(tmp_path):
    sample = tmp_path / "alice.wav"
    sample.write_bytes(b"first recording")
    app_module.record_user_transcript_edit(
        app_module.get_reference_id(sample),
        "Old words",
        {},
        "alice",
        tmp_path,
    )
    sample.write_bytes(b"a different recording")
    text, status, should_run = app_module.resolve_reference_transcript(
        app_module.get_reference_id(sample),
        {},
        set(),
        "alice",
        tmp_path,
    )
    assert (text, status, should_run) == ("", "transcribing", True)


def test_invalid_metadata_does_not_break_voice_selection(tmp_path):
    (tmp_path / "alice.json").write_text('["wrong shape"]')
    assert app_module._load_voice_metadata("alice", tmp_path) == {}


def test_importing_replacement_voice_clears_old_transcript(tmp_path):
    voices = tmp_path / "voices"
    voices.mkdir()
    app_module._save_voice_metadata("alice", {"transcript": "Old words"}, voices)
    source = tmp_path / "source.wav"
    sf.write(source, np.ones(24000, dtype=np.float32) * 0.1, 24000)
    app_module.import_voice_file(source, "alice.wav", voices)
    assert not app_module._load_voice_metadata("alice", voices).get("transcript")


def test_only_saved_audio_uses_voice_metadata(tmp_path, monkeypatch):
    voices = tmp_path / "voices"
    voices.mkdir()
    monkeypatch.setattr(app_module, "VOICE_SAMPLES_DIR", voices)
    saved = voices / "alice.wav"
    saved.write_bytes(b"wav")
    upload = tmp_path / "upload"
    upload.write_bytes(b"audio")
    resolve = getattr(app_module, "saved_reference_name", lambda ref: Path(ref[1]).stem)
    assert resolve((str(saved), "alice.wav")) == "alice"
    assert resolve((str(upload), "alice.wav")) is None


def test_estimate_generation_seconds_single_take():
    low, high = app_module.estimate_generation_seconds(10.0, "qwen", "high", 1)
    assert low == high == pytest.approx(15.0)


def test_estimate_generation_seconds_more_takes_widens_range():
    low, high = app_module.estimate_generation_seconds(10.0, "qwen", "high", 3)
    assert low == pytest.approx(16.5)
    assert high == pytest.approx(49.5)


def test_format_generation_estimate():
    assert app_module.format_generation_estimate(15.0, 15.0) == "about 15s to create"
    assert app_module.format_generation_estimate(16.5, 49.5) == "about 15s–50s to create"
    assert app_module.format_generation_estimate(1.0, 1.0) == "about 5s to create"
    assert app_module.format_generation_estimate(150.0, 400.0) == "about 2 min–7 min to create"


def test_reference_speech_used_seconds(tmp_path):
    sr = 24000
    t = np.arange(sr * 20) / sr
    long_path = tmp_path / "long.wav"
    sf.write(str(long_path), (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32), sr)
    used, truncated = app_module.reference_speech_used_seconds(long_path)
    assert truncated is True
    assert used <= app_module.MAX_REFERENCE_SECONDS

    short_path = tmp_path / "short.wav"
    sf.write(str(short_path), (0.3 * np.sin(2 * np.pi * 200 * t[: sr * 4])).astype(np.float32), sr)
    assert app_module.reference_speech_used_seconds(short_path)[1] is False


def test_ui_includes_pause_button_and_takes_help():
    rendered = str(app_module.app_ui)
    assert "Insert pause" in rendered
    assert "takes_per_line" in rendered
    assert "More takes are slower but catch skipped words." in rendered
