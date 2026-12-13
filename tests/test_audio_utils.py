import tempfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from scipy.ndimage import maximum_filter1d

from src.audio_utils import (
    analyze_reference_audio,
    apply_fades,
    enhance_audio,
    high_pass_filter,
    join_with_room_tone,
    load_audio,
    normalize_audio,
    prepare_reference_audio,
    reduce_background_noise,
    resample_audio,
    save_audio,
    slice_audio,
    time_stretch,
    trim_silence,
)


def test_normalize_audio():
    audio = np.array([0.1, -0.2, 0.5, -0.8], dtype=np.float32)
    normalized = normalize_audio(audio)
    assert isinstance(normalized, np.ndarray)
    assert np.max(np.abs(normalized)) <= 1.0


def test_normalize_empty_audio():
    empty = np.array([], dtype=np.float32)
    res = normalize_audio(empty)
    assert len(res) == 0


def test_resample_audio():
    orig_sr = 16000
    target_sr = 24000
    audio_tensor = torch.randn(1, 16000)
    resampled = resample_audio(audio_tensor, orig_sr, target_sr)
    assert resampled.shape[1] == 24000
    assert resampled.shape[0] == 1


def test_save_and_load_audio():
    with tempfile.TemporaryDirectory() as tmpdir:
        file_path = Path(tmpdir) / "test.wav"
        sr = 24000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        tone = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

        saved_path = save_audio(file_path, tone, sample_rate=sr)
        assert saved_path.exists()

        loaded_tensor, loaded_sr = load_audio(saved_path, target_sr=sr, max_duration_seconds=30.0)
        assert loaded_sr == sr
        assert loaded_tensor.shape[0] == 1
        assert loaded_tensor.shape[1] == sr


def test_load_audio_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_audio("non_existent_audio_file.wav")


def _make_tone(sr: int = 24000, seconds: float = 1.0, freq: float = 440.0) -> np.ndarray:
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_save_audio_mp3():
    with tempfile.TemporaryDirectory() as tmpdir:
        file_path = Path(tmpdir) / "test.mp3"
        sr = 24000
        saved_path = save_audio(file_path, _make_tone(sr), sample_rate=sr)
        assert saved_path.exists()
        assert saved_path.stat().st_size > 0

        loaded_tensor, loaded_sr = load_audio(saved_path, target_sr=sr)
        assert loaded_sr == sr
        assert loaded_tensor.shape[1] > 0


def test_save_audio_format_override():
    with tempfile.TemporaryDirectory() as tmpdir:
        file_path = Path(tmpdir) / "test.bin"
        saved_path = save_audio(file_path, _make_tone(), sample_rate=24000, output_format="mp3")
        assert saved_path.exists()


def test_save_audio_unsupported_format():
    with (
        tempfile.TemporaryDirectory() as tmpdir,
        pytest.raises(ValueError, match="Unsupported output format"),
    ):
        save_audio(Path(tmpdir) / "test.xyz", _make_tone(), sample_rate=24000)


def test_normalize_audio_respects_peak_ceiling():
    audio = np.array([0.9, -0.95, 1.0, -1.0], dtype=np.float32)
    normalized = normalize_audio(audio, target_level_db=-6.0, peak_ceiling_db=-1.0)
    assert np.max(np.abs(normalized)) <= 10.0 ** (-1.0 / 20.0) + 1e-6


def test_high_pass_filter_removes_dc_offset():
    sr = 24000
    audio = _make_tone(sr) + 0.3
    filtered = high_pass_filter(audio, sr)
    assert abs(np.mean(filtered)) < 0.01


def test_trim_silence_removes_edges():
    sr = 24000
    silence = np.zeros(sr, dtype=np.float32)
    tone = _make_tone(sr)
    padded = np.concatenate([silence, tone, silence])
    trimmed = trim_silence(padded, sr)
    assert len(trimmed) < len(padded)
    assert len(trimmed) >= len(tone)


def test_trim_silence_all_quiet_returns_input():
    sr = 24000
    silence = np.zeros(sr, dtype=np.float32)
    assert len(trim_silence(silence, sr)) == len(silence)


def test_apply_fades_zeroes_endpoints():
    sr = 24000
    audio = np.ones(sr, dtype=np.float32)
    faded = apply_fades(audio, sr)
    assert faded[0] == 0.0
    assert faded[-1] == 0.0
    assert faded[sr // 2] == 1.0


def test_prepare_reference_shortens_long_pauses():
    sr = 24000
    tone = _make_tone(sr)
    audio = np.concatenate([np.zeros(sr), tone, np.zeros(2 * sr), tone, np.zeros(sr)])
    prepared = prepare_reference_audio(audio, sr, tail_silence_seconds=0.0)
    assert len(prepared) < 3 * sr


def test_prepare_reference_cuts_at_pause_and_ends_silent():
    sr = 24000
    speech = np.concatenate([_make_tone(sr), np.zeros(sr // 5, dtype=np.float32)] * 10)
    prepared = prepare_reference_audio(
        speech, sr, max_duration_seconds=6.0, tail_silence_seconds=0.3
    )
    assert len(prepared) <= int(6.3 * sr)
    tail_start = len(prepared) - int(0.35 * sr)
    assert np.max(np.abs(prepared[tail_start:])) < 1e-3


def test_join_with_room_tone_keeps_background_noise_in_pauses():
    sr = 24000
    rng = np.random.default_rng(1)
    noise = (0.003 * rng.standard_normal(sr)).astype(np.float32)
    piece = np.concatenate(
        [noise[: sr // 4], _make_tone(sr, 0.5) + noise[: sr // 2], noise[: sr // 4]]
    )
    joined = join_with_room_tone([(piece, 0.0), (piece, 0.4)], sr)
    assert len(joined) == 2 * len(piece) + int(0.4 * sr)
    pause = joined[len(piece) : len(piece) + int(0.4 * sr)]
    pause_rms = np.sqrt(np.mean(pause**2))
    assert 0.5 * 0.003 < pause_rms < 2.0 * 0.003


def test_room_tone_does_not_repeat_quiet_sibilants_in_pauses():
    sr = 24000
    rng = np.random.default_rng(5)
    # A low hum with a few quiet "s" sounds among the quietest 15% of frames.
    t = np.arange(sr) / sr
    quiet = 0.003 * np.sin(2 * np.pi * 130 * t)
    quiet += 0.00003 * rng.standard_normal(sr)
    quiet[: sr // 5] += 0.001 * rng.standard_normal(sr // 5)
    piece = np.concatenate([_make_tone(sr, 5.4), quiet]).astype(np.float32)
    joined = join_with_room_tone([(piece, 0.0), (piece, 0.4)], sr)
    pause = joined[len(piece) : len(piece) + int(0.4 * sr)]

    # First differences emphasize hiss. The gap should resemble the steady
    # part of the background, even when a consonant is near the noise floor.
    steady = quiet[sr // 2 :]
    assert np.std(np.diff(pause)) < 2 * np.std(np.diff(steady))
    assert np.std(pause) > 0.5 * np.std(steady)
    np.testing.assert_array_equal(joined[: len(piece) - int(0.03 * sr)], piece[: -int(0.03 * sr)])


def test_join_with_room_tone_uses_silence_for_clean_audio():
    sr = 24000
    joined = join_with_room_tone([(_make_tone(sr, 0.2), 0.0), (_make_tone(sr, 0.2), 0.3)], sr)
    assert np.all(joined[int(0.2 * sr) : int(0.5 * sr)] == 0)


def test_reduce_background_noise_lowers_pauses_and_keeps_speech():
    sr = 24000
    rng = np.random.default_rng(2)
    noise = (0.003 * rng.standard_normal(3 * sr)).astype(np.float32)
    audio = noise.copy()
    audio[sr : 2 * sr] += _make_tone(sr)
    reduced = reduce_background_noise(audio, sr)
    pause_ratio = np.sqrt(np.mean(reduced[: sr // 2] ** 2)) / np.sqrt(
        np.mean(audio[: sr // 2] ** 2)
    )
    speech_ratio = np.sqrt(np.mean(reduced[sr + sr // 4 : 2 * sr - sr // 4] ** 2)) / np.sqrt(
        np.mean(audio[sr + sr // 4 : 2 * sr - sr // 4] ** 2)
    )
    assert pause_ratio < 0.25
    assert speech_ratio > 0.99


def test_enhance_audio_pipeline():
    sr = 24000
    audio = np.concatenate(
        [np.zeros(sr // 2, dtype=np.float32), _make_tone(sr), np.zeros(sr // 2, dtype=np.float32)]
    )
    enhanced = enhance_audio(audio, sr)
    assert enhanced.dtype == np.float32
    assert len(enhanced) > 0
    assert np.max(np.abs(enhanced)) <= 1.0


def test_enhance_audio_empty():
    enhanced = enhance_audio(np.array([], dtype=np.float32), 24000)
    assert len(enhanced) == 0


def test_analyze_reference_audio_good_sample(tmp_path):
    sr = 24000
    path = tmp_path / "good.wav"
    tone = 0.3 * np.sin(2 * np.pi * 200 * np.linspace(0, 6.0, sr * 6, endpoint=False))
    sf.write(str(path), tone.astype(np.float32), sr)

    report = analyze_reference_audio(path)
    assert report["duration_seconds"] == pytest.approx(6.0)
    assert report["sample_rate"] == sr
    assert report["warnings"] == []


def test_analyze_reference_audio_short_sample(tmp_path):
    sr = 24000
    path = tmp_path / "short.wav"
    sf.write(str(path), _make_tone(sr, seconds=1.0), sr)

    report = analyze_reference_audio(path)
    assert any("shorter than 3 seconds" in w for w in report["warnings"])


def test_analyze_reference_audio_clipped_sample(tmp_path):
    sr = 24000
    path = tmp_path / "clipped.wav"
    tone = np.clip(3.0 * _make_tone(sr, seconds=6.0), -1.0, 1.0)
    sf.write(str(path), tone, sr)

    report = analyze_reference_audio(path)
    assert report["clipping_ratio"] > 0.001
    assert any("clipped" in w for w in report["warnings"])


def test_analyze_reference_audio_silent_sample(tmp_path):
    sr = 24000
    path = tmp_path / "silent.wav"
    tone = np.concatenate([_make_tone(sr, seconds=2.0), np.zeros(sr * 4, dtype=np.float32)])
    sf.write(str(path), tone, sr)

    report = analyze_reference_audio(path)
    assert report["silence_ratio"] > 0.4
    assert any("long silences" in w for w in report["warnings"])


def test_analyze_reference_audio_missing_file():
    with pytest.raises(FileNotFoundError):
        analyze_reference_audio("does_not_exist.wav")


def test_slice_audio_valid(tmp_path):
    sr = 24000
    source = tmp_path / "source.wav"
    out = tmp_path / "sliced.wav"
    t = np.linspace(0, 5.0, sr * 5, endpoint=False)
    tone = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    sf.write(str(source), tone, sr)

    sliced, out_sr = slice_audio(source, 1.0, 3.0, out)
    assert out_sr == sr
    assert len(sliced) == sr * 2
    assert out.exists()

    info = sf.info(str(out))
    assert info.frames == pytest.approx(sr * 2.0, abs=100)


def test_slice_audio_invalid_range(tmp_path):
    sr = 24000
    source = tmp_path / "source.wav"
    out = tmp_path / "sliced.wav"
    tone = (0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, 2.0, sr * 2, endpoint=False))).astype(
        np.float32
    )
    sf.write(str(source), tone, sr)

    with pytest.raises(ValueError):
        slice_audio(source, 3.0, 1.0, out)
    assert not out.exists()


def test_slice_audio_rejects_start_past_end_of_recording(tmp_path):
    source = tmp_path / "short.wav"
    sf.write(source, np.ones(24000, dtype=np.float32), 24000)
    with pytest.raises(ValueError):
        slice_audio(source, 2.0, 3.0)


def test_slice_audio_clamped_end(tmp_path):
    sr = 24000
    source = tmp_path / "source.wav"
    out = tmp_path / "sliced.wav"
    tone = (0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, 2.0, sr * 2, endpoint=False))).astype(
        np.float32
    )
    sf.write(str(source), tone, sr)

    sliced, out_sr = slice_audio(source, 1.0, 10.0, out)
    assert out_sr == sr
    assert len(sliced) == sr * 1
    info = sf.info(str(out))
    assert info.frames == pytest.approx(sr * 1.0, abs=100)


def test_slice_audio_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        slice_audio(tmp_path / "missing.wav", 0.0, 1.0)


@pytest.mark.parametrize("rate", [0.8, 1.25])
def test_time_stretch_changes_duration_keeps_pitch_and_waveform(rate):
    sr = 24000
    tone = _make_tone(sr, 1.0, 220.0)
    stretched = time_stretch(tone, sr, rate)
    assert len(stretched) == round(sr / rate)
    spectrum = np.abs(np.fft.rfft(stretched))
    assert np.argmax(spectrum) * sr / len(stretched) == pytest.approx(220, abs=2)
    # WSOLA aligns frames, so the sine stays continuous; no phasey jumps.
    max_slope = 0.5 * 2 * np.pi * 220 / sr
    interior = stretched[sr // 20 : -sr // 20]
    assert np.max(np.abs(np.diff(interior))) < 1.2 * max_slope


def test_time_stretch_rate_one_is_identity():
    tone = _make_tone(24000, 0.2)
    np.testing.assert_array_equal(time_stretch(tone, 24000, 1.0), tone)


def test_prepare_reference_crossfades_shortened_pauses():
    sr = 24000
    hum = 0.003 * np.sin(2 * np.pi * 60 * np.arange(3 * sr) / sr).astype(np.float32)
    tone = _make_tone(sr, 1.0, 100.0)
    audio = np.concatenate([tone, hum[: int(1.37 * sr)], tone, hum[: int(1.61 * sr)], tone])
    prepared = prepare_reference_audio(audio, sr, tail_silence_seconds=0.0)
    assert len(prepared) < len(audio) - 2 * sr
    quiet = maximum_filter1d(np.abs(prepared), size=int(0.02 * sr)) < 0.01
    jumps = np.abs(np.diff(prepared))[quiet[1:] & quiet[:-1]]
    # A hard splice of the hum jumps by up to 0.006; its own slope is under 1e-4.
    assert np.max(jumps) < 1e-3


def test_enhance_audio_keeps_breath_level_sounds():
    sr = 24000
    rng = np.random.default_rng(3)
    breath = (0.01 * rng.standard_normal(sr)).astype(np.float32)
    audio = np.concatenate([_make_tone(sr), breath, _make_tone(sr)])
    enhanced = enhance_audio(audio, sr)

    def ratio(signal):
        mid = signal[len(signal) // 2 - sr // 4 : len(signal) // 2 + sr // 4]
        return np.sqrt(np.mean(mid**2)) / np.sqrt(np.mean(signal[: sr // 2] ** 2))

    # The pause between words loses no more than about 7 dB.
    assert ratio(enhanced) / ratio(audio) > 10 ** (-8 / 20)


def test_prepare_reference_reports_truncation():
    sr = 24000
    short = _make_tone(sr, 3.0)
    long = _make_tone(sr, 20.0)
    assert prepare_reference_audio(short, sr, return_truncated=True)[1] is False
    assert prepare_reference_audio(long, sr, return_truncated=True)[1] is True
