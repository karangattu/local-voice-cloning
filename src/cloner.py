import functools
import hashlib
import importlib.util
import json
import os
import re
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import soundfile as sf

from src.audio_utils import (
    enhance_audio,
    join_with_room_tone,
    load_audio,
    normalize_audio,
    prepare_reference_audio,
    time_stretch,
    trim_silence,
)
from src.qwen_batch import GenerationBatcher, generate_icl_batch, supports_batched_icl
from src.text_normalize import normalize_english_text, should_normalize

MAX_REFERENCE_SECONDS = 12.0
MAX_SOURCE_SECONDS = 120.0
LINE_BREAK_PAUSE_SECONDS = 0.4
CLAUSE_PAUSE_SECONDS = 0.2
TRAILING_OFF_PAUSE_SECONDS = 0.6
# mlx-audio forces at least 1.5 in voice-cloning mode. In listening tests 1.2 gave
# more natural pitch movement with no extra word errors or looping.
QWEN_REPETITION_PENALTY = 1.2
MAX_CANDIDATES = 5
DEFAULT_ENGINE = "zonos3"
ENGINES = {
    "zonos3": "ZONOS3-Mini",
    "reverb": "Reverb-TTS",
    "qwen": "Qwen3-TTS 1.7B",
    "omnivoice": "OmniVoice",
    "chatterbox": "Chatterbox",
}
ENGINE_NAME = ENGINES[DEFAULT_ENGINE]
ZONOS3_MODEL_ID = "mlx-community/ZONOS3-Mini"
REVERB_MODEL_ID = "nativ-community/Reverb-TTS"
REVERB_LANGUAGE_CODES = {
    "English": "en",
    "German": "de",
    "French": "fr",
    "Spanish": "es",
    "Italian": "it",
    "Polish": "pl",
    "Portuguese": "pt",
}
REVERB_LANGUAGES = ("auto", *REVERB_LANGUAGE_CODES.keys())
_REVERB_LANGUAGE_LOOKUP = {
    **{name.lower(): code for name, code in REVERB_LANGUAGE_CODES.items()},
    **{code: code for code in REVERB_LANGUAGE_CODES.values()},
}
OMNIVOICE_MODEL_ID = "mlx-community/OmniVoice-bfloat16"
CHATTERBOX_MODEL_IDS = {
    "high": "mlx-community/chatterbox-fp16",
    "fast": "mlx-community/chatterbox-turbo-fp16",
}
CHATTERBOX_LANGUAGES = ("auto", "English")
ENGINES_WITHOUT_TRANSCRIPT = frozenset({"zonos3", "chatterbox"})
NATIVE_SPEED_ENGINES = frozenset({"zonos3", "reverb"})
DEFAULT_SAMPLE_RATES = {
    "zonos3": 44100,
    "reverb": 24000,
    "qwen": 24000,
    "omnivoice": 24000,
    "chatterbox": 24000,
}
ASR_MODEL_ID = "mlx-community/whisper-large-v3-turbo-asr-fp16"
MODEL_VARIANTS = {
    "high": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16",
    "fast": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit",
}
SUPPORTED_LANGUAGES = (
    "auto",
    "Chinese",
    "English",
    "French",
    "German",
    "Italian",
    "Japanese",
    "Korean",
    "Portuguese",
    "Russian",
    "Spanish",
)
ProgressCallback = Callable[[str], None]
REFERENCE_CACHE_SIZE = 4


def _env_number(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


# Batched Qwen generation: takes of one line, and lines from concurrent requests
# that share a reference voice and language, run as one batched MLX pass.
# VOICE_BATCHING=0 restores one-at-a-time generation.
BATCHING_ENABLED = os.environ.get("VOICE_BATCHING", "1").strip() not in ("0", "false", "no")
MAX_BATCH_SIZE = max(1, int(_env_number("VOICE_MAX_BATCH_SIZE", 8)))
BATCH_WINDOW_SECONDS = max(0.0, _env_number("VOICE_BATCH_WINDOW_MS", 50) / 1000)


def sidecar_transcript(reference_audio_path: str | Path) -> str:
    """Transcript stored in a JSON sidecar next to a reference clip, if any.

    The sidecar shares the clip's stem and adds .json, e.g. voice_samples/karan.wav
    -> voice_samples/karan.json containing {"transcript": "...", "reference_id": "..."}.
    """
    sidecar_path = Path(reference_audio_path).with_suffix(".json")
    if not sidecar_path.is_file():
        return ""
    try:
        metadata = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    transcript = metadata.get("transcript", "") if isinstance(metadata, dict) else ""
    if not isinstance(transcript, str):
        return ""
    return transcript.strip()


def reference_content_hash(reference_audio_path: str | Path) -> str:
    """SHA-256 of a reference clip's bytes; keys the canonical-reference cache."""
    path = Path(reference_audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {reference_audio_path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def transcribe_backend_available() -> bool:
    """Whether the Whisper transcription backend (mlx-audio) can be imported."""
    try:
        return importlib.util.find_spec("mlx_audio.stt") is not None
    except (ImportError, ValueError):
        return False


def _load_model(loader: Callable[[str], Any], model_id: str) -> Any:
    """Load a checkpoint, turning bare download OSErrors into an actionable message."""
    try:
        return loader(model_id)
    except OSError as exc:
        raise RuntimeError(
            f"model download failed for {model_id}; "
            f"check network/HF access and rerun warmup (original error: {exc})"
        ) from exc


def _load_tts_model(model_id: str):
    from mlx_audio.tts.utils import load_model

    return load_model(model_id)


def resolve_reverb_language(language: str) -> str:
    """Map a Reverb-TTS language name or ISO code to the code mlx-audio expects."""
    cleaned = language.strip()
    if not cleaned or cleaned.lower() == "auto":
        return "None"
    code = _REVERB_LANGUAGE_LOOKUP.get(cleaned.lower())
    if code is None:
        supported = ", ".join(REVERB_LANGUAGES)
        raise ValueError(
            f"Unsupported Reverb-TTS language '{language}'. Choose one of: {supported}."
        )
    return code


def validate_engine(engine: str) -> None:
    if engine not in ENGINES:
        choices = ", ".join(ENGINES)
        raise ValueError(f"Unknown engine '{engine}'. Choose one of: {choices}.")


def _load_icl_reference(path: str | Path, sample_rate: int):
    """Reference clip as an MLX array for Qwen's voice-cloning path.

    MLX needs its native runtime, so import it only here. Unit tests replace
    this function, because Linux CI has no MLX runtime."""
    from mlx_audio.utils import load_audio

    return load_audio(str(path), sample_rate=sample_rate)


def _load_stt_model(model_id: str):
    from mlx_audio.stt.utils import load_model

    model = load_model(model_id)
    # Transformers skips this cleanup for Whisper's BPE tokenizer and logs a
    # warning on each load. Turn it off to get the same text without the warning.
    tokenizer = getattr(getattr(model, "_processor", None), "tokenizer", None)
    if tokenizer is not None:
        tokenizer.clean_up_tokenization_spaces = False
    return model


@dataclass
class SynthesisResult:
    audio: np.ndarray
    sample_rate: int
    duration_seconds: float
    matched_voice: str


_SENTENCE_END = (".", "!", "?", ",", ";", ":", "…", "。", "！", "？")
PAUSE_TAG_PATTERN = re.compile(r"\[(?:pause(?:\s*([\d.]+)\s*s?)?|break)\]", re.IGNORECASE)


def prepare_gen_text(text: str) -> str:
    text = text.strip()
    if text and not text.endswith(_SENTENCE_END):
        text += "."
    return text


def _line_end_pause(segment: str) -> float:
    """Pause after a line, by its last punctuation: short after a clause, long
    after a trailing-off ellipsis, and a sentence pause otherwise."""
    if segment.endswith(("…", "...")):
        return TRAILING_OFF_PAUSE_SECONDS
    if segment.endswith((",", ";", ":", "—", "–", "-")):
        return CLAUSE_PAUSE_SECONDS
    return LINE_BREAK_PAUSE_SECONDS


def _script_segments(text: str) -> list[tuple[str, float]]:
    segments: list[tuple[str, float]] = []
    pending_pause = 0.0
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    for index, line in enumerate(normalized.split("\n")):
        if index:
            # The first line break after a line takes its pause from that line's
            # punctuation; each extra blank line adds a full sentence pause.
            if pending_pause == 0.0 and segments:
                pending_pause = _line_end_pause(segments[-1][0])
            else:
                pending_pause += LINE_BREAK_PAUSE_SECONDS
        matches = list(PAUSE_TAG_PATTERN.finditer(line))
        if not matches:
            prepared = prepare_gen_text(line)
            if prepared:
                segments.append((prepared, pending_pause if segments else 0.0))
                pending_pause = 0.0
            continue

        last_pos = 0
        for match in matches:
            chunk = line[last_pos : match.start()]
            prepared = prepare_gen_text(chunk)
            if prepared:
                segments.append((prepared, pending_pause if segments else 0.0))
                pending_pause = 0.0
            sec_str = match.group(1)
            tag_pause = float(sec_str) if sec_str else LINE_BREAK_PAUSE_SECONDS
            pending_pause = max(pending_pause, tag_pause)
            last_pos = match.end()

        tail = line[last_pos:]
        prepared_tail = prepare_gen_text(tail)
        if prepared_tail:
            segments.append((prepared_tail, pending_pause if segments else 0.0))
            pending_pause = 0.0
    return segments


_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def spoken_tokens(text: str, normalize: bool = False) -> list[str]:
    """Words to compare a script with a transcript. Chinese, Japanese and
    Korean have no spaces between words, so they compare per character."""
    if normalize:
        text = normalize_english_text(text)
    text = text.lower().replace("'", "").replace("’", "")
    if _CJK.search(text):
        return [char for char in text if char.isalnum()]
    return re.findall(r"\w+", text)


def word_error_rate(expected: list[str], heard: list[str]) -> float:
    """Word-level edit distance divided by the expected word count."""
    distances = list(range(len(heard) + 1))
    for i, word in enumerate(expected, 1):
        previous, distances[0] = distances[0], i
        for j, other in enumerate(heard, 1):
            previous, distances[j] = (
                distances[j],
                min(distances[j] + 1, distances[j - 1] + 1, previous + (word != other)),
            )
    return distances[-1] / max(1, len(expected))


def transcript_outlasts_clip(transcript: str, clip_transcript: str) -> bool:
    """Whether a transcript has clearly more words than the clip contains."""
    return len(spoken_tokens(transcript)) > 1.2 * len(spoken_tokens(clip_transcript)) + 2


def seed_generators(seed: int) -> None:
    """Seed every sampler the engines draw from (NumPy, MLX, PyTorch)."""
    np.random.seed(seed)
    try:
        import mlx.core as mx

        mx.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def model_id_for_quality(quality: str) -> str:
    try:
        return MODEL_VARIANTS[quality]
    except KeyError as exc:
        choices = ", ".join(sorted(MODEL_VARIANTS))
        raise ValueError(f"Unknown quality '{quality}'. Choose one of: {choices}.") from exc


def detect_device() -> str:
    """MLX uses Apple Silicon's unified-memory GPU backend."""
    return "mlx"


@dataclass(eq=False)
class _CachedReference:
    audio: np.ndarray
    sample_rate: int
    transcript: str | None = None
    asr_transcript: str | None = None
    truncated: bool = False


class _ReferenceCache:
    """Small LRU of canonicalized references keyed by content hash."""

    def __init__(self, maxsize: int = REFERENCE_CACHE_SIZE) -> None:
        self.maxsize = maxsize
        self._entries: OrderedDict[str, _CachedReference] = OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: str, sample_rate: int) -> _CachedReference | None:
        entry = self._entries.get(key)
        if entry is None or entry.sample_rate != sample_rate:
            return None
        self._entries.move_to_end(key)
        return entry

    def put(
        self, key: str, sample_rate: int, audio: np.ndarray, truncated: bool = False
    ) -> _CachedReference:
        entry = _CachedReference(audio=audio, sample_rate=sample_rate, truncated=truncated)
        self._entries[key] = entry
        self._entries.move_to_end(key)
        while len(self._entries) > self.maxsize:
            self._entries.popitem(last=False)
        return entry

    def set_transcript(self, key: str, transcript: str) -> None:
        entry = self._entries.get(key)
        if entry is not None and transcript:
            entry.transcript = transcript
            self._entries.move_to_end(key)


def _counts_in_flight(method):
    """Count calls in progress, for queue_stats()."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._counter_lock:
            self._requests_in_flight += 1
        try:
            return method(self, *args, **kwargs)
        finally:
            with self._counter_lock:
                self._requests_in_flight -= 1

    return wrapper


class LocalVoiceCloner:
    def __init__(
        self,
        quality: str = "high",
        sample_rate: int | None = None,
        tts_loader: Callable[[str], Any] | None = None,
        stt_loader: Callable[[str], Any] | None = None,
        engine: str = DEFAULT_ENGINE,
    ) -> None:
        validate_engine(engine)
        qwen_model_id = model_id_for_quality(quality)
        self.engine = engine
        self.quality = quality
        if engine == "zonos3":
            self.model_id = ZONOS3_MODEL_ID
        elif engine == "reverb":
            self.model_id = REVERB_MODEL_ID
        elif engine == "omnivoice":
            self.model_id = OMNIVOICE_MODEL_ID
        elif engine == "chatterbox":
            self.model_id = CHATTERBOX_MODEL_IDS[quality]
        else:
            self.model_id = qwen_model_id
        self.sample_rate = DEFAULT_SAMPLE_RATES[engine] if sample_rate is None else sample_rate
        self.device = detect_device()
        self.engine_name = ENGINES[engine]
        self._tts_loader = tts_loader or _load_tts_model
        self._stt_loader = stt_loader or _load_stt_model
        self._tts_model: Any | None = None
        self._stt_model: Any | None = None
        self._model_lock = threading.Lock()
        # One lock per loaded model: MLX inference never runs twice at once on
        # the same weights, even when requests arrive in parallel.
        self._tts_lock = threading.Lock()
        self._stt_lock = threading.Lock()
        self._reference_cache = _ReferenceCache()
        self._batcher: GenerationBatcher | None = None
        self._batcher_lock = threading.Lock()
        self._requests_in_flight = 0
        self._counter_lock = threading.Lock()

    @property
    def model_loaded(self) -> bool:
        return self._tts_model is not None

    def _ensure_tts_model(self):
        if self._tts_model is None:
            with self._model_lock:
                if self._tts_model is None:
                    self._tts_model = _load_model(self._tts_loader, self.model_id)
                    rate = (
                        getattr(self._tts_model, "sample_rate", None)
                        or getattr(self._tts_model, "sampling_rate", None)
                        or getattr(self._tts_model, "sr", None)
                    )
                    if rate is not None:
                        self.sample_rate = int(rate)
        return self._tts_model

    def _ensure_stt_model(self):
        if self._stt_model is None:
            with self._model_lock:
                if self._stt_model is None:
                    self._stt_model = _load_model(self._stt_loader, ASR_MODEL_ID)
        return self._stt_model

    def warmup(self, include_transcriber: bool = False) -> dict[str, float]:
        """Fetch and load models outside a synthesis request.

        Returns the load time in seconds per stage. Model-download failures raise
        RuntimeError with an actionable message instead of a bare OSError.
        """
        timings: dict[str, float] = {}
        started = time.perf_counter()
        self._ensure_tts_model()
        timings["tts"] = time.perf_counter() - started
        if include_transcriber:
            started = time.perf_counter()
            self._ensure_stt_model()
            timings["transcribe"] = time.perf_counter() - started
        return timings

    def _transcribe_canonical(self, canonical_ref_path: Path | str) -> str:
        stt_model = self._ensure_stt_model()
        with self._stt_lock:
            stt_result = stt_model.generate(
                str(canonical_ref_path),
                verbose=False,
            )
        transcript = str(getattr(stt_result, "text", "")).strip()
        if not transcript:
            raise RuntimeError("The reference recording could not be transcribed.")
        return transcript

    def _load_reference(self, reference_audio_path: str | Path) -> tuple[np.ndarray, int, bool]:
        tensor_audio, ref_sr = load_audio(
            reference_audio_path,
            target_sr=self.sample_rate,
            max_duration_seconds=MAX_SOURCE_SECONDS,
        )
        audio_np, truncated = prepare_reference_audio(
            tensor_audio.squeeze().numpy(),
            ref_sr,
            max_duration_seconds=MAX_REFERENCE_SECONDS,
            return_truncated=True,
        )
        return normalize_audio(audio_np), ref_sr, truncated

    def _canonical_reference(
        self, reference_audio_path: str | Path
    ) -> tuple[str, _CachedReference]:
        """Canonicalized reference audio, memoized by content hash."""
        digest = reference_content_hash(reference_audio_path)
        cached = self._reference_cache.get(digest, self.sample_rate)
        if cached is None:
            audio_np, ref_sr, truncated = self._load_reference(reference_audio_path)
            if len(audio_np) == 0:
                raise ValueError("Reference audio is empty.")
            cached = self._reference_cache.put(digest, ref_sr, audio_np, truncated)
        return digest, cached

    def _asr_transcript(self, cached: _CachedReference) -> str:
        """Whisper transcript of the canonical (trimmed) clip, memoized."""
        if cached.asr_transcript is None:
            cached.asr_transcript = self._transcribe_audio(cached.audio, cached.sample_rate)
        return cached.asr_transcript

    def _transcribe_audio(self, audio: np.ndarray, sample_rate: int) -> str:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            path = Path(tmp.name)
        try:
            sf.write(str(path), audio, sample_rate, subtype="PCM_16")
            return self._transcribe_canonical(path)
        finally:
            path.unlink(missing_ok=True)

    def transcribe(self, reference_audio_path: str | Path) -> str:
        digest, cached = self._canonical_reference(reference_audio_path)
        if cached.transcript:
            return cached.transcript
        transcript = self._asr_transcript(cached)
        self._reference_cache.set_transcript(digest, transcript)
        return transcript

    def _take_error(
        self, segment: str, audio: np.ndarray, sample_rate: int, normalize: bool
    ) -> float:
        """Word error rate of one generated take against its script line."""
        try:
            heard = self._transcribe_audio(audio, sample_rate)
        except RuntimeError:
            return float("inf")
        return word_error_rate(spoken_tokens(segment, normalize), spoken_tokens(heard, normalize))

    def _generate_segment(
        self,
        tts_model: Any,
        segment: str,
        ref_path: Path,
        ref_audio: Any,
        transcript: str,
        speed: float,
        language: str,
        repetition_penalty: float,
        zonos_text_normalization: bool = False,
    ) -> list[Any]:
        if self.engine == "zonos3":
            return list(
                tts_model.generate(
                    text=segment,
                    ref_audio=str(ref_path),
                    speed=speed,
                    text_normalization=zonos_text_normalization,
                )
            )
        if self.engine == "reverb":
            lang_code = resolve_reverb_language(language)
            return list(
                tts_model.generate(
                    text=segment,
                    ref_audio=str(ref_path),
                    ref_text=transcript,
                    lang_code=lang_code,
                    language=lang_code,
                    speed=speed,
                    num_steps=32 if self.quality == "high" else 16,
                    ref_audio_max_duration_s=MAX_REFERENCE_SECONDS + 1.0,
                )
            )
        if self.engine == "chatterbox":
            return list(
                tts_model.generate(
                    text=segment,
                    ref_audio=str(ref_path),
                )
            )
        if self.engine == "omnivoice":
            return list(
                tts_model.generate(
                    text=segment,
                    ref_audio=str(ref_path),
                    ref_text=transcript,
                    language="None" if language == "auto" else language,
                    num_steps=32 if self.quality == "high" else 16,
                )
            )
        if ref_audio is not None:
            # Call the cloning path directly: generate() raises the penalty to 1.5.
            return list(
                tts_model._generate_icl(
                    text=segment,
                    ref_audio=ref_audio,
                    ref_text=transcript,
                    language=language,
                    repetition_penalty=repetition_penalty,
                )
            )
        return list(
            tts_model.generate(
                text=segment,
                ref_audio=str(ref_path),
                ref_text=transcript,
                speed=1.0,
                lang_code=language,
                stream=False,
                verbose=False,
                repetition_penalty=repetition_penalty,
            )
        )

    def _batching_available(self, tts_model: Any, ref_audio: Any) -> bool:
        return (
            BATCHING_ENABLED
            and self.engine == "qwen"
            and ref_audio is not None
            and supports_batched_icl(tts_model)
        )

    def _get_batcher(self) -> GenerationBatcher:
        with self._batcher_lock:
            if self._batcher is None:
                self._batcher = GenerationBatcher(
                    self._run_qwen_batch,
                    max_batch_size=MAX_BATCH_SIZE,
                    window_seconds=BATCH_WINDOW_SECONDS,
                    name=f"qwen-batcher-{self.quality}",
                )
            return self._batcher

    def _run_qwen_batch(self, payload: tuple, texts: list[str], seeds: list[int]) -> list[Any]:
        tts_model, ref_audio, transcript, language, repetition_penalty = payload
        with self._tts_lock:
            audios = generate_icl_batch(
                tts_model,
                texts,
                seeds,
                ref_audio=ref_audio,
                ref_text=transcript,
                language=language,
                repetition_penalty=repetition_penalty,
            )
        rate = int(getattr(tts_model, "sample_rate", self.sample_rate))
        return [
            [SimpleNamespace(audio=np.array(audio, dtype=np.float32), sample_rate=rate)]
            if audio.shape[0]
            else []
            for audio in audios
        ]

    def _batched_takes(
        self,
        tts_model: Any,
        group: tuple,
        segment: str,
        seeds: list[int],
        ref_audio: Any,
        transcript: str,
        language: str,
        repetition_penalty: float,
    ) -> list[list[Any]]:
        """All takes of one line in one batch (shared with concurrent requests)."""
        payload = (tts_model, ref_audio, transcript, language, repetition_penalty)
        return self._get_batcher().submit(group, payload, [segment] * len(seeds), seeds)

    def close(self) -> None:
        """Stop the batch worker thread; it holds a reference to the model."""
        with self._batcher_lock:
            batcher, self._batcher = self._batcher, None
        if batcher is not None:
            batcher.close()

    def queue_stats(self) -> dict[str, Any]:
        """Requests inside clone_voice and the batch queue, for /health and /queue."""
        with self._counter_lock:
            in_flight = self._requests_in_flight
        stats: dict[str, Any] = {"requests_in_flight": in_flight, "batching": False}
        batcher = self._batcher
        if batcher is not None:
            stats.update(batcher.stats(), batching=True)
        return stats

    @_counts_in_flight
    def clone_voice(
        self,
        reference_audio_path: str | Path,
        text: str,
        reference_text: str = "",
        speed: float = 1.0,
        language: str = "auto",
        progress_callback: ProgressCallback | None = None,
        seed: int | None = None,
        candidates: int = 1,
        repetition_penalty: float = QWEN_REPETITION_PENALTY,
        normalize_text: bool = True,
        **_legacy_options,
    ) -> SynthesisResult:
        """Synthesize text in the reference voice.

        candidates > 1 generates that many takes per line and keeps the one whose
        Whisper transcript best matches the line. normalize_text spells out
        numbers and symbols in English scripts."""
        if not text.strip():
            raise ValueError("Input text cannot be empty.")
        if not 1 <= candidates <= MAX_CANDIDATES:
            raise ValueError(f"candidates must be between 1 and {MAX_CANDIDATES}.")
        if self.engine == "chatterbox" and language not in CHATTERBOX_LANGUAGES:
            raise ValueError(
                f"Unsupported Chatterbox language '{language}'. "
                "Chatterbox supports English only ('auto' or 'English')."
            )
        if self.engine == "reverb":
            resolve_reverb_language(language)

        notify = progress_callback or (lambda _stage: None)
        notify("prepare")
        digest, cached = self._canonical_reference(reference_audio_path)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            canonical_ref_path = Path(tmp.name)

        try:
            sf.write(str(canonical_ref_path), cached.audio, cached.sample_rate, subtype="PCM_16")
            notify("load")
            tts_model = self._ensure_tts_model()

            given = reference_text.strip() or sidecar_transcript(reference_audio_path)
            transcript = given or cached.transcript or ""
            if self.engine not in ENGINES_WITHOUT_TRANSCRIPT:
                if not transcript:
                    transcript = self._asr_transcript(cached)
                elif given and cached.truncated:
                    # The clip was cut to fit. A transcript of the full recording
                    # makes the model say words the clip does not contain.
                    clip_transcript = self._asr_transcript(cached)
                    if transcript_outlasts_clip(given, clip_transcript):
                        transcript = clip_transcript
            self._reference_cache.set_transcript(digest, transcript)

            ref_audio = None
            if (
                self.engine == "qwen"
                and transcript
                and hasattr(tts_model, "_generate_icl")
                and getattr(getattr(tts_model, "speech_tokenizer", None), "has_encoder", False)
            ):
                ref_audio = _load_icl_reference(canonical_ref_path, self.sample_rate)
            normalize = normalize_text and should_normalize(text, language, self.engine)
            batched = self._batching_available(tts_model, ref_audio)
            batch_group = (digest, transcript, language, repetition_penalty)

            notify("voice")
            sample_rate = self.sample_rate
            pieces: list[tuple[np.ndarray, float]] = []
            # One seed per job, reapplied before each line, so every line draws the
            # same sampling noise and pitch and pace do not drift between lines.
            job_seed = seed if seed is not None else int.from_bytes(os.urandom(4), "little")
            for segment, segment_pause in _script_segments(text):
                if normalize:
                    segment = normalize_english_text(segment)
                generations: list[Any] = []
                best_error = float("inf")
                # Take k uses seed job_seed + k on every line, so lines stay consistent.
                seeds = [job_seed + take for take in range(candidates)]
                batch_takes: dict[int, list[Any]] = {}
                for take in range(candidates):
                    if batched:
                        if take not in batch_takes:
                            # Take 1 runs alone (identical to the sequential path), so a
                            # perfect take 1 still ends the line early. Any remaining
                            # takes then run together in one batch.
                            wanted = [0] if take == 0 else list(range(take, candidates))
                            batch_takes.update(
                                zip(
                                    wanted,
                                    self._batched_takes(
                                        tts_model,
                                        batch_group,
                                        segment,
                                        [seeds[k] for k in wanted],
                                        ref_audio,
                                        transcript,
                                        language,
                                        repetition_penalty,
                                    ),
                                    strict=True,
                                )
                            )
                        takes = batch_takes[take]
                    else:
                        with self._tts_lock:
                            seed_generators(seeds[take])
                            takes = self._generate_segment(
                                tts_model,
                                segment,
                                canonical_ref_path,
                                ref_audio,
                                transcript,
                                speed,
                                language,
                                repetition_penalty,
                                zonos_text_normalization=normalize_text and not normalize,
                            )
                    if not takes:
                        continue
                    if candidates == 1:
                        generations = takes
                        break
                    take_audio = np.concatenate(
                        [np.asarray(item.audio).reshape(-1) for item in takes]
                    ).astype(np.float32)
                    take_rate = int(getattr(takes[0], "sample_rate", sample_rate))
                    error = self._take_error(segment, take_audio, take_rate, normalize)
                    if not generations or error < best_error:
                        generations, best_error = takes, error
                    if error == 0.0:
                        break
                if not generations:
                    raise RuntimeError("The voice model returned no audio.")

                sample_rate = int(getattr(generations[0], "sample_rate", sample_rate))
                for index, item in enumerate(generations):
                    if index:
                        pause = 0.08
                    else:
                        pause = segment_pause if pieces else 0.0
                    piece = np.asarray(item.audio).squeeze().astype(np.float32)
                    # Remove the model's near-silent edges; room tone fills the joins instead.
                    piece = trim_silence(
                        piece, sample_rate, threshold_db=-70.0, padding_seconds=0.0
                    )
                    if self.engine not in NATIVE_SPEED_ENGINES and speed != 1.0 and len(piece):
                        piece = time_stretch(piece, sample_rate, rate=speed)
                    pieces.append((piece, pause))
            generated = join_with_room_tone(pieces, sample_rate)

            notify("finish")
            enhanced = enhance_audio(generated, sample_rate, target_level_db=-16.0)
        finally:
            canonical_ref_path.unlink(missing_ok=True)

        quality_label = "high fidelity" if self.quality == "high" else "fast"
        return SynthesisResult(
            audio=enhanced,
            sample_rate=sample_rate,
            duration_seconds=float(len(enhanced) / sample_rate),
            matched_voice=f"{self.engine_name} · {quality_label}",
        )


_shared_cloners: dict[tuple[str, str], LocalVoiceCloner] = {}
_shared_cloner_lock = threading.Lock()


def shared_queue_stats() -> dict[str, dict[str, Any]]:
    """Queue depth per shared cloner, keyed "engine:quality"."""
    with _shared_cloner_lock:
        cloners = dict(_shared_cloners)
    return {f"{engine}:{quality}": c.queue_stats() for (engine, quality), c in cloners.items()}


def get_shared_cloner(quality: str = "high", engine: str = DEFAULT_ENGINE) -> LocalVoiceCloner:
    validate_engine(engine)
    model_id_for_quality(quality)
    key = (engine, quality)
    with _shared_cloner_lock:
        if key not in _shared_cloners:
            _shared_cloners[key] = LocalVoiceCloner(quality=quality, engine=engine)
        return _shared_cloners[key]


def is_shared_cloner_loaded(quality: str | None = None, engine: str = DEFAULT_ENGINE) -> bool:
    if quality is not None:
        cloner = _shared_cloners.get((engine, quality))
        return bool(cloner and cloner.model_loaded)
    return any(cloner.model_loaded for cloner in _shared_cloners.values())


def unload_shared_cloners() -> int:
    with _shared_cloner_lock:
        count = len(_shared_cloners)
        cloners = list(_shared_cloners.values())
        _shared_cloners.clear()
    for cloner in cloners:
        cloner.close()
    import gc

    gc.collect()
    try:
        import mlx.core as mx

        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
    except (ImportError, AttributeError):
        pass
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except (ImportError, AttributeError):
        pass
    return count
