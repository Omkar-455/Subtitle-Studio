from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from typing import Any

from app.config import MODELS_DIR, configure_cuda_dll_paths
from app.models.base import WordTiming

logger = logging.getLogger(__name__)

_PCS_DIR = MODELS_DIR / "pcs_47lang"
_PUNCT_MODEL_LOCK = threading.Lock()
_PUNCT_MODEL: Any = None
_PUNCT_LOAD_ERROR: str | None = None

_END_PUNCT_RE = re.compile(r"([.,?!।॥]+)$")


@dataclass
class PunctuationReport:
    applied: bool
    model_name: str
    provider: str
    elapsed_sec: float
    punctuation_marks_added: int
    limitations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "applied": self.applied,
            "model_name": self.model_name,
            "provider": self.provider,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "punctuation_marks_added": self.punctuation_marks_added,
            "limitations": self.limitations,
        }


def _strip_edge_punct(token: str) -> str:
    return (token or "").strip().strip(".,?!।॥;:\"'”’()[]{}")


def _trailing_punct(token: str) -> str:
    m = _END_PUNCT_RE.search((token or "").strip())
    return m.group(1) if m else ""


def unload_punctuation_model() -> None:
    """Release cached ONNX punctuation session to free host/GPU memory when switching large ASR models."""
    global _PUNCT_MODEL
    with _PUNCT_MODEL_LOCK:
        if _PUNCT_MODEL is not None:
            _PUNCT_MODEL = None
            import gc
            gc.collect()


def _load_pcs_model() -> Any | None:
    global _PUNCT_MODEL, _PUNCT_LOAD_ERROR
    if _PUNCT_MODEL is not None:
        return _PUNCT_MODEL
    if _PUNCT_LOAD_ERROR is not None:
        return None
    with _PUNCT_MODEL_LOCK:
        if _PUNCT_MODEL is not None:
            return _PUNCT_MODEL
        pcs_dir = _PCS_DIR
        if not (pcs_dir / "punct_cap_seg_47lang.onnx").exists():
            try:
                from app.services.model_manager import resolve_model_path

                reg_pcs = resolve_model_path("pcs_47lang")
                if reg_pcs is not None:
                    pcs_dir = reg_pcs
            except Exception:
                pass
        if not (pcs_dir / "punct_cap_seg_47lang.onnx").exists():
            _PUNCT_LOAD_ERROR = f"Local punctuation model not found in {pcs_dir}"
            return None
        try:
            configure_cuda_dll_paths()
            import onnxruntime as ort
            from punctuators.models.punc_cap_seg_model import PunctCapSegConfigONNX, PunctCapSegModelONNX

            avail = ort.get_available_providers()
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
            cfg = PunctCapSegConfigONNX(
                spe_filename="spe_unigram_64k_lowercase_47lang.model",
                model_filename="punct_cap_seg_47lang.onnx",
                config_filename="config.yaml",
                directory=str(pcs_dir),
            )
            try:
                _PUNCT_MODEL = PunctCapSegModelONNX(cfg, ort_providers=providers)
            except Exception:
                _PUNCT_MODEL = PunctCapSegModelONNX(cfg, ort_providers=["CPUExecutionProvider"])
            return _PUNCT_MODEL
        except Exception as exc:
            if not any(k in str(exc).lower() for k in ("bad_alloc", "memory", "alloc", "1455")):
                _PUNCT_LOAD_ERROR = str(exc)
            logger.warning("Punctuation model load failed: %s", exc)
            return None


def restore_punctuation_on_words(
    words: list[WordTiming],
    *,
    language: str | None = None,
    enabled: bool = True,
) -> tuple[list[WordTiming], PunctuationReport]:
    """Attach predicted sentence/clause punctuation without altering, dropping, or adding words.

    Preserves original Devanagari/English tokens and timestamps verbatim; if the transcript
    is already heavily punctuated (e.g., Whisper output) or the local model cannot align
    cleanly, preserves conservative existing punctuation.
    """
    if not enabled or not words:
        return list(words), PunctuationReport(
            applied=False,
            model_name="none",
            provider="none",
            elapsed_sec=0.0,
            punctuation_marks_added=0,
            limitations=[] if words else ["Empty transcript."],
        )

    # Check if words already carry dense sentence punctuation (typical for Whisper)
    existing_punct = sum(1 for w in words if _trailing_punct(w.text) in (".", "?", "!", "।"))
    if len(words) >= 8 and (existing_punct / len(words)) >= 0.05:
        return list(words), PunctuationReport(
            applied=False,
            model_name="existing_asr_punctuation",
            provider="asr",
            elapsed_sec=0.0,
            punctuation_marks_added=0,
            limitations=["Retained ASR model's native punctuation."],
        )

    model = _load_pcs_model()
    if model is None:
        return list(words), PunctuationReport(
            applied=False,
            model_name="1-800-BAD-CODE/punct_cap_seg_47_language",
            provider="unavailable",
            elapsed_sec=0.0,
            punctuation_marks_added=0,
            limitations=[_PUNCT_LOAD_ERROR or "Punctuation restoration model unavailable; retained conservative punctuation."],
        )

    t0 = time.perf_counter()
    raw_tokens = [_strip_edge_punct(w.text) or w.text.strip() for w in words]
    # Process in manageable ~90-word chunks well inside the 512-subword ONNX encoder window
    chunk_size = 90
    punctuated_tokens: list[str] = []
    for start_idx in range(0, len(raw_tokens), chunk_size):
        chunk_words = raw_tokens[start_idx : start_idx + chunk_size]
        chunk_text = " ".join(chunk_words)
        try:
            preds = model.infer([chunk_text])
            if preds and isinstance(preds[0], list):
                joined = " ".join(str(s).strip() for s in preds[0] if str(s).strip())
            elif preds:
                joined = str(preds[0]).strip()
            else:
                joined = chunk_text
            punctuated_tokens.extend(joined.split())
        except Exception as exc:
            logger.warning("Punctuation inference error on chunk: %s", exc)
            punctuated_tokens.extend(chunk_words)

    # Align predicted punctuated tokens strictly back to original word list (word-invariant!)
    orig_keys = [_strip_edge_punct(w.text).lower() for w in words]
    pred_keys = [_strip_edge_punct(tok).lower() for tok in punctuated_tokens]
    matcher = SequenceMatcher(None, orig_keys, pred_keys, autojunk=False)

    added_count = 0
    out_words = [replace(w) for w in words]
    is_devanagari_lang = (language or "").lower() in ("mr", "marathi", "hi", "hindi")

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("equal", "replace") and (i2 - i1) == (j2 - j1):
            for oi, pj in zip(range(i1, i2), range(j1, j2)):
                if orig_keys[oi] != pred_keys[pj] and tag == "replace":
                    continue
                pred_p = _trailing_punct(punctuated_tokens[pj])
                orig_p = _trailing_punct(out_words[oi].text)
                if pred_p and not orig_p:
                    # Only propagate safe pause/sentence punctuation ('.', ',', '?', '!', '।')
                    mark = pred_p[-1]
                    if mark in (".", ",", "?", "!", "।"):
                        if mark == "." and is_devanagari_lang and any("\u0900" <= c <= "\u097f" for c in out_words[oi].text):
                            # Respect natural Devanagari/mixed period style: keep '.' in mixed script
                            pass
                        out_words[oi] = replace(out_words[oi], text=f"{out_words[oi].text}{mark}")
                        added_count += 1

    # Also reinforce strong acoustic pause (> 0.65s gap) sentence end if no trailing punctuation exists
    for idx in range(len(out_words) - 1):
        gap = out_words[idx + 1].start - out_words[idx].end
        if gap >= 0.70 and not _trailing_punct(out_words[idx].text):
            out_words[idx] = replace(out_words[idx], text=f"{out_words[idx].text}.")
            added_count += 1

    if out_words and not _trailing_punct(out_words[-1].text):
        out_words[-1] = replace(out_words[-1], text=f"{out_words[-1].text}.")
        added_count += 1

    dt = time.perf_counter() - t0
    providers = getattr(getattr(model, "_ort_session", None), "get_providers", lambda: ["CPUExecutionProvider"])()
    return out_words, PunctuationReport(
        applied=True,
        model_name="1-800-BAD-CODE/punct_cap_seg_47_language",
        provider=providers[0] if providers else "CPUExecutionProvider",
        elapsed_sec=dt,
        punctuation_marks_added=added_count,
        limitations=[
            "Punctuation predicted without modifying recognized words or timestamps; pause gaps > 0.70s also terminate unpunctuated clauses."
        ],
    )
