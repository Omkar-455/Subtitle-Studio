from __future__ import annotations

import gc
import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config import MODELS_DIR
from app.models.base import WordTiming

logger = logging.getLogger(__name__)

SENTENCE_END_CHARS = (".", "?", "!", "।", "॥")
CLAUSE_END_CHARS = (",", ";", ":", "—")

_PUNCT_ONLY_RE = re.compile(r"^[^\w\u0900-\u097F]+$")
_ROMAN_ALPHA_RE = re.compile(r"^[A-Za-z][A-Za-z0-9'’.\-]*$")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

# Structural UD relations/UPOS tags derived dynamically from Stanza parser (no fixed lexical word lists)
_TIGHT_DEPENDENT_DEPRELS = frozenset(
    {
        "case",
        "aux",
        "aux:pass",
        "cop",
        "det",
        "amod",
        "compound",
        "flat",
        "fixed",
        "nummod",
        "mark",
        "nmod:poss",
        "cc",
        "goeswith",
    }
)
_CLAUSE_OPEN_DEPRELS = frozenset({"mark", "cc", "advcl", "ccomp", "parataxis", "conj"})

_STANZA_LOCK = threading.Lock()
_STANZA_PIPELINES: dict[str, Any] = {}
_STANZA_FAILED_LANGS: set[str] = set()
_STANZA_DIR = MODELS_DIR / "stanza"


@dataclass
class SegmentationConfig:
    max_words_per_line: int = 4  # Ideal target (strict max 5)
    hard_max_words: int = 5
    min_duration_sec: float = 0.55
    max_duration_sec: float = 4.2
    pause_threshold_sec: float = 0.30
    max_chars_per_second: float = 19.0
    single_line: bool = True


@dataclass
class SubtitleCue:
    id: int
    start: float
    end: float
    text: str
    words: list[WordTiming] = field(default_factory=list)
    review_flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "start": round(float(self.start), 3),
            "end": round(float(self.end), 3),
            "text": self.text,
            "word_count": len(self.words),
            "words": [w.to_dict() for w in self.words],
        }
        if self.review_flags:
            payload["review_flags"] = self.review_flags
        return payload


@dataclass
class _TokenSyntax:
    word: WordTiming
    clean: str
    is_roman: bool
    ends_sentence: bool
    ends_clause: bool
    upos: str = "X"
    deprel: str = ""
    head_offset: int = 0  # Relative index (head_token_index - current_token_index); 0 = root/none


def _clean_token(text: str) -> str:
    return (text or "").strip(".,?!।॥;:\"'”’()[]{}").lower()


def _ends_with(text: str, charset: tuple[str, ...]) -> bool:
    stripped = (text or "").strip().rstrip("\"'”’)]")
    return bool(stripped) and stripped.endswith(charset)


def _join_words(words: list[WordTiming]) -> str:
    return " ".join(w.text.strip() for w in words if w.text.strip()).strip()


def _fold_standalone_punctuation(words: list[WordTiming]) -> list[WordTiming]:
    """Attach standalone punctuation tokens onto preceding word without inventing extra words."""
    folded: list[WordTiming] = []
    for w in words:
        txt = (w.text or "").strip()
        if not txt:
            continue
        if _PUNCT_ONLY_RE.match(txt) and folded:
            prev = folded[-1]
            folded[-1] = WordTiming(
                start=prev.start,
                end=max(prev.end, w.end),
                text=f"{prev.text}{txt}",
                probability=prev.probability,
                source=prev.source,
                raw_start=prev.raw_start,
                raw_end=prev.raw_end,
                correction_reason=prev.correction_reason,
                is_estimated=prev.is_estimated,
            )
            continue
        folded.append(
            WordTiming(
                start=float(w.start),
                end=float(w.end),
                text=txt,
                probability=w.probability,
                source=w.source,
                raw_start=w.raw_start,
                raw_end=w.raw_end,
                correction_reason=w.correction_reason,
                is_estimated=w.is_estimated,
            )
        )
    return folded


def unload_stanza_pipelines() -> None:
    """Release cached Stanza NLP pipelines to free PyTorch host RAM before heavy CUDA ASR loads."""
    with _STANZA_LOCK:
        if _STANZA_PIPELINES:
            _STANZA_PIPELINES.clear()
            gc.collect()


def _get_stanza_pipeline(lang_code: str) -> Any | None:
    if lang_code in _STANZA_FAILED_LANGS:
        return None
    if lang_code in _STANZA_PIPELINES:
        return _STANZA_PIPELINES[lang_code]
    with _STANZA_LOCK:
        if lang_code in _STANZA_PIPELINES:
            return _STANZA_PIPELINES[lang_code]
        if lang_code in _STANZA_FAILED_LANGS:
            return None
        stanza_dir = _STANZA_DIR
        lang_dir = stanza_dir / lang_code
        if not lang_dir.exists():
            try:
                from app.services.model_manager import resolve_model_path

                reg_stanza = resolve_model_path("stanza-nlp")
                if reg_stanza is not None and (reg_stanza / lang_code).exists():
                    stanza_dir = reg_stanza
                    lang_dir = stanza_dir / lang_code
            except Exception:
                pass
        if not lang_dir.exists():
            _STANZA_FAILED_LANGS.add(lang_code)
            return None
        try:
            import stanza

            # Single-resident pipeline cache prevents >1 GB Stanza RAM accumulation on 16GB hosts
            if _STANZA_PIPELINES:
                _STANZA_PIPELINES.clear()
                gc.collect()

            nlp = stanza.Pipeline(
                lang=lang_code,
                dir=str(stanza_dir),
                processors="tokenize,pos,lemma,depparse",
                tokenize_pretokenized=True,
                use_gpu=False,
                download_method=None,
                logging_level="ERROR",
            )
            _STANZA_PIPELINES[lang_code] = nlp
            return nlp
        except Exception as exc:
            logger.warning("Stanza '%s' pipeline unavailable: %s", lang_code, exc)
            if not any(k in str(exc).lower() for k in ("memory", "alloc", "1455")):
                _STANZA_FAILED_LANGS.add(lang_code)
            return None


def _run_stanza_annotations(words: list[WordTiming], language: str | None) -> tuple[list[_TokenSyntax], str]:
    """Annotate exact ASR words with Stanza UD syntax (no token splitting, no lexical word lists).

    Code-switched English sub-spans inside Marathi/Hindi sentences are additionally tagged with
    Stanza English UD so mixed noun/prepositional phrases get valid English syntactic structure.
    """
    tokens = [
        _TokenSyntax(
            word=w,
            clean=_clean_token(w.text),
            is_roman=bool(_ROMAN_ALPHA_RE.match(_clean_token(w.text))),
            ends_sentence=_ends_with(w.text, SENTENCE_END_CHARS),
            ends_clause=_ends_with(w.text, CLAUSE_END_CHARS),
        )
        for w in words
    ]
    if not tokens:
        return tokens, "prosody_punctuation_dp_fallback"

    has_dev = any(bool(_DEVANAGARI_RE.search(t.word.text)) for t in tokens)
    lang_norm = (language or "").lower().strip()
    if lang_norm in ("mr", "marathi", "marathi_english") or (has_dev and lang_norm in ("auto", "")):
        primary_code = "mr"
    elif lang_norm in ("hi", "hindi", "hindi_english"):
        primary_code = "hi"
    elif lang_norm in ("en", "english") or not has_dev:
        primary_code = "en"
    else:
        primary_code = "hi"

    primary_nlp = _get_stanza_pipeline(primary_code)
    used_stanza = False

    # Chunk sentences by terminal punctuation so depparse gets clean clause contexts
    sent_ranges: list[tuple[int, int]] = []
    start_i = 0
    for idx, t in enumerate(tokens):
        if t.ends_sentence or idx - start_i >= 35:
            sent_ranges.append((start_i, idx + 1))
            start_i = idx + 1
    if start_i < len(tokens):
        sent_ranges.append((start_i, len(tokens)))

    if primary_nlp is not None:
        try:
            batch_inputs = [[(_clean_token(tokens[k].word.text) or tokens[k].word.text) for k in range(s, e)] for s, e in sent_ranges]
            doc = primary_nlp(batch_inputs)
            if len(doc.sentences) == len(sent_ranges):
                for (s, e), sent in zip(sent_ranges, doc.sentences):
                    if len(sent.words) == (e - s):
                        for local_i, sw in enumerate(sent.words):
                            tok = tokens[s + local_i]
                            tok.upos = str(sw.upos or "X")
                            tok.deprel = str(sw.deprel or "").split(":")[0]
                            tok.head_offset = (int(sw.head) - 1 - local_i) if int(sw.head or 0) > 0 else 0
                used_stanza = True
        except Exception as exc:
            logger.warning("Stanza primary UD parse failed (%s): %s", primary_code, exc)

    # Enrich contiguous English runs >= 2 words inside Marathi/Hindi sentences only when runs actually exist
    if primary_code != "en":
        run_start: int | None = None
        en_runs: list[tuple[int, int]] = []
        for idx, tok in enumerate(tokens):
            if tok.is_roman:
                if run_start is None:
                    run_start = idx
            else:
                if run_start is not None and idx - run_start >= 2:
                    en_runs.append((run_start, idx))
                run_start = None
        if run_start is not None and len(tokens) - run_start >= 2:
            en_runs.append((run_start, len(tokens)))

        if en_runs:
            en_nlp = _get_stanza_pipeline("en")
            if en_nlp is not None:
                try:
                    en_inputs = [[(_clean_token(tokens[k].word.text) or tokens[k].word.text) for k in range(s, e)] for s, e in en_runs]
                    en_doc = en_nlp(en_inputs)
                    if len(en_doc.sentences) == len(en_runs):
                        for (s, e), sent in zip(en_runs, en_doc.sentences):
                            if len(sent.words) == (e - s):
                                for local_i, sw in enumerate(sent.words):
                                    tok = tokens[s + local_i]
                                    tok.upos = str(sw.upos or tok.upos)
                                    tok.deprel = str(sw.deprel or tok.deprel)
                                    tok.head_offset = (int(sw.head) - 1 - local_i) if int(sw.head or 0) > 0 else 0
                        used_stanza = True
                except Exception:
                    pass

    method = f"stanza_ud_{primary_code}_dp" if used_stanza else "prosody_punctuation_dp_fallback"
    return tokens, method


def _boundary_cost(infos: list[_TokenSyntax], j: int, cfg: SegmentationConfig, use_ud: bool) -> float:
    """Compute subtitle break desirability between infos[j-1] and infos[j] using prosody + UD syntax."""
    prev = infos[j - 1]
    curr = infos[j]
    gap = curr.word.start - prev.word.end

    cost = 0.0
    if prev.ends_sentence:
        cost -= 24.0
    elif prev.ends_clause:
        cost -= 11.0

    if gap >= max(0.45, cfg.pause_threshold_sec * 1.4):
        cost -= 13.5
    elif gap >= cfg.pause_threshold_sec:
        cost -= 8.0
    elif gap >= 0.14:
        cost -= 3.2
    elif gap < 0.03:
        cost += 1.0

    if prev.ends_sentence or gap >= 0.55:
        return cost

    if use_ud:
        # Never split across direct local syntactic attachment (e.g., noun<-case/postposition,
        # verb<-aux, det->noun, amod->noun, compound/nummod edges inferred by Stanza UD parser).
        prev_attaches_to_curr = prev.head_offset == 1
        curr_attaches_to_prev = curr.head_offset == -1

        if curr_attaches_to_prev and (
            curr.deprel.split(":")[0] in _TIGHT_DEPENDENT_DEPRELS
            or curr.upos in ("ADP", "AUX", "PART")
        ):
            cost += 15.0

        if prev_attaches_to_curr and (
            prev.deprel.split(":")[0] in _TIGHT_DEPENDENT_DEPRELS
            or prev.upos in ("DET", "NUM", "ADJ", "ADP", "SCONJ", "CCONJ")
        ):
            cost += 14.0

        # Avoid splitting right inside tight short-distance syntactic links inside a phrase
        if (prev_attaches_to_curr or curr_attaches_to_prev) and not prev.ends_clause:
            cost += 4.5

        # Do not strand SCONJ / CCONJ / DET / ADP at end of a cue
        if prev.upos in ("SCONJ", "DET", "ADP"):
            cost += 13.0
        elif prev.upos == "CCONJ":
            cost += 5.5

        # Reward breaking AFTER completed finite verb / predicate / copula phrase
        if prev.upos in ("VERB", "AUX") and not curr_attaches_to_prev and curr.upos not in ("AUX", "ADP", "PART"):
            cost -= 8.5

        # Reward breaking BEFORE clause-opening coordinator / subordinator
        if curr.upos in ("SCONJ", "CCONJ") and not prev.ends_clause and gap >= 0.04:
            if not (curr.upos == "CCONJ" and prev.upos in ("NOUN", "PROPN") and gap < 0.08):
                cost -= 7.0
    else:
        # Pure prosody + punctuation + code-switch-span fallback (no lexical lists)
        if prev.is_roman and curr.is_roman and not prev.ends_clause and gap < 0.12:
            cost += 3.5

    return cost


def _cue_cost(infos: list[_TokenSyntax], i: int, j: int, cfg: SegmentationConfig, ideal_words: int, use_ud: bool) -> float:
    k = j - i
    cost = 0.0

    # Strict length shaping: prefer 4 words, allow 3 or 5 to preserve complete phrases, avoid 1-word orphans.
    if k == ideal_words:
        cost += 0.0
    elif k == 3:
        cost += 1.4
    elif k == 5:
        cost += 2.6
    elif k == 2:
        cost += 4.5
    elif k == 1:
        prev_ok = i == 0 or infos[i - 1].ends_sentence or (infos[i].word.start - infos[i - 1].word.end >= 0.45)
        next_ok = j == len(infos) or infos[i].ends_sentence or (infos[j].word.start - infos[i].word.end >= 0.45)
        cost += 5.5 if (prev_ok and next_ok) else 18.5

    if use_ud:
        if infos[i].upos in ("SCONJ", "CCONJ") and k >= 2:
            cost -= 1.2
        if infos[j - 1].ends_sentence or infos[j - 1].ends_clause or infos[j - 1].upos == "AUX":
            cost -= 1.5
    else:
        if infos[j - 1].ends_sentence or infos[j - 1].ends_clause:
            cost -= 1.5

    for m in range(i + 1, j):
        if infos[m - 1].ends_sentence:
            cost += 26.0
        elif infos[m - 1].ends_clause and k >= 4:
            cost += 5.0
        inner_gap = infos[m].word.start - infos[m - 1].word.end
        if inner_gap >= max(0.55, cfg.pause_threshold_sec * 1.8):
            cost += 14.5

    actual_start = infos[i].word.start
    actual_end = max(actual_start + 0.05, infos[j - 1].word.end)
    dur = actual_end - actual_start
    chars = sum(len(infos[m].word.text) for m in range(i, j)) + max(0, k - 1)
    cps = chars / max(0.15, dur)

    if dur > cfg.max_duration_sec:
        cost += 6.0 * (dur - cfg.max_duration_sec)
    if cps > cfg.max_chars_per_second:
        cost += 0.35 * (cps - cfg.max_chars_per_second)
    if dur < cfg.min_duration_sec and k == 1:
        cost += 4.0

    return cost


def segment_words_into_cues_with_info(
    words: list[WordTiming],
    config: SegmentationConfig | None = None,
    audio_duration: float | None = None,
    *,
    language: str | None = None,
) -> tuple[list[SubtitleCue], str]:
    """Segment word timings into meaningful cues via Stanza UD syntactic inference + DP boundary optimization."""
    cfg = config or SegmentationConfig()
    folded = _fold_standalone_punctuation(words)
    if not folded:
        return [], "empty"

    requested = max(1, int(cfg.max_words_per_line))
    if requested < 4:
        ideal_words = requested
        hard_max = requested
    else:
        ideal_words = 4
        hard_max = min(5, max(cfg.hard_max_words, 5))

    infos, method = _run_stanza_annotations(folded, language=language)
    use_ud = method.startswith("stanza_ud_")
    n = len(infos)

    inf = float("inf")
    dp = [inf] * (n + 1)
    choice = [n] * (n + 1)
    dp[n] = 0.0

    for i in range(n - 1, -1, -1):
        max_j = min(n, i + hard_max)
        for j in range(i + 1, max_j + 1):
            c_cost = _cue_cost(infos, i, j, cfg, ideal_words, use_ud)
            b_cost = _boundary_cost(infos, j, cfg, use_ud) if j < n else 0.0
            total = c_cost + b_cost + dp[j]
            if total < dp[i]:
                dp[i] = total
                choice[i] = j

    cues: list[SubtitleCue] = []
    idx = 0
    cue_num = 1
    while idx < n:
        end_idx = choice[idx]
        grp_infos = infos[idx:end_idx]
        grp_words = [gi.word for gi in grp_infos]

        start = round(float(grp_words[0].start), 3)
        end = round(max(start + 0.05, float(grp_words[-1].end)), 3)

        if cues and start < cues[-1].end:
            start = cues[-1].end
            if end <= start:
                end = round(start + 0.05, 3)

        if audio_duration is not None and audio_duration > 0:
            end = min(end, round(float(audio_duration), 3))
            if end <= start:
                start = max(0.0, round(end - 0.05, 3))

        text = _join_words(grp_words)
        dur = max(0.05, end - start)
        cps = len(text) / dur

        flags: list[str] = []
        if dur < cfg.min_duration_sec:
            flags.append(f"short_duration ({dur:.2f}s < {cfg.min_duration_sec:.2f}s)")
        elif dur > cfg.max_duration_sec:
            flags.append(f"long_duration ({dur:.2f}s > {cfg.max_duration_sec:.2f}s)")
        if cps > cfg.max_chars_per_second + 3.0:
            flags.append(f"high_reading_speed ({cps:.1f} cps)")
        if any(w.source in ("estimated_segment_only", "segment_unaligned") for w in grp_words):
            flags.append("unaligned_word_timestamps")

        cues.append(
            SubtitleCue(
                id=cue_num,
                start=start,
                end=end,
                text=text,
                words=grp_words,
                review_flags=flags,
            )
        )
        cue_num += 1
        idx = end_idx

    return cues, method


def segment_words_into_cues(
    words: list[WordTiming],
    config: SegmentationConfig | None = None,
    audio_duration: float | None = None,
    *,
    language: str | None = None,
) -> list[SubtitleCue]:
    cues, _ = segment_words_into_cues_with_info(
        words, config=config, audio_duration=audio_duration, language=language
    )
    return cues
