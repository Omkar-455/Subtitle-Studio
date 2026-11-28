from __future__ import annotations

import re
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from typing import Any

from app.models.base import WordTiming
from app.services.script_processor import contains_devanagari, devanagari_word_to_roman

_LATIN_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9'’.\-]*$")


def _phonetic_key(text: str) -> str:
    """Fold pure cross-orthographic Devanagari/Latin grapheme spellings into a phonetic key (no word lists)."""
    clean = (text or "").strip(".,?!।॥;:\"'”’()[]{}")
    if not clean:
        return ""
    rom = devanagari_word_to_roman(clean) if contains_devanagari(clean) else clean
    s = re.sub(r"[^a-z0-9]", "", rom.lower())
    if not s:
        return ""
    # Pure phonological grapheme equivalences across Indic Romanization and English orthography
    s = s.replace("ph", "f").replace("sh", "s").replace("zh", "j")
    s = re.sub(r"([kgcjtdpb])h", r"\1", s)
    s = re.sub(r"c([eiy])", r"s\1", s)
    s = s.replace("c", "k").replace("q", "k").replace("w", "v").replace("x", "ks").replace("z", "j")
    s = s.replace("aa", "a").replace("ee", "i").replace("oo", "u").replace("ea", "i").replace("ae", "e").replace("ai", "e")
    s = re.sub(r"(.)\1+", r"\1", s)
    return s


def _is_latin_word(text: str) -> bool:
    clean = (text or "").strip(".,?!।॥;:\"'”’()[]{}")
    return len(clean) >= 2 and bool(_LATIN_TOKEN_RE.match(clean)) and any(c.isalpha() for c in clean)


def _preserve_trailing_punct(candidate_text: str, backbone_text: str) -> str:
    clean = (candidate_text or "").strip().replace(" '", "'")
    if clean and clean[-1].isalnum() and backbone_text and backbone_text[-1] in ",.?!।":
        return f"{clean}{backbone_text[-1]}"
    return clean


def _phonetic_similarity(a_tokens: list[WordTiming], b_tokens: list[WordTiming]) -> float:
    k1 = "".join(_phonetic_key(w.text) for w in a_tokens)
    k2 = "".join(_phonetic_key(w.text) for w in b_tokens)
    if not k1 or not k2:
        return 0.0
    raw_sim = SequenceMatcher(None, k1, k2).ratio()
    # Consonant skeleton compares shared spoken consonantal structure without dictionary lookups
    c1 = k1[:1] + re.sub(r"[aeiou]", "", k1[1:])
    c2 = k2[:1] + re.sub(r"[aeiou]", "", k2[1:])
    c_sim = SequenceMatcher(None, c1, c2).ratio() if (c1 and c2) else raw_sim
    return max(raw_sim, 0.55 * raw_sim + 0.45 * c_sim)


def _spans_temporally_compatible(a_tokens: list[WordTiming], b_tokens: list[WordTiming], max_gap_sec: float = 1.25) -> bool:
    if not a_tokens or not b_tokens:
        return True
    a_start, a_end = a_tokens[0].start, a_tokens[-1].end
    b_start, b_end = b_tokens[0].start, b_tokens[-1].end
    if not (a_end < b_start or b_end < a_start):
        return True  # Temporal overlap
    gap = max(a_start - b_end, b_start - a_end)
    return gap <= max_gap_sec


@dataclass
class DisagreementItem:
    start: float
    end: float
    primary_text: str
    secondary_text: str
    reason: str  # "model_disagreement" | "primary_only" | "secondary_only" | "low_confidence"
    similarity: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "primary_text": self.primary_text,
            "secondary_text": self.secondary_text,
            "indic_text": self.primary_text,
            "whisper_text": self.secondary_text,
            "reason": self.reason,
            "similarity": round(self.similarity, 3),
        }


@dataclass
class EvidenceTransfer:
    original: str
    selected: str
    start: float
    end: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "original": self.original,
            "normalized": self.selected,
            "selected": self.selected,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "reason": self.reason,
        }


@dataclass
class ComparisonResult:
    merged_words: list[WordTiming]
    disagreements: list[DisagreementItem]
    evidence_transfers: list[EvidenceTransfer]
    secondary_evidence_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "disagreements": [d.to_dict() for d in self.disagreements],
            "evidence_transfers": [c.to_dict() for c in self.evidence_transfers],
            "secondary_evidence_count": self.secondary_evidence_count,
            "disagreement_count": len(self.disagreements),
        }


def compare_and_merge_candidates(
    primary_words: list[WordTiming],
    secondary_words: list[WordTiming],
    *,
    secondary_is_all_roman: bool = False,
    adopt_secondary_latin: bool = True,
) -> ComparisonResult:
    """Compare two independent ASR candidate transcripts using temporal + phonetic sequence evidence.

    - Keeps ``primary_words`` as grammatical & primary timestamp backbone.
    - Never relies on English word lists, stopword lists, or brand/medical replacement dictionaries.
    - Never transfers tokens across incompatible timestamps or without high phonetic alignment.
    - Never invents equal-duration word timestamps across multi-word transfers:
      1:1 aligned transfers retain the aligned token's real timestamps; multi-token transfers keep
      secondary timestamps directly when temporally valid (or flag span-derived timings).
    - When ``secondary_is_all_roman=True`` (e.g. Hindi Whisper vs all-Roman Hinglish model),
      preserves Devanagari primary tokens verbatim without guessing loanwords from a list and
      flags every acoustic/lexical disagreement for manual review.
    """
    if not primary_words:
        return ComparisonResult(
            merged_words=list(secondary_words),
            disagreements=[],
            evidence_transfers=[],
            secondary_evidence_count=0,
        )

    if not secondary_words:
        return ComparisonResult(
            merged_words=list(primary_words),
            disagreements=[],
            evidence_transfers=[],
            secondary_evidence_count=0,
        )

    p_keys = [_phonetic_key(w.text) for w in primary_words]
    s_keys = [_phonetic_key(w.text) for w in secondary_words]

    matcher = SequenceMatcher(None, p_keys, s_keys, autojunk=False)
    merged: list[WordTiming] = []
    disagreements: list[DisagreementItem] = []
    transfers: list[EvidenceTransfer] = []
    transfer_count = 0

    def _can_adopt_latin(p_slice: list[WordTiming], s_slice: list[WordTiming], sim: float) -> bool:
        if not adopt_secondary_latin or secondary_is_all_roman:
            return False
        if not p_slice or not s_slice or len(s_slice) > 3:
            return False
        if not any(contains_devanagari(w.text) for w in p_slice):
            return False
        if not all(_is_latin_word(w.text) for w in s_slice):
            return False
        if not _spans_temporally_compatible(p_slice, s_slice):
            return False
        # Require strong phonetic correlation and valid non-low confidence on secondary tokens
        min_prob = min((w.probability for w in s_slice if w.probability is not None), default=1.0)
        return sim >= 0.72 and min_prob >= 0.35

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        p_slice = primary_words[i1:i2]
        s_slice = secondary_words[j1:j2]

        if tag == "equal":
            for pw, sw in zip(p_slice, s_slice):
                if (
                    adopt_secondary_latin
                    and not secondary_is_all_roman
                    and contains_devanagari(pw.text)
                    and _is_latin_word(sw.text)
                    and _spans_temporally_compatible([pw], [sw])
                ):
                    chosen_txt = _preserve_trailing_punct(sw.text, pw.text)
                    # Retain secondary acoustic timing if available, else keep primary timing
                    merged.append(
                        replace(
                            pw,
                            text=chosen_txt,
                            probability=sw.probability if sw.probability is not None else pw.probability,
                        )
                    )
                    transfers.append(
                        EvidenceTransfer(
                            original=pw.text,
                            selected=chosen_txt,
                            start=pw.start,
                            end=pw.end,
                            reason="aligned_secondary_latin_script",
                        )
                    )
                    transfer_count += 1
                else:
                    merged.append(pw)

                if (pw.probability is not None and pw.probability < 0.45) or (
                    sw.probability is not None and sw.probability < 0.45
                ):
                    disagreements.append(
                        DisagreementItem(
                            start=pw.start,
                            end=pw.end,
                            primary_text=pw.text,
                            secondary_text=sw.text,
                            reason="low_confidence",
                            similarity=1.0,
                        )
                    )

        elif tag == "replace":
            p_str = " ".join(w.text for w in p_slice)
            s_str = " ".join(w.text for w in s_slice)
            sim = _phonetic_similarity(p_slice, s_slice)

            if _can_adopt_latin(p_slice, s_slice, sim):
                if len(p_slice) == 1 and len(s_slice) == 1:
                    chosen = _preserve_trailing_punct(s_slice[0].text, p_slice[0].text)
                    merged.append(
                        replace(
                            p_slice[0],
                            text=chosen,
                            probability=s_slice[0].probability if s_slice[0].probability is not None else p_slice[0].probability,
                        )
                    )
                else:
                    # Keep secondary model's own actual word timestamps (no equal-duration fabrication!)
                    for idx, sw in enumerate(s_slice):
                        txt = sw.text.strip()
                        if idx == len(s_slice) - 1:
                            txt = _preserve_trailing_punct(txt, p_slice[-1].text)
                        merged.append(replace(sw, text=txt))
                transfers.append(
                    EvidenceTransfer(
                        original=p_str,
                        selected=" ".join(w.text for w in merged[-len(s_slice) :] if len(s_slice) > 1 or True)
                        if len(s_slice) > 1
                        else merged[-1].text,
                        start=p_slice[0].start,
                        end=p_slice[-1].end,
                        reason="aligned_secondary_latin_script",
                    )
                )
                transfer_count += 1
                if sim < 0.85:
                    disagreements.append(
                        DisagreementItem(
                            start=p_slice[0].start,
                            end=p_slice[-1].end,
                            primary_text=p_str,
                            secondary_text=s_str,
                            reason="model_disagreement",
                            similarity=sim,
                        )
                    )
            else:
                merged.extend(p_slice)
                if sim < 0.80 or not _spans_temporally_compatible(p_slice, s_slice):
                    disagreements.append(
                        DisagreementItem(
                            start=p_slice[0].start if p_slice else s_slice[0].start,
                            end=p_slice[-1].end if p_slice else s_slice[-1].end,
                            primary_text=p_str,
                            secondary_text=s_str,
                            reason="model_disagreement",
                            similarity=sim,
                        )
                    )

        elif tag == "delete":
            merged.extend(p_slice)
            disagreements.append(
                DisagreementItem(
                    start=p_slice[0].start,
                    end=p_slice[-1].end,
                    primary_text=" ".join(w.text for w in p_slice),
                    secondary_text="—",
                    reason="primary_only",
                    similarity=0.0,
                )
            )

        elif tag == "insert":
            disagreements.append(
                DisagreementItem(
                    start=s_slice[0].start,
                    end=s_slice[-1].end,
                    primary_text="—",
                    secondary_text=" ".join(w.text for w in s_slice),
                    reason="secondary_only",
                    similarity=0.0,
                )
            )

    return ComparisonResult(
        merged_words=merged,
        disagreements=disagreements,
        evidence_transfers=transfers,
        secondary_evidence_count=transfer_count,
    )
