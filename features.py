"""Stylometric feature extraction. All features are per-text floats,
roughly scale-normalized so the model trains cleanly."""
from __future__ import annotations

import re
import statistics

# Words disproportionately common in LLM output (heuristic, extend via error analysis)
AI_TELL_WORDS = {
    "delve", "furthermore", "moreover", "ultimately", "crucial", "essential",
    "significant", "significantly", "remarkable", "landscape", "foster",
    "leverage", "robust", "seamless", "comprehensive", "pivotal", "notably",
    "underscore", "testament", "meaningful", "invaluable", "additionally",
}
HEDGE_PHRASES = [
    "it is important to note", "it is worth", "at its core", "in conclusion",
    "on the other hand", "in today's", "plays a vital role", "plays a crucial role",
    "a wide range of", "in an era of", "the key is", "perhaps most importantly",
]

FEATURE_NAMES = [
    "avg_sentence_len",      # words per sentence
    "sentence_len_stdev",    # burstiness: humans vary sentence length more
    "type_token_ratio",      # vocabulary richness
    "avg_word_len",
    "comma_rate",            # per sentence
    "semicolon_dash_rate",   # per 100 words (em/en dash, semicolon)
    "exclam_question_rate",  # per sentence
    "first_person_rate",     # per 100 words (I, me, my, we)
    "ai_tell_word_rate",     # per 100 words
    "hedge_phrase_rate",     # per 100 sentences
    "paragraph_uniformity",  # 1/(1+stdev of paragraph word counts)
    "contraction_rate",      # per 100 words: humans contract more
    # v2 — register-robust signals (work even when AI writes casually)
    "sentence_start_diversity",  # unique first-words / sentences: LLMs recycle openers
    "bigram_repetition",         # repeated word-pairs per 100 bigrams: LLM phrasing loops
    "word_len_stdev",            # humans mix tiny and huge words less evenly
    "punct_diversity",           # distinct punctuation marks used (of 10 tracked)
    "ly_adverb_rate",            # per 100 words: LLMs lean on -ly intensifiers
    "quote_dialogue_rate",       # quotes per 100 words: dialogue/citation is human-heavy
]


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s for s in parts if s.strip()]


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z']+", text.lower())


def extract(text: str) -> list[float]:
    sents = sentences(text)
    ws = words(text)
    n_w = max(len(ws), 1)
    n_s = max(len(sents), 1)
    slens = [len(words(s)) for s in sents] or [0]
    paras = [len(words(p)) for p in text.split("\n\n") if p.strip()] or [n_w]

    hedges = sum(text.lower().count(p) for p in HEDGE_PHRASES)
    contractions = len(re.findall(r"\b\w+'(?:t|s|re|ve|ll|d|m)\b", text.lower()))

    return [
        len(ws) / n_s,
        statistics.stdev(slens) if len(slens) > 1 else 0.0,
        len(set(ws)) / n_w,
        sum(len(w) for w in ws) / n_w,
        text.count(",") / n_s,
        (text.count(";") + text.count("—") + text.count("–")) * 100 / n_w,
        (text.count("!") + text.count("?")) / n_s,
        sum(1 for w in ws if w in {"i", "me", "my", "we", "our", "us"}) * 100 / n_w,
        sum(1 for w in ws if w in AI_TELL_WORDS) * 100 / n_w,
        hedges * 100 / n_s,
        1 / (1 + (statistics.stdev(paras) if len(paras) > 1 else 0.0)),
        contractions * 100 / n_w,
        # v2
        len({words(s)[0] for s in sents if words(s)}) / n_s,
        _bigram_repetition(ws),
        statistics.stdev([len(w) for w in ws]) if len(ws) > 1 else 0.0,
        float(sum(1 for c in ",.;:!?—-'\"" if c in text)),
        sum(1 for w in ws if w.endswith("ly") and len(w) > 4) * 100 / n_w,
        (text.count('"') + text.count("“") + text.count("”")) * 100 / n_w,
    ]


def _bigram_repetition(ws: list[str]) -> float:
    """Repeated word-pairs per 100 bigrams. LLMs re-use phrasal templates."""
    if len(ws) < 2:
        return 0.0
    bigrams = list(zip(ws, ws[1:], strict=False))
    return (len(bigrams) - len(set(bigrams))) * 100 / len(bigrams)
