import json

import numpy as np
import pytest

from corpus import add_sample, chunk_text, load_corpus, stats
from evaluate import source_folds
from features import FEATURE_NAMES, extract, sentences
from model import LogisticModel
from server import analyze

NF = len(FEATURE_NAMES)

LONG_HUMAN = ("So I burned the rice again, third time this week! My roommate says "
              "I should just buy a rice cooker but honestly? I think the pot's cursed. "
              "We ate it anyway, crunchy bits and all. ") * 4
LONG_AI = ("Furthermore, it is important to note that a comprehensive approach "
           "remains essential. Ultimately, these significant developments foster "
           "a robust and meaningful landscape for all stakeholders involved. ") * 4


# --- corpus ---

def test_add_and_load_round_trip(tmp_path):
    p = tmp_path / "c.jsonl"
    s = add_sample(LONG_HUMAN, "human", "test", p)
    assert load_corpus(p) == [s]

def test_add_rejects_short_text(tmp_path):
    with pytest.raises(ValueError, match="too short"):
        add_sample("hello there", "human", "test", tmp_path / "c.jsonl")

def test_add_rejects_bad_label(tmp_path):
    with pytest.raises(ValueError, match="label"):
        add_sample(LONG_HUMAN, "robot", "test", tmp_path / "c.jsonl")

def test_add_rejects_duplicates(tmp_path):
    p = tmp_path / "c.jsonl"
    add_sample(LONG_HUMAN, "human", "test", p)
    with pytest.raises(ValueError, match="duplicate"):
        add_sample(LONG_HUMAN, "human", "test", p)

def test_load_corrupted_line_raises(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text('{"ok": 1}\n{broken\n')
    with pytest.raises(ValueError, match="not valid JSON"):
        load_corpus(p)

def test_stats_counts_by_label(tmp_path, monkeypatch):
    p = tmp_path / "c.jsonl"
    add_sample(LONG_HUMAN, "human", "essay", p)
    add_sample(LONG_AI, "ai", "claude", p)
    s = stats(p)
    assert s["total"] == 2 and s["human"]["count"] == 1 and s["ai"]["count"] == 1

def test_chunk_text_respects_min_words():
    chunks = chunk_text("short para\n\n" + LONG_HUMAN, target_words=50)
    assert all(len(c.split()) >= 40 for c in chunks)


# --- features ---

def test_extract_returns_all_features():
    v = extract(LONG_AI)
    assert len(v) == len(FEATURE_NAMES)
    assert all(isinstance(x, float) for x in v)

def test_tell_words_fire_on_ai_style():
    idx = FEATURE_NAMES.index("ai_tell_word_rate")
    assert extract(LONG_AI)[idx] > extract(LONG_HUMAN)[idx]

def test_contractions_fire_on_human_style():
    idx = FEATURE_NAMES.index("contraction_rate")
    assert extract(LONG_HUMAN)[idx] > extract(LONG_AI)[idx]

def test_extract_survives_degenerate_input():
    extract("word")
    extract("!!! ??? ...")
    extract("a\n\n\n\nb")


# --- model ---

def test_training_separates_separable_data():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (40, NF)), rng.normal(2, 1, (40, NF))])
    y = np.array([0.0] * 40 + [1.0] * 40)
    m = LogisticModel.train(X, y)
    xn = (X - m.mean) / m.std
    acc = (((1 / (1 + np.exp(-(xn @ m.w + m.b)))) >= 0.5) == y).mean()
    assert acc > 0.9

def test_save_load_round_trip(tmp_path):
    m = LogisticModel(np.ones(NF), 0.5, np.zeros(NF), np.ones(NF))
    m.save(tmp_path / "m.json")
    m2 = LogisticModel.load(tmp_path / "m.json")
    assert m2.predict_proba(LONG_AI) == m.predict_proba(LONG_AI)

def test_load_placeholder_raises(tmp_path):
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"placeholder": True}))
    with pytest.raises(FileNotFoundError):
        LogisticModel.load(p)

def test_explain_orders_by_impact():
    m = LogisticModel(np.ones(NF) * 0.3, 0.0, np.zeros(NF), np.ones(NF))
    sig = m.explain(LONG_AI, top=5)
    impacts = [s["impact"] for s in sig]
    assert impacts == sorted(impacts, reverse=True)


# --- server logic ---

def test_analyze_rejects_short_text():
    with pytest.raises(ValueError, match="too short"):
        analyze("only a few words here")

def test_sentences_split():
    assert len(sentences("One. Two! Three?")) == 3


def test_source_folds_never_split_a_source():
    samples = [{"label": lb, "source": f"{lb}{i % 6}"} for lb in ("human", "ai") for i in range(30)]
    folds = source_folds(samples)
    seen: dict[str, set[int]] = {}
    for s, f in zip(samples, folds, strict=True):
        seen.setdefault(s["source"], set()).add(f)
    assert all(len(fs) == 1 for fs in seen.values())
    assert len(set(folds)) == 5
