import json, subprocess, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "data"))
import make_data as md
from metrics import score, parse, target, wilson


def test_no_template_or_cue_overlap():
    tr, te = md.make("train", 2000, 1), md.make("test", 500, 2)
    cues_tr = {c for v in md.CUES.values() for c in v[:md.N_CUE_TRAIN]}
    cues_te = {c for v in md.CUES.values() for c in v[md.N_CUE_TRAIN:]}
    assert not cues_tr & cues_te
    assert all(any(c in r["text"] for c in cues_tr) for r in tr)
    assert all(any(c in r["text"] for c in cues_te) for r in te)
    for cat, t in md.CATEGORIES.items():
        assert not set(t[:md.N_TPL_TRAIN]) & set(t[md.N_TPL_TRAIN:])


def test_deterministic_and_balanced():
    assert md.make("test", 50, 2) == md.make("test", 50, 2)
    cats = {r["label"]["category"] for r in md.make("train", 500, 1)}
    assert cats == set(md.CATEGORIES)


def test_perfect_and_broken_predictions():
    rows = md.make("test", 40, 2)
    labels = [r["label"] for r in rows]
    perfect = [target(l) for l in labels]
    s = score(perfect, labels)
    assert s["exact_match"] == 1.0 and s["json_valid"] == 1.0
    s = score(["not json"] * 40, labels)
    assert s["exact_match"] == 0.0 and s["json_valid"] == 0.0
    assert parse('Sure! {"category":"bug"} thanks') == {"category": "bug"}


def test_needs_human_rule():
    assert md.label("billing", "low", 250) is True
    assert md.label("billing", "low", 19) is False
    assert md.label("bug", "urgent", 0) is True
    assert md.label("cancellation", "low", 0) is True


def test_wilson_interval_contains_p():
    lo, hi = wilson(0.8, 500)
    assert lo < 0.8 < hi
