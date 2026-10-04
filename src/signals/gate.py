"""
gate.py — FUNDA/TRIVIA gate + difficulty scoring + India blindspot guard.

Stage A: gate()   — FUNDA or TRIVIA
Stage B: score()  — ES, FS (only meaningful for FUNDA)

These are two separate stages. Never collapse them.

Usage:
    from src.signals.gate import gate, score, full_classify

Run regression suite:
    pytest gate.py -v
"""

import math


# Frozen thresholds (single source: config.py; calibrate.py fits + freezes these)
from config import DEFAULT_RED_THR, DEFAULT_LIFT_THR, DEFAULT_PRIOR_THR


def gate(
    P_full: float,
    P_direct: float,
    P_bare: float,
    AR_en: int,
    AR_in: int,
    red_thr:   float = DEFAULT_RED_THR,
    lift_thr:  float = DEFAULT_LIFT_THR,
    prior_thr: float = DEFAULT_PRIOR_THR,
) -> str:
    """
    Classify a question as FUNDA or TRIVIA.

    Args:
        P_full:   P(answer | full question)
        P_direct: P(answer | Q_direct — bare spine)
        P_bare:   P(answer | generic cold-recall prompt)
        AR_en:    Wikipedia pageview bucket 1–5, English
        AR_in:    Wikipedia pageview bucket 1–5, Indian (max hi/ta)
        red_thr, lift_thr, prior_thr: classification thresholds

    Returns:
        "FUNDA" or "TRIVIA"
    """
    reducibility = P_direct / max(P_full, 1e-3)
    clue_lift    = P_full - P_direct
    prior_lift   = P_full - P_bare          # NOT P_bare alone — known bug
    AR           = max(AR_en, AR_in)

    REDUCIBLE = reducibility >= red_thr
    AR_HIGH   = AR >= 3

    if not REDUCIBLE:
        return "FUNDA"       # clue is the construction (Albanian, IISc, USSR/Red Wedding)

    if not AR_HIGH:
        return "TRIVIA"      # reduces + obscure answer = bare recall (Baffin Island)

    if clue_lift >= lift_thr or prior_lift >= prior_thr:
        return "FUNDA"       # reduces but a lift reaches a known answer (Vogue, Quattro, Oxygen)

    return "TRIVIA"          # reduces + known + no lift = dressed-up retrieval (SGNP, hard-Titanic)


def score(
    P_full: float,
    AR_en: int,
    AR_in: int,
    P_bare: float = 0.0,
    funda_bank_threshold: float = 3.0,
    funda_bank_ar_min: int = 2,
) -> dict:
    """
    Compute ES, FS, and india_blindspot for a FUNDA question.
    Only call this after gate() returns FUNDA.

    Returns dict with: ES, FS, in_funda_bank, india_blindspot, audience_context
    """
    AR = max(AR_en, AR_in)

    ES = 1.0 + (1.0 - P_full) * 4.0          # Edge Surprise: 1 (easy) .. 5 (hard)

    # India blindspot guard
    india_blindspot = (P_bare < 0.20) and (AR_en <= 2) and (AR_in >= 3)
    if india_blindspot:
        ES = 0.5 * ES + 0.5 * (1.0 + (5.0 - AR_in))

    FS = math.sqrt(ES * AR)                    # Funda Score

    in_funda_bank = (FS >= funda_bank_threshold) and (AR >= funda_bank_ar_min)

    audience_context = ["india"] if india_blindspot else []

    return {
        "ES":               round(ES, 3),
        "FS":               round(FS, 3),
        "in_funda_bank":    in_funda_bank,
        "india_blindspot":  india_blindspot,
        "audience_context": audience_context,
    }


def full_classify(
    P_full: float,
    P_direct: float,
    P_bare: float,
    AR_en: int,
    AR_in: int,
    red_thr:   float = DEFAULT_RED_THR,
    lift_thr:  float = DEFAULT_LIFT_THR,
    prior_thr: float = DEFAULT_PRIOR_THR,
) -> dict:
    """
    Run both stages and return a complete classification dict.
    """
    reducibility = P_direct / max(P_full, 1e-3)
    clue_lift    = P_full - P_direct
    prior_lift   = P_full - P_bare

    verdict = gate(P_full, P_direct, P_bare, AR_en, AR_in, red_thr, lift_thr, prior_thr)

    result = {
        "verdict":      verdict,
        "reducibility": round(reducibility, 3),
        "clue_lift":    round(clue_lift, 3),
        "prior_lift":   round(prior_lift, 3),
        "AR_en":        AR_en,
        "AR_in":        AR_in,
        "AR":           max(AR_en, AR_in),
    }

    if verdict == "FUNDA":
        result.update(score(P_full, AR_en, AR_in, P_bare))
    else:
        result.update({
            "ES": None, "FS": None,
            "in_funda_bank": False,
            "india_blindspot": False,
            "audience_context": [],
        })

    return result


# ── §7 Regression suite ────────────────────────────────────────────────────────
# These hand-traced cases encode the decision boundary.
# The RELATIVE logic must hold even as live model numbers drift.

_REGRESSION_CASES = [
    # (name,              P_full, P_direct, P_bare, AR_en, AR_in, expected)
    ("Albanian",          0.40,   0.02,    0.05,   2,     2,     "FUNDA"),
    ("IISc routes",       0.35,   0.04,    0.10,   2,     2,     "FUNDA"),
    ("USSR/Red Wedding",  0.30,   0.03,    0.08,   4,     4,     "FUNDA"),
    ("Vogue",             0.55,   0.30,    0.60,   5,     5,     "FUNDA"),
    ("Quattro",           0.45,   0.20,    0.50,   4,     4,     "FUNDA"),
    ("Oxygen Express",    0.45,   0.38,    0.05,   4,     4,     "FUNDA"),
    ("India-specific",    0.15,   0.10,    0.12,   1,     4,     "FUNDA"),
    ("SGNP",              0.55,   0.50,    0.45,   4,     4,     "TRIVIA"),
    ("hard-Titanic",      0.85,   0.82,    0.80,   5,     5,     "TRIVIA"),
    ("only-state trivia", 0.50,   0.47,    0.45,   3,     3,     "TRIVIA"),
    ("Baffin Island",     0.30,   0.28,    0.10,   1,     1,     "TRIVIA"),
    ("capital Australia", 0.70,   0.70,    0.68,   4,     3,     "TRIVIA"),
]


def run_regression() -> bool:
    """Run all §7 cases. Returns True if all pass."""
    all_pass = True
    for name, p_full, p_direct, p_bare, ar_en, ar_in, expected in _REGRESSION_CASES:
        verdict = gate(p_full, p_direct, p_bare, ar_en, ar_in)
        ok = verdict == expected
        if not ok:
            all_pass = False
        mark = "✓" if ok else "✗ FAIL"
        print(f"  {mark}  {name:25s}  expect={expected:6s}  got={verdict}")
    return all_pass


# ── pytest hooks ──────────────────────────────────────────────────────────────

def test_regression_suite():
    """pytest: all §7 regression cases must pass."""
    for name, p_full, p_direct, p_bare, ar_en, ar_in, expected in _REGRESSION_CASES:
        result = gate(p_full, p_direct, p_bare, ar_en, ar_in)
        assert result == expected, (
            f"Regression FAIL — {name}: expected {expected}, got {result}"
        )


def test_score_formula():
    """pytest: ES and FS formula spot-checks."""
    s = score(P_full=0.0, AR_en=5, AR_in=5)
    assert s["ES"] == 5.0
    assert abs(s["FS"] - math.sqrt(5 * 5)) < 0.01

    s2 = score(P_full=1.0, AR_en=1, AR_in=1)
    assert s2["ES"] == 1.0
    assert abs(s2["FS"] - math.sqrt(1 * 1)) < 0.01


def test_india_blindspot():
    """pytest: blindspot fires when model ignorant + Indian-known."""
    s = score(P_full=0.15, AR_en=1, AR_in=4, P_bare=0.10)
    assert s["india_blindspot"] is True
    assert "india" in s["audience_context"]
    # ES should be tempered down from raw 4.4 toward India-side knowness
    raw_es = 1.0 + (1.0 - 0.15) * 4.0   # = 4.4
    tempered = 0.5 * raw_es + 0.5 * (1.0 + (5.0 - 4))  # = 0.5*4.4 + 0.5*2 = 3.2
    assert abs(s["ES"] - tempered) < 0.01


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Running §7 regression suite...\n")
    passed = run_regression()
    print(f"\n{'ALL PASSED' if passed else 'FAILURES DETECTED'}")
