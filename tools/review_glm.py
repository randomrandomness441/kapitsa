"""
review_glm.py — glm-5.3 ENFORCES the rules in CLAUDE.md. It is a gate, not advice.

Run as a Stop hook, it blocks the turn when a diff violates a rule, and the
findings come back as work to do. Nothing is "approved" by argument — the diff
changes or the gate stays shut.

WHY A DIFFERENT MODEL ENFORCES
Not because it is better. On the independent SWE-bench Verified leaderboard
glm-5.3 does not place above Claude Opus 4.8; the 31.4 vs 29.5 result people cite
is z.ai benchmarking their own model. What is real is efficiency — comparable
accuracy at roughly 2.4x fewer output tokens — and, more usefully here,
INDEPENDENCE.

A Claude reviewer checking Claude-written code shares its blind spots. CLAUDE.md
puts it as a principle: a check that compares an artifact to itself proves
nothing, and at least one check must reach outside the system. `video_sweep.py`
exists for the same reason — it fails differently from the scene detector, which
is its entire value.

Local evidence for the model choice: glm-5.3 scored 3/3 on the judge's
discriminating cases where glm-4.7 scored 2/3, and ran 2.6x faster. Measured on
this project's task, which beats any leaderboard.

USE IT SELECTIVELY. Most diffs do not need it. Run it on changes that touch
measurement code, add a guard, or introduce a constant — which is exactly where
every expensive bug in this project has lived.

    git diff | python3 -m tools.review_glm
    python3 -m tools.review_glm --staged
    python3 -m tools.review_glm --commit HEAD
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from src.llm.llm_client import LLMError, call_zai, parse_json

MODEL = "glm-5.3"
BUDGET = 8000            # thinking draws from this; diffs are long

SYSTEM = (
    "You review a code diff for a research project whose bugs are never style "
    "issues. Every rule below was paid for by a real failure that reached "
    "production data. Check for these and nothing else.\n\n"

    "1. A CONSTANT MEASURED ONCE. Any threshold, dimension, crop, tolerance, "
    "concurrency figure or timeout: where did the number come from? If it was "
    "read off a single example it is a sample, not a constant. A crop measured "
    "on one video clipped slide text on 88% of another's questions.\n\n"

    "2. A CHECK THAT VALIDATES AGAINST ITSELF. Does a new guard compare an "
    "artifact to another artifact and call that verification? A guard confirming "
    "text appeared on the slide it named passed clipped text matching a clipped "
    "image. Something must reach outside the system.\n\n"

    "3. A FAILURE STORED OR REPORTED AS A VALUE. `except: return []`, "
    "`except: raw = ''`, a caught error becoming a default. A failed call must "
    "never be indistinguishable from a legitimate empty result. Two experiments "
    "reported 0/8 that meant 'no call reached the model'.\n\n"

    "4. A CLAIM THAT OVERSTATES WHAT WAS CHECKED. Print statements, summaries, "
    "docstrings. '21/21 verified' came from a check that only confirmed a string "
    "appeared on a slide. If a claim cannot survive being restated precisely, "
    "flag it.\n\n"

    "5. A GUARD THE MODEL APPLIES TO ITSELF. A prompt saying 'do not X' with no "
    "code enforcing it is not a guard. One said 'answer IDENTIFIES if you cannot "
    "write steps' and got the opposite 79% of the time.\n\n"

    "6. A LONG RUN WITHOUT PROGRESS OR RESUME. Anything over ~2 minutes must "
    "print per item with flush=True and persist per item so a re-run skips "
    "completed work.\n\n"

    "7. A THRESHOLD CHOSEN RATHER THAN MEASURED. Thresholds come from measured "
    "distributions. If two distributions overlap, no threshold exists.\n\n"

    "Report only defects you can point at in the diff. Do not comment on "
    "formatting, naming or style. If the diff is clean, return an empty list — "
    "inventing findings to seem useful is worse than silence.\n"
    'Output ONLY JSON: {"findings":[{"file":"<path>","rule":<1-7>,'
    '"problem":"<the defect>","failure":"<concrete input -> wrong output>",'
    '"fix":"<what to change>"}]}'
)


def get_diff(args) -> str:
    if args.commit:
        cmd = ["git", "show", args.commit]
    elif args.staged:
        cmd = ["git", "diff", "--staged"]
    elif not sys.stdin.isatty():
        return sys.stdin.read()
    else:
        cmd = ["git", "diff"]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def review(diff: str, max_chars: int = 24000) -> list[dict]:
    if len(diff) > max_chars:
        print(f"  diff is {len(diff)} chars; reviewing the first {max_chars}",
              file=sys.stderr)
        diff = diff[:max_chars]
    got = parse_json(call_zai(SYSTEM, f"DIFF:\n{diff}", max_tokens=BUDGET,
                              model=MODEL, thinking=True))
    return [f for f in got.get("findings", []) if isinstance(f, dict)]


def main() -> None:
    ap = argparse.ArgumentParser(description="Second-opinion review from glm-5.3.")
    ap.add_argument("--staged", action="store_true")
    ap.add_argument("--commit", default="")
    ap.add_argument("--hook", action="store_true",
                    help="emit Claude Code hook JSON and block on findings")
    a = ap.parse_args()

    diff = get_diff(a)
    if not diff.strip():
        if a.hook:
            print(json.dumps({}))
        else:
            print("  nothing to review")
        return

    try:
        findings = review(diff)
    except (LLMError, ValueError) as e:
        # Loud, and NOT an empty finding list — a failed enforcement must never
        # look like a passed one. That confusion produced two invalid experiments.
        if a.hook:
            print(json.dumps({"systemMessage":
                              f"rule enforcement could not run: {e}"}))
            return
        print(f"  ENFORCEMENT FAILED — {e}", file=sys.stderr)
        raise SystemExit(2)

    if not findings:
        if a.hook:
            print(json.dumps({}))
        else:
            print("  glm-5.3: no violations of the 7 rules")
        return

    lines = [f"glm-5.3 found {len(findings)} violation(s) of CLAUDE.md. "
             f"Fix each, then the turn may end."]
    for i, f in enumerate(findings, 1):
        lines.append(f"\n{i}. [rule {f.get('rule')}] {f.get('file')}"
                     f"\n   {f.get('problem')}"
                     f"\n   fails when: {f.get('failure')}"
                     f"\n   fix: {f.get('fix')}")
    report = "\n".join(lines)

    if a.hook:
        # decision=block returns the findings to the agent as work, and the turn
        # does not end until the diff changes. Enforcement, not advice.
        print(json.dumps({"decision": "block", "reason": report}))
        return
    print("  " + report.replace("\n", "\n  "))
    raise SystemExit(1)


if __name__ == "__main__":
    main()
