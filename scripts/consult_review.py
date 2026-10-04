"""One-off: adversarial design review of the judge's layer-3 proposal from
glm-5.3. Not part of the pipeline; output goes to data_gold/bank_pilot/glm_review.log."""

from src.llm.llm_client import call_zai

SYSTEM = (
    "You are an adversarial reviewer of LLM-judge designs. A quiz project classifies "
    "questions as FUNDA (the answer is derivable by reasoning; there is an aha) vs "
    "TRIVIA (pure recall). Their judge asks an LLM whether the answer EXPLAINS the "
    "question's details or merely SATISFIES it, requires a quoted derivation, and "
    "was validated: 88% on a quizmaster's gold fundas, ~1-2% on real trivia, flat "
    "across a length-matched padding control. Critique the proposal below: find "
    "where each layer fails, name edge cases with concrete question shapes, and "
    "give a clear recommendation. Be specific, not diplomatic."
)

USER = """
PROBLEM: padded recall questions still score EXPLAINS. Two shapes escape:
(A) decoration + recallable ask: a descriptive profile precedes a famous final
    ask. E.g. 2 sentences about a sports brand, then "What name did Tom Hanks
    give his volleyball companion in Cast Away?" -> Wilson. Everyone recalls
    Wilson; the profile is decoration.
(B) shallow association: an unstated but trivial leap. "Scientists specialize
    in orders such as beetles, butterflies, or ants. What do you study if you
    study entomology?" -> Insects.

DEEP-THINK FINDINGS TO CRITIQUE:
1. Shape A may be an APPLICATION failure, not a criterion failure: the existing
   prompt already says SATISFIES when "details DESCRIBE or LOCATE the answer" —
   the brand profile describes Wilson. The model over-weighted path-existence
   (an inferential bridge exists: ball->brand) over direction.
2. Proposed layer 3 (STRIP TEST): "delete the descriptive details; if the bare
   final ask still retrieves the answer for anyone who knows the subject, the
   details are decoration -> SATISFIES."
   Risk: this makes the model SIMULATE what a knower would recall — a fame
   judgment, hindsight-prone, population-relative.
3. Alternative: measure instead of judge — mechanically strip to the final
   interrogative, run a small closed-book model on the bare ask; if it answers,
   details are decoration.
4. Alternative architecture: two separate LLM calls (direction+bridge; then
   strip-recallability) composed in code, instead of one 3-rule prompt.
5. Meta-risk: all failing examples are SYNTHETIC (real trivia we padded to test
    length-sensitivity). The real bank EXPLAINS side (~77 items) has never been
   human-adjudicated; maybe the real population has no shape-A items and
   layer 3 optimizes against our own artifacts.

QUESTIONS:
- Is necessity (details load-bearing) genuinely separate from direction (answer
  accounts for details)? Construct counterexamples where they diverge.
- Does the strip test have failure modes on GOOD fundas (false rejections)?
  Construct a real-funda-looking question the strip test would wrongly kill.
- One 3-rule prompt vs two composed calls?
- Judge-simulated recall vs closed-book-model-measured recall: which is more
  robust, and for which population (Indian quiz circuit)?
- What is the minimal next experiment that settles whether layer 3 is needed?
"""

if __name__ == "__main__":
    raw = call_zai(SYSTEM, USER, max_tokens=20000, model="glm-5.3",
                   thinking=True, timeout=420)
    print(raw)
