<p align="center"><img src="assets/logo.png" width="200" alt="Kapitsa"></p>

# Kapitsa

**A computer program that learns what makes a quiz question clever.**

## The idea, in plain words

Some quiz questions are just memory tests. *"What is the capital of France?"* You either know it or you don't.

Other questions are puzzles. The question gives you odd little clues, and when you work out the answer, the clues suddenly click into place. In the Indian quiz scene these are called **"fundas."** They're the questions people remember and talk about afterwards.

Kapitsa tries to do three things with them:

1. **Tell the two kinds apart**, automatically.
2. **Collect and organise** thousands of real quiz questions.
3. **Write new funda questions** (this is the unfinished part, see "Status" below).

Telling puzzles from memory tests turned out to be much harder than it sounds. A lot of this repo is the record of the ways I got it wrong first, and how I checked myself.

## What it can do

- **Read quiz decks and quiz videos.** Give it PowerPoint or PDF decks, or a recorded quiz session on video, and it pulls out each question and its answer.
- **Judge a question.** For each question, it asks an AI: *"Does the answer explain the clues, or does it just fit them?"* The AI has to write out its reasoning, and the code throws away any verdict that comes with no reasoning.
- **Guess how hard a question is.** A small AI tries to answer the question with no internet and no notes. If it gets the answer, the question is easy. If it can't, the question is harder.
- **Sort questions by type.** Seven kinds of cleverness, like *wordplay* (the answer hides in the name) or *connect* (what do these things have in common?). The types were found by clustering real questions, not invented by me.
- **Search the question bank.** A chat-style page lets you look up questions by topic.
- **Find the source.** Every good question starts from some fact in a real article. The project can work backwards from a question to the web page it came from.
- **Build quiz rounds** that start easy and get harder.
- **Turn coding talks into lessons.** A side experiment: it watches a screen-recorded programming talk and writes a short chapter from it, and a chapter only counts if its code actually compiles.

## How it works, at a high level

```
 quiz decks  ──┐
 quiz videos ──┼──►  1. EXTRACT  ──►  question bank  ──►  2. JUDGE  ──►  keep the real fundas
 web pages   ──┘     (read slides)    (a database)        (explains or    │
                                                           just fits?)    ▼
                                                               3. FIND THE SOURCE
                                                               (which article was this
                                                                question built from?)
                                                                          │
                                                                          ▼
                                                               4. WRITE NEW QUESTIONS
                                                               (train a model on
                                                                question + source pairs)
```

Step by step:

1. **Extract.** AI reads the slides (or video frames) and writes each question and answer into a database.
2. **Judge.** Another AI decides whether the question is a puzzle or a memory test, and has to show its working.
3. **Find the source.** For each good question, the project searches the web for the article behind it. The hidden fact in that article is the "hook" the question is built around.
4. **Write new ones.** A model is trained on pairs of (source article, question) so it can eventually write a new funda from a fresh article. A judge then filters what it writes.

The key rule through the whole project: **an AI's opinion doesn't count as proof.** Every AI decision has to come with something that can be checked, and every score gets compared against a dumb baseline, so I know it isn't just measuring something silly like how long the question is.

## Status (the honest version)

| part | state |
|---|---|
| Reading decks and quiz videos | works |
| The judge | works. Tested against a small expert-written question set, and on trivia padded to different lengths |
| Difficulty guessing | works, but only gives rough easy / medium / hard buckets |
| Question types and search | works |
| Finding sources | works for most questions. About 1 in 5 questions use knowledge no article seems to contain |
| **Writing new questions** | **not finished.** A first model was trained, but it made up facts, and I traced that to the training data, not the model. A fixed version is the next step |
| Relabelling the whole question bank with the new judge | not done yet |

Along the way I found that my first "92% accurate" judge was really just measuring question length, and that a one-line character counter scored 91.5% on the same data. Not everything here is a success story, and the experiments log keeps the failures on purpose.

## For developers

### Layout

```
fundaquiz/
├── config.py            # single home: frozen models, URLs, thresholds, paths
├── embedding.py         # get_embedder(), unit_norm(), named_vectors(question, concepts)
├── app/                 # chat UI + hybrid (semantic + tag) search over Qdrant
├── src/
│   ├── measure/    extract.py, run.py, db.py        # decks → questions DB → signals
│   ├── pipeline/   ingest.py, qdrant_store.py       # orchestration + Qdrant I/O
│   ├── llm/        explanation_judge.py, blind_guess.py, reduce.py, enrich.py, tagging.py
│   ├── signals/    gate.py, knowness.py, kb_cache.py
│   ├── generate/   find source articles, build training pairs, hook checks
│   ├── lecture/    screencast video → compile-checked C++ chapters
│   └── eval/       calibrate.py, validate.py
├── tests/
├── scripts/        pilots, judge runs, round builder (rounds.py)
```

### Run everything from repo root, with `-m`

Modules use **absolute imports** (`from src.…`, `from config`, `from embedding`).
Run them as modules, **not** by script path, or the imports break:

```bash
# Build the question bank, then measure it
python3 -m src.measure.extract                                  # decks (PDF/PPTX) → questions table
python3 -m src.measure.extract --dir quiz_data/ --limit 3       # first N decks only
python3 -m src.measure.run --from-db                            # measure questions already in the table
python3 -m src.measure.run --input funda_dump.csv --label funda # insert a labeled dump AND measure it

# The judge, and the older difficulty gate
python3 -m src.llm.explanation_judge --n 20
python3 -m src.signals.gate            # §7 regression suite
python3 -m src.pipeline.ingest --input seed_data/some_deck.csv --dry-run
```

### Prerequisites

- **Python deps:** `pip install -r requirements.txt`
- **Services up:** Qdrant (`http://localhost:6333`) and Ollama (`http://localhost:11434`, model `qwen3:8b` pulled).
- **`.env`** at repo root with `GROQ_API_KEY`, `ZAI_API_KEY`, `CEREBRAS_API_KEY`, and `GEMINI_API_KEY`.
- **LibreOffice** for PPTX extraction (`brew install --cask libreoffice`). It falls back to `python-pptx` text if absent.

### Models (frozen: do not swap without recalibrating the gate)

| Role | Model | Module |
|------|-------|--------|
| Guesser (blind, closed-book) | Groq `llama-3.1-8b-instant` → Cerebras `zai-glm-4.7` → z.ai `glm-4.5-air` | `src/llm/blind_guess.py` |
| Reducer (Q_direct, answer-blind) | Groq `llama-3.3-70b-versatile` | `src/llm/reduce.py` |
| Clue/enrichment | z.ai `glm-4.5-air` | `src/llm/enrich.py` |
| Explanation judge | z.ai `glm-5.3` (thinking on) | `src/llm/explanation_judge.py` |
| Tagging | local Ollama `qwen3:8b` | `src/llm/tagging.py` |
| Embeddings | `all-MiniLM-L6-v2` (384-d, cosine, Qdrant collection `fundaquiz`) | `embedding.py` |
