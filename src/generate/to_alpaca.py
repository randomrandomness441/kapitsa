"""
to_alpaca.py — re-shape the training pairs into the format LLaMA-Factory reads.

build_pairs.py emits the pairs in our own shape; LLaMA-Factory wants "alpaca"
(instruction / input / output). This is a rename, not a transformation — the
[FIND_HOOK] and [WRITE_QUESTION] tags stay exactly where they are, because they
are what lets both tasks share ONE adapter instead of training two thin ones.

    ours:    {"task": "find_hook", "qid": 1501,
              "input":  "[FIND_HOOK] type=origin-story\n\nARTICLE:\n...",
              "output": "<the hook>"}

    alpaca:  {"instruction": "[FIND_HOOK] type=origin-story\n\nARTICLE:\n...",
              "input": "",
              "output": "<the hook>"}

`input` is deliberately left empty: alpaca's "input" is a SECOND field appended
after the instruction, and splitting the article out there would change the
prompt the model sees between training and generation.

Usage (repo root):
    python3 -m src.generate.to_alpaca --out data/train/alpaca
"""

import argparse
import json
from pathlib import Path

SPLITS = ("train", "test")


def convert(src: Path, dst: Path) -> int:
    rows = [json.loads(line) for line in src.open()]
    out = [{"instruction": r["input"], "input": "", "output": r["output"]}
           for r in rows]
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return len(out)


def build(src_dir: str, out_dir: str) -> None:
    src, out = Path(src_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    counts = {}
    for split in SPLITS:
        counts[split] = convert(src / f"{split}.jsonl", out / f"fundaquiz_{split}.json")

    # LLaMA-Factory finds datasets through this index, not by filename.
    (out / "dataset_info.json").write_text(json.dumps({
        f"fundaquiz_{s}": {"file_name": f"fundaquiz_{s}.json"} for s in SPLITS
    }, indent=1))

    for split, n in counts.items():
        print(f"  fundaquiz_{split}.json  {n:,} examples")
    print(f"  dataset_info.json written -> {out}")


def main():
    p = argparse.ArgumentParser(description="Convert training pairs to alpaca format.")
    p.add_argument("--src", default="data/train")
    p.add_argument("--out", default="data/train/alpaca")
    a = p.parse_args()
    build(a.src, a.out)


if __name__ == "__main__":
    main()
