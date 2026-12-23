"""funda_bank_v2 on a throwaway in-memory database:  python3 -m tests.test_funda_bank_view"""
import sqlite3

from src.measure import db


def build():
    c = sqlite3.connect(":memory:")
    c.executescript(db._SCHEMA)
    for i in range(1, 6):
        c.execute("INSERT INTO questions (id, question_text, answer) VALUES (?, ?, ?)",
                  (i, f"q{i}", f"a{i}"))
    # old run says 5 explains; latest run: 1 explains, 2 satisfies, 3 explains
    c.execute("INSERT INTO construction_v2 VALUES (5,1,'explains','d','','m','old',1,'2026-01-01')")
    for qid, st, ts in [(1, "explains", "2026-02-01"), (2, "satisfies", "2026-02-02"),
                        (3, "explains", "2026-02-03")]:
        c.execute("INSERT INTO construction_v2 VALUES (?,?,?,?,?,?,?,?,?)",
                  (qid, int(st == "explains"), st, "d", "", "m", "new", 1, ts))
    for qid in (2, 3, 4):   # 2: wordplay+satisfies, 3: wordplay+explains, 4: wordplay only
        c.execute("INSERT INTO question_types VALUES (?, 'name-wordplay', 2, 'name-wordplay', 't')", (qid,))
    return c


def test_view():
    c = build()
    got = {(r[0], r[1]) for r in c.execute("SELECT question_id, reason FROM funda_bank_v2")}
    assert got == {(1, "judge"), (3, "judge"), (2, "wordplay"), (4, "wordplay")}, got
    assert db.funda_bank_v2_counts(c) == {"judge": 2, "wordplay": 2}


if __name__ == "__main__":
    test_view()
    print("1/1 passed")
