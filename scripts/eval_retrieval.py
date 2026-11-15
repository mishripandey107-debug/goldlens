"""Tiny retrieval evaluation: does the right document show up in the top-k for known questions?

Run:  python scripts/eval_retrieval.py
Put this number in your README / resume ("hit@4 = X% on a hand-written test set").
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402
from src.retriever import Retriever  # noqa: E402

# (question, substring that must appear in at least one retrieved chunk)
TESTS = [
    ("What is a gold token?", "digital token on a blockchain whose value is tied to physical gold"),
    ("How much gold does one BIGOD token represent?", "250 grams"),
    ("What is the total supply of BIGOD?", "2,500,000"),
    ("Which blockchain is BIGOD built on?", "BNB"),
    ("Who is the custodian of the gold?", "AIIONGOLD"),
    ("What is a smart contract?", "program stored on a blockchain"),
    ("What does BEP-20 mean?", "BEP-20"),
    ("What is proof of reserve?", "Proof of Reserve"),
    ("What are the risks of gold tokens?", "Custody risk"),
    ("How is a gold token different from a stablecoin?", "stablecoin"),
    ("What does 24 karat mean?", "99.9 percent"),
    ("What is a private key?", "secret number"),
]

r = Retriever.load(config.INDEX_DIR)
hits = 0
for q, needle in TESTS:
    ok = any(needle.lower() in h.text.lower() for h in r.search(q, k=config.TOP_K))
    hits += ok
    print(("PASS " if ok else "FAIL ") + q)
print(f"\nhit@{config.TOP_K}: {hits}/{len(TESTS)} = {hits / len(TESTS):.0%}  (backend: {r.backend})")
