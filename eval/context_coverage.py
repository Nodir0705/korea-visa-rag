"""Share of answerable questions whose gold documents (and pages) all reached the generator.

    python eval/context_coverage.py results/<run>.jsonl [...]

Needs no grader: it reads the passages saved with each answer. A question with several gold
documents counts as covered only if every one of them is in the context.
"""
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
names = {}
for line in (ROOT / "data/parsed/catalog.jsonl").read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    names[row["sha12"]] = row["file_name"]


def in_context(gold: dict, passages: list[dict]) -> bool:
    doc = gold["doc"]
    if doc.startswith("page-"):
        return any(p["file_name"] == doc[5:] + ".md" for p in passages)
    pages = set(gold.get("pages") or [])
    return any(
        p["file_name"] == names.get(doc) and (not pages or pages & set(p["pages"] or [p["page"]])) for p in passages
    )


for path in sys.argv[1:]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    by_type = collections.defaultdict(lambda: [0, 0])
    missed = []
    for r in rows:
        if not r["gold"]:
            continue
        ok = all(in_context(g, r["passages"]) for g in r["gold"])
        by_type[r["type"]][0] += ok
        by_type[r["type"]][1] += 1
        if not ok:
            missed.append(r["id"])
    full = sum(v[0] for v in by_type.values())
    n = sum(v[1] for v in by_type.values())
    print(f"{Path(path).name}: all gold in context {full}/{n} = {full / n:.1%}")
    print("  " + "  ".join(f"{t} {a}/{b}" for t, (a, b) in sorted(by_type.items())))
    print("  missed:", " ".join(missed))
