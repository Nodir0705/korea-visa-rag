"""Build blind grading batches from answer runs.

    python eval/make_blind.py heldout7 4 gpu16=results/A.jsonl gpu16-fix=results/B.jsonl ...

Every run's answers are pooled; identical (question, answer) pairs are graded once. A run given as
``name=path:draft`` takes the ``draft`` field of the file (the answer before the second lookup and
the list check), and ``name=path:draft+list`` takes the draft with only the list check applied, so
one evaluation run yields the answer with and without each new step.

All answers to one question go into the same batch, so the same pair of graders judges every
variant of it. Writes results/sealed/<set>-blind-<n>.json and <set>-mapping.json (or, when the
first argument is a path prefix, <prefix>-blind-<n>.json and <prefix>-mapping.json).
"""
import hashlib
import json
import random
import re
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load(spec: str) -> list[dict]:
    path, _, variant = spec.partition(":")
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not variant:
        return rows
    from visarag.complete import list_guard

    out = []
    for r in rows:
        text = r.get("draft") or r["answer"]
        if variant == "draft+list":
            hits = [types.SimpleNamespace(source=p.get("source", "pdf"), body=p["snippet"]) for p in r["passages"]]
            text = list_guard(r["question"], text, hits)[0]
        elif variant != "draft":
            raise SystemExit(f"unknown variant {variant!r}")
        out.append({**r, "answer": text})
    return out


def main() -> None:
    name, n_batches, specs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    items: dict[str, dict] = {}
    by_question: dict[str, list[str]] = {}
    mapping = []
    for spec in specs:
        run, _, where = spec.partition("=")
        for r in load(where):
            gid = hashlib.sha256(f"{r['question']}\n{r['answer']}".encode()).hexdigest()[:12]
            mapping.append({"run": run, "id": r["id"], "h": gid})
            if gid not in items:
                cited = {int(n) for n in re.findall(r"\[(\d+)\]", r["answer"])}
                items[gid] = {
                    "gid": gid,
                    "type": r["type"],
                    "question": r["question"],
                    "reference": r.get("reference", ""),
                    "answer": r["answer"],
                    "cited_passages": [{"n": p["n"], "title": p["title"], "page": p["page"]}
                                       for p in r["passages"] if p["n"] in cited],
                }
                by_question.setdefault(r["id"], []).append(gid)
    rng = random.Random(7)
    questions = sorted(by_question)
    rng.shuffle(questions)
    batches: list[list[dict]] = [[] for _ in range(n_batches)]
    for q in questions:  # fill the emptiest batch, one whole question at a time
        target = min(batches, key=len)
        group = [items[g] for g in by_question[q]]
        rng.shuffle(group)
        target.extend(group)
    out = ROOT / "results" / "sealed"
    if "/" in name:  # a path prefix instead of a set name: write there (used for development rounds)
        out, name = Path(name).parent, Path(name).name
    for i, batch in enumerate(batches, 1):
        (out / f"{name}-blind-{i}.json").write_text(json.dumps(batch, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / f"{name}-mapping.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(items)} unique answers for {len(questions)} questions in {n_batches} batches: {[len(b) for b in batches]}")


if __name__ == "__main__":
    main()
