# Results

File names are `YYYYMMDD-HHMM-<what>-<tag>`. Each answer run is a `.jsonl` file (one answer per line, with its passages, citations, flags and timings) plus a `.summary.json`.

## Sealed evaluations

Each question set was written from the corpus and committed before the system was run on it. Then the answers from every run were shuffled together with the run names hidden, and two LLM graders checked each one against the corpus using [`eval/RUBRIC.md`](../eval/RUBRIC.md). An answer is *fully right* only if both graders say yes, and *main point right* only if neither says no.

```bash
python eval/score_sealed.py heldout5 gpu8 gpu16
```

| Set | Code | Run | Main point | Fully right | Files |
|---|---|---|---:|---:|---|
| `heldout7` (104 Q) | 5ff58ea | gemma4:12b | 91.3% | 82.7% | `20261206-0434-answers-s7-cand-gpu16-heldout7*` |
| | | qwen3.5:4b | 86.5% | 67.3% | `20261206-0442-answers-s7-cand-gpu8-heldout7*` |
| | 5ff58ea, new steps off | gemma4:12b | 91.3% | 81.7% | the `draft` field of the same file |
| | | qwen3.5:4b | 85.6% | 65.4% | the `draft` field of the same file |
| `heldout6` (103 Q) | 1f898d0 | gemma4:12b | 92.2% | 82.5% | `20261205-0208-answers-s6-base-gpu16-heldout6*` |
| | | qwen3.5:4b | 91.3% | 71.8% | `20261205-0224-answers-s6-base-gpu8-heldout6*` |
| | 1386a85 | gemma4:12b | 93.2% | 83.5% | `20261205-0306-answers-s6-fix-gpu16-heldout6*` |
| | | qwen3.5:4b | 92.2% | 71.8% | `20261205-0335-answers-s6-fix-gpu8-heldout6*` |
| `heldout5` (98 Q) | 1f898d0 | gemma4:12b | 91.8% | 82.7% | `20261126-2100-answers-sealed-gpu16-heldout5*` |
| | | qwen3.5:4b | 89.8% | 72.4% | `20261126-2115-answers-sealed-gpu8-heldout5*` |
| `heldout4` (58 Q) | d8d1d84 | gemma4:12b | 98.3% | 93.1% | `20261126-1832-answers-sealed-gpu16-heldout4*` |
| | | qwen3.5:4b | 96.6% | 84.5% | `20261126-1843-answers-sealed-gpu8-heldout4*` |
| `heldout3` (99 Q) | a6a2c02 | gemma4:12b | 96.0% | 92.9% | `20261126-1440-answers-final-gpu16-heldout3*` |
| | | qwen3.5:4b | 90.9% | 81.8% | `20261126-1443-answers-final-gpu8-heldout3*` |
| | earlier code | qwen3.5:4b | 91.9% | 78.8% | `20261125-1744-answers-baseline-heldout3*` |

The blind batches, both graders' verdicts (each with a note and an evidence quote), the run mapping and the scores are in `sealed/`.

The heldout4 and heldout5 runs shared the GPU with another workload, so the reranker ran on the CPU (fp32 instead of fp16). That puts total latency in those files at ~10 s; generation p50 was 1.4 s (16 GB) and 0.7–0.8 s (8 GB).

heldout7 measures two steps added in 5ff58ea: a check in code that appends, word for word, the lines of a guide-page list the answer left out (`complete.py`), and a second lookup for the part of a several-part question that the first answer leaves out. Answers were not stable from run to run on 2026-12-06 (26 of 103 answers of qwen3.5:4b changed wording with the same passages and prompt), so the comparison is made inside one run: every row stores the answer before the two steps (`draft`), and the graders judged the draft, the draft with only the list check, and the final answer of each question in the same batch. The list check changed 3 answers of each model and moved one from partly to fully right on each. The second lookup added nothing for gemma4:12b; for qwen3.5:4b it added to 4 answers and moved one from wrong to fully right. No answer got worse and nothing was added to an unanswerable question. heldout7 is the first set graded with the multi-part rule in `eval/RUBRIC.md` (a wrongly answered part makes the answer wrong), so its scores are not directly comparable with the sets above it. The draft already includes two other changes in 5ff58ea: citation markers such as `[1, 3]` are now read as two markers (answers of gemma4:12b citing a gold page: 92.7% in the run before the change, 96.3% in the run after; two separate runs), and a question about family accompanying a visa holder keeps the family's guide page (not triggered in this set). Runs of a52a714 (the code of 1386a85) on the same set, made back to back with these (`*s7-base-*`), were not graded; they give the latency comparison: total p50 2.52 s / p95 4.88 s before and 2.57 s / 5.33 s after for gemma4:12b, 1.26 s / 2.43 s and 1.27 s / 2.84 s for qwen3.5:4b. The authors of heldout7 were asked to weight it towards lists whose items carry conditions and questions with two asked parts, the cases these steps target, so the gain on ordinary questions is smaller than here. On the 20 already graded answers of sets 3-6 that the list check changes, two graders moved 15 from partly to fully right and 1 from fully right to partly (fixed before heldout7 was run); those sets were used during development, and that round and the development runs on heldout6 are in `dev/`. Grading caveats for heldout7: the graders' brief described the appended list block, so that variant was recognisable; five graders listed the file names in `sealed/` (none opened another file).

heldout6 compares 1f898d0 with 1386a85 (search once per part of a multi-part question; add the guide page of a visa code the draft names). The change makes no measurable difference: with gemma4:12b two questions got better and one worse, with qwen3.5:4b four better and four worse. A second gemma4:12b run on 1f898d0 (`20261205-0239-answers-s6-base-gpu16r-heldout6*`) gave the same 103 answers as the first. Generation in the gemma4:12b run on 1386a85 was about four times slower across all questions (p50 6.7 s against 1.5 s). That was the shared GPU, not the change: both versions were run again one after the other on 2026-12-06 (`20261206-0102-answers-s6-base-gpu16-rerun-heldout6*`, `20261206-0057-answers-s6-fix-gpu16-rerun-heldout6*`) and generation p50 was 2.05 s on 1f898d0 and 2.07 s on 1386a85. Total latency was 2.2 s p50 / 4.0 s p95 on 1f898d0 and 2.4 s / 5.0 s on 1386a85; the 13 questions that are searched once per part take about 1.4 s longer. In these two runs the reranker was on the GPU (fp16), not the CPU as on 2026-12-05, and 39 of the 103 answers differ from the graded ones, so they are timing runs only and were not graded.

The eight heldout6 graders shared one scratch folder. One of them (batch 3, grader B) saw the other grader's total counts for its batch, not the verdicts, and then changed three of its own verdicts. Undoing those three changes moves fully right for qwen3.5:4b from 74 to 75 on both 1f898d0 and 1386a85 and changes nothing else. The graders read the PDFs as plain text extracted per page; the apostille authority list is interleaved in that text.

heldout5 was written to avoid the angles of the earlier sets, and has more multi-part, table and cross-document questions; it scores lower than heldout4.

## Other runs

Everything else in this folder is development runs on `golden.yaml`, `heldout.yaml` and `heldout2.yaml`, kept as they were. Those sets were used while building the system, so their scores are in-sample.
