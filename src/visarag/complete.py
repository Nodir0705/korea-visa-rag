"""Completeness check for lists copied from a visa guide page.

The generator is told to give every item of a list, but a small model still drops items and,
more often, the condition printed under an item ("※ The employer's income should be three
times ..."). The guide pages have a fixed outline: every route or case has an "Eligibility"
and a "Required documents" block, one item or note per line. That makes the check a job for
code, not for a second model call:

1. Only for questions about required documents or eligibility.
2. Find the block the answer is listing: the block of a cited guide passage whose lines the
   answer reproduces.
3. A note printed under an item the answer names (a condition, a threshold, the accepted forms)
   is appended word for word if the answer left it out.
4. If the answer names all but one or two of a document list's items, or the question plainly
   asks what a named case must submit, the answer is meant to be the whole list, and the items
   it left out are appended too. An answer that names only some items is
   answering a narrower question ("which documents prove the relationship") and gets no extra
   items; neither does a question about a difference or a part of the list.

Nothing is removed or reworded, and nothing is added from a block the answer did not use, so
the check cannot introduce a claim that is not on the page for the case the model chose.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"
MARKER = re.compile(r"\[(\d+)\]")
HEADING = re.compile(r"^(#{2,6})\s+(.*)$")
WORD = re.compile(r"[A-Za-z]{3,}|\d[\d,.]*\d|\d")
STOP = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "been", "being", "have", "has",
    "had", "not", "but", "you", "your", "his", "her", "their", "its", "who", "whom", "which", "what", "when",
    "where", "will", "would", "should", "shall", "must", "may", "can", "could", "any", "all", "each", "other",
    "such", "than", "then", "also", "into", "onto", "per", "via", "one", "out", "about", "above", "below",
    "under", "over", "between", "within", "without", "does", "did",
})

# Questions about the documents to submit, or about who is eligible.
ASK_DOCS = re.compile(
    r"\b(documents?|papers?|paperwork|certificates?)\b|\b(submit|submitted|hand in|provide|prepare|attach)\b",
    re.IGNORECASE,
)
ASK_ELIGIBLE = re.compile(
    r"\b(eligib\w+|qualif\w+|who can|who may|who is|who are|covered|covers)\b",
    re.IGNORECASE,
)
# Notes printed under almost every list; a complete answer does not need them.
GENERIC_NOTE = re.compile(
    r"request (for )?additional documents|additional documents (may|can|could) be requested|power of attorney|"
    r"\brepresentative\b|for more information|hi ?korea",
    re.IGNORECASE,
)
ALTERNATIVE = re.compile(r"^[-*※•＊\s]*(when|if|in case|in the case|where|for (those|a|an|the))\b", re.IGNORECASE)
PREAMBLE = re.compile(r"^you are eligible to apply for this visa if you are\b", re.IGNORECASE)
SUBHEAD = re.compile(r"^\s*[<\[【].{3,120}[>\]】]\s*$")
# The question asks for a part of the list or for a difference between two lists.
PART_OF_LIST = re.compile(
    r"\b(extra|additional(ly)?|compared?|comparison|differ\w*|instead|other than|besides|apart from|which of|which one|"
    r"\w+-specific|common|only|to (prove|show|verify|demonstrate|confirm)|proof of|as (proof|evidence))\b",
    re.IGNORECASE,
)
# The question plainly asks for everything a case requires ("what must X submit ... (Case 4)?").
WHOLE_LIST_ASKED = re.compile(
    r"\bwhat (documents? )?(must|does|do|should|will|would)\b(?!.*\b(about|regarding|concerning)\b).{0,140}?"
    r"\b(submit|have to submit|need to submit)\b",
    re.IGNORECASE,
)
NOT_STATED = re.compile(r"\b(not (specified|stated|listed|mentioned|given|provided)|do(es)? not (specify|state|list|mention|say))\b",
                        re.IGNORECASE)
CASE = re.compile(r"\bcase\s*(\d{1,2})\b", re.IGNORECASE)
ROUTE_WORDS = (
    (re.compile(r"\b(embass(y|ies)|consulates?|diplomatic missions?)\b", re.IGNORECASE), "Embassy visa application"),
    (re.compile(r"\b(ccvi|confirmation of visa issuance|visa issuance confirmation)\b", re.IGNORECASE),
     "Visa Issuance Confirmation (CCVI) application"),
    (re.compile(r"\be-?visa\b", re.IGNORECASE), "E-visa application"),
)

LINE_COVERED = 0.6  # share of a line's content words that must be in the answer
WHOLE_LIST = 0.7  # an answer naming this share of a document list (and missing at most WHOLE_LIST_GAP items)
WHOLE_LIST_GAP = 2  # is giving the whole list
NOTE_LEAD = "-*※•＊"
NUMBERED = re.compile(r"^(\d{1,2}[.)]\s|[" + CIRCLED + "])")
MAX_ADDED = 14  # never append more lines than this; a longer gap means the answer is about something else


def content_words(text: str) -> list[str]:
    """Content words of a text, cut to six letters so that inflected forms match."""
    return [w.lower()[:6] for w in WORD.findall(text) if w.lower() not in STOP]


@dataclass
class Item:
    """One numbered item (or one plain line) of a block, with the notes printed under it."""
    head: str
    notes: list[str] = field(default_factory=list)
    group: int = 0  # 0 = the list itself; 1.. = a variant under a "< ... >" sub-heading


@dataclass
class Block:
    kind: str  # "documents" or "eligible"
    path: str  # "Embassy visa application > Embassy visa application — Case 2"
    items: list[Item]
    numbered: bool = False  # the block numbers its items (①, 1.), so other lines are notes


def blocks(body: str) -> list[Block]:
    """The "Required documents" and "Eligibility" blocks of a guide passage."""
    out: list[Block] = []
    stack: list[tuple[int, str]] = []
    cur: Block | None = None
    group = 0
    for raw in body.splitlines():
        line = raw.strip()
        m = HEADING.match(line)
        if m:
            level, title = len(m.group(1)), m.group(2).strip()
            stack = [(lv, t) for lv, t in stack if lv < level] + [(level, title)]
            kind = "documents" if title == "Required documents" else "eligible" if title == "Eligibility" else ""
            cur = Block(kind, " > ".join(t for _, t in stack[:-1]), []) if kind else None
            group = 0
            if cur is not None:
                out.append(cur)
            continue
        if cur is not None and not cur.items and line:
            cur.numbered = bool(NUMBERED.match(line))
        if cur is None or not line or PREAMBLE.match(line):
            continue
        if SUBHEAD.match(line):
            group += 1
            cur.items.append(Item(line, [], group))
            continue
        prev = cur.items[-1] if cur.items and not SUBHEAD.match(cur.items[-1].head) else None
        if cur.kind == "documents":
            is_note = prev is not None and cur.numbered and not NUMBERED.match(line)
        else:
            is_note = prev is not None and line[0] in NOTE_LEAD
        if is_note:
            prev.notes.append(line)  # a note or sub-item of the item above
        else:
            cur.items.append(Item(line, [], group))
    return [b for b in out if b.items]


def _coverage(line: str, answer: set[str]) -> float:
    words = content_words(line)
    return sum(w in answer for w in words) / len(words) if words else 1.0


def _named(items: list[Item], answer: set[str]) -> list[bool]:
    """Which items the answer names. Words that several items share ("copy", "certificate") say
    nothing about which item is meant, so an item counts as named by the words only it has."""
    heads = [set(content_words(it.head)) for it in items]
    out = []
    for i, words in enumerate(heads):
        own = {w for w in words if not any(w in other for j, other in enumerate(heads) if j != i)}
        pool = own if len(own) >= 2 else words
        need = LINE_COVERED if len(own) >= 2 else 0.8
        out.append(bool(pool) and sum(w in answer for w in pool) / len(pool) >= need)
    return out


def _missing(block: Block, answer: set[str], question: set[str], items_too: bool,
             asked_whole: bool = False) -> tuple[int, list[str]]:
    """(lines of the block the answer reproduces, lines to append)."""
    used = {0}
    for it in block.items:
        if it.group and not SUBHEAD.match(it.head) and _coverage(it.head, answer) >= LINE_COVERED:
            used.add(it.group)
    items = [it for it in block.items if it.group in used and not SUBHEAD.match(it.head)]
    named = _named(items, answer)
    absent = len(items) - sum(named)
    whole = items_too and block.kind == "documents" and absent > 0 and (
        asked_whole or (absent <= WHOLE_LIST_GAP and sum(named) >= 3 and sum(named) >= WHOLE_LIST * len(items)))
    covered, add = 0, []
    for it, has_head in zip(items, named):
        notes = [ln for ln in it.notes if not GENERIC_NOTE.search(ln)]
        if block.kind == "eligible":
            notes = [ln for ln in notes if ln[0] == "※"]  # conditions only, never the other categories
        gaps = [ln for ln in notes if _coverage(ln, answer) < LINE_COVERED]
        covered += has_head + len(notes) - len(gaps)
        if len(gaps) < len(notes):
            # The answer gives one of the item's alternatives ("- when making investment in kind, ...");
            # the alternatives for other situations are not missing.
            gaps = [ln for ln in gaps if not ALTERNATIVE.match(ln)]
        if _coverage(it.head, question) >= LINE_COVERED:
            continue  # the question itself names this item (often to set it aside)
        if has_head and gaps:
            add.append(" ".join([it.head, *gaps]))
        elif not has_head and whole and not GENERIC_NOTE.search(it.head):
            add.append(" ".join([it.head, *notes]))
    return covered, add


def list_guard(question: str, text: str, hits: list) -> tuple[str, list[str]]:
    """Append the lines of a guide list that the answer left out. ``hits`` are the passages the
    answer's ``[n]`` markers point at (objects with ``source`` and ``body``)."""
    kinds = set()
    if ASK_DOCS.search(question):
        kinds.add("documents")
    if ASK_ELIGIBLE.search(question):
        kinds.add("eligible")
    first = re.split(r"(?<=[.!?])\s+|\n+", text.strip(), maxsplit=1)[0] if text.strip() else ""
    if not kinds or NOT_STATED.search(first):
        return text, []
    answer, asked = set(content_words(text)), set(content_words(question))
    items_too = not PART_OF_LIST.search(question)
    cases = set(CASE.findall(question))
    # Only with the case named can the block be told apart from its neighbours with certainty.
    asked_whole = items_too and bool(cases) and bool(WHOLE_LIST_ASKED.search(question))
    routes = [name for rx, name in ROUTE_WORDS if rx.search(question)]
    added: list[str] = []
    for n in sorted({int(x) for x in MARKER.findall(text) if 1 <= int(x) <= len(hits)}):
        h = hits[n - 1]
        if getattr(h, "source", "") != "page":
            continue
        for kind in sorted(kinds):
            cands = [b for b in blocks(h.body) if b.kind == kind]
            if cases and any(set(CASE.findall(b.path)) & cases for b in cands):
                cands = [b for b in cands if set(CASE.findall(b.path)) & cases]
            if len(routes) == 1 and any(routes[0] in b.path for b in cands):
                cands = [b for b in cands if routes[0] in b.path]
            scored = sorted(((*_missing(b, answer, asked, items_too, asked_whole), i) for i, b in enumerate(cands)),
                            key=lambda t: -t[0])
            if not scored or scored[0][0] < 2:
                continue  # the answer is not listing any block of this passage
            if len(scored) > 1 and scored[1][0] == scored[0][0]:
                continue  # two cases fit equally well: do not guess which one was meant
            add = scored[0][1]
            if add and len(add) <= MAX_ADDED:
                added += [f"- {ln} [{n}]" for ln in add]
    if not added:
        return text, []
    lead = "The same list in the guide also has:"
    return f"{text.rstrip()}\n{lead}\n" + "\n".join(added), [f"list_completed_{len(added)}"]
