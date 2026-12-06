"""Rubric integrity check for every V3 question (no model, no API call).

For each question: (1) the reference answer must pass its own rubric; (2) for a document
question, every key fact's pattern must match the source document text, and every quoted
sentence in the reference must appear verbatim; (3) for P01-P60, every key fact has a verbatim
evidence quote (EVIDENCE) that its pattern matches. General-knowledge questions can only be
checked against their reference; those used in V3 were reviewed by hand (see PROTOCOL.md).
Run: python results/v3/rubric_integrity.py > results/v3/rubric_integrity.json
"""
import json, os, re, sys
from pathlib import Path

sys.path.insert(0, os.getcwd())
from app.tracking.benchmark_v3 import EXCLUDED_QUESTIONS, FLAGGED_QUESTIONS, UNVERIFIED_QUESTIONS, question_bank, scenarios
from app.tracking.rubrics import evaluate, has_fact, normalize
from app.tracking.rubrics_v3_pref import EVIDENCE

norm = lambda text: re.sub(r"\s+", " ", text)
docs = {p.name: norm(normalize(p.read_text(encoding="utf-8"))) for p in Path("data/sample_docs").glob("*.md")}  # marked as an answer would be
bank = question_bank()
used = sorted({q for s in scenarios() for q in s.workload})
out = {"questions": len(bank), "used_in_workloads": len(used), "reference_fails_own_rubric": [],
       "key_fact_not_in_source": [], "quote_not_verbatim": [], "evidence_problems": [],
       "general_knowledge_used": [], "flagged": sorted(FLAGGED_QUESTIONS), "unverified": sorted(UNVERIFIED_QUESTIONS)}
for qid, q in bank.items():
    if not evaluate(q.rubric.reference, q.rubric).correct:
        out["reference_fails_own_rubric"].append(qid)
    sources = [d for d in docs if d in q.source]
    if not sources:
        if qid in used:
            out["general_knowledge_used"].append(qid)
        continue
    text = " ".join(docs[d] for d in sources)
    for fact in q.rubric.key_facts:
        if not has_fact(text, fact):
            out["key_fact_not_in_source"].append([qid, fact.label])
    for quote in re.findall(r'"([^"]{25,})"', q.rubric.reference):
        if norm(normalize(quote)).strip() not in text:
            out["quote_not_verbatim"].append([qid, quote[:60]])
    if qid.startswith("P"):
        for fact in q.rubric.key_facts:
            quote = EVIDENCE.get(qid, {}).get(fact.label)
            if not quote or norm(normalize(quote)).strip() not in text or not has_fact(normalize(quote), fact):
                out["evidence_problems"].append([qid, fact.label])
missing = {q for q, _ in out["key_fact_not_in_source"]}
out["every_failing_question_is_excluded"] = missing <= EXCLUDED_QUESTIONS
out["workloads_use_excluded"] = sorted(set(used) & EXCLUDED_QUESTIONS)
print(json.dumps(out, indent=1))
