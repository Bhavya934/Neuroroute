"""The preference question set (P01-P60) and its rubrics.

For every question: the reference answer must be marked correct, every key fact
must be backed by a verbatim quote from one of the question's source documents,
and a plausible wrong answer must not be marked correct. No model and no
network call is involved: marking is the regular-expression ``evaluate``.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest

from app.tracking.rubrics import COMPETITIVE_QUERIES, evaluate, has_fact, normalize
from app.tracking.rubrics_v3 import V3_QUERIES
from app.tracking.rubrics_v3_pref import EVIDENCE, PREFERENCE_QUERIES

BY_ID = {query.id: query for query in PREFERENCE_QUERIES}

SAMPLE_DOCS = {
    "01_plans_and_pricing.md",
    "02_api_rate_limits.md",
    "03_sla_and_support.md",
    "04_security_and_data.md",
    "05_billing_and_refunds.md",
}
DOCS_DIR = Path(__file__).resolve().parents[1] / "data" / "sample_docs"
DOC_TEXT = {name: " ".join((DOCS_DIR / name).read_text(encoding="utf-8").split()) for name in SAMPLE_DOCS}


def _flat(text: str) -> str:
    return " ".join(text.split())


def _parts(query):
    return [part.strip() for part in query.source.split(",")]


# --------------------------------------------------------------------------- #
# Plausible wrong answers (a swapped number, plan or rule)
# --------------------------------------------------------------------------- #

WRONG = {
    "P01": [
        "Yes, the 20% discount applies to all three plans, and Enterprise is billed monthly.",
        "The annual discount is 15% on Starter and Pro; Enterprise is negotiated with sales and "
        "billed monthly.",
    ],
    "P02": ["The trial gives you the Starter plan: 2 projects and 10 GB of storage for 14 days."],
    "P03": ["Starter includes 100 GB, Pro 1 TB and Enterprise 10 TB; extra bandwidth costs $0.08 per GB."],
    "P04": ["Pro is $39 a month versus $12 for Starter, and it gives you 10 projects and 100 GB."],
    "P05": ["Pro includes 1 TB of bandwidth; the extra costs $0.08 per GB and is charged immediately."],
    "P06": ["Enterprise adds phone support, IP allow-listing and backups kept for 30 days."],
    "P07": ["The cheapest plan is Starter at $10 a month with 5 projects, 20 GB of storage and email support."],
    "P08": ["Enterprise includes 1 TB of storage and 10 TB of bandwidth, from $299 a month."],
    "P09": ["Pro allows 100,000 requests per day and 10 keys; Enterprise 1,000,000 per day and 50 keys."],
    "P10": [
        "Yes, 429 responses count toward the daily total; the longest wait is 60 seconds.",
        "They do count against the quota, and the backoff caps at 64 seconds.",
    ],
    "P11": ["The header gives the time of day the limit resets; give up after three retries."],
    "P12": ["The burst lets you go 50% over for a minute; a temporary increase doubles your limit for 30 days."],
    "P13": [
        "Yes, Pro allows single uploads up to 5 GB, so one request is fine.",
        "No, the Pro limit is 1 GB; use the multipart endpoint with 5 MB to 100 MB parts.",
    ],
    "P14": [
        "Limits are shared across the account, so the three services split 60 requests per minute, "
        "and Starter allows only 3 keys.",
    ],
    "P15": ["An Enterprise key allows 600 requests per minute, 250,000 per day and 2 GB single uploads."],
    "P16": ["Starter allows 100 requests per minute and 1 GB uploads; Pro 1,000 per minute and 5 GB."],
    "P17": ["Yes, Enterprise can request three times its 600 per-minute limit with 48 hours' notice."],
    "P18": [
        "A Pro customer gets 50% and an Enterprise customer 25%.",
        "Pro earns 10% and Enterprise earns 30%.",
    ],
    "P19": ["Yes, Pro earns a 10% credit at 99.95%, and Enterprise would get 30%."],
    "P20": ["Pro gets phone support within 24 hours; Enterprise within 4 hours."],
    "P21": ["Support responds within 1 hour, and an incident report follows within 30 days."],
    "P22": [
        "99.92% earns a 30% credit and 99.85% earns a 50% credit.",
        "99.92% gets 30%, while 99.85% gets 10%.",
    ],
    "P23": ["Yes, Pro support runs 24/7 and Pro commits to 99.99% uptime."],
    "P24": ["The 10% credit applies, and the maintenance window counts as downtime."],
    "P25": ["Severity 3 is degraded service with a 1-hour response; Pro gets a reply within 24 hours."],
    "P26": ["Data is encrypted with AES-128 at rest and TLS 1.2 in transit; keys are rotated yearly."],
    "P27": ["Yes, you can switch the region from the project settings; data is replicated to all four regions."],
    "P28": [
        "Reports are acknowledged within 24 hours; critical issues are fixed within 30 days and others within 90 days.",
    ],
    "P29": ["Make the contractor a Viewer; Viewers can deploy but cannot change members."],
    "P30": ["Enterprise backs up daily and keeps backups for 30 days; 100 GB takes about an hour."],
    "P31": ["Yes, Starter keeps audit logs for 7 days, and Pro keeps them for 90 days."],
    "P32": ["Yes, Starter takes weekly backups kept for 7 days, so you can restore it."],
    "P33": ["It is removed from live systems within 7 days and from backups within 90 days."],
    "P34": ["No, two-factor authentication is optional for Viewers, and Viewers can deploy projects."],
    "P35": ["Yes, there's a Delhi region you can switch to any time; backups are always stored in Virginia."],
    "P36": ["Acme Cloud retries after 1 day and 2 days, then suspends the account immediately."],
    "P37": ["Projects stay online for 7 more days, and data is kept for 60 days once paused."],
    "P38": ["Yes, monthly plans are refundable within 30 days, and the service stops immediately."],
    "P39": ["UPI is not accepted, and prices include 18% GST."],
    "P40": ["You're billed on the 1st of each month; invoices go to every member and are due in 30 days."],
    "P41": ["You get a partial refund minus a 15% fee, credited to your account within 30 days."],
    "P42": ["No, GST numbers can't be shown; invoices go to all Editors and the GST rate is 12%."],
    "P43": ["Yes, Pro customers can pay by bank transfer or PayPal."],
    "P44": ["Yes, you'll get a pro-rated refund for the unused half, and data is deleted within 30 days."],
    "P45": ["Annual Pro has a 10% discount, and after 30 days annual plans are not refundable at all."],
    "P46": ["No, bank transfer isn't accepted, and Enterprise is billed monthly."],
    "P47": ["Yes, the overage is refunded along with the plan fee; storage overage is $0.05 per GB."],
    "P48": ["Yes, the card you entered is charged automatically for Pro; you can pay by card or PayPal."],
    "P49": ["Storage overage is $0.05 per GB, so 800 GB over; you can request a refund within 7 days."],
    "P50": ["Overage is charged immediately when it happens, and plan fees on the 1st of each month."],
    "P51": ["Starter allows 3 projects and 3 keys; Pro allows 10 projects and 10 keys."],
    "P52": ["The Pro plan, at $49 a month, has no daily cap.", "Enterprise, from $299 a month, has a 1,000,000 daily cap."],
    "P53": ["Pro at $49 meets both: 1,000 per minute and 5 GB uploads."],
    "P54": ["Pro commits to 99.5% for $49 and Enterprise to 99.9% from $299."],
    "P55": ["Enterprise adds IP allow-listing and hardware security keys; audit logs are kept for 90 days."],
    "P56": ["No, the trial has no backups.", "The trial is Starter, which backs up weekly and keeps backups 7 days."],
    "P57": ["Enterprise allows 600 requests per minute; severity 1 gets a response within 1 hour."],
    "P58": ["No, single uploads are capped at 2 GB, and data is replicated to Virginia."],
    "P59": ["Enterprise commits to 99.9% uptime and backs up daily; 500 GB takes about an hour."],
    "P60": ["Yes, Editors can cancel and update the card from the billing page."],
}

#: Wrong answers that a key-fact check alone would pass; a forbidden pattern must catch them.
MUST_BE_FORBIDDEN = {
    "P01": [WRONG["P01"][0]],
    "P10": [WRONG["P10"][0]],
    "P13": [WRONG["P13"][0]],
    "P14": WRONG["P14"],
    "P18": [WRONG["P18"][0]],
    "P19": WRONG["P19"],
    "P22": [WRONG["P22"][1]],
    "P23": WRONG["P23"],
    "P24": WRONG["P24"],
    "P27": WRONG["P27"],
    "P29": WRONG["P29"],
    "P34": WRONG["P34"],
    "P38": WRONG["P38"],
    "P39": WRONG["P39"],
    "P43": WRONG["P43"],
    "P44": WRONG["P44"],
    "P46": WRONG["P46"],
    "P47": WRONG["P47"],
    "P48": WRONG["P48"],
    "P52": [WRONG["P52"][0]],
    "P53": WRONG["P53"],
    "P56": [WRONG["P56"][0]],
    "P58": WRONG["P58"],
    "P60": WRONG["P60"],
}


def _cases(samples):
    return [(qid, answer) for qid, answers in samples.items() for answer in answers]


# --------------------------------------------------------------------------- #
# (a) The set as a whole
# --------------------------------------------------------------------------- #


def test_sixty_unique_ids_in_order():
    ids = [query.id for query in PREFERENCE_QUERIES]
    assert ids == [f"P{n:02d}" for n in range(1, 61)]
    assert len(set(ids)) == 60


def test_categories_and_sources():
    for query in PREFERENCE_QUERIES:
        assert query.category == "moderate_reasoning", query.id
        parts = _parts(query)
        assert parts and all(part in SAMPLE_DOCS for part in parts), query.id
    used = Counter(part for query in PREFERENCE_QUERIES for part in _parts(query))
    assert set(used) == SAMPLE_DOCS


def test_two_to_four_key_facts_with_unique_labels():
    for query in PREFERENCE_QUERIES:
        assert 2 <= len(query.rubric.key_facts) <= 4, query.id
        labels = [f.label for f in query.rubric.key_facts + query.rubric.extra_facts]
        assert len(labels) == len(set(labels)), query.id


def test_no_duplicate_questions_and_none_from_earlier_sets():
    def canon(text):
        return " ".join(text.lower().split())

    texts = [canon(query.query) for query in PREFERENCE_QUERIES]
    assert len(set(texts)) == len(texts)
    earlier = {canon(query.query) for query in V3_QUERIES + COMPETITIVE_QUERIES}
    assert not earlier.intersection(texts)
    assert not {query.id for query in V3_QUERIES + COMPETITIVE_QUERIES} & set(BY_ID)


# --------------------------------------------------------------------------- #
# (b) References
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("query", PREFERENCE_QUERIES, ids=lambda query: query.id)
def test_reference_answer_is_marked_correct(query):
    result = evaluate(query.rubric.reference, query.rubric)
    assert result.correct, (query.id, result.facts_missing, result.forbidden_found)
    assert not result.forbidden_found


@pytest.mark.parametrize("query", PREFERENCE_QUERIES, ids=lambda query: query.id)
def test_reference_quotes_the_documents_exactly(query):
    quotes = re.findall(r'"([^"]+)"', query.rubric.reference)
    assert quotes, query.id
    for quote in quotes:
        assert any(_flat(quote) in DOC_TEXT[part] for part in _parts(query)), (query.id, quote)


# --------------------------------------------------------------------------- #
# (c) Evidence
# --------------------------------------------------------------------------- #


def test_every_key_fact_has_evidence():
    assert set(EVIDENCE) == set(BY_ID)
    for qid, query in BY_ID.items():
        assert set(EVIDENCE[qid]) == {fact.label for fact in query.rubric.key_facts}, qid


@pytest.mark.parametrize("query", PREFERENCE_QUERIES, ids=lambda query: query.id)
def test_evidence_is_verbatim_and_supports_the_fact(query):
    reference = normalize(query.rubric.reference)
    for fact in query.rubric.key_facts:
        quote = EVIDENCE[query.id][fact.label]
        assert any(_flat(quote) in DOC_TEXT[part] for part in _parts(query)), (query.id, quote)
        assert has_fact(normalize(quote), fact) or has_fact(reference, fact), (query.id, fact.label)


# --------------------------------------------------------------------------- #
# (d) Wrong answers
# --------------------------------------------------------------------------- #


def test_every_question_has_a_wrong_sample():
    assert set(WRONG) == set(BY_ID)
    assert all(WRONG[qid] for qid in BY_ID)


@pytest.mark.parametrize("qid, answer", _cases(WRONG))
def test_wrong_answer_is_not_marked_correct(qid, answer):
    result = evaluate(answer, BY_ID[qid].rubric)
    assert result.answered
    assert not result.correct, (qid, result.facts_found)


@pytest.mark.parametrize("qid, answer", _cases(MUST_BE_FORBIDDEN))
def test_likely_wrong_claim_trips_a_forbidden_pattern(qid, answer):
    result = evaluate(answer, BY_ID[qid].rubric)
    assert result.forbidden_found, qid
    assert not result.correct


@pytest.mark.parametrize("query", PREFERENCE_QUERIES, ids=lambda query: query.id)
def test_repeating_the_question_is_not_correct(query):
    text = normalize(query.query)
    matched = [fact.label for fact in query.rubric.key_facts if has_fact(text, fact)]
    assert len(matched) < len(query.rubric.key_facts), (query.id, matched)
    assert not evaluate(query.query, query.rubric).correct


@pytest.mark.parametrize("query", PREFERENCE_QUERIES, ids=lambda query: query.id)
def test_empty_answer_is_incorrect(query):
    result = evaluate("   ", query.rubric)
    assert not result.answered and not result.correct
