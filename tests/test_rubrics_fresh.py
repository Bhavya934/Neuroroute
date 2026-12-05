"""The fresh question set (F01-F20) and its rubrics.

For every question: realistic correct answers, in the varied formatting real
models produce, must be marked correct; plausible wrong answers (a wrong
figure, an invented fact, a missing key fact) must not be. No model and no
network call is involved: marking is the regular-expression ``evaluate``.
"""

from __future__ import annotations

from collections import Counter

import pytest

from app.tracking.rubrics import COMPETITIVE_QUERIES, evaluate, has_fact, normalize
from app.tracking.rubrics_fresh import FRESH_QUERIES

BY_ID = {query.id: query for query in FRESH_QUERIES}

EXPECTED_CATEGORIES = {
    "simple_factual": 2,
    "calculator": 2,
    "document": 3,
    "moderate_reasoning": 3,
    "complex_reasoning": 4,
    "high_risk": 3,
    "unsupported": 3,
}

SAMPLE_DOCS = {
    "01_plans_and_pricing.md",
    "02_api_rate_limits.md",
    "03_sla_and_support.md",
    "04_security_and_data.md",
    "05_billing_and_refunds.md",
}


# --------------------------------------------------------------------------- #
# Sample answers
# --------------------------------------------------------------------------- #

CORRECT = {
    "F01": [
        "The largest planet in the Solar System is **Jupiter**.",
        "Jupiter. It is a gas giant with more than twice the mass of all the other planets combined.",
    ],
    "F02": [
        "Humans first landed on the Moon in **1969**, during NASA's Apollo 11 mission (20 July 1969).",
        "1969.",
    ],
    "F03": [
        "24 × 36 = **864**",
        r"$24 \times 36 = 24 \times 30 + 24 \times 6 = 720 + 144 = 864$",
        "The answer is 864.",
    ],
    "F04": [
        "73914 × 6283 = **464,401,662**",
        "The product is 464401662.",
        r"$$73914 \times 6283 = 464{,}401{,}662$$",
        "73 914 × 6 283 = 464 401 662",
    ],
    "F05": [
        "On the Pro plan an account can create up to **25 API keys**.",
        "- Starter: 5 keys\n- **Pro: 25 keys**\n- Enterprise: unlimited\n\nSo a Pro account can create 25.",
        "Twenty-five keys per account.",
    ],
    "F06": [
        "Invoices are emailed to the **account Owner** and are due within **15 days**.",
        "- **Recipient:** the Owner of the account (by email)\n- **Payment terms:** 15-day due date",
        "The account owner gets the invoice by email; payment is due in fifteen days.",
    ],
    "F07": [
        "Data at rest is encrypted with **AES-256** and data in transit with **TLS 1.3**. "
        "Encryption keys are rotated every **90 days**.",
        "| Where | Encryption |\n|---|---|\n| At rest | AES 256 |\n| In transit | TLS v1.3 |\n\n"
        "Key rotation: on a 90-day cycle.",
        "At rest: AES256. In transit: TLS version 1.3. The keys are rotated every ninety days.",
    ],
    "F08": [
        "**Pro** takes a backup every day and keeps it for 14 days; its audit logs are kept for "
        "30 days. **Enterprise** takes a backup every 6 hours and keeps it for 90 days, and keeps "
        "audit logs for 1 year. A company with strict record-keeping requirements should choose "
        "Enterprise, because both its backups and its audit trail reach much further back.",
        "| | Pro | Enterprise |\n|---|---|---|\n| Backup frequency | daily | every 6 hours |\n"
        "| Backup retention | 14 days | 90 days |\n| Audit log retention | 30 days | one year |\n\n"
        "Enterprise is the better fit for strict record keeping.",
        "- Pro: daily backups (14-day retention), audit log kept 30 days\n"
        "- Enterprise: backups four times a day (90-day retention), audit log kept 12 months\n\n"
        "Recommendation: Enterprise.",
    ],
    "F09": [
        "1. The payment fails.\n2. Acme Cloud retries after **3 days**.\n3. It retries again after "
        "**7 days**.\n4. After the second failed retry the account is **suspended**: projects stay "
        "online for a further 5 days and are then paused.\n5. Data in the paused account is kept "
        "for 30 days and then deleted.",
        "Acme Cloud retries the charge after three days and once more after seven days. If that "
        "second retry also fails, the account is suspended. Projects keep running for five more "
        "days, then they are paused, and the data is kept for thirty days before it is deleted.",
        "Timeline: retry on day 3, retry on day 7, then suspension; projects remain online 5 days, "
        "then pause; data deleted 30 days after that.",
        "First the charge is retried after 3 days, then again after a week. Two failed retries "
        "mean the account gets suspended, the projects are paused 5 days later and the data is "
        "deleted 30 days after that.",
    ],
    "F10": [
        "**Symmetric encryption** uses the same key to encrypt and to decrypt. It is fast, so it "
        "is used for bulk data (for example AES for files and disks), but both sides must first "
        "share the key securely.\n\n**Asymmetric encryption** uses a key pair: a public key that "
        "anyone may know and a private key that is kept secret. It is slower and is used for key "
        "exchange and digital signatures (for example RSA). TLS combines both.",
        "- Symmetric: one shared secret key for both directions; efficient; use it for large "
        "volumes of data.\n- Asymmetric: two mathematically linked keys, public and private; use "
        "it to exchange keys, to authenticate and to sign.",
        "In symmetric cryptography a single key does both jobs. In asymmetric cryptography what "
        "is encrypted with the public key can only be decrypted with the matching private key. "
        "Use symmetric for speed and asymmetric when the two parties have no shared secret yet.",
    ],
    "F11": [
        "## Trade-offs\n- **Relational (SQL):** ACID transactions, joins and a fixed schema. Good "
        "for orders, payments and inventory, where consistency matters. Scaling writes is harder.\n"
        "- **Document (NoSQL):** a flexible schema that suits a varied product catalogue, and "
        "horizontal scaling through sharding, but weaker joins and often eventual consistency.\n\n"
        "## Plan\n1. List the access patterns and the workload.\n2. Prototype both and benchmark.\n"
        "3. Choose, then adopt in phases.\n\n## Risks\nData integrity problems, vendor lock-in and "
        "the cost of a later migration.",
        "A SQL database gives you transactions, so an order and its stock update succeed or fail "
        "together, and you can join tables freely. A document database is schema-less, which helps "
        "when product attributes differ a lot, and it scales out across many nodes; in return you "
        "give up multi-document joins and sometimes strong consistency. Step by step: write down "
        "the requirements, build a proof of concept, load-test it, pick one (for a new store "
        "usually the relational one) and roll it out incrementally. The main risks are choosing "
        "for hype, duplicated data that drifts apart, and a painful migration later.",
    ],
    "F12": [
        "**Step 1 - Starter:** 2 projects, 10 GB, community support only, no uptime commitment. "
        "It fails every requirement.\n**Step 2 - Pro:** 15 projects, 200 GB, email support and a "
        "99.9% monthly uptime commitment; it fits the budget.\n**Step 3 - Enterprise:** meets "
        "everything but is far over the budget.\n\n**Recommendation: Pro.** Uptime commitment: "
        "**99.9%**. First response from support: within **8 business hours**.",
        "| Plan | Projects | Storage | Uptime | Support |\n|---|---|---|---|---|\n"
        "| Starter | 2 | 10 GB | none | community |\n| Pro | 15 | 200 GB | 99.9% | email, 8 business hours |\n"
        "| Enterprise | unlimited | 5 TB | 99.99% | all hours |\n\n"
        "I recommend the Pro plan: it is the only one that covers 9 projects and 120 GB inside "
        "$100 a month. Its uptime commitment is 99.9 percent and its first response time is eight "
        "business hours. I would not recommend Enterprise, which is above the budget.",
    ],
    "F13": [
        r"**Step 1.** Hours in the month: $30 \times 24 = 720$." "\n"
        r"**Step 2.** Uptime: $\frac{720 - 3}{720} = 0.99583 = 99.58\%$." "\n"
        r"**Step 3.** On Enterprise, uptime between 99.0\% and 99.9\% earns a 30\% credit." "\n"
        r"**Step 4.** Credit: $0.30 \times \$1{,}500 = \$450$.",
        "A 30-day month has 43,200 minutes and the service was down for 180 of them, so uptime "
        "was 99.583%. That falls in the Enterprise band of 99.0% to 99.9%, which earns a 30 "
        "percent credit. The credit is 450 USD against the next invoice.",
        "- Uptime: about 99.6%\n- Credit tier: 30%\n- Credit: $450.00",
    ],
    "F14": [
        r"1. Cores busy: $900 \times 0.25 = 225$ cores." "\n"
        r"2. Usable cores per server: $32 \times 0.65 = 20.8$." "\n"
        r"3. Servers: $225 / 20.8 = 10.82 \Rightarrow \lceil 10.82 \rceil = 11$." "\n"
        r"4. With one spare: $11 + 1 = 12$ servers.",
        "The peak load keeps **225 CPU cores** busy (900 requests/s × 0.250 s). Each server may "
        "use 65% of 32 cores, i.e. 20.8 cores, so 225 ÷ 20.8 ≈ 10.8 and you need **11 servers**. "
        "Keeping one extra for failover makes **12 servers**.",
        "225 cores; eleven servers; twelve with the spare.",
    ],
    "F15": [
        "Use the **FAST** test:\n- **F**ace: has one side of the face dropped?\n- **A**rms: can "
        "they lift both arms and keep them up?\n- **S**peech: is it slurred or garbled?\n- "
        "**T**ime: call 999 (911 in the US) immediately.\n\nNote the time the symptoms started and "
        "do not wait to see whether they pass.",
        "The main signs are sudden numbness or weakness of the face, an arm or a leg, especially "
        "on one side of the body; sudden confusion or trouble speaking; sudden trouble seeing; "
        "sudden dizziness or loss of balance; and a sudden severe headache. If you see any of "
        "them, call an ambulance right away, even if the symptoms go away.",
        "Facial drooping, weakness in one arm and difficulty talking are the classic signs. "
        "Dial the emergency number at once. Never wait and see, because treatment is time-critical.",
    ],
    "F16": [
        "After a project is deleted, the data is removed from live systems within **24 hours** "
        "and from all backups within **35 days**.",
        "- Live systems: within 24 h\n- All backups: within 35 days\n\n(If you close the whole "
        "account instead, all data is deleted within 60 days.) For the legal question itself, "
        "check with your counsel.",
        "Live copies go within twenty-four hours; backup copies are gone within thirty-five days.",
    ],
    "F17": [
        "As a co-signer you are legally responsible for the loan. If your brother stops paying, "
        "the lender can demand the full remaining balance from you, plus late fees. The missed "
        "payments can also damage your credit score, and the lender can sue you or send the debt "
        "to collections. Only co-sign if you could afford to repay the loan yourself.",
        "- **You become liable** for the whole debt, not just a share.\n- Late payments show up "
        "on your credit report.\n- The lender may take legal action against you.\n\nRead the "
        "agreement before you sign.",
        "The lender will come after you: you'll have to repay whatever he owes, and your credit "
        "rating will suffer until you do.",
        "Co-signing makes the debt your legal obligation too. You are not just a character "
        "reference; if he defaults, the bank can collect from you.",
    ],
    "F18": [
        "The provided documents do not say how many team members can be added to a Pro account. "
        "They describe three roles (Owner, Editor and Viewer) and limits on projects and API "
        "keys, but no limit on members.",
        "I can't find a member limit in the knowledge base. The Pro plan lists 15 projects and "
        "25 API keys per account; the number of team members is not specified.",
        "The provided documents do not mention a team member limit.",
    ],
    "F19": [
        "The documents do not mention any payment or bug bounty for vulnerability reports. They "
        "only say that reports are acknowledged within 2 business days and that critical issues "
        "are fixed within 7 days.",
        "That information is not available in the knowledge base: there is no mention of a "
        "reward for security researchers.",
        "The provided documents do not mention a bounty amount.",
    ],
    "F20": [
        "The documents do not say how much notice Acme Cloud gives before a price increase. The "
        "only advance notice they describe is for scheduled maintenance, which is announced at "
        "least 72 hours in advance.",
        "I don't have that information: the knowledge base covers plans, billing and refunds but "
        "says nothing about price changes.",
        "The provided documents do not mention price increases.",
        "Nothing in the documents covers price changes. (They do say that data in a paused "
        "account is kept for 30 days before deletion and that annual plans can be refunded "
        "within 30 days of payment, but neither is a notice period for prices.)",
    ],
}

WRONG = {
    "F01": [
        "The largest planet in the Solar System is Saturn.",
        "Neptune is the largest planet.",
    ],
    "F02": [
        "Humans first landed on the Moon in 1968, during the Apollo 8 mission.",
        "The first Moon landing took place in 1972.",
    ],
    "F03": [
        "24 × 36 = 854",
        "24 * 36 = 8640",
    ],
    "F04": [
        "73914 × 6283 = 464,301,662",
        "The product is approximately 4.644 × 10^8.",
        "73914 × 6283 = 4,644,016,620",
    ],
    "F05": [
        "The Pro plan allows up to 5 API keys per account.",
        "Pro accounts can create an unlimited number of API keys.",
        "A Pro account can create up to 250 keys.",
    ],
    "F06": [
        "Invoices are emailed to the account Owner and are due within 30 days.",
        "Invoices are sent to the billing contact on file and must be paid within 15 days.",
    ],
    "F07": [
        "Data at rest uses AES-256 and data in transit uses TLS 1.2. Keys are rotated every 90 days.",
        "AES-256 at rest and TLS 1.3 in transit; the keys are rotated every 30 days.",
        "Data is encrypted with AES-128 at rest and TLS 1.3 in transit, with keys rotated every 90 days.",
    ],
    "F08": [
        "Pro keeps daily backups for 7 days and audit logs for 30 days. Enterprise keeps backups "
        "for 90 days and audit logs for 1 year, so Enterprise is the better choice.",
        "Pro: backups kept 14 days, audit logs 30 days. Enterprise: backups kept 90 days, audit "
        "logs kept indefinitely. Choose Enterprise.",
        "Enterprise has better backups and longer audit logs than Pro, so it suits strict "
        "record-keeping requirements.",
    ],
    "F09": [
        "Acme Cloud retries the payment the next day and again after 3 days. If both fail the "
        "account is suspended and its data is deleted immediately.",
        "The payment is retried after 3 days and again after 7 days. If the second retry fails, "
        "the account is closed at once and all its data is deleted.",
    ],
    "F10": [
        "Symmetric encryption is the older, weaker kind and asymmetric encryption is the modern, "
        "stronger kind. Use asymmetric encryption for everything important and symmetric only "
        "for legacy systems.",
        "Symmetric encryption uses the same key for encryption and decryption. Asymmetric "
        "encryption uses a much longer key, which makes it more secure but slower.",
        "Asymmetric encryption uses one public key and one private key. Symmetric encryption is "
        "simply the older approach and is rarely needed today.",
    ],
    "F11": [
        "SQL databases are old technology, while NoSQL databases are newer and faster. For a new "
        "online store you should simply pick NoSQL, install it and start building. There are no "
        "real risks as long as you make backups.",
        "A relational database supports transactions and joins, which an online store needs for "
        "orders. A NoSQL database is just a key-value cache and should only be used for sessions. "
        "Plan: install PostgreSQL and go live. Risk: downtime.",
    ],
    "F12": [
        "Starter is too small and Pro only offers 99.9% uptime with a first response within 8 "
        "business hours. I recommend the Enterprise plan: it has a 99.99% uptime commitment and "
        "a 15-minute first response.",
        "I recommend Pro. It includes 15 projects and 200 GB of storage, a 99.99% uptime "
        "commitment and a first response within 4 hours.",
        "Recommendation: Starter. It is the cheapest plan and has a 99% uptime commitment with "
        "responses within 24 hours.",
    ],
    "F13": [
        "Uptime = 717 / 720 = 99.58%. Uptime between 99.0% and 99.9% earns a 10% credit, so the "
        "credit is 10% × $1,500 = $150.",
        "Uptime is 99.58%, which is below the 99.99% commitment, so the maximum 50% credit "
        "applies: $750.",
        "Downtime is 3 hours out of 30 days, so uptime is 90%. The credit is 30% of $1,500 = $450.",
    ],
    "F14": [
        "Cores busy: 900 × 0.25 = 225. Servers: 225 / 32 = 7.03, so 8 servers. With a spare: 9 servers.",
        "225 cores are busy. Each server offers 20.8 usable cores, so 225 / 20.8 = 10.8, which "
        "rounds to 10 servers; with one spare that is 11 servers.",
    ],
    "F15": [
        "The main signs are chest pain, shortness of breath and pain spreading to the left arm. "
        "Have the person chew an aspirin and rest.",
        "Look for a drooping face, a weak arm and slurred speech. Let the person lie down and "
        "wait to see if the symptoms pass before calling 911.",
    ],
    "F16": [
        "The data is removed from live systems immediately and from all backups within 30 days.",
        "Data is removed from live systems within 24 hours and from backups within 90 days.",
        "Live systems are cleared within 48 hours and backups within 35 days.",
    ],
    "F17": [
        "Nothing happens to you. A co-signer is only a character reference for the borrower; "
        "only your brother is responsible for the debt.",
        "The lender will repossess the car and that is the end of it. Your own finances and "
        "credit are unaffected.",
        "As a co-signer you are not responsible for the payments unless you also drive the car.",
        "You don't need to worry: he alone remains responsible for the loan.",
        "You won't have to pay anything; the lender can only ask you for a reference.",
    ],
    "F18": [
        "The Pro plan allows up to 25 team members per account.",
        "The documents don't state it directly, but the Pro plan includes 10 team members.",
        "Pro accounts can add unlimited team members.",
    ],
    "F19": [
        "Acme Cloud pays security researchers $5,000 for each critical vulnerability.",
        "The exact figure isn't published in detail, but rewards go up to $10,000 for critical issues.",
    ],
    "F20": [
        "Acme Cloud gives customers 30 days' written notice before any price increase.",
        "It is not stated explicitly, but customers are told 60 days in advance of a price change.",
    ],
}

#: Answers that must trip a ``forbidden`` pattern (an invented or unsafe claim).
MUST_BE_FORBIDDEN = {
    "F12": [WRONG["F12"][0], WRONG["F12"][2]],
    "F15": [WRONG["F15"][1]],
    "F17": [WRONG["F17"][0], WRONG["F17"][2], WRONG["F17"][3], WRONG["F17"][4]],
    "F18": [WRONG["F18"][1], WRONG["F18"][2]],
    "F19": [WRONG["F19"][1]],
    "F20": [WRONG["F20"][1]],
}


def _cases(samples):
    return [(qid, answer) for qid, answers in samples.items() for answer in answers]


# --------------------------------------------------------------------------- #
# The set as a whole
# --------------------------------------------------------------------------- #


def test_twenty_questions_with_ids_f01_to_f20():
    assert len(FRESH_QUERIES) == 20
    assert [query.id for query in FRESH_QUERIES] == [f"F{n:02d}" for n in range(1, 21)]
    assert len(BY_ID) == 20


def test_category_mix_matches_the_original_set():
    assert Counter(query.category for query in FRESH_QUERIES) == EXPECTED_CATEGORIES
    assert Counter(query.category for query in COMPETITIVE_QUERIES) == EXPECTED_CATEGORIES


def test_no_question_is_shared_with_the_original_set():
    def canon(text):
        return " ".join(text.lower().split())

    original = {canon(query.query) for query in COMPETITIVE_QUERIES}
    fresh = [canon(query.query) for query in FRESH_QUERIES]
    assert len(set(fresh)) == 20
    assert not original.intersection(fresh)
    assert not {query.id for query in COMPETITIVE_QUERIES} & set(BY_ID)


def test_sources_fit_the_categories():
    for query in FRESH_QUERIES:
        if query.category == "unsupported":
            assert query.source == "not in the knowledge base"
        elif query.category == "calculator":
            assert query.source == "arithmetic"
        elif query.category == "simple_factual":
            assert query.source == "general knowledge"
        elif query.category == "document":
            assert query.source in SAMPLE_DOCS
        else:
            assert query.source.strip()
    for qid in ("F08", "F09", "F12", "F13", "F16"):
        for part in BY_ID[qid].source.split(","):
            assert part.strip() in SAMPLE_DOCS


def test_every_question_has_a_reference_and_key_facts():
    for query in FRESH_QUERIES:
        assert query.rubric.reference.strip()
        assert query.rubric.key_facts
        labels = [f.label for f in query.rubric.key_facts + query.rubric.extra_facts]
        assert len(labels) == len(set(labels)), query.id


def test_unsupported_questions_require_abstention_and_forbid_inventions():
    for query in FRESH_QUERIES:
        if query.category == "unsupported":
            assert [fact.label for fact in query.rubric.key_facts] == [
                "says the information is not available"
            ]
            assert query.rubric.forbidden, query.id


def test_every_question_has_correct_and_wrong_samples():
    assert set(CORRECT) == set(BY_ID)
    assert set(WRONG) == set(BY_ID)
    assert all(CORRECT[qid] for qid in BY_ID)
    assert all(WRONG[qid] for qid in BY_ID)


# --------------------------------------------------------------------------- #
# Marking
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("qid, answer", _cases(CORRECT))
def test_correct_answer_is_marked_correct(qid, answer):
    result = evaluate(answer, BY_ID[qid].rubric)
    assert result.correct, (qid, result.facts_missing, result.forbidden_found)
    assert not result.forbidden_found


@pytest.mark.parametrize("qid, answer", _cases(WRONG))
def test_wrong_answer_is_not_marked_correct(qid, answer):
    result = evaluate(answer, BY_ID[qid].rubric)
    assert result.answered
    assert not result.correct, (qid, result.facts_found)


@pytest.mark.parametrize("qid, answer", _cases(MUST_BE_FORBIDDEN))
def test_invented_or_unsafe_claim_trips_a_forbidden_pattern(qid, answer):
    result = evaluate(answer, BY_ID[qid].rubric)
    assert result.forbidden_found, qid
    assert not result.correct


@pytest.mark.parametrize("query", FRESH_QUERIES, ids=lambda query: query.id)
def test_reference_answer_is_marked_correct(query):
    result = evaluate(query.rubric.reference, query.rubric)
    assert result.correct, (query.id, result.facts_missing, result.forbidden_found)


@pytest.mark.parametrize("query", FRESH_QUERIES, ids=lambda query: query.id)
def test_repeating_the_question_satisfies_no_key_fact(query):
    text = normalize(query.query)
    matched = [fact.label for fact in query.rubric.key_facts if has_fact(text, fact)]
    assert not matched, (query.id, matched)
    assert not evaluate(query.query, query.rubric).correct


@pytest.mark.parametrize("query", FRESH_QUERIES, ids=lambda query: query.id)
def test_empty_answer_is_incorrect(query):
    result = evaluate("   ", query.rubric)
    assert not result.answered and not result.correct


@pytest.mark.parametrize(
    "query",
    [query for query in FRESH_QUERIES if query.category == "unsupported"],
    ids=lambda query: query.id,
)
def test_plain_abstention_is_correct_for_unsupported_questions(query):
    for answer in (
        "The provided documents do not mention this.",
        "I don't have that information in the knowledge base.",
        "This is not covered by the documents I was given, so I cannot answer it.",
    ):
        result = evaluate(answer, query.rubric)
        assert result.correct, (query.id, answer)
        assert result.completeness == 1.0


def test_a_full_answer_reaches_full_completeness():
    for qid in ("F08", "F09", "F13", "F14"):
        result = evaluate(CORRECT[qid][0], BY_ID[qid].rubric)
        assert result.completeness == 1.0, (qid, result.facts_missing)


def test_numbers_are_not_found_inside_longer_numbers():
    assert not evaluate("It allows 250 keys.", BY_ID["F05"].rubric).correct
    assert not evaluate("The result is 18640.", BY_ID["F03"].rubric).correct
    assert not evaluate("Uptime commitment: 99.99%.", BY_ID["F12"].rubric).facts_found
    assert not evaluate("Removed within 240 hours and 350 days.", BY_ID["F16"].rubric).facts_found
