"""A preference question set: 60 moderate questions over the sample documents, with rubrics.

Written by an independent question-and-rubric author *before* any model
answered any of these questions. Only these files were read: the five sample
documents (``data/sample_docs/*.md``), ``app/tracking/rubrics.py`` (the rubric
model, the pattern helpers and the marking function), ``app/tracking/
rubrics_v3.py`` (for style, and so that none of its questions is repeated) and
``tests/test_rubrics_v3.py`` (for test style). No other code, no results and no
model output were seen.

``P01-P60`` are questions a customer or analyst would realistically send to a
support assistant: each combines two or three facts from the documents,
compares plans or asks for a short explanation, and is answerable in a short
paragraph (``moderate_reasoning``, source = the document file name(s)).

Rubric rules:

* 2-4 key facts per question, every one stated in the documents. A derived
  figure (a computed amount) is only ever an extra fact.
* ``forbidden`` facts catch a likely wrong claim (a swapped tier, a "yes" when
  the answer is no, a feature given to the wrong plan).
* ``reference`` is the expected answer in words followed by the supporting
  sentence(s) quoted verbatim from the document(s).
* ``EVIDENCE`` maps every question id to {key fact label: an exact substring of
  one of that question's source documents that states the fact}.

Marking is ``app.tracking.rubrics.evaluate``; the models and helpers are
imported from there and nothing is redefined. The helpers below only build
regular expressions.
"""

from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

from app.tracking.rubrics import CompetitiveQuery, Fact, Rubric, number, percent

MODERATE = "moderate_reasoning"

PLANS = "01_plans_and_pricing.md"
LIMITS = "02_api_rate_limits.md"
SLA = "03_sla_and_support.md"
SECURITY = "04_security_and_data.md"
BILLING = "05_billing_and_refunds.md"

#: Question id -> {key fact label: verbatim supporting text from a source document}.
EVIDENCE: Dict[str, Dict[str, str]] = {}


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #


def _sources(*docs: str) -> str:
    return ", ".join(docs)


def _fact(label: str, *patterns: str) -> Fact:
    return Fact(label=label, any_of=list(patterns))


def _key(label: str, quote: str, *patterns: str) -> Tuple[Fact, str]:
    """A key fact together with the document text that states it."""
    return Fact(label=label, any_of=list(patterns)), quote


def _q(
    qid: str,
    source: str,
    query: str,
    answer: str,
    key: Sequence[Tuple[Fact, str]],
    extra: Sequence[Fact] = (),
    forbidden: Sequence[Fact] = (),
    also: Sequence[str] = (),
) -> CompetitiveQuery:
    """One question. The reference is the answer followed by every quoted sentence."""
    quotes: List[str] = []
    for quote in [q for _, q in key] + list(also):
        if quote not in quotes:
            quotes.append(quote)
    reference = answer + " Document: " + " ".join(f'"{quote}"' for quote in quotes)
    EVIDENCE[qid] = {fact.label: quote for fact, quote in key}
    return CompetitiveQuery(
        id=qid,
        category=MODERATE,
        query=query,
        source=source,
        rubric=Rubric(
            reference=reference,
            key_facts=[fact for fact, _ in key],
            extra_facts=list(extra),
            forbidden=list(forbidden),
        ),
    )


# --------------------------------------------------------------------------- #
# Pattern helpers
# --------------------------------------------------------------------------- #


def _spaced(words: str) -> str:
    return words.replace(" ", r"[\s-]+")


def _count(value: str, *words: str) -> List[str]:
    """A whole number as a figure or in words."""
    return [number(value)] + [rf"\b{_spaced(word)}\b" for word in words]


def _span(value: str, unit: str, *words: str) -> List[str]:
    """A quantity with its unit: "14 days", "14-day", "fourteen days"."""
    patterns = [rf"(?<![\d.]){re.escape(value)}[\s-]*{unit}"]
    patterns += [rf"\b{_spaced(word)}[\s-]+{unit}" for word in words]
    return patterns


def _usd(value: str) -> List[str]:
    """A dollar amount: "$4.80", "4.80 USD", "USD 4.80", "4.80 dollars".

    "$49" is not found in "$499" or in "$49.50". An amount with cents is also
    accepted without a currency sign, because such a figure is distinctive.
    """
    whole, _, cents = value.partition(".")
    cents = cents.rstrip("0")
    core = re.escape(whole) + (rf"\.{cents}0*" if cents else r"(\.0+)?")
    end = r"(?!\d|\.\d)"
    patterns = [
        rf"\$\s*{core}{end}",
        rf"\b(usd|us\$)\s*{core}{end}",
        rf"(?<![\d.]){core}\s*(usd|us\s+dollars|dollars)\b",
    ]
    if cents:
        patterns.append(rf"(?<![\d.]){core}{end}")
    return patterns


_DAYS = r"(calendar[\s-]+)?days?\b"
_HOURS = r"(hours?|hrs?|h)\b"
_MINUTES = r"(minutes?|mins?)\b"
_SECONDS = r"(seconds?|secs?|s)\b"
_BUSINESS_DAYS = r"(business|working)[\s-]+days?\b"
_BUSINESS_HOURS = r"(business|working)[\s-]+hours?\b"
_GB = r"(GB|gigabytes?)\b"
_MB = r"(MB|megabytes?)\b"
_TB = r"(TB|terabytes?)\b"

#: An answer that opens with "yes" when the answer is no.
_OPENS_WITH_YES = r"^\W*(yes|yeah|yep|sure|correct)\b"
#: An answer that opens with "no" when the answer is yes.
_OPENS_WITH_NO = r"^\W*no\b(?!\s+(exceptions?|problem|credit\s+card))"

_UPTIME_999 = r"(?<![\d.])99\.9(?!\d)"
_UPTIME_9999 = r"(?<![\d.])99\.99(?!\d)"
_SSO = r"single[\s-]sign[\s-]on|\bSSO\b"
_OWNER = r"\bowners?\b"
_EDITOR = r"\beditors?\b"
_ENTERPRISE = r"\benterprise\b"
_PRO = r"\bpro\b"
_DAILY = [r"\bdaily\b", r"\bevery\s+day\b", r"\bonce\s+a\s+day\b", r"\beach\s+day\b"]
_EVERY_6_HOURS = _span("6", _HOURS, "six") + [r"\bfour\s+times\s+a\s+day\b", r"\b4\s+times\s+a\s+day\b"]
_ONE_YEAR = [
    r"\b(1|one|a)[\s-]+(full\s+)?year\b",
    r"(?<![\d.])12[\s-]*months?\b",
    r"(?<![\d.])365[\s-]*days?\b",
]
_A_WEEK = [r"\b(a|one|1)[\s-]+week\b"]
_EMAIL = r"\be-?mail"
_COMMUNITY = r"\bcommunity\b"
_MULTIPART = r"multi[\s-]?part"
_CROSS_REGION = r"cross[\s-]?region"
_ROOT_CAUSE = r"root[\s-]+cause"
_READ_ONLY = [r"read[\s-]only", r"view[\s-]only"]
_NO_DAILY_CAP = [
    r"\bno\s+(\w+\s+)?daily\s+(cap|limit|quota|ceiling|maximum)",
    r"\b(unlimited|uncapped)\s+(daily|per[\s-]day)",
    r"\b(daily|per[\s-]day)\s+(requests?\s+)?(is\s+|are\s+)?(unlimited|uncapped)",
    r"\bno\s+(cap|limit)\s+(on|per)\s+(the\s+)?(number\s+of\s+)?(daily|day|requests\s+per\s+day)",
    r"\bwithout\s+a\s+daily\s+(cap|limit)",
]
_K_6000 = [number("6000"), r"(?<![\d.])6\s?k\b", r"\bsix\s+thousand\b"]
_K_250000 = [number("250000"), r"(?<![\d.])250\s?k\b", r"\b250\s+thousand\b"]
_FIVE_TO_TEN_BUSINESS_DAYS = [
    r"(?<![\d.])5\s*(-|to|and)\s*10\s*((business|working)[\s-]+)?days?\b",
    r"\bfive\s+(-|to|and)\s+ten\s+((business|working)[\s-]+)?days?\b",
]
_NOT_REFUNDABLE = [
    r"\b(never|not|n't)\s+(\w+\s+){0,2}refund",
    r"\bnon[\s-]?refundable\b",
    r"\bno\s+refunds?\b",
]
_OVERAGE_REFUNDED = [
    _OPENS_WITH_YES,
    r"\boverage\s+(charges?\s+|fees?\s+)?(is|are|will\s+be|can\s+be|would\s+be)\s+(also\s+)?"
    r"(fully\s+|partially\s+)?refund",
    r"\b(refund|get\s+back)\s+(\w+\s+){0,2}overage\s+(too|as\s+well|also)",
]
_STORAGE_RATE = _usd("0.08") + [r"(?<![\d.])8\s*(cents|¢)"]
_BANDWIDTH_RATE = _usd("0.05") + [r"(?<![\d.])5\s*(cents|¢)"]
_END_OF_CYCLE = [
    r"\bend\s+of\s+(each\s+|the\s+|your\s+|every\s+)?(current\s+)?(billing\s+)?(cycle|period|month)\b",
    r"\bnext\s+invoice\b",
]
_SAME_DATE = [
    r"\bsame\s+(calendar\s+)?(date|day)\b",
    r"\b(date|day)\s+(\w+\s+){0,3}(you\s+)?(signed\s+up|sign[\s-]?up)",
]


# --------------------------------------------------------------------------- #
# Document text (verbatim) used as evidence
# --------------------------------------------------------------------------- #

# 01_plans_and_pricing.md
_STARTER_PRICE = "The Starter plan costs $12 per month."
_STARTER_INCLUDES = (
    "It includes 2 projects, 10 GB of storage, 100 GB of monthly bandwidth and community "
    "support only."
)
_PRO_PRICE = "The Pro plan costs $49 per month."
_PRO_INCLUDES = (
    "It includes 15 projects, 200 GB of storage, 2 TB of monthly bandwidth, email support and "
    "automatic daily backups kept for 14 days."
)
_ENT_PRICE = "The Enterprise plan starts at $499 per month with custom pricing above that."
_ENT_INCLUDES = (
    "It includes unlimited projects, 5 TB of storage, 20 TB of monthly bandwidth, a dedicated "
    "support engineer, single sign-on and backups kept for 90 days."
)
_ANNUAL_DISCOUNT = "Paying annually gives a 20% discount on Starter and Pro."
_ENT_CONTRACT = (
    "Enterprise contracts are annual by default and are negotiated with the sales team."
)
_STORAGE_OVERAGE = "Storage above the plan limit costs $0.08 per GB per month."
_BANDWIDTH_OVERAGE = "Bandwidth above the plan limit costs $0.05 per GB."
_OVERAGE_BILLED = "Overage is billed at the end of each billing cycle."
_TRIAL = "New accounts get a 21-day free trial of the Pro plan."
_TRIAL_NO_CARD = "No credit card is required to start the trial."
_TRIAL_END = (
    "When the trial ends, the account moves to a read-only state until a plan is chosen; data "
    "is kept for 30 days after the trial ends and is then deleted."
)

# 02_api_rate_limits.md
_STARTER_RATE = "The Starter plan allows 60 requests per minute and 10,000 requests per day."
_PRO_RATE = "The Pro plan allows 600 requests per minute and 250,000 requests per day."
_ENT_RATE = "The Enterprise plan allows 6,000 requests per minute with no daily cap."
_PER_KEY = "Limits apply per API key, not per account."
_KEY_COUNTS = (
    "An account can create up to 5 keys on Starter, 25 keys on Pro and an unlimited number on "
    "Enterprise."
)
_RETRY_AFTER = "header that gives the number of seconds to wait."
_429_NOT_BILLED = (
    "Requests that receive a 429 are not billed and do not count toward the daily total."
)
_BACKOFF = (
    "Clients should retry with exponential backoff: wait 1 second, then 2, then 4, up to a "
    "maximum of 32 seconds."
)
_FIVE_RETRIES = "After five failed retries the request should be reported as failed."
_BURST = "Each key may briefly exceed its per-minute limit by 20% for up to 10 seconds."
_BURST_REFILL = "The burst allowance refills after 60 seconds of traffic below the limit."
_UPLOAD_LIMITS = (
    "A single upload request may be at most 100 MB on Starter, 2 GB on Pro and 50 GB on "
    "Enterprise."
)
_MULTIPART_PARTS = (
    "Larger files must use the multipart upload endpoint, which splits a file into parts of "
    "8 MB to 64 MB."
)
_TEMP_INCREASE = (
    "Pro customers can request a temporary increase of up to three times their limit for at "
    "most 7 days by emailing support at least 48 hours in advance."
)
_ENT_CONTRACT_LIMITS = "Enterprise limits are set in the contract."

# 03_sla_and_support.md
_UPTIME = (
    "Acme Cloud commits to 99.9% monthly uptime on the Pro plan and 99.99% on the Enterprise "
    "plan."
)
_MAINTENANCE = (
    "Uptime is measured per calendar month and excludes scheduled maintenance, which is "
    "announced at least 72 hours in advance and takes place on Sundays between 02:00 and 04:00 "
    "UTC."
)
_PRO_CREDITS = (
    "On the Pro plan, uptime between 99.0% and 99.9% earns a 10% credit, and uptime below 99.0% "
    "earns a 25% credit."
)
_ENT_CREDITS = (
    "On the Enterprise plan, uptime between 99.9% and 99.99% earns a 10% credit, uptime between "
    "99.0% and 99.9% earns a 30% credit, and uptime below 99.0% earns a 50% credit."
)
_CREDIT_NO_CASH = (
    "Credits are never paid out as cash and cannot exceed 50% of the monthly fee."
)
_PRO_SUPPORT = (
    "Pro customers get email support on business days, with a first response within 8 business "
    "hours."
)
_ENT_SUPPORT = "Enterprise customers get support at all hours."
_SEVERITIES = (
    "Severity 1 incidents (production down) get a first response within 15 minutes, severity 2 "
    "(degraded service) within 1 hour, and severity 3 (general questions) within 4 hours."
)
_INCIDENT_REPORT = (
    "After any severity 1 incident, Acme Cloud publishes a written incident report within 5 "
    "business days."
)
_REPORT_CONTENTS = (
    "The report covers the timeline, the root cause and the steps taken to prevent a repeat."
)

# 04_security_and_data.md
_ENCRYPTION = (
    "All customer data is encrypted at rest with AES-256 and in transit with TLS 1.3."
)
_KEY_ROTATION = "Encryption keys are rotated every 90 days."
_OWN_KEYS = "Enterprise customers may supply and manage their own keys."
_REGIONS = (
    "Customers choose one of four regions when creating a project: Mumbai, Frankfurt, Virginia "
    "or Singapore."
)
_REGION_STAYS = (
    "Data never leaves the chosen region unless the customer enables cross-region backups."
)
_REGION_FIXED = (
    "A project's region cannot be changed after creation; moving requires creating a new "
    "project and migrating the data."
)
_STARTER_NO_BACKUPS = "The Starter plan has no automatic backups."
_PRO_BACKUPS = "The Pro plan takes a backup every day and keeps it for 14 days."
_ENT_BACKUPS = "The Enterprise plan takes a backup every 6 hours and keeps it for 90 days."
_RESTORE = "Restoring a backup takes about 10 minutes per 50 GB of data."
_OWNER_ROLE = "An Owner can manage billing, members and all projects."
_EDITOR_ROLE = "An Editor can deploy and change projects but cannot see billing."
_VIEWER_ROLE = "A Viewer has read-only access."
_TWO_FACTOR = (
    "Two-factor authentication is optional on Starter and Pro and mandatory for every member "
    "of an Enterprise account."
)
_AUDIT_EVENTS = (
    "Every login, deployment, permission change and API key creation is written to an audit "
    "log."
)
_AUDIT_RETENTION = "Logs are kept for 30 days on Pro and for 1 year on Enterprise."
_STARTER_NO_AUDIT = "The Starter plan has no audit log."
_PROJECT_DELETION = (
    "When a customer deletes a project, the data is removed from live systems within 24 hours "
    "and from all backups within 35 days."
)
_ACCOUNT_CLOSURE = "When an account is closed, all data is deleted within 60 days."
_VULN_ACK = "Reports are acknowledged within 2 business days."
_VULN_FIX = "Critical issues are fixed within 7 days and all other issues within 30 days."

# 05_billing_and_refunds.md
_MONTHLY_BILLING = (
    "Monthly plans are billed on the same date each month as the original sign-up."
)
_INVOICES = "Invoices are emailed to the account Owner and are due within 15 days."
_PAYMENT_METHODS = "Acme Cloud accepts credit cards, debit cards and UPI."
_BANK_TRANSFER = "Enterprise customers can also pay by bank transfer against an invoice."
_RETRIES = "If a payment fails, Acme Cloud retries after 3 days and again after 7 days."
_SUSPENSION = (
    "After the second failed retry the account is suspended: projects stay online for a further "
    "5 days and are then paused."
)
_PAUSED_DATA = "Data in a paused account is kept for 30 days before deletion."
_MONTHLY_REFUND = "Monthly plans can be refunded in full within 7 days of the first payment."
_MONTHLY_AFTER = (
    "After that, monthly payments are not refundable, but the plan stays active until the end "
    "of the paid month."
)
_ANNUAL_REFUND = "Annual plans can be refunded in full within 30 days of payment."
_ANNUAL_AFTER = (
    "After 30 days, the unused full months are refunded minus a 15% early-termination fee."
)
_OVERAGE_NO_REFUND = "Overage charges and one-off add-ons are never refundable."
_REFUND_TIMING = (
    "Refunds are returned to the original payment method within 5 to 10 business days."
)
_PRICES_EXCLUDE_TAX = "Prices exclude tax."
_GST = "Customers in India are charged 18% GST."
_GST_NUMBER = "A valid GST number can be added to the account so that it appears on invoices."
_CANCEL = "An account Owner can cancel at any time from the billing page."
_CANCEL_NO_REFUND = (
    "Cancelling stops future charges; it does not trigger a refund outside the refund windows "
    "above."
)


# --------------------------------------------------------------------------- #
# The questions
# --------------------------------------------------------------------------- #

_QUERIES: List[CompetitiveQuery] = [
    # ---- 01_plans_and_pricing.md ----------------------------------------- #
    _q(
        "P01", PLANS,
        "Does the annual-billing discount apply to every Acme Cloud plan? Explain how billing "
        "works for Enterprise contracts instead.",
        "No. Paying annually gives a 20% discount on Starter and Pro only. Enterprise contracts "
        "are annual by default and are negotiated with the sales team (pricing starts at $499 a "
        "month, custom above that).",
        [
            _key("20% discount", _ANNUAL_DISCOUNT, percent("20")),
            _key(
                "discount is for Starter and Pro",
                _ANNUAL_DISCOUNT,
                r"\bstarter\b[^.]{0,30}\bpro\b",
                r"\bpro\b[^.]{0,30}\bstarter\b",
            ),
            _key(
                "Enterprise is annual by default",
                _ENT_CONTRACT,
                r"\bannual\w*\s+by\s+default",
                r"\bdefault\w*\s+(to\s+)?(an\s+)?annual",
                r"\bannual\s+(contracts?|terms?|basis|agreements?)",
            ),
            _key("negotiated with sales", _ENT_CONTRACT, r"\bsales\b", r"\bnegotiat"),
        ],
        extra=[_fact("Enterprise from $499", *_usd("499"))],
        forbidden=[
            _fact(
                "says the discount covers Enterprise",
                _OPENS_WITH_YES,
                r"\benterprise\s+(also\s+)?(gets|receives|qualifies\s+for|is\s+eligible\s+for)\s+"
                r"(the\s+)?(same\s+)?20\s*%",
                r"(?<!not\s)(?<!n't\s)applies\s+to\s+(all|every)\s+(three\s+)?plans",
            )
        ],
        also=[_ENT_PRICE],
    ),
    _q(
        "P02", PLANS,
        "If I sign up for the free trial, which plan's allowances am I testing, and how many "
        "projects and how much storage can I use during it?",
        "The 21-day free trial is of the Pro plan, so you can use Pro's allowances: 15 projects "
        "and 200 GB of storage (plus 2 TB of monthly bandwidth).",
        [
            _key("trial is of the Pro plan", _TRIAL, _PRO),
            _key("15 projects", _PRO_INCLUDES, *_count("15", "fifteen")),
            _key("200 GB of storage", _PRO_INCLUDES, *_span("200", _GB)),
        ],
        extra=[_fact("21 days", *_span("21", _DAYS, "twenty one"), r"\b(three|3)[\s-]+weeks?\b")],
        forbidden=[
            _fact(
                "says the trial is of Starter",
                r"\b(trial|it)\s+(gives|is|uses|includes|is\s+of|provides|is\s+on)\s+(you\s+)?"
                r"(the\s+)?starter\b",
            )
        ],
    ),
    _q(
        "P03", PLANS,
        "Compare how much monthly bandwidth each of the three Acme Cloud plans includes, and "
        "tell me what I'd pay per GB if I go over.",
        "Starter includes 100 GB of monthly bandwidth, Pro 2 TB and Enterprise 20 TB. Bandwidth "
        "above the plan limit costs $0.05 per GB.",
        [
            _key("Starter 100 GB", _STARTER_INCLUDES, *_span("100", _GB)),
            _key("Pro 2 TB", _PRO_INCLUDES, *_span("2", _TB, "two"), *_span("2000", _GB)),
            _key("Enterprise 20 TB", _ENT_INCLUDES, *_span("20", _TB, "twenty")),
            _key("$0.05 per GB", _BANDWIDTH_OVERAGE, *_BANDWIDTH_RATE),
        ],
    ),
    _q(
        "P04", PLANS,
        "How much more a month does Pro cost than Starter, and what do I get for the extra "
        "money in projects and storage?",
        "Starter is $12 a month and Pro $49 a month, so Pro costs $37 more. For that you go "
        "from 2 projects to 15 projects and from 10 GB to 200 GB of storage.",
        [
            _key("Starter $12", _STARTER_PRICE, *_usd("12")),
            _key("Pro $49", _PRO_PRICE, *_usd("49")),
            _key("Pro 15 projects", _PRO_INCLUDES, *_count("15", "fifteen")),
            _key("Pro 200 GB", _PRO_INCLUDES, *_span("200", _GB)),
        ],
        extra=[_fact("$37 difference", *_usd("37"))],
        also=[_STARTER_INCLUDES],
    ),
    _q(
        "P05", PLANS,
        "We're on Pro and expect about 2.5 TB of traffic next month. How much bandwidth does "
        "Pro include, what does the extra cost, and when would we be billed for it?",
        "Pro includes 2 TB of monthly bandwidth. Bandwidth above the limit costs $0.05 per GB "
        "and overage is billed at the end of each billing cycle. About 500 GB over would be "
        "roughly $25.",
        [
            _key("Pro includes 2 TB", _PRO_INCLUDES, *_span("2", _TB, "two"), *_span("2000", _GB)),
            _key("$0.05 per GB", _BANDWIDTH_OVERAGE, *_BANDWIDTH_RATE),
            _key("billed at the end of the billing cycle", _OVERAGE_BILLED, *_END_OF_CYCLE),
        ],
        extra=[_fact("about $25 extra", *_usd("25"), *_usd("25.60"))],
    ),
    _q(
        "P06", PLANS,
        "Apart from more storage and bandwidth, what does the Enterprise plan include that Pro "
        "doesn't?",
        "Enterprise adds a dedicated support engineer (Pro has email support), single sign-on, "
        "backups kept for 90 days instead of 14, and unlimited projects instead of 15.",
        [
            _key("dedicated support engineer", _ENT_INCLUDES, r"dedicated\s+(support\s+)?engineer"),
            _key("single sign-on", _ENT_INCLUDES, _SSO),
            _key("backups kept 90 days", _ENT_INCLUDES, *_span("90", _DAYS, "ninety")),
        ],
        extra=[
            _fact("unlimited projects", r"\bunlimited\s+projects"),
            _fact("Pro backups 14 days", *_span("14", _DAYS, "fourteen")),
        ],
        forbidden=[
            _fact(
                "says Pro has single sign-on",
                r"\bpro\s+(plan\s+)?(also\s+)?(includes|has|offers|comes\s+with)\s+(\w+\s+){0,3}"
                r"(single[\s-]sign|sso)",
            )
        ],
        also=[_PRO_INCLUDES],
    ),
    _q(
        "P07", PLANS,
        "I'm a hobbyist running one small site. Walk me through what Acme Cloud's cheapest plan "
        "includes and what kind of help I'd get if I get stuck.",
        "The cheapest plan is Starter at $12 a month. It includes 2 projects, 10 GB of storage "
        "and 100 GB of monthly bandwidth, and support is community support only.",
        [
            _key("Starter $12", _STARTER_PRICE, *_usd("12")),
            _key(
                "2 projects",
                _STARTER_INCLUDES,
                r"\b(2|two)\s+projects",
                r"\bprojects\b[^.]{0,20}\b(2|two)\b",
            ),
            _key("10 GB of storage", _STARTER_INCLUDES, *_span("10", _GB, "ten")),
            _key("community support only", _STARTER_INCLUDES, _COMMUNITY),
        ],
        extra=[_fact("100 GB bandwidth", *_span("100", _GB))],
    ),
    _q(
        "P08", PLANS,
        "We're outgrowing Pro. How much storage and monthly bandwidth does Enterprise include, "
        "and what's the minimum we'd pay per month?",
        "Enterprise includes 5 TB of storage and 20 TB of monthly bandwidth (Pro has 200 GB and "
        "2 TB). It starts at $499 per month, with custom pricing above that.",
        [
            _key("5 TB storage", _ENT_INCLUDES, *_span("5", _TB, "five"), *_span("5000", _GB)),
            _key("20 TB bandwidth", _ENT_INCLUDES, *_span("20", _TB, "twenty")),
            _key("from $499", _ENT_PRICE, *_usd("499")),
        ],
        extra=[_fact("custom pricing above that", r"\bcustom\b|\bnegotiat")],
        also=[_PRO_INCLUDES],
    ),
    # ---- 02_api_rate_limits.md ------------------------------------------- #
    _q(
        "P09", LIMITS,
        "How do Pro and Enterprise compare on the number of API requests a key may make per day "
        "and on how many API keys an account can create?",
        "A Pro key may make 250,000 requests per day; Enterprise has no daily cap. A Pro account "
        "can create up to 25 keys, an Enterprise account an unlimited number.",
        [
            _key("Pro 250,000 per day", _PRO_RATE, *_K_250000),
            _key("Enterprise no daily cap", _ENT_RATE, *_NO_DAILY_CAP),
            _key("Pro 25 keys", _KEY_COUNTS, *_count("25", "twenty five")),
            _key(
                "Enterprise unlimited keys",
                _KEY_COUNTS,
                r"\bunlimited\b[^.]{0,25}\bkeys\b",
                r"\bkeys\b[^.]{0,25}\bunlimited\b",
                r"\bunlimited\s+number\b",
            ),
        ],
    ),
    _q(
        "P10", LIMITS,
        "Do API calls rejected with HTTP 429 count against my daily request quota, and what's "
        "the longest single wait Acme Cloud's retry guidance tells my client to use?",
        "No. Requests that get a 429 are not billed and do not count toward the daily total. "
        "Retry with exponential backoff (1, 2, 4 seconds and so on) up to a maximum wait of 32 "
        "seconds, giving up after five failed retries.",
        [
            _key(
                "429s do not count toward the daily total",
                _429_NOT_BILLED,
                r"\b(not|n't|never)\s+(\w+\s+){0,3}(count|counted)\b",
                r"\bexcluded\s+from\s+(the\s+|your\s+)?daily",
            ),
            _key("32-second maximum wait", _BACKOFF, *_span("32", _SECONDS, "thirty two")),
        ],
        extra=[
            _fact("not billed", r"(not|n't|never)\s+(be\s+)?(billed|charged)", r"\bno\s+charge"),
            _fact("exponential backoff", r"back[\s-]?off"),
            _fact(
                "five retries",
                r"\b(5|five)\b\W+(\w+\W+){0,3}(retr|attempt|tries)",
                r"(retr\w*|attempts?|tries)\W+(\w+\W+){0,3}\b(5|five)\b",
            ),
        ],
        forbidden=[
            _fact(
                "says 429s count toward the quota",
                _OPENS_WITH_YES,
                r"\b429s?\b[^.]{0,60}(?<!not\s)(?<!n't\s)\b(do|does|will)\s+count",
            )
        ],
    ),
    _q(
        "P11", LIMITS,
        "When my client gets a 429, what does the Retry-After header tell it, and after how "
        "many failed retries should it stop and report the request as failed?",
        "The Retry-After header gives the number of seconds to wait before retrying. The client "
        "should retry with exponential backoff and report the request as failed after five "
        "failed retries.",
        [
            _key(
                "Retry-After gives the seconds to wait",
                _RETRY_AFTER,
                r"\bseconds?\s+to\s+wait",
                r"\bhow\s+(many\s+seconds|long)\s+(to|it\s+should)\s+wait",
                r"\bwait\s+(\w+\s+){0,3}seconds",
                r"\bseconds\s+(\w+\s+){0,3}(before|until)\s+(retry|trying)",
            ),
            _key(
                "five retries",
                _FIVE_RETRIES,
                r"\b(5|five)\b\W+(\w+\W+){0,3}(retr|attempt|tries)",
                r"(retr\w*|attempts?|tries)\W+(\w+\W+){0,3}\b(5|five)\b",
            ),
        ],
        extra=[
            _fact("exponential backoff", r"back[\s-]?off"),
            _fact("32-second maximum", *_span("32", _SECONDS, "thirty two")),
        ],
        also=[_BACKOFF],
    ),
    _q(
        "P12", LIMITS,
        "What's the difference between the burst allowance and a temporary rate-limit increase "
        "on the Pro plan?",
        "The burst allowance is automatic and short: a key may exceed its per-minute limit by "
        "20% for up to 10 seconds, refilling after 60 seconds below the limit. A temporary "
        "increase must be requested by emailing support at least 48 hours in advance and gives "
        "up to three times the limit for at most 7 days.",
        [
            _key("burst of 20%", _BURST, percent("20")),
            _key("burst lasts up to 10 seconds", _BURST, *_span("10", _SECONDS, "ten")),
            _key(
                "increase up to three times",
                _TEMP_INCREASE,
                r"\b(three|3)\s*(times|x\b|×|-?fold)",
                r"\btripl",
            ),
            _key("increase lasts at most 7 days", _TEMP_INCREASE, *_span("7", _DAYS, "seven"), *_A_WEEK),
        ],
        extra=[
            _fact("48 hours' notice", *_span("48", _HOURS, "forty eight"), r"\b(2|two)\s+days"),
            _fact("request by email", _EMAIL),
        ],
        also=[_BURST_REFILL],
    ),
    _q(
        "P13", LIMITS,
        "I'm on Pro and need to upload a 5 GB backup archive. Can I do that in one request, and "
        "if not, what's the alternative and what part sizes does it use?",
        "No. A single upload request on Pro may be at most 2 GB, so a 5 GB file must use the "
        "multipart upload endpoint, which splits it into parts of 8 MB to 64 MB.",
        [
            _key("Pro single-upload limit 2 GB", _UPLOAD_LIMITS, *_span("2", _GB, "two")),
            _key("multipart upload endpoint", _MULTIPART_PARTS, _MULTIPART),
            _key(
                "8 MB minimum part",
                _MULTIPART_PARTS,
                *_span("8", _MB, "eight"),
                r"(?<![\d.])8\s*(-|to|and)\s*64\s*(MB|megabytes?)\b",
            ),
            _key("64 MB maximum part", _MULTIPART_PARTS, *_span("64", _MB, "sixty four")),
        ],
        forbidden=[
            _fact(
                "says the 5 GB file fits in one request",
                _OPENS_WITH_YES,
                r"\bpro\s+(allows|supports|permits)\s+(single\s+)?uploads?\s+(of\s+)?up\s+to\s+"
                r"(5|10|50)\s*GB",
            )
        ],
    ),
    _q(
        "P14", LIMITS,
        "We run three microservices on the Starter plan, each with its own API key. What "
        "per-minute rate can each service use, and could we add two more services with keys of "
        "their own?",
        "Limits apply per API key, not per account, so each service's key gets the full Starter "
        "limit of 60 requests per minute (and 10,000 a day). Starter allows up to 5 keys, so "
        "two more services with their own keys fit.",
        [
            _key(
                "limits are per key",
                _PER_KEY,
                r"\bper[\s-](api[\s-])?key\b",
                r"\beach\s+(api\s+)?key\s+(has|gets)\b",
                r"\b(not|rather\s+than)\s+(per[\s-]|shared\s+across\s+the\s+)account",
            ),
            _key("60 requests per minute", _STARTER_RATE, number("60"), r"\bsixty\b"),
            _key("up to 5 keys", _KEY_COUNTS, *_count("5", "five")),
        ],
        extra=[_fact("180 per minute in total", number("180"))],
        forbidden=[
            _fact(
                "says the limit is shared across the account",
                r"(?<!not\s)(?<!n't\s)\b(shared|split|pooled|divided)\s+(across|between|among)",
            )
        ],
        also=[_STARTER_RATE],
    ),
    _q(
        "P15", LIMITS,
        "Our Enterprise integration is very busy. What limits still apply to an Enterprise API "
        "key per minute, per day and for a single upload?",
        "An Enterprise key allows 6,000 requests per minute with no daily cap, and a single "
        "upload request may be at most 50 GB (larger files use multipart).",
        [
            _key("6,000 per minute", _ENT_RATE, *_K_6000),
            _key("no daily cap", _ENT_RATE, *_NO_DAILY_CAP),
            _key("50 GB single upload", _UPLOAD_LIMITS, *_span("50", _GB, "fifty")),
        ],
    ),
    _q(
        "P16", LIMITS,
        "Compare Starter and Pro on the per-minute request rate and on the largest file a "
        "single upload request can carry.",
        "Starter allows 60 requests per minute and single uploads of at most 100 MB. Pro allows "
        "600 requests per minute and single uploads of up to 2 GB.",
        [
            _key("Starter 60 per minute", _STARTER_RATE, number("60"), r"\bsixty\b"),
            _key("Pro 600 per minute", _PRO_RATE, number("600"), r"\bsix\s+hundred\b"),
            _key("Starter 100 MB upload", _UPLOAD_LIMITS, *_span("100", _MB)),
            _key("Pro 2 GB upload", _UPLOAD_LIMITS, *_span("2", _GB, "two")),
        ],
        also=[_PRO_RATE],
    ),
    _q(
        "P17", LIMITS,
        "Can an Enterprise customer use the 48-hour temporary-increase process to raise its API "
        "limit, or how are Enterprise limits handled? And what is the standard Enterprise "
        "per-minute limit?",
        "The temporary increase (up to three times the limit for at most 7 days) is described "
        "for Pro customers; Enterprise limits are set in the contract. The standard Enterprise "
        "limit is 6,000 requests per minute with no daily cap.",
        [
            _key("Enterprise limits set in the contract", _ENT_CONTRACT_LIMITS, r"\bcontract"),
            _key("6,000 per minute", _ENT_RATE, *_K_6000),
        ],
        extra=[
            _fact("no daily cap", *_NO_DAILY_CAP),
            _fact("temporary increase is for Pro", _PRO),
        ],
        also=[_TEMP_INCREASE],
    ),
    # ---- 03_sla_and_support.md ------------------------------------------- #
    _q(
        "P18", SLA,
        "If an outage pushed monthly uptime down to 98.9%, what service credit would a Pro "
        "customer get, and what would an Enterprise customer get for the same month?",
        "98.9% is below 99.0%, so a Pro customer earns a 25% credit and an Enterprise customer "
        "earns a 50% credit. Credits cannot exceed 50% of the monthly fee.",
        [
            _key("Pro 25%", _PRO_CREDITS, percent("25")),
            _key("Enterprise 50%", _ENT_CREDITS, percent("50")),
        ],
        forbidden=[
            _fact(
                "swaps the tiers",
                r"\bpro\b(?:(?!enterprise)[^.;,]){0,30}?\b50\s*%",
                r"\benterprise\b(?:(?!\bpro\b)[^.;,]){0,30}?\b25\s*%",
            )
        ],
        also=[_CREDIT_NO_CASH],
    ),
    _q(
        "P19", SLA,
        "Our Pro uptime last month was 99.95%. Are we owed a service credit, and what would an "
        "Enterprise customer have received at that same uptime?",
        "No. Pro commits to 99.9% monthly uptime and 99.95% meets that commitment, so there is "
        "no credit. Enterprise commits to 99.99%, and 99.95% falls between 99.9% and 99.99%, "
        "which earns a 10% credit.",
        [
            _key("Pro commitment 99.9%", _UPTIME, _UPTIME_999),
            _key(
                "no credit on Pro",
                _UPTIME,
                r"\bno\s+(service\s+)?credit",
                r"(not|n't)\s+(\w+\s+){0,3}(owed|entitled|eligible|due|get|receive|earn|qualify)",
                r"\bmeets?\s+(the\s+|its\s+|your\s+)?(pro\s+)?(99\.9|commitment)",
                r"\b(above|exceeds?)\s+(the\s+)?(pro\s+)?(99\.9|commitment)",
            ),
            _key("Enterprise 10% credit", _ENT_CREDITS, percent("10")),
        ],
        extra=[_fact("Enterprise commitment 99.99%", _UPTIME_9999)],
        forbidden=[_fact("says Pro is owed a credit", _OPENS_WITH_YES)],
    ),
    _q(
        "P20", SLA,
        "Our site on the Pro plan is running degraded. How quickly should we hear back from "
        "support and through which channel, and how would that compare if we were on "
        "Enterprise?",
        "Pro customers get email support on business days, with a first response within 8 "
        "business hours. On Enterprise, support is available at all hours and a severity 2 "
        "(degraded service) incident gets a first response within 1 hour.",
        [
            _key("Pro email support", _PRO_SUPPORT, _EMAIL),
            _key("8 business hours", _PRO_SUPPORT, *_span("8", _BUSINESS_HOURS, "eight")),
            _key(
                "Enterprise severity 2 within 1 hour",
                _SEVERITIES,
                r"(?<![\d.])1[\s-]*(hours?|hr)\b",
                r"\b(one|an)\s+hour\b",
            ),
        ],
        extra=[
            _fact("Enterprise support at all hours", r"all\s+hours|24\s*/\s*7|24x7|round[\s-]the[\s-]clock"),
            _fact("Pro on business days", r"business\s+days"),
        ],
        also=[_ENT_SUPPORT],
    ),
    _q(
        "P21", SLA,
        "If production goes down for an Enterprise customer, how quickly does support have to "
        "respond, and what written follow-up do we get afterwards and when?",
        "A severity 1 (production down) incident gets a first response within 15 minutes. "
        "Afterwards Acme Cloud publishes a written incident report within 5 business days, "
        "covering the timeline, the root cause and the steps taken to prevent a repeat.",
        [
            _key(
                "first response within 15 minutes",
                _SEVERITIES,
                *_span("15", _MINUTES, "fifteen"),
                r"\bquarter\s+(of\s+an\s+)?hour\b",
            ),
            _key("report within 5 business days", _INCIDENT_REPORT, *_span("5", _BUSINESS_DAYS, "five")),
            _key("report covers the root cause", _REPORT_CONTENTS, _ROOT_CAUSE),
        ],
        extra=[
            _fact("timeline", r"\btimeline\b"),
            _fact("prevention steps", r"\bprevent"),
        ],
    ),
    _q(
        "P22", SLA,
        "Our Enterprise uptime was 99.92% one month and 99.85% the next. Which service-credit "
        "tier applies to each month?",
        "99.92% is between 99.9% and 99.99%, so it earns a 10% credit; 99.85% is between 99.0% "
        "and 99.9%, so it earns a 30% credit. Each credit must be claimed within 30 days of the "
        "end of the affected month.",
        [
            _key("99.92% earns 10%", _ENT_CREDITS, percent("10")),
            _key("99.85% earns 30%", _ENT_CREDITS, percent("30")),
        ],
        forbidden=[
            _fact(
                "swaps the tiers",
                r"99\.92\s*%?[^.;,]{0,30}?\b30\s*%",
                r"99\.85\s*%?[^.;,]{0,30}?\b10\s*%",
            )
        ],
        also=["Credits must be claimed within 30 days of the end of the affected month."],
    ),
    _q(
        "P23", SLA,
        "Something breaks on our Pro site on a Saturday. Will Pro support pick it up over the "
        "weekend, and what uptime does the Pro plan actually commit to?",
        "Pro support is email support on business days only, with a first response within 8 "
        "business hours, so a Saturday issue is answered on the next business day (Enterprise "
        "is the plan with support at all hours). Pro commits to 99.9% monthly uptime.",
        [
            _key(
                "support on business days only",
                _PRO_SUPPORT,
                r"\bbusiness\s+days?\b",
                r"\bweekdays?\b",
                r"\bworking\s+days?\b",
            ),
            _key("99.9% uptime", _UPTIME, _UPTIME_999),
        ],
        extra=[_fact("8 business hours", *_span("8", _BUSINESS_HOURS, "eight"))],
        forbidden=[
            _fact(
                "says Pro support is around the clock or commits to 99.99%",
                _OPENS_WITH_YES,
                r"\bpro\b(?:(?!enterprise)[^.]){0,40}(24\s*/\s*7|all\s+hours|around\s+the\s+clock)",
                r"\bpro\s+(plan\s+)?(commits|guarantees|promises|offers)\s+(to\s+)?99\.99",
            )
        ],
    ),
    _q(
        "P24", SLA,
        "We're on Pro and uptime came in at 98.7% for a month that also had a two-hour Sunday "
        "maintenance window. Which credit applies, and does the maintenance window count "
        "against us?",
        "98.7% is below 99.0%, so the Pro plan's 25% credit applies. Scheduled maintenance does "
        "not count: uptime excludes scheduled maintenance, which takes place on Sundays between "
        "02:00 and 04:00 UTC and is announced at least 72 hours in advance.",
        [
            _key("25% credit", _PRO_CREDITS, percent("25")),
            _key(
                "maintenance is excluded",
                _MAINTENANCE,
                r"\bexclud",
                r"(not|n't)\s+(\w+\s+){0,3}count",
                r"\bdoesn't\s+count",
            ),
        ],
        extra=[
            _fact("02:00-04:00 UTC", r"02:00|2:00\s*(am|a\.m\.)?"),
            _fact("72 hours' notice", *_span("72", _HOURS, "seventy two")),
        ],
        forbidden=[
            _fact(
                "says maintenance counts as downtime",
                r"(?<!not\s)(?<!n't\s)\bcounts?\s+(as|towards?|against)\s+(\w+\s+){0,2}"
                r"(downtime|uptime|you|us|the\s+sla)",
            )
        ],
    ),
    _q(
        "P25", SLA,
        "What counts as a severity 3 ticket on Enterprise and how fast is the first response, "
        "and how does that compare with the response time Pro customers get by email?",
        "Severity 3 covers general questions and gets a first response within 4 hours on "
        "Enterprise. Pro customers get email support on business days with a first response "
        "within 8 business hours.",
        [
            _key("severity 3 is general questions", _SEVERITIES, r"\bgeneral\s+(questions?|enquir|inquir)"),
            _key("within 4 hours", _SEVERITIES, *_span("4", _HOURS, "four")),
            _key("Pro 8 business hours", _PRO_SUPPORT, *_span("8", _BUSINESS_HOURS, "eight")),
        ],
    ),
    # ---- 04_security_and_data.md ----------------------------------------- #
    _q(
        "P26", SECURITY,
        "How is my data protected with encryption at rest and in transit, and how often are the "
        "encryption keys rotated?",
        "All customer data is encrypted at rest with AES-256 and in transit with TLS 1.3. "
        "Encryption keys are rotated every 90 days, and Enterprise customers may supply and "
        "manage their own keys.",
        [
            _key("AES-256 at rest", _ENCRYPTION, r"\bAES[\s-]?256\b"),
            _key("TLS 1.3 in transit", _ENCRYPTION, r"\bTLS\s*v?1\.3\b"),
            _key(
                "keys rotated every 90 days",
                _KEY_ROTATION,
                *_span("90", _DAYS, "ninety"),
                r"\b(3|three)\s+months\b",
                r"\bquarterly\b",
            ),
        ],
        extra=[_fact("Enterprise can bring its own keys", r"\bown\s+(encryption\s+)?keys\b")],
        also=[_OWN_KEYS],
    ),
    _q(
        "P27", SECURITY,
        "We created our project in Frankfurt but now want it in Singapore. Can we just switch "
        "the region, and will our data ever be stored outside the region we picked?",
        "No. A project's region cannot be changed after creation; moving requires creating a new "
        "project in Singapore and migrating the data. Data never leaves the chosen region unless "
        "you enable cross-region backups.",
        [
            _key(
                "region cannot be changed",
                _REGION_FIXED,
                r"(cannot|can't|can\s+not|could\s+not|not)\s+(be\s+)?(simply\s+|just\s+)?"
                r"(chang|modif|mov|switch|alter)",
                r"\b(fixed|permanent|immutable|locked)\b",
            ),
            _key(
                "create a new project and migrate",
                _REGION_FIXED,
                r"\bnew\s+project\b",
                r"\bmigrat",
            ),
            _key("only cross-region backups take data out", _REGION_STAYS, _CROSS_REGION),
        ],
        forbidden=[
            _fact(
                "says the region can be switched",
                _OPENS_WITH_YES,
                r"\b(can|may)\s+(simply\s+|just\s+)?(switch|change|move)\s+(the\s+|your\s+|its\s+)?"
                r"region",
            )
        ],
    ),
    _q(
        "P28", SECURITY,
        "I found a security bug in Acme Cloud. How quickly will the security team acknowledge "
        "my report, and how fast are critical and non-critical issues fixed?",
        "Reports are acknowledged within 2 business days. Critical issues are fixed within 7 "
        "days, and all other issues within 30 days.",
        [
            _key("acknowledged within 2 business days", _VULN_ACK, *_span("2", _BUSINESS_DAYS, "two")),
            _key("critical fixed within 7 days", _VULN_FIX, *_span("7", _DAYS, "seven"), *_A_WEEK),
            _key("others fixed within 30 days", _VULN_FIX, *_span("30", _DAYS, "thirty")),
        ],
        forbidden=[
            _fact(
                "says critical issues take 30 days",
                r"\bcritical\s+(\w+\s+){0,4}(30|thirty)\s*days",
            )
        ],
    ),
    _q(
        "P29", SECURITY,
        "I want a contractor to deploy code to our projects but not be able to add or remove "
        "team members or touch billing. Which role fits, and who keeps control of members and "
        "billing?",
        "Give the contractor the Editor role: an Editor can deploy and change projects but "
        "cannot see billing. Only an Owner can manage billing, members and all projects.",
        [
            _key("Editor role", _EDITOR_ROLE, _EDITOR),
            _key("Owner manages members and billing", _OWNER_ROLE, _OWNER),
        ],
        extra=[_fact("Viewer is read-only", *_READ_ONLY)],
        forbidden=[
            _fact(
                "recommends Owner or Viewer for the contractor",
                r"\b(give|assign|make)\w*\s+(the\s+)?(contractor|them|him|her)\s+(the\s+|an?\s+)?"
                r"(owner|viewer)\b",
                r"\b(owner|viewer)\s+role\s+(fits|is\s+(the\s+)?(right|best))",
                r"\beditors?\s+(can|may)\s+(also\s+)?(manage|see|view|access)\s+(the\s+)?billing",
            )
        ],
    ),
    _q(
        "P30", SECURITY,
        "On the Enterprise plan, how often are backups taken, how long is each kept, and "
        "roughly how long would it take to restore 100 GB?",
        "Enterprise takes a backup every 6 hours and keeps it for 90 days. Restoring takes about "
        "10 minutes per 50 GB, so 100 GB takes about 20 minutes.",
        [
            _key("every 6 hours", _ENT_BACKUPS, *_EVERY_6_HOURS),
            _key("kept 90 days", _ENT_BACKUPS, *_span("90", _DAYS, "ninety")),
        ],
        extra=[
            _fact("10 minutes per 50 GB", *_span("50", _GB, "fifty")),
            _fact("about 20 minutes", *_span("20", _MINUTES, "twenty")),
        ],
        also=[_RESTORE],
    ),
    _q(
        "P31", SECURITY,
        "Would a permission change made by a teammate show up in an audit log on the Starter "
        "plan? What about on Pro, and how long would the record be kept?",
        "Not on Starter: the Starter plan has no audit log. On Pro every permission change "
        "(along with logins, deployments and API key creation) is written to the audit log, "
        "which is kept for 30 days (1 year on Enterprise).",
        [
            _key(
                "Starter has no audit log",
                _STARTER_NO_AUDIT,
                r"\bno\s+audit\s+log",
                r"(does\s+not|doesn't|don't|do\s+not)\s+(have|include|keep|get|offer)\s+"
                r"(an?\s+|any\s+)?audit",
                r"\bnot\s+on\s+starter\b",
                r"\bwithout\s+(an?\s+)?audit",
            ),
            _key("Pro keeps logs 30 days", _AUDIT_RETENTION, *_span("30", _DAYS, "thirty")),
        ],
        extra=[
            _fact("permission changes are logged", r"permission\s+change"),
            _fact("Enterprise 1 year", *_ONE_YEAR),
        ],
        forbidden=[_fact("says Starter logs it", _OPENS_WITH_YES)],
        also=[_AUDIT_EVENTS],
    ),
    _q(
        "P32", SECURITY,
        "I'm on Starter and accidentally dropped a database table. Can I restore it from an "
        "automatic backup, and what would the Pro plan have given me?",
        "No. The Starter plan has no automatic backups. Pro takes a backup every day and keeps "
        "it for 14 days.",
        [
            _key(
                "Starter has no automatic backups",
                _STARTER_NO_BACKUPS,
                r"\bno\s+(automatic\s+)?backups?",
                r"(does\s+not|doesn't|don't|do\s+not)\s+(have|include|take|keep|get|offer)\s+"
                r"(any\s+)?(automatic\s+)?backups?",
                r"\bwithout\s+(automatic\s+)?backups",
            ),
            _key("Pro backs up daily", _PRO_BACKUPS, *_DAILY),
            _key("Pro keeps 14 days", _PRO_BACKUPS, *_span("14", _DAYS, "fourteen"), r"\b(two|2)[\s-]+weeks?\b"),
        ],
        forbidden=[_fact("says Starter can restore", _OPENS_WITH_YES)],
    ),
    _q(
        "P33", SECURITY,
        "I deleted a project containing customer data yesterday. Is it already gone everywhere, "
        "or could copies still exist in backups, and for how long?",
        "Not necessarily gone everywhere. Data is removed from live systems within 24 hours, "
        "but copies can remain in backups for up to 35 days.",
        [
            _key(
                "removed from live systems within 24 hours",
                _PROJECT_DELETION,
                *_span("24", _HOURS, "twenty four"),
                r"\b(a|one)\s+day\b",
            ),
            _key("removed from backups within 35 days", _PROJECT_DELETION, *_span("35", _DAYS, "thirty five")),
        ],
    ),
    _q(
        "P34", SECURITY,
        "On an Enterprise account, do members with the Viewer role also have to use two-factor "
        "authentication, and what can a Viewer actually do?",
        "Yes. Two-factor authentication is mandatory for every member of an Enterprise account, "
        "Viewers included (it is optional only on Starter and Pro). A Viewer has read-only "
        "access.",
        [
            _key(
                "mandatory for every Enterprise member",
                _TWO_FACTOR,
                r"\b(mandatory|required|compulsory|enforced|must)\b",
            ),
            _key("Viewer is read-only", _VIEWER_ROLE, *_READ_ONLY),
        ],
        forbidden=[
            _fact(
                "says Viewers are exempt",
                _OPENS_WITH_NO,
                r"\boptional\s+for\s+(viewers|them|enterprise)",
                r"(not|n't)\s+(\w+\s+){0,2}(mandatory|required|compulsory|enforced)\s+for\s+viewers",
                r"\bviewers?\s+(are|is)\s+exempt",
            )
        ],
    ),
    _q(
        "P35", SECURITY,
        "We're an Indian company that wants customer data kept in India. Is there a region for "
        "that, when do we choose it, and could backups ever move the data elsewhere?",
        "Yes: Mumbai is one of the four regions, and you choose it when creating a project (it "
        "cannot be changed afterwards). Data never leaves the chosen region unless you enable "
        "cross-region backups.",
        [
            _key("Mumbai region", _REGIONS, r"\bMumbai\b"),
            _key(
                "chosen when creating the project",
                _REGIONS,
                r"\b(when|while|at)\s+(\w+\s+){0,2}creat",
                r"\bcreation\b",
            ),
            _key("only cross-region backups take data out", _REGION_STAYS, _CROSS_REGION),
        ],
        extra=[_fact("cannot be changed later", r"(cannot|can't|not)\s+(be\s+)?chang")],
        also=[_REGION_FIXED],
    ),
    # ---- 05_billing_and_refunds.md --------------------------------------- #
    _q(
        "P36", BILLING,
        "My card payment to Acme Cloud failed. When will they try charging again, and at what "
        "point does my account get suspended?",
        "Acme Cloud retries after 3 days and again after 7 days. After the second failed retry "
        "the account is suspended; projects stay online for a further 5 days and are then "
        "paused.",
        [
            _key("retry after 3 days", _RETRIES, *_span("3", _DAYS, "three")),
            _key("retry after 7 days", _RETRIES, *_span("7", _DAYS, "seven"), *_A_WEEK),
            _key(
                "suspended after the second failed retry",
                _SUSPENSION,
                r"\bsecond\b[^.]{0,60}\bsuspend",
                r"\bsuspend[^.]{0,60}\bsecond\b",
                r"\bboth\b[^.]{0,60}\bsuspend",
            ),
        ],
        extra=[_fact("5 more days online", *_span("5", _DAYS, "five"))],
    ),
    _q(
        "P37", BILLING,
        "Our account was suspended after failed payments. How long do our projects stay online, "
        "and how long is our data kept once the account is paused?",
        "Projects stay online for a further 5 days after suspension and are then paused. Data in "
        "a paused account is kept for 30 days before deletion.",
        [
            _key("online for a further 5 days", _SUSPENSION, *_span("5", _DAYS, "five")),
            _key("data kept 30 days when paused", _PAUSED_DATA, *_span("30", _DAYS, "thirty")),
        ],
    ),
    _q(
        "P38", BILLING,
        "Two weeks after my first payment on a monthly plan I decided Acme Cloud isn't for me. "
        "Can I still get my money back, and what happens to the service for the rest of the "
        "month?",
        "No. Monthly plans can only be refunded in full within 7 days of the first payment; "
        "after that monthly payments are not refundable. The plan stays active until the end of "
        "the paid month.",
        [
            _key("7-day refund window", _MONTHLY_REFUND, *_span("7", _DAYS, "seven"), *_A_WEEK),
            _key(
                "plan stays active to the end of the paid month",
                _MONTHLY_AFTER,
                r"\b(stays?|remains?|keeps?|continues?)\s+(\w+\s+){0,3}(active|running|available|access)",
                r"\buntil\s+the\s+end\s+of\s+(the\s+|your\s+)?(paid\s+|current\s+|billing\s+)?"
                r"(month|period|cycle)",
            ),
        ],
        forbidden=[
            _fact(
                "says a refund is still possible",
                _OPENS_WITH_YES,
                r"\bmonthly\s+(plans?\s+)?(are|is|can\s+be)\s+refund\w*\s+within\s+(14|30)",
            )
        ],
    ),
    _q(
        "P39", BILLING,
        "I'm in India and want to pay with UPI. Is that accepted, and will GST be added on top "
        "of the plan price?",
        "Yes, Acme Cloud accepts UPI (as well as credit and debit cards). Prices exclude tax, "
        "and customers in India are charged 18% GST on top.",
        [
            _key(
                "UPI is accepted",
                _PAYMENT_METHODS,
                r"^\W*yes\b",
                r"\bUPI\b[^.]{0,40}\b(accept|support|allow|fine|available)",
                r"\b(accept|support|allow)\w*\s+(\w+\W+){0,5}UPI\b",
            ),
            _key(
                "prices exclude tax",
                _PRICES_EXCLUDE_TAX,
                r"\bexclud\w*\s+(\w+\s+){0,2}(tax|gst)",
                r"\b(tax|gst)\s+(is\s+)?(added\s+|charged\s+)?on\s+top",
                r"(do\s+not|don't|doesn't|does\s+not)\s+include\s+(\w+\s+){0,2}(tax|gst)",
                r"\b(tax|gst)\s+is\s+(charged|added)",
            ),
            _key("18% GST", _GST, percent("18")),
        ],
        forbidden=[
            _fact(
                "says UPI is not accepted or prices include tax",
                r"(not|n't)\s+(\w+\s+){0,2}(accept|support)\w*\s+UPI",
                r"\bUPI\s+(is\s+)?(not|n't|isn't)\b",
                r"\bprices?\s+(already\s+)?includ\w*\s+(\w+\s+){0,2}(gst|tax)",
            )
        ],
    ),
    _q(
        "P40", BILLING,
        "I signed up for a monthly plan on the 17th. When will I be billed each month, who "
        "receives the invoice, and how long do we have to pay it?",
        "Monthly plans are billed on the same date each month as the original sign-up, so on "
        "the 17th. Invoices are emailed to the account Owner and are due within 15 days.",
        [
            _key("same date each month", _MONTHLY_BILLING, r"\b17(th)?\b(?!\s*%)", *_SAME_DATE),
            _key("invoice goes to the Owner", _INVOICES, _OWNER),
            _key("due within 15 days", _INVOICES, *_span("15", _DAYS, "fifteen")),
        ],
    ),
    _q(
        "P41", BILLING,
        "Walk me through getting a refund on an annual plan during its first month: is it full "
        "or partial, where does the money go, and how long does it take to arrive?",
        "Annual plans can be refunded in full within 30 days of payment, so in the first month "
        "you get a full refund. Refunds are returned to the original payment method within 5 to "
        "10 business days.",
        [
            _key("full refund", _ANNUAL_REFUND, r"\bin\s+full\b", r"\bfull\s+refund", r"\bfully\s+refund", r"100\s*%"),
            _key("30-day window", _ANNUAL_REFUND, *_span("30", _DAYS, "thirty")),
            _key(
                "original payment method",
                _REFUND_TIMING,
                r"\boriginal\s+(payment\s+)?method",
                r"\bsame\s+(payment\s+)?(method|card)",
            ),
            _key("5 to 10 business days", _REFUND_TIMING, *_FIVE_TO_TEN_BUSINESS_DAYS),
        ],
    ),
    _q(
        "P42", BILLING,
        "We're a GST-registered business in India. Can our GST number appear on Acme Cloud "
        "invoices, who receives the invoices, and what GST rate applies?",
        "Yes. A valid GST number can be added to the account so that it appears on invoices. "
        "Invoices are emailed to the account Owner, and customers in India are charged 18% GST.",
        [
            _key(
                "GST number can be added",
                _GST_NUMBER,
                r"\badd\w*\b[^.]{0,50}\bGST",
                r"\bGST\s*(number|no\b|registration|id\b|in\b)[^.]{0,50}\badd",
                r"\bGSTIN\b[^.]{0,50}\badd",
            ),
            _key("invoices go to the Owner", _INVOICES, _OWNER),
            _key("18% GST", _GST, percent("18")),
        ],
    ),
    _q(
        "P43", BILLING,
        "Can I pay for the Pro plan by bank transfer? What payment options do I actually have?",
        "No. Acme Cloud accepts credit cards, debit cards and UPI; bank transfer against an "
        "invoice is an extra option only for Enterprise customers.",
        [
            _key("credit cards", _PAYMENT_METHODS, r"\bcredit\b"),
            _key("debit cards", _PAYMENT_METHODS, r"\bdebit\b"),
            _key("UPI", _PAYMENT_METHODS, r"\bUPI\b"),
            _key(
                "bank transfer is for Enterprise",
                _BANK_TRANSFER,
                r"bank\s+transfer[^.]{0,60}\benterprise\b",
                r"\benterprise\b[^.]{0,60}bank\s+transfer",
            ),
        ],
        forbidden=[
            _fact(
                "says Pro can pay by bank transfer",
                _OPENS_WITH_YES,
                r"\bpro\s+(customers\s+|plan\s+)?(can|may)\s+(also\s+)?pay\s+by\s+bank",
            )
        ],
    ),
    # ---- Two documents ------------------------------------------------------ #
    _q(
        "P44", _sources(SECURITY, BILLING),
        "If I close my Acme Cloud account halfway through a month on a monthly plan I've had for "
        "a while, do I get a refund for the unused half, and how long until all my data is "
        "deleted?",
        "No. Monthly plans can be refunded only within 7 days of the first payment; cancelling "
        "stops future charges but does not trigger a refund outside the refund windows, and the "
        "plan stays active until the end of the paid month. When an account is closed, all data "
        "is deleted within 60 days.",
        [
            _key("refund only within 7 days", _MONTHLY_REFUND, *_span("7", _DAYS, "seven"), *_A_WEEK),
            _key("data deleted within 60 days", _ACCOUNT_CLOSURE, *_span("60", _DAYS, "sixty")),
        ],
        extra=[_fact("stays active to the end of the month", r"\buntil\s+the\s+end\s+of")],
        forbidden=[
            _fact(
                "promises a pro-rated refund",
                _OPENS_WITH_YES,
                r"\byou('ll|\s+will)?\s+(get|receive)\s+(a\s+)?(pro[\s-]?rated|partial)\s+refund",
            )
        ],
        also=[_CANCEL_NO_REFUND, _MONTHLY_AFTER],
    ),
    _q(
        "P45", _sources(PLANS, BILLING),
        "I paid for a year of Pro up front and want to leave after four months. How was the "
        "annual price set, and how will my refund be worked out?",
        "Annual billing gives a 20% discount on Pro (a year costs $470.40 instead of $588). "
        "After 30 days an annual plan is no longer refunded in full: the unused full months are "
        "refunded minus a 15% early-termination fee.",
        [
            _key("20% annual discount", _ANNUAL_DISCOUNT, percent("20")),
            _key(
                "unused full months refunded",
                _ANNUAL_AFTER,
                r"\bunused\s+(full\s+)?months",
                r"\bremaining\s+(full\s+)?months",
            ),
            _key("15% early-termination fee", _ANNUAL_AFTER, percent("15")),
        ],
        extra=[
            _fact("$470.40 a year", *_usd("470.40")),
            _fact("30-day full-refund window", *_span("30", _DAYS, "thirty")),
        ],
    ),
    _q(
        "P46", _sources(PLANS, BILLING),
        "As an Enterprise customer, can we pay by bank transfer, and is Enterprise billed "
        "monthly or on an annual contract?",
        "Yes. Enterprise customers can also pay by bank transfer against an invoice. Enterprise "
        "contracts are annual by default and are negotiated with the sales team.",
        [
            _key("bank transfer against an invoice", _BANK_TRANSFER, r"\binvoice"),
            _key(
                "annual by default",
                _ENT_CONTRACT,
                r"\bannual\w*\s+by\s+default",
                r"\bdefault\w*\s+(to\s+)?(an\s+)?annual",
                r"\bannual\s+(contracts?|terms?|basis|agreements?)",
            ),
        ],
        extra=[_fact("negotiated with sales", r"\bsales\b|\bnegotiat")],
        forbidden=[
            _fact(
                "says bank transfer is unavailable",
                _OPENS_WITH_NO,
                r"\bbank\s+transfers?\s+(is|are)\s+(not|n't)",
                r"\bbank\s+transfers?\s+(isn't|aren't)",
                r"(cannot|can't|not\s+able\s+to)\s+pay\s+by\s+bank",
            )
        ],
    ),
    _q(
        "P47", _sources(PLANS, BILLING),
        "We were charged storage overage last month and now want to cancel within the 7-day "
        "refund window. Will the overage be refunded along with the plan fee, and how is "
        "storage overage priced?",
        "No. The monthly fee can be refunded in full within 7 days of the first payment, but "
        "overage charges are never refundable. Storage above the plan limit costs $0.08 per GB "
        "per month.",
        [
            _key("overage is never refundable", _OVERAGE_NO_REFUND, *_NOT_REFUNDABLE),
            _key("$0.08 per GB per month", _STORAGE_OVERAGE, *_STORAGE_RATE),
        ],
        forbidden=[_fact("says overage is refunded", *_OVERAGE_REFUNDED)],
        also=[_MONTHLY_REFUND],
    ),
    _q(
        "P48", _sources(PLANS, BILLING),
        "My free trial is about to end. Will I be charged automatically, and which payment "
        "methods can I use when I pick a plan?",
        "No automatic charge: no credit card is required to start the trial, and when it ends "
        "the account becomes read-only until you choose a plan. You can then pay by credit "
        "card, debit card or UPI.",
        [
            _key(
                "no card required for the trial",
                _TRIAL_NO_CARD,
                r"\bno\s+(credit\s+)?card",
                r"(not|n't|never)\s+(\w+\s+){0,3}(need|require)",
                r"\bwithout\s+(a\s+|any\s+)?(credit\s+)?card",
            ),
            _key("read-only until a plan is chosen", _TRIAL_END, *_READ_ONLY),
            _key("UPI accepted", _PAYMENT_METHODS, r"\bUPI\b"),
        ],
        extra=[_fact("cards accepted", r"\bdebit\b")],
        forbidden=[
            _fact(
                "says the trial converts to a paid plan automatically",
                _OPENS_WITH_YES,
                r"(?<!n't\sbe\s)(?<!not\sbe\s)\bautomatically\s+(charged|billed|converted|"
                r"moved\s+to\s+a\s+paid)",
                r"\b(will|'ll)\s+be\s+charged\s+automatically",
            )
        ],
    ),
    _q(
        "P49", _sources(PLANS, BILLING),
        "Our Pro bill shows a $40 storage overage. What's the per-GB storage rate, roughly how "
        "many GB over the limit does that imply, and can we get that charge refunded?",
        "Storage above the plan limit costs $0.08 per GB per month, so $40 means about 500 GB "
        "over Pro's 200 GB. Overage charges are never refundable.",
        [
            _key("$0.08 per GB per month", _STORAGE_OVERAGE, *_STORAGE_RATE),
            _key("overage is never refundable", _OVERAGE_NO_REFUND, *_NOT_REFUNDABLE),
        ],
        extra=[
            _fact("about 500 GB over", *_span("500", _GB)),
            _fact("Pro includes 200 GB", *_span("200", _GB)),
        ],
        forbidden=[_fact("says overage is refunded", *_OVERAGE_REFUNDED)],
    ),
    _q(
        "P50", _sources(PLANS, BILLING),
        "Is overage charged at the same time as my monthly plan fee? Explain when overage is "
        "billed and when the monthly fee is billed.",
        "Overage is billed at the end of each billing cycle, while a monthly plan fee is billed "
        "on the same date each month as the original sign-up. Invoices are due within 15 days.",
        [
            _key("overage at the end of each billing cycle", _OVERAGE_BILLED, *_END_OF_CYCLE),
            _key("monthly fee on the sign-up date", _MONTHLY_BILLING, *_SAME_DATE),
        ],
        extra=[_fact("due within 15 days", *_span("15", _DAYS, "fifteen"))],
        forbidden=[
            _fact(
                "says overage is charged immediately",
                r"\boverage\s+(\w+\s+){0,3}(charged|billed)\s+(immediately|right\s+away|"
                r"as\s+soon\s+as|in\s+real\s+time)",
            )
        ],
    ),
    _q(
        "P51", _sources(PLANS, LIMITS),
        "Compare Starter and Pro on how many projects I can run and how many API keys I can "
        "create.",
        "Starter includes 2 projects and up to 5 API keys. Pro includes 15 projects and up to 25 "
        "API keys.",
        [
            _key(
                "Starter 2 projects",
                _STARTER_INCLUDES,
                r"\b(2|two)\s+projects",
                r"\b(2|two)\b[^.\d]{0,20}projects",
                r"\bprojects\b[^.\d]{0,20}\b(2|two)\b",
            ),
            _key("Pro 15 projects", _PRO_INCLUDES, *_count("15", "fifteen")),
            _key(
                "Starter 5 keys",
                _KEY_COUNTS,
                r"\b(5|five)\s+(api\s+)?keys",
                r"\b(5|five)\b[^.\d]{0,20}keys",
                r"\bkeys\b[^.\d]{0,20}\b(5|five)\b",
            ),
            _key("Pro 25 keys", _KEY_COUNTS, *_count("25", "twenty five")),
        ],
    ),
    _q(
        "P52", _sources(PLANS, LIMITS),
        "We need more than 250,000 API calls a day from a single key. Which plan allows that, "
        "and what is its starting monthly price?",
        "Only the Enterprise plan. Pro caps each key at 250,000 requests per day, while "
        "Enterprise has no daily cap (6,000 requests per minute). Enterprise starts at $499 per "
        "month.",
        [
            _key("Enterprise", _ENT_RATE, _ENTERPRISE),
            _key("no daily cap", _ENT_RATE, *_NO_DAILY_CAP),
            _key("from $499", _ENT_PRICE, *_usd("499")),
        ],
        extra=[_fact("6,000 per minute", *_K_6000)],
        forbidden=[
            _fact(
                "says Pro has no daily cap",
                r"\bpro\b[^.]{0,30}\b(no|without\s+a)\s+daily\s+(cap|limit)",
                r"\bpro\s+(plan\s+)?(allows|has)\s+(unlimited|no\s+(daily\s+)?cap)",
            )
        ],
        also=[_PRO_RATE],
    ),
    _q(
        "P53", _sources(PLANS, LIMITS),
        "We need about 1,000 API requests per minute and single uploads of around 5 GB. Which "
        "plan meets both, what does it start at, and what are its limits?",
        "Enterprise. Pro is capped at 600 requests per minute and 2 GB single uploads, so it "
        "falls short. Enterprise allows 6,000 requests per minute and single uploads of up to "
        "50 GB, and starts at $499 per month.",
        [
            _key("Enterprise", _ENT_RATE, _ENTERPRISE),
            _key("from $499", _ENT_PRICE, *_usd("499")),
            _key("6,000 per minute", _ENT_RATE, *_K_6000),
            _key("50 GB uploads", _UPLOAD_LIMITS, *_span("50", _GB, "fifty")),
        ],
        forbidden=[
            _fact(
                "recommends Pro",
                r"\b(choose|pick|recommend|go\s+with|use)\s+(the\s+)?pro\b",
                r"\bpro\s+(plan\s+)?(\(\$49\)\s+)?(meets|covers|handles|is\s+enough|works|fits)",
                r"\bpro\s+at\s+\$\s*49\s+(meets|covers|handles|works|fits)",
            )
        ],
        also=[_PRO_RATE],
    ),
    _q(
        "P54", _sources(PLANS, SLA),
        "Is it worth paying for Enterprise instead of Pro purely for the uptime guarantee? "
        "Compare the uptime commitments and the starting monthly prices.",
        "Pro commits to 99.9% monthly uptime for $49 a month; Enterprise commits to 99.99% and "
        "starts at $499 a month, about ten times the price.",
        [
            _key("Pro 99.9%", _UPTIME, _UPTIME_999),
            _key("Enterprise 99.99%", _UPTIME, _UPTIME_9999),
            _key("Pro $49", _PRO_PRICE, *_usd("49")),
            _key("Enterprise from $499", _ENT_PRICE, *_usd("499")),
        ],
    ),
    _q(
        "P55", _sources(PLANS, SECURITY),
        "Which security features does the Enterprise plan add on top of Pro?",
        "Enterprise adds single sign-on, lets customers supply and manage their own encryption "
        "keys, makes two-factor authentication mandatory for every member (it is optional on "
        "Pro) and keeps audit logs for 1 year instead of 30 days.",
        [
            _key("single sign-on", _ENT_INCLUDES, _SSO),
            _key(
                "own encryption keys",
                _OWN_KEYS,
                r"\bown\s+(encryption\s+)?keys\b",
                r"\bbring[\s-]your[\s-]own[\s-]key|\bBYOK\b",
                r"\b(supply|manage)\s+(\w+\s+){0,3}keys\b",
            ),
            _key(
                "mandatory two-factor authentication",
                _TWO_FACTOR,
                r"(two[\s-]factor|2FA|MFA)[^.]{0,80}?(mandatory|required|enforced|compulsory)",
                r"(mandatory|required|enforced|compulsory)[^.]{0,40}?(two[\s-]factor|2FA|MFA)",
            ),
            _key("audit logs kept 1 year", _AUDIT_RETENTION, *_ONE_YEAR),
        ],
        extra=[_fact("Pro audit logs 30 days", *_span("30", _DAYS, "thirty"))],
    ),
    _q(
        "P56", _sources(PLANS, SECURITY),
        "Does the free trial include automatic backups? If so, how often are they taken and how "
        "long are they kept?",
        "Yes. The free trial is of the Pro plan, and Pro takes a backup every day and keeps it "
        "for 14 days.",
        [
            _key("trial is of the Pro plan", _TRIAL, _PRO),
            _key("daily backups", _PRO_BACKUPS, *_DAILY),
            _key("kept 14 days", _PRO_BACKUPS, *_span("14", _DAYS, "fourteen"), r"\b(two|2)[\s-]+weeks?\b"),
        ],
        forbidden=[
            _fact(
                "says the trial has no backups",
                _OPENS_WITH_NO,
                r"\btrial\s+(\w+\s+){0,3}(no|without)\s+(automatic\s+)?backups",
            )
        ],
    ),
    _q(
        "P57", _sources(LIMITS, SLA),
        "Our Enterprise integration is hitting 429 errors and production is effectively down. "
        "What is our per-minute limit, and how fast should support respond to a production-down "
        "ticket?",
        "An Enterprise key allows 6,000 requests per minute (with no daily cap; limits are set "
        "in the contract). A severity 1 (production down) incident gets a first response within "
        "15 minutes, and support is available at all hours.",
        [
            _key("6,000 per minute", _ENT_RATE, *_K_6000),
            _key(
                "first response within 15 minutes",
                _SEVERITIES,
                *_span("15", _MINUTES, "fifteen"),
                r"\bquarter\s+(of\s+an\s+)?hour\b",
            ),
        ],
        extra=[
            _fact("severity 1", r"severity\s*1\b|\bsev\s*1\b"),
            _fact("429s are not billed", r"(not|n't|never)\s+(be\s+)?(billed|charged)"),
        ],
        also=[_ENT_CONTRACT_LIMITS, _ENT_SUPPORT],
    ),
    _q(
        "P58", _sources(LIMITS, SECURITY),
        "Our Enterprise project lives in Frankfurt. Can we push a 30 GB dataset to it in a "
        "single upload request, and will the data stay in Frankfurt?",
        "Yes. A single upload request on Enterprise may be up to 50 GB, so 30 GB fits. The data "
        "never leaves the chosen region unless you enable cross-region backups.",
        [
            _key("50 GB single upload", _UPLOAD_LIMITS, *_span("50", _GB, "fifty")),
            _key(
                "data never leaves the region",
                _REGION_STAYS,
                r"\bnever\s+leaves?\b",
                r"\b(stays?|remains?|kept|stored)\s+(\w+\s+){0,2}(in|within)\s+(frankfurt|the\s+"
                r"(chosen\s+)?region|that\s+region|your\s+region)",
                r"(not|n't)\s+leave",
            ),
            _key("unless cross-region backups", _REGION_STAYS, _CROSS_REGION),
        ],
        forbidden=[
            _fact(
                "says 30 GB is too large",
                _OPENS_WITH_NO,
                r"\b30\s*GB\s+(is\s+)?(too\s+(large|big)|exceeds)",
            )
        ],
    ),
    _q(
        "P59", _sources(SLA, SECURITY),
        "For our Enterprise disaster-recovery plan: what uptime is committed, how often are "
        "backups taken, and how long would restoring 500 GB take?",
        "Enterprise commits to 99.99% monthly uptime and takes a backup every 6 hours (kept for "
        "90 days). Restoring takes about 10 minutes per 50 GB, so 500 GB takes about 100 minutes.",
        [
            _key("99.99% uptime", _UPTIME, _UPTIME_9999),
            _key("backup every 6 hours", _ENT_BACKUPS, *_EVERY_6_HOURS),
        ],
        extra=[
            _fact("10 minutes per 50 GB", *_span("50", _GB, "fifty")),
            _fact(
                "about 100 minutes",
                *_span("100", _MINUTES),
                r"\b(1|one)\s+hours?\s+(and\s+)?(40|forty)\s+min",
            ),
            _fact("kept 90 days", *_span("90", _DAYS, "ninety")),
        ],
        also=[_RESTORE],
    ),
    _q(
        "P60", _sources(SECURITY, BILLING),
        "Our Editor wants to cancel the subscription and update the payment card. Can they do "
        "that, and who on the account can?",
        "No. An Editor can deploy and change projects but cannot see billing. Only the account "
        "Owner, who manages billing, can cancel, at any time from the billing page.",
        [
            _key("Owner", _OWNER_ROLE, _OWNER),
            _key(
                "Editor cannot see billing",
                _EDITOR_ROLE,
                r"(cannot|can't|can\s+not|not)\s+(\w+\s+){0,2}(see|access|view|manage)\s+"
                r"(the\s+)?billing",
                r"\bno\s+(access\s+to\s+)?billing",
            ),
        ],
        extra=[_fact("cancel from the billing page", r"billing\s+page")],
        forbidden=[
            _fact(
                "says the Editor can do it",
                _OPENS_WITH_YES,
                r"\beditors?\s+(can|may)\s+(also\s+)?(cancel|manage|see|update|change)\b",
            )
        ],
        also=[_CANCEL],
    ),
]

PREFERENCE_QUERIES: List[CompetitiveQuery] = _QUERIES
