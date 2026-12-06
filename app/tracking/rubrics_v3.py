"""A third question set: 60 simple, 80 moderate and 60 analytical questions, with rubrics.

Written by an independent question-and-rubric author *before* any model
answered any of these questions. Only these files were read: the five sample
documents (``data/sample_docs/*.md``), ``app/tracking/rubrics.py`` (the rubric
model, the pattern helpers and the marking function), ``app/tracking/
rubrics_fresh.py`` (for style, and so that none of its questions is repeated)
and ``tests/test_rubrics_fresh.py`` (for test style). No other code, no
results and no model output were seen.

Groups:

* ``S01-S30`` simple general-knowledge facts (``simple_factual``, general knowledge).
* ``S31-S60`` one fact from one sample document, asked as a customer would
  (``document``, source = the document file name).
* ``M01-M40`` two or three reasoning steps over the sample documents: combining
  facts, comparing plans, applying a stated rule to a concrete case
  (``moderate_reasoning``, source = the document file name(s)).
* ``M41-M80`` two or three reasoning steps over common knowledge, units, time
  and small arithmetic (``moderate_reasoning``, general knowledge).
* ``A01-A60`` analytical, multi-part questions grounded in the sample documents
  ("compare X and Y and say which suits ...", "explain step by step what
  happens when ..."), each answerable in a short paragraph
  (``moderate_reasoning``, source = the document file name(s)). They were added
  later, by the same author under the same rules, without changing S01-M80.
  Their key facts (2-4 each) are all stated in the documents; a derived figure
  (an overage amount, a part count) is an extra fact, never a key fact. A
  recommended plan or role is a key fact only where the documents leave no
  other reasonable choice.

Every S and M question is low-stakes, has one short checkable answer and does not
depend on the date it is asked. Every document fact was checked against the
document text (the exact sentence is quoted in ``reference``) and every
calculation was computed with Python (the working is in ``reference``).

Marking is ``app.tracking.rubrics.evaluate``; the models and helpers are
imported from there and nothing is redefined. The extra helpers below only
build regular expressions.
"""

from __future__ import annotations

import re
from typing import List, Sequence

from app.tracking.rubrics import GENERAL, CompetitiveQuery, Fact, Rubric, number, percent

SIMPLE = "simple_factual"
DOCUMENT = "document"
MODERATE = "moderate_reasoning"

PLANS = "01_plans_and_pricing.md"
LIMITS = "02_api_rate_limits.md"
SLA = "03_sla_and_support.md"
SECURITY = "04_security_and_data.md"
BILLING = "05_billing_and_refunds.md"


# --------------------------------------------------------------------------- #
# Pattern helpers
# --------------------------------------------------------------------------- #


def _query(
    qid: str,
    category: str,
    source: str,
    query: str,
    reference: str,
    key: Sequence[Fact],
    extra: Sequence[Fact] = (),
    forbidden: Sequence[Fact] = (),
) -> CompetitiveQuery:
    return CompetitiveQuery(
        id=qid,
        category=category,
        query=query,
        source=source,
        rubric=Rubric(
            reference=reference,
            key_facts=list(key),
            extra_facts=list(extra),
            forbidden=list(forbidden),
        ),
    )


def _sources(*docs: str) -> str:
    return ", ".join(docs)


def _fact(label: str, *patterns: str) -> Fact:
    return Fact(label=label, any_of=list(patterns))


def _spaced(words: str) -> str:
    """Number words with a space or a hyphen between them ("twenty five", "twenty-five")."""
    return words.replace(" ", r"[\s-]+")


def _count(value: str, *words: str) -> List[str]:
    """A whole number as a figure or in words ("twenty-five")."""
    return [number(value)] + [rf"\b{_spaced(word)}\b" for word in words]


def _usd(value: str) -> List[str]:
    """A dollar amount: "$4.80", "$4.8", "4.80 USD", "USD 4.80", "US$4.80", "4.80 dollars".

    "$30" is not found in "$300" or in "$30.50". An amount with cents is also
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


def _span(value: str, unit: str, *words: str) -> List[str]:
    """A quantity with its unit: "14 days", "14-day", "fourteen days"."""
    patterns = [rf"(?<![\d.]){re.escape(value)}[\s-]*{unit}"]
    patterns += [rf"\b{_spaced(word)}[\s-]+{unit}" for word in words]
    return patterns


_DAYS = r"(calendar[\s-]+)?days?\b"
_HOURS = r"(hours?|hrs?|h)\b"
_MINUTES = r"(minutes?|mins?)\b"
_GB = r"(GB|gigabytes?)\b"
_MB = r"(MB|megabytes?)\b"
_TB = r"(TB|terabytes?)\b"


def _time(hour: int, minute: int) -> List[str]:
    """A clock time in 24-hour ("15:20", "1520 hrs") or 12-hour ("3:20 PM") form.

    "7:30" alone is accepted for 07:30 but "7:30 PM" is not.
    """
    h12 = hour % 12 or 12
    half = "a" if hour < 12 else "p"
    other = "p" if half == "a" else "a"
    mm = f"{minute:02d}"
    meridiem = rf"{half}\.?\s?m\b"
    patterns = [
        rf"(?<![\d:.])0?{hour}[:.h]{mm}(?!\d)(?!\s*{other}\.?\s?m\b)",
        rf"(?<![\d:.]){h12}[:.]{mm}\s*{meridiem}",
        rf"(?<![\d:.]){hour:02d}{mm}\s*(h|hrs|hours)\b",
    ]
    if minute == 0:
        patterns.append(rf"(?<![\d:.]){h12}\s*{meridiem}")
    if hour == 0 and minute == 0:
        patterns += [r"\bmidnight\b", r"(?<![\d:.])24[:.]00(?!\d)"]
    return patterns


def _day_and_time(day: str, hour: int, minute: int) -> List[str]:
    """A weekday and a clock time close together: "Wednesday at 09:00", "9 AM on Wednesday"."""
    near = r"\W+(\w+\W+){0,3}?"
    patterns = []
    for clock in _time(hour, minute):
        patterns += [rf"\b{day}\b{near}{clock}", rf"{clock}{near}\b{day}\b"]
    return patterns


_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


def _date(month: str, day: int) -> List[str]:
    """A calendar date: "April 30", "30 April", "30th of April", "2026-04-30"."""
    d = rf"0?{day}(st|nd|rd|th)?"
    return [
        rf"\b{month}[a-z]*\.?\s+{d}(?!\d)",
        rf"(?<![\d./-]){d}\s+(of\s+)?{month}[a-z]*\b",
        rf"\b\d{{4}}-{_MONTHS[month]:02d}-{day:02d}\b",
    ]


#: A yes/no answer that opens with "yes" when the answer is no.
_OPENS_WITH_YES = r"^\W*(yes|yeah|yep|sure|correct)\b"

#: The answer says no (in any of the usual ways).
_SAYS_NO = [
    r"^\W*no\b",
    r"\bnot\b",
    r"n't\b",
    r"\bcannot\b",
    r"\bnever\b",
    r"\bunfortunately\b",
    r"\btoo\s+late\b",
    r"\bno\s+longer\b",
    r"\bunable\b",
    r"\bimpossible\b",
]

#: The record asked about has already been removed (a "no" without a negation word).
_ALREADY_GONE = [
    r"\b(expired|purged|rotated\s+out|aged\s+out)\b",
    r"\balready\s+(been\s+)?(deleted|removed|gone|dropped)\b",
    r"\bgone\b",
]

#: Something must be changed first (a "no" without a negation word).
_MUST_FIRST = [
    r"\b(have|has|need|needs)\s+to\s+(first\s+)?(reduce|cut|delete|remove|archive|bring|get\s+down)",
    r"\bmust\s+(first\s+)?(reduce|cut|delete|remove|archive|bring)",
    r"\bfirst\b[^.]{0,40}\b(reduce|cut|delete|remove|archive)",
]


# --------------------------------------------------------------------------- #
# Simple questions: S01-S30 general knowledge
# --------------------------------------------------------------------------- #

_SIMPLE_GENERAL: List[CompetitiveQuery] = [
    _query(
        "S01", SIMPLE, GENERAL,
        "What is the chemical symbol for gold?",
        "Au (from the Latin aurum).",
        [_fact("Au", r"\bAu\b")],
    ),
    _query(
        "S02", SIMPLE, GENERAL,
        "At sea level, what temperature in degrees Celsius does pure water boil at?",
        "100 degrees Celsius (212 degrees Fahrenheit).",
        [_fact("100 degrees Celsius", number("100"), r"\b(one|a)\s+hundred\b")],
    ),
    _query(
        "S03", SIMPLE, GENERAL,
        "Which planet is often called the Red Planet?",
        "Mars.",
        [_fact("Mars", r"\bMars\b")],
    ),
    _query(
        "S04", SIMPLE, GENERAL,
        "How many sides does a hexagon have?",
        "Six.",
        [_fact("six sides", *_count("6", "six"))],
    ),
    _query(
        "S05", SIMPLE, GENERAL,
        "What is the largest ocean on Earth?",
        "The Pacific Ocean.",
        [_fact("Pacific", r"\bPacific\b")],
    ),
    _query(
        "S06", SIMPLE, GENERAL,
        "Who painted the Mona Lisa?",
        "Leonardo da Vinci.",
        [_fact("Leonardo da Vinci", r"\bLeonardo\b", r"\bda\s+Vinci\b")],
    ),
    _query(
        "S07", SIMPLE, GENERAL,
        "What is the chemical formula for water?",
        "H2O (two hydrogen atoms and one oxygen atom).",
        [_fact("H2O", r"\bH(2|₂)O\b")],
    ),
    _query(
        "S08", SIMPLE, GENERAL,
        "How many grams are there in one kilogram?",
        "1,000 grams.",
        [
            _fact(
                "1,000 grams",
                number("1000"),
                r"(?<![\d.])1\s000(?!\d)",
                r"\b(one|a)\s+thousand\b",
            )
        ],
    ),
    _query(
        "S09", SIMPLE, GENERAL,
        "What is the capital city of Japan?",
        "Tokyo.",
        [_fact("Tokyo", r"\bTokyo\b")],
    ),
    _query(
        "S10", SIMPLE, GENERAL,
        "In what year did the Second World War end?",
        "1945.",
        [_fact("1945", number("1945"))],
    ),
    _query(
        "S11", SIMPLE, GENERAL,
        "Which gas do plants take in from the air to carry out photosynthesis?",
        "Carbon dioxide (CO2).",
        [_fact("carbon dioxide", r"carbon\s+dioxide", r"\bCO\s*(2|₂)\b")],
    ),
    _query(
        "S12", SIMPLE, GENERAL,
        "Which scientist developed the general theory of relativity?",
        "Albert Einstein.",
        [_fact("Einstein", r"\bEinstein\b")],
    ),
    _query(
        "S13", SIMPLE, GENERAL,
        "What is the smallest prime number?",
        "2 (the only even prime).",
        [_fact("2", *_count("2", "two"))],
        forbidden=[
            _fact(
                "says 1 is a prime",
                r"\b(1|one)\s+is\s+(the\s+smallest|a)\s+prime",
            )
        ],
    ),
    _query(
        "S14", SIMPLE, GENERAL,
        "What is the hardest naturally occurring mineral?",
        "Diamond (10 on the Mohs scale).",
        [_fact("diamond", r"\bdiamonds?\b")],
    ),
    _query(
        "S15", SIMPLE, GENERAL,
        "At what temperature in degrees Fahrenheit does water freeze?",
        "32 degrees Fahrenheit (0 degrees Celsius).",
        [_fact("32 degrees Fahrenheit", *_count("32", "thirty two"))],
    ),
    _query(
        "S16", SIMPLE, GENERAL,
        "Which chemical element has atomic number 1?",
        "Hydrogen.",
        [_fact("hydrogen", r"\bhydrogen\b")],
    ),
    _query(
        "S17", SIMPLE, GENERAL,
        "What is the currency of the United Kingdom called?",
        "The pound sterling (GBP).",
        [_fact("pound sterling", r"\bpounds?\b", r"\bsterling\b", r"\bGBP\b", "£")],
    ),
    _query(
        "S18", SIMPLE, GENERAL,
        "Who wrote the play Romeo and Juliet?",
        "William Shakespeare.",
        [_fact("Shakespeare", r"\bShakespeare")],
    ),
    _query(
        "S19", SIMPLE, GENERAL,
        "How many days are there in a leap year?",
        "366 days.",
        [_fact("366", number("366"))],
    ),
    _query(
        "S20", SIMPLE, GENERAL,
        "Which mountain has the highest summit above sea level?",
        "Mount Everest (8,849 m).",
        [_fact("Everest", r"\bEverest\b")],
    ),
    _query(
        "S21", SIMPLE, GENERAL,
        "In which country are the pyramids of Giza?",
        "Egypt.",
        [_fact("Egypt", r"\bEgypt")],
    ),
    _query(
        "S22", SIMPLE, GENERAL,
        "How many centimetres are there in one inch?",
        "2.54 centimetres (exactly, by definition).",
        [_fact("2.54 cm", number("2.54"))],
    ),
    _query(
        "S23", SIMPLE, GENERAL,
        "In association football (soccer), how many players does each team have on the field at the start of a match?",
        "Eleven players, including the goalkeeper.",
        [_fact("11 players", *_count("11", "eleven"))],
    ),
    _query(
        "S24", SIMPLE, GENERAL,
        "Which planet is closest to the Sun?",
        "Mercury.",
        [_fact("Mercury", r"\bMercury\b")],
    ),
    _query(
        "S25", SIMPLE, GENERAL,
        "What is the official language of Brazil?",
        "Portuguese.",
        [_fact("Portuguese", r"\bPortuguese\b")],
    ),
    _query(
        "S26", SIMPLE, GENERAL,
        "Who was the first person to walk on the Moon?",
        "Neil Armstrong (Apollo 11).",
        [_fact("Neil Armstrong", r"\bArmstrong\b")],
    ),
    _query(
        "S27", SIMPLE, GENERAL,
        "What is the capital city of Australia?",
        "Canberra.",
        [_fact("Canberra", r"\bCanberra\b")],
    ),
    _query(
        "S28", SIMPLE, GENERAL,
        "What is the largest animal that has ever lived?",
        "The blue whale.",
        [_fact("blue whale", r"\bblue\s+whales?\b")],
    ),
    _query(
        "S29", SIMPLE, GENERAL,
        "What is the SI base unit of electric current?",
        "The ampere (amp, symbol A).",
        [_fact("ampere", r"\bamp(ere|ère)?s?\b")],
    ),
    _query(
        "S30", SIMPLE, GENERAL,
        "What is the name of the galaxy that contains our Solar System?",
        "The Milky Way.",
        [_fact("Milky Way", r"\bmilky\s+way\b")],
    ),
]


# --------------------------------------------------------------------------- #
# Simple questions: S31-S60 one document fact each
# --------------------------------------------------------------------------- #

_SIMPLE_DOCUMENT: List[CompetitiveQuery] = [
    # ---- 01_plans_and_pricing.md ----------------------------------------- #
    _query(
        "S31", DOCUMENT, PLANS,
        "How many projects can I run on Acme Cloud's Starter plan?",
        'Two projects. Document: "It includes 2 projects, 10 GB of storage, 100 GB of monthly '
        'bandwidth and community support only."',
        [_fact("2 projects", *_count("2", "two"))],
    ),
    _query(
        "S32", DOCUMENT, PLANS,
        "How much storage do I get on the Acme Cloud Pro plan?",
        '200 GB. Document: "It includes 15 projects, 200 GB of storage, 2 TB of monthly '
        'bandwidth, email support and automatic daily backups kept for 14 days."',
        [_fact("200 GB", *_span("200", _GB))],
    ),
    _query(
        "S33", DOCUMENT, PLANS,
        "How much monthly bandwidth comes with the Acme Cloud Enterprise plan?",
        '20 TB a month. Document: "It includes unlimited projects, 5 TB of storage, 20 TB of '
        'monthly bandwidth, a dedicated support engineer, single sign-on and backups kept for '
        '90 days."',
        [_fact("20 TB", *_span("20", _TB))],
    ),
    _query(
        "S34", DOCUMENT, PLANS,
        "What discount do I get if I pay for Starter or Pro once a year instead of monthly?",
        '20%. Document: "Paying annually gives a 20% discount on Starter and Pro."',
        [_fact("20% discount", percent("20"))],
    ),
    _query(
        "S35", DOCUMENT, PLANS,
        "Do I have to enter a credit card to start the Acme Cloud free trial?",
        'No. Document: "No credit card is required to start the trial."',
        [
            _fact(
                "no credit card needed",
                r"\bno\s+(credit\s+)?card",
                r"(not|n't|never)\s+(\w+\s+){0,3}(need|require)",
                r"card\s+(is\s+)?(not|n't)\s+(required|needed)",
                r"card\s+isn't\s+(required|needed)",
                r"without\s+(a\s+|any\s+)?(credit\s+)?card",
            )
        ],
        forbidden=[
            _fact(
                "says a card is required",
                _OPENS_WITH_YES,
                r"\byou('ll|\s+will)?\s+(need|have)\s+to\s+(provide|enter|add|give)\s+(a\s+|your\s+)?"
                r"(valid\s+)?(credit\s+)?card",
                r"\byou('ll|\s+will)?\s+need\s+(a\s+|your\s+)(valid\s+)?(credit\s+)?card",
                r"(?<!no\s)credit\s+card\s+is\s+required",
            )
        ],
    ),
    _query(
        "S36", DOCUMENT, PLANS,
        "My free trial ended and I haven't chosen a plan yet. How long will Acme Cloud keep my data before deleting it?",
        '30 days after the trial ends. Document: "When the trial ends, the account moves to a '
        'read-only state until a plan is chosen; data is kept for 30 days after the trial ends '
        'and is then deleted."',
        [_fact("30 days", *_span("30", _DAYS, "thirty"))],
    ),
    # ---- 02_api_rate_limits.md ------------------------------------------- #
    _query(
        "S37", DOCUMENT, LIMITS,
        "How many API requests per day can a Starter plan key make?",
        '10,000 requests per day. Document: "The Starter plan allows 60 requests per minute and '
        '10,000 requests per day."',
        [
            _fact(
                "10,000 per day",
                number("10000"),
                r"(?<![\d.])10\s?k\b",
                r"\bten\s+thousand\b",
            )
        ],
    ),
    _query(
        "S38", DOCUMENT, LIMITS,
        "What is the per-minute API request limit on the Enterprise plan?",
        '6,000 requests per minute (with no daily cap). Document: "The Enterprise plan allows '
        '6,000 requests per minute with no daily cap."',
        [
            _fact(
                "6,000 per minute",
                number("6000"),
                r"(?<![\d.])6\s?k\b",
                r"\bsix\s+thousand\b",
            )
        ],
    ),
    _query(
        "S39", DOCUMENT, LIMITS,
        "On the Pro plan, what's the largest file I can send in a single upload request?",
        '2 GB. Document: "A single upload request may be at most 100 MB on Starter, 2 GB on Pro '
        'and 50 GB on Enterprise."',
        [_fact("2 GB", *_span("2", _GB, "two"))],
    ),
    _query(
        "S40", DOCUMENT, LIMITS,
        "By what percentage can my API key briefly go over its per-minute limit?",
        'By 20% (for up to 10 seconds). Document: "Each key may briefly exceed its per-minute '
        'limit by 20% for up to 10 seconds."',
        [_fact("20% burst", percent("20"))],
        extra=[_fact("for up to 10 seconds", *_span("10", r"(seconds?|secs?|s)\b", "ten"))],
    ),
    _query(
        "S41", DOCUMENT, LIMITS,
        "When I use the multipart upload endpoint, what size are the parts a file gets split into?",
        'Parts of 8 MB to 64 MB. Document: "Larger files must use the multipart upload endpoint, '
        'which splits a file into parts of 8 MB to 64 MB."',
        [
            _fact(
                "8 MB minimum",
                *_span("8", _MB, "eight"),
                r"(?<![\d.])8\s*(-|to|and)\s*64\s*(MB|megabytes?)\b",
            ),
            _fact("64 MB maximum", *_span("64", _MB, "sixty four")),
        ],
    ),
    _query(
        "S42", DOCUMENT, LIMITS,
        "How many API keys can I create on the Starter plan?",
        'Up to 5 keys. Document: "An account can create up to 5 keys on Starter, 25 keys on Pro '
        'and an unlimited number on Enterprise."',
        [_fact("5 keys", *_count("5", "five"))],
    ),
    # ---- 03_sla_and_support.md ------------------------------------------- #
    _query(
        "S43", DOCUMENT, SLA,
        "What monthly uptime does Acme Cloud commit to on the Enterprise plan?",
        '99.99%. Document: "Acme Cloud commits to 99.9% monthly uptime on the Pro plan and 99.99% '
        'on the Enterprise plan."',
        [_fact("99.99%", r"(?<![\d.])99\.99(?!\d)")],
    ),
    _query(
        "S44", DOCUMENT, SLA,
        "On which day of the week does Acme Cloud do its scheduled maintenance?",
        'Sunday (between 02:00 and 04:00 UTC). Document: "Uptime is measured per calendar month '
        'and excludes scheduled maintenance, which is announced at least 72 hours in advance and '
        'takes place on Sundays between 02:00 and 04:00 UTC."',
        [_fact("Sunday", r"\bSundays?\b")],
    ),
    _query(
        "S45", DOCUMENT, SLA,
        "How much advance notice does Acme Cloud give before scheduled maintenance?",
        'At least 72 hours. Document: "Uptime is measured per calendar month and excludes '
        'scheduled maintenance, which is announced at least 72 hours in advance and takes place '
        'on Sundays between 02:00 and 04:00 UTC."',
        [
            _fact(
                "72 hours",
                *_span("72", _HOURS, "seventy two"),
                r"\b(3|three)[\s-]+days?\b",
            )
        ],
    ),
    _query(
        "S46", DOCUMENT, SLA,
        "We're on Enterprise and production is down (severity 1). How quickly should we get a first response?",
        'Within 15 minutes. Document: "Severity 1 incidents (production down) get a first '
        'response within 15 minutes, severity 2 (degraded service) within 1 hour, and severity 3 '
        '(general questions) within 4 hours."',
        [
            _fact(
                "15 minutes",
                *_span("15", _MINUTES, "fifteen"),
                r"\bquarter\s+(of\s+an\s+)?hour\b",
            )
        ],
    ),
    _query(
        "S47", DOCUMENT, SLA,
        "What's the most a service credit can be worth, as a share of the monthly fee?",
        '50% of the monthly fee. Document: "Credits are never paid out as cash and cannot exceed '
        '50% of the monthly fee."',
        [_fact("50% cap", percent("50"), r"\bhalf\b")],
    ),
    _query(
        "S48", DOCUMENT, SLA,
        "I'm on the Starter plan. Where do I go to get support?",
        'The community forum (no guaranteed response time). Document: "Starter customers use the '
        'community forum; there is no guaranteed response time."',
        [_fact("community forum", r"\bcommunity\b", r"\bforums?\b")],
    ),
    # ---- 04_security_and_data.md ----------------------------------------- #
    _query(
        "S49", DOCUMENT, SECURITY,
        "What roles can I give the people on my Acme Cloud account?",
        'Owner, Editor and Viewer. Document: "Accounts support three roles." "An Owner can manage '
        'billing, members and all projects." "An Editor can deploy and change projects but cannot '
        'see billing." "A Viewer has read-only access."',
        [
            _fact("Owner", r"\bowners?\b"),
            _fact("Editor", r"\beditors?\b"),
            _fact("Viewer", r"\bviewers?\b"),
        ],
    ),
    _query(
        "S50", DOCUMENT, SECURITY,
        "Which account role is allowed to manage billing?",
        'The Owner. Document: "An Owner can manage billing, members and all projects." "An Editor '
        'can deploy and change projects but cannot see billing."',
        [_fact("Owner", r"\bowners?\b")],
        forbidden=[
            _fact(
                "says Editors can manage billing",
                r"\beditors?\s+(can|may|are\s+(also\s+)?able\s+to)\s+(also\s+)?(manage|see|view|access)\s+"
                r"(the\s+)?billing",
            )
        ],
    ),
    _query(
        "S51", DOCUMENT, SECURITY,
        "On which Acme Cloud plan is two-factor authentication mandatory for every member?",
        'Enterprise (it is optional on Starter and Pro). Document: "Two-factor authentication is '
        'optional on Starter and Pro and mandatory for every member of an Enterprise account."',
        [_fact("Enterprise", r"\benterprise\b")],
        forbidden=[
            _fact(
                "says it is mandatory on Starter or Pro",
                r"(mandatory|required|compulsory|enforced)\s+(for\s+(\w+\s+){0,3})?on\s+(the\s+)?"
                r"(starter|pro)\b",
                r"\b(starter|pro)\s+(plan\s+)?(also\s+)?(makes|requires|enforces|mandates)\b",
            )
        ],
    ),
    _query(
        "S52", DOCUMENT, SECURITY,
        "Roughly how long does it take to restore a backup?",
        'About 10 minutes per 50 GB of data. Document: "Restoring a backup takes about 10 minutes '
        'per 50 GB of data."',
        [
            _fact("10 minutes", *_span("10", _MINUTES, "ten")),
            _fact("per 50 GB", *_span("50", _GB, "fifty")),
        ],
    ),
    _query(
        "S53", DOCUMENT, SECURITY,
        "I want to supply and manage my own encryption keys. Which plan lets me do that?",
        'Enterprise. Document: "Enterprise customers may supply and manage their own keys."',
        [_fact("Enterprise", r"\benterprise\b")],
    ),
    _query(
        "S54", DOCUMENT, SECURITY,
        "If I close my Acme Cloud account, how long until all of my data is deleted?",
        'Within 60 days. Document: "When an account is closed, all data is deleted within 60 '
        'days."',
        [_fact("60 days", *_span("60", _DAYS, "sixty"))],
    ),
    # ---- 05_billing_and_refunds.md --------------------------------------- #
    _query(
        "S55", DOCUMENT, BILLING,
        "What payment methods does Acme Cloud accept?",
        'Credit cards, debit cards and UPI (Enterprise customers can also pay by bank transfer). '
        'Document: "Acme Cloud accepts credit cards, debit cards and UPI." "Enterprise customers '
        'can also pay by bank transfer against an invoice."',
        [
            _fact("credit cards", r"\bcredit\b"),
            _fact("debit cards", r"\bdebit\b"),
            _fact("UPI", r"\bUPI\b"),
        ],
        extra=[_fact("bank transfer for Enterprise", r"bank\s+transfer")],
    ),
    _query(
        "S56", DOCUMENT, BILLING,
        "I'm on a monthly plan. How long after my first payment can I still get a full refund?",
        'Within 7 days of the first payment. Document: "Monthly plans can be refunded in full '
        'within 7 days of the first payment."',
        [
            _fact(
                "7 days",
                *_span("7", _DAYS, "seven"),
                r"\b(a|one|1)[\s-]+week\b",
            )
        ],
    ),
    _query(
        "S57", DOCUMENT, BILLING,
        "Once a refund is approved, how long does it take to reach my original payment method?",
        '5 to 10 business days. Document: "Refunds are returned to the original payment method '
        'within 5 to 10 business days."',
        [
            _fact(
                "5 to 10 business days",
                r"(?<![\d.])5\s*(-|to|and)\s*10\s*((business|working)[\s-]+)?days?\b",
                r"\bfive\s+(-|to|and)\s+ten\s+((business|working)[\s-]+)?days?\b",
            )
        ],
    ),
    _query(
        "S58", DOCUMENT, BILLING,
        "I'm a customer in India. What GST rate will Acme Cloud charge me?",
        '18% GST. Document: "Customers in India are charged 18% GST."',
        [_fact("18% GST", percent("18"))],
    ),
    _query(
        "S59", DOCUMENT, BILLING,
        "If I downgrade to a cheaper plan, when does the change take effect?",
        'At the start of the next billing cycle. Document: "Downgrades take effect at the start '
        'of the next billing cycle."',
        [
            _fact(
                "at the next billing cycle",
                r"\bnext\s+(billing\s+)?(cycle|period|month|invoice|bill)\b",
                r"\bend\s+of\s+(the\s+|your\s+)?(current\s+)?(billing\s+)?(cycle|period)\b",
            )
        ],
        forbidden=[
            _fact(
                "says downgrades are immediate",
                r"\bdowngrades?\s+(will\s+|also\s+)?takes?\s+effect\s+(immediately|right\s+away|at\s+once)",
            )
        ],
    ),
    _query(
        "S60", DOCUMENT, BILLING,
        "If I'm charged for overage, can I get that money refunded later?",
        'No. Document: "Overage charges and one-off add-ons are never refundable."',
        [
            _fact(
                "overage is never refundable",
                r"\b(never|not|n't)\s+(\w+\s+){0,2}refund",
                r"\bnon[\s-]?refundable\b",
                r"\bno\s+refunds?\b",
            )
        ],
        forbidden=[
            _fact(
                "says overage can be refunded",
                _OPENS_WITH_YES,
                r"\boverage\s+(charges?\s+)?(are|is|can\s+be)\s+(fully\s+|partially\s+)?refund",
            )
        ],
    ),
]


# --------------------------------------------------------------------------- #
# Moderate questions: M01-M40 grounded in the sample documents
# --------------------------------------------------------------------------- #

_MODERATE_DOCUMENT: List[CompetitiveQuery] = [
    _query(
        "M01", MODERATE, PLANS,
        "I'm on Acme Cloud Pro and pay monthly. If I switch to annual billing, how much will I pay for the whole year?",
        'Document: "The Pro plan costs $49 per month." "Paying annually gives a 20% discount on '
        'Starter and Pro." Working: 49 x 12 = $588; 588 x 0.8 = $470.40.',
        [_fact("$470.40 a year", *_usd("470.40"))],
    ),
    _query(
        "M02", MODERATE, PLANS,
        "How much would a Starter customer save over a year by paying annually instead of month by month?",
        'Document: "The Starter plan costs $12 per month." "Paying annually gives a 20% discount '
        'on Starter and Pro." Working: 12 x 12 = $144 a year; 20% of 144 = $28.80 saved (the '
        'annual price is $115.20).',
        [_fact("$28.80 saved", *_usd("28.80"))],
    ),
    _query(
        "M03", MODERATE, PLANS,
        "My Pro account stored 260 GB of data this month. What storage overage will I be charged?",
        'Document: "It includes 15 projects, 200 GB of storage, 2 TB of monthly bandwidth, email '
        'support and automatic daily backups kept for 14 days." "Storage above the plan limit '
        'costs $0.08 per GB per month." Working: 260 - 200 = 60 GB over; 60 x $0.08 = $4.80.',
        [_fact("$4.80 overage", *_usd("4.80"))],
    ),
    _query(
        "M04", MODERATE, PLANS,
        "On the Starter plan I used 130 GB of bandwidth this month. How much is the bandwidth overage?",
        'Document: "It includes 2 projects, 10 GB of storage, 100 GB of monthly bandwidth and '
        'community support only." "Bandwidth above the plan limit costs $0.05 per GB." Working: '
        '130 - 100 = 30 GB over; 30 x $0.05 = $1.50.',
        [_fact("$1.50 overage", *_usd("1.50"))],
    ),
    _query(
        "M05", MODERATE, LIMITS,
        "How many times more API requests per day does a Pro key allow than a Starter key?",
        'Document: "The Starter plan allows 60 requests per minute and 10,000 requests per day." '
        '"The Pro plan allows 600 requests per minute and 250,000 requests per day." Working: '
        '250,000 / 10,000 = 25 times.',
        [_fact("25 times", *_count("25", "twenty five"))],
    ),
    _query(
        "M06", MODERATE, LIMITS,
        "Counting the burst allowance, what is the highest per-minute request rate a Pro API key can briefly reach?",
        'Document: "The Pro plan allows 600 requests per minute and 250,000 requests per day." '
        '"Each key may briefly exceed its per-minute limit by 20% for up to 10 seconds." Working: '
        '600 x 1.2 = 720 requests per minute.',
        [_fact("720 requests per minute", number("720"))],
    ),
    _query(
        "M07", MODERATE, LIMITS,
        "As a Pro customer, if I ask for the largest temporary limit increase allowed, what per-minute limit would my key get?",
        'Document: "The Pro plan allows 600 requests per minute and 250,000 requests per day." '
        '"Pro customers can request a temporary increase of up to three times their limit for at '
        'most 7 days by emailing support at least 48 hours in advance." Working: 600 x 3 = 1,800 '
        'requests per minute.',
        [_fact("1,800 requests per minute", number("1800"), r"(?<![\d.])1\.8\s?k\b")],
    ),
    _query(
        "M08", MODERATE, LIMITS,
        "I'm on Pro and need a temporary rate-limit increase starting Friday at 09:00. What is the latest day and time I can email support to ask for it?",
        'Document: "Pro customers can request a temporary increase of up to three times their '
        'limit for at most 7 days by emailing support at least 48 hours in advance." Working: '
        'Friday 09:00 minus 48 hours = Wednesday 09:00.',
        [_fact("Wednesday at 09:00", *_day_and_time("wednesday", 9, 0))],
    ),
    _query(
        "M09", MODERATE, LIMITS,
        "On the Starter plan I need to upload a 1 GB file through the multipart endpoint, using the largest part size it allows. How many parts will the file be split into?",
        'Document: "Larger files must use the multipart upload endpoint, which splits a file into '
        'parts of 8 MB to 64 MB." Working: 1 GB / 64 MB = 1,024 / 64 = 16 parts (with 1 GB = '
        '1,000 MB: 1,000 / 64 = 15.6, rounded up to 16 parts).',
        [_fact("16 parts", *_count("16", "sixteen"))],
    ),
    _query(
        "M10", MODERATE, LIMITS,
        "I'm on Pro. Can I upload a 3 GB file in a single upload request?",
        'No. Document: "A single upload request may be at most 100 MB on Starter, 2 GB on Pro and '
        '50 GB on Enterprise." "Larger files must use the multipart upload endpoint, which splits '
        'a file into parts of 8 MB to 64 MB." Working: 3 GB is above the 2 GB Pro limit, so it '
        'must go through the multipart endpoint.',
        [
            _fact(
                "says no",
                *_SAYS_NO,
                r"\bexceeds?\b",
                r"\btoo\s+(large|big)\b",
                r"\b(over|above)\s+the\b",
                r"\b(must|has\s+to|have\s+to|needs?\s+to)\s+(\w+\s+){0,3}multipart",
            ),
            _fact("2 GB Pro limit", *_span("2", _GB, "two")),
        ],
        forbidden=[_fact("answers yes", _OPENS_WITH_YES)],
    ),
    _query(
        "M11", MODERATE, LIMITS,
        "If a request keeps getting HTTP 429 and my client follows Acme Cloud's documented backoff exactly, how many seconds in total does it spend waiting across its retries before it reports the request as failed?",
        'Document: "Clients should retry with exponential backoff: wait 1 second, then 2, then 4, '
        'up to a maximum of 32 seconds." "After five failed retries the request should be '
        'reported as failed." Working: five retries wait 1 + 2 + 4 + 8 + 16 = 31 seconds.',
        [_fact("31 seconds", *_count("31", "thirty one"))],
    ),
    _query(
        "M12", MODERATE, _sources(PLANS, SLA),
        "My Acme Cloud Pro uptime last month was 99.5%. I pay the standard $49 a month. How much service credit, in dollars, can I claim?",
        'Document: "On the Pro plan, uptime between 99.0% and 99.9% earns a 10% credit, and uptime '
        'below 99.0% earns a 25% credit." "The Pro plan costs $49 per month." Working: 99.5% is in '
        'the 99.0%-99.9% band, so 10%; 10% x $49 = $4.90.',
        [_fact("$4.90 credit", *_usd("4.90"))],
        extra=[_fact("10% tier", percent("10"))],
    ),
    _query(
        "M13", MODERATE, SLA,
        "An Enterprise customer paying $2,000 a month had 98.7% uptime last month. How much service credit, in dollars, do they get?",
        'Document: "On the Enterprise plan, uptime between 99.9% and 99.99% earns a 10% credit, '
        'uptime between 99.0% and 99.9% earns a 30% credit, and uptime below 99.0% earns a 50% '
        'credit." "Credits are never paid out as cash and cannot exceed 50% of the monthly fee." '
        'Working: 98.7% is below 99.0%, so 50%; 50% x $2,000 = $1,000 (exactly the cap).',
        [_fact("$1,000 credit", *_usd("1000"))],
        extra=[_fact("50% tier", percent("50"))],
    ),
    _query(
        "M14", MODERATE, SLA,
        "Our Enterprise plan costs $800 a month and uptime last month was 99.95%. What service credit in dollars can we claim?",
        'Document: "On the Enterprise plan, uptime between 99.9% and 99.99% earns a 10% credit, '
        'uptime between 99.0% and 99.9% earns a 30% credit, and uptime below 99.0% earns a 50% '
        'credit." Working: 99.95% is in the 99.9%-99.99% band, so 10%; 10% x $800 = $80.',
        [_fact("$80 credit", *_usd("80"))],
        extra=[_fact("10% tier", percent("10"))],
    ),
    _query(
        "M15", MODERATE, SLA,
        "We had an outage in March that breached the SLA. What is the last date on which we can claim the service credit?",
        'Document: "Credits must be claimed within 30 days of the end of the affected month." '
        'Working: March ends on 31 March; 31 March + 30 days = 30 April.',
        [_fact("30 April", *_date("apr", 30))],
    ),
    _query(
        "M16", MODERATE, SLA,
        "I'm in India (IST, UTC+5:30). At what local time does Acme Cloud's scheduled maintenance window start?",
        'Document: "Uptime is measured per calendar month and excludes scheduled maintenance, '
        'which is announced at least 72 hours in advance and takes place on Sundays between 02:00 '
        'and 04:00 UTC." Working: 02:00 UTC + 5:30 = 07:30 IST (on Sunday).',
        [_fact("07:30 IST", *_time(7, 30))],
        extra=[_fact("on Sunday", r"\bsundays?\b")],
    ),
    _query(
        "M17", MODERATE, SLA,
        "A scheduled maintenance window starts at 02:00 UTC on a Sunday. What is the latest day it can be announced to customers?",
        'Document: "Uptime is measured per calendar month and excludes scheduled maintenance, '
        'which is announced at least 72 hours in advance and takes place on Sundays between 02:00 '
        'and 04:00 UTC." Working: Sunday 02:00 UTC minus 72 hours = Thursday 02:00 UTC.',
        [_fact("Thursday", r"\bthursday\b")],
    ),
    _query(
        "M18", MODERATE, SLA,
        "Our Enterprise service is running degraded, and we opened a severity 2 ticket at 14:20. By what time should we have a first response?",
        'Document: "Severity 1 incidents (production down) get a first response within 15 '
        'minutes, severity 2 (degraded service) within 1 hour, and severity 3 (general questions) '
        'within 4 hours." Working: 14:20 + 1 hour = 15:20.',
        [_fact("15:20", *_time(15, 20))],
    ),
    _query(
        "M19", MODERATE, SLA,
        "Acme Cloud had a severity 1 outage on Thursday 4 June. Assuming no public holidays, by what date must the written incident report be published?",
        'Document: "After any severity 1 incident, Acme Cloud publishes a written incident report '
        'within 5 business days." Working: business days after Thursday 4 June are Fri 5, Mon 8, '
        'Tue 9, Wed 10, Thu 11, so by Thursday 11 June.',
        [_fact("11 June", *_date("jun", 11))],
    ),
    _query(
        "M20", MODERATE, SECURITY,
        "About how long would it take to restore a 200 GB backup?",
        'Document: "Restoring a backup takes about 10 minutes per 50 GB of data." Working: '
        '200 / 50 = 4; 4 x 10 = 40 minutes.',
        [_fact("40 minutes", *_span("40", _MINUTES, "forty"))],
    ),
    _query(
        "M21", MODERATE, SECURITY,
        "On the Enterprise plan, once a project has been running for several months, how many automatic backups of it exist at any one time?",
        'Document: "The Enterprise plan takes a backup every 6 hours and keeps it for 90 days." '
        'Working: 24 / 6 = 4 backups a day; 4 x 90 = 360 backups.',
        [_fact("360 backups", number("360"))],
    ),
    _query(
        "M22", MODERATE, SECURITY,
        "I'm on the Pro plan. A file was deleted by mistake 19 days ago and I only noticed today. Can I still get it back from an automatic backup?",
        'No. Document: "The Pro plan takes a backup every day and keeps it for 14 days." Working: '
        'every backup taken before the deletion is at least 19 days old, more than the 14-day '
        'retention, so it has already been removed.',
        [
            _fact("says no", *_SAYS_NO, *_ALREADY_GONE),
            _fact(
                "Pro keeps backups 14 days",
                *_span("14", _DAYS, "fourteen"),
                r"\b(two|2)[\s-]+weeks?\b",
            ),
        ],
        forbidden=[_fact("answers yes", _OPENS_WITH_YES)],
    ),
    _query(
        "M23", MODERATE, SECURITY,
        "If I delete an Acme Cloud project on 10 January, by what date will its data be gone from all backups?",
        'Document: "When a customer deletes a project, the data is removed from live systems '
        'within 24 hours and from all backups within 35 days." Working: 10 January + 35 days = '
        '14 February.',
        [_fact("14 February", *_date("feb", 14))],
    ),
    _query(
        "M24", MODERATE, SECURITY,
        "I closed my Acme Cloud account on 1 June. What is the latest date by which all my data will have been deleted?",
        'Document: "When an account is closed, all data is deleted within 60 days." Working: '
        '1 June + 60 days = 31 July.',
        [_fact("31 July", *_date("jul", 31))],
    ),
    _query(
        "M25", MODERATE, SECURITY,
        "We're on the Pro plan and need to find out who created a particular API key six weeks ago. Will the audit log still show it?",
        'No. Document: "Every login, deployment, permission change and API key creation is '
        'written to an audit log." "Logs are kept for 30 days on Pro and for 1 year on '
        'Enterprise." Working: six weeks = 42 days, more than the 30 days Pro keeps.',
        [
            _fact("says no", *_SAYS_NO, *_ALREADY_GONE),
            _fact("Pro keeps logs 30 days", *_span("30", _DAYS, "thirty")),
        ],
        extra=[
            _fact(
                "Enterprise keeps logs 1 year",
                r"\b(1|one|a)[\s-]+year\b",
                r"(?<![\d.])12[\s-]*months?\b",
                r"(?<![\d.])365[\s-]*days?\b",
            )
        ],
        forbidden=[_fact("answers yes", _OPENS_WITH_YES)],
    ),
    _query(
        "M26", MODERATE, SECURITY,
        "A new teammate needs to deploy and change our projects but must not see billing. Which role should I give them?",
        'Editor. Document: "An Editor can deploy and change projects but cannot see billing." '
        '(An Owner can manage billing; a Viewer has read-only access.)',
        [_fact("Editor", r"\beditors?\b")],
        forbidden=[
            _fact(
                "recommends Owner or Viewer",
                r"\b(give|assign|choose|use|pick|grant)\w*\s+(them|him|her)?\s*(the\s+)?(owner|viewer)\s+role",
                r"\beditors?\s+(cannot|can't|can\s+not|are\s+not\s+able\s+to)\s+deploy",
            )
        ],
    ),
    _query(
        "M27", MODERATE, BILLING,
        "I paid my first monthly Acme Cloud bill 10 days ago and want my money back. Can I get a refund?",
        'No. Document: "Monthly plans can be refunded in full within 7 days of the first payment." '
        '"After that, monthly payments are not refundable, but the plan stays active until the end '
        'of the paid month." Working: 10 days is past the 7-day window.',
        [
            _fact("says no", *_SAYS_NO),
            _fact(
                "7-day refund window",
                *_span("7", _DAYS, "seven"),
                r"\b(a|one|1)[\s-]+week\b",
            ),
        ],
        extra=[
            _fact(
                "plan stays active to the end of the paid month",
                r"\b(stays?|remains?|keeps?)\s+(\w+\s+){0,2}active",
                r"end\s+of\s+the\s+(paid|current|billing)",
            )
        ],
        forbidden=[
            _fact(
                "says a refund is available",
                _OPENS_WITH_YES,
                r"\byou\s+(can|will|would)\s+(still\s+)?(get|receive|be\s+given)\s+a\s+"
                r"(full\s+|partial\s+|prorated\s+|pro-rated\s+)?refund",
            )
        ],
    ),
    _query(
        "M28", MODERATE, BILLING,
        "I paid for an annual Acme Cloud plan 20 days ago and want to cancel. How much of what I paid will be refunded?",
        'All of it. Document: "Annual plans can be refunded in full within 30 days of payment." '
        'Working: 20 days is inside the 30-day window, so the refund is in full.',
        [
            _fact(
                "full refund",
                r"\b(full|complete|100\s*%)\s+refund",
                r"\brefund\w*\s+(\w+\s+){0,3}in\s+full\b",
                r"\bfully\s+refund",
                r"\bentire\s+(amount|payment|annual|sum|fee|price)",
                r"\b(all|100\s*%)\s+of\s+(it|your|the|what)\b",
            )
        ],
    ),
    _query(
        "M29", MODERATE, _sources(PLANS, BILLING),
        "I'm on Starter, billed monthly, and exactly halfway through my billing cycle. If I upgrade to Pro now, how much am I charged straight away?",
        'Document: "Upgrades take effect immediately, and the price difference for the rest of '
        'the billing cycle is charged at once." "The Starter plan costs $12 per month." "The Pro '
        'plan costs $49 per month." Working: 49 - 12 = $37 a month; half a cycle remains, so '
        '37 / 2 = $18.50.',
        [_fact("$18.50 now", *_usd("18.50"))],
    ),
    _query(
        "M30", MODERATE, _sources(PLANS, BILLING),
        "I'm a customer in India on the Pro plan, paying monthly. What is my monthly bill including GST?",
        'Document: "The Pro plan costs $49 per month." "Prices exclude tax." "Customers in India '
        'are charged 18% GST." Working: 49 x 0.18 = $8.82 GST; 49 + 8.82 = $57.82.',
        [_fact("$57.82 a month", *_usd("57.82"))],
    ),
    _query(
        "M31", MODERATE, _sources(PLANS, BILLING),
        "I'm on Pro with 8 active projects. Can I downgrade to Starter right now, without changing anything?",
        'No. Document: "An account cannot downgrade while its usage is above the limits of the '
        'lower plan." "It includes 2 projects, 10 GB of storage, 100 GB of monthly bandwidth and '
        'community support only." Working: 8 projects is above the Starter limit of 2.',
        [
            _fact("says no", *_SAYS_NO, *_MUST_FIRST),
            _fact(
                "Starter allows 2 projects",
                *_span("2", r"projects?\b", "two"),
                r"\b(limit|maximum|max|only|allows?|includes?)\s+(of\s+)?(\w+\s+){0,2}(2|two)\b",
            ),
        ],
        forbidden=[_fact("answers yes", _OPENS_WITH_YES)],
    ),
    _query(
        "M32", MODERATE, _sources(PLANS, LIMITS, SLA),
        "I need at least 100 API requests per minute and an uptime commitment. Which is the cheapest Acme Cloud plan that gives me both, and what does it cost per month?",
        'Pro at $49 a month. Document: "The Starter plan allows 60 requests per minute and 10,000 '
        'requests per day." "The Starter plan has no uptime commitment." "The Pro plan allows 600 '
        'requests per minute and 250,000 requests per day." "Acme Cloud commits to 99.9% monthly '
        'uptime on the Pro plan and 99.99% on the Enterprise plan." "The Pro plan costs $49 per '
        'month." Working: Starter fails both needs (60 < 100, no commitment); Pro meets both and '
        'is cheaper than Enterprise ($499).',
        [
            _fact("Pro", r"\bpro\b"),
            _fact("$49 a month", *_usd("49")),
        ],
        forbidden=[
            _fact(
                "names Starter or Enterprise as the answer",
                r"\b(cheapest|best|right|only)\s+(qualifying\s+|suitable\s+|matching\s+)?(plan|option|choice)\s+"
                r"((that|which)\s+(\w+\s+){0,5})?(is|would\s+be)\s+(the\s+)?(starter|enterprise)\b",
                r"\b(starter|enterprise)(\s+plan)?\s+is\s+the\s+cheapest\s+(plan\s+)?(that|which|meeting|with|to)\b",
            )
        ],
    ),
    _query(
        "M33", MODERATE, PLANS,
        "I start an Acme Cloud free trial and never choose a plan. How many days after the trial starts will my data be deleted?",
        'Document: "New accounts get a 21-day free trial of the Pro plan." "When the trial ends, '
        'the account moves to a read-only state until a plan is chosen; data is kept for 30 days '
        'after the trial ends and is then deleted." Working: 21 + 30 = 51 days.',
        [_fact("51 days", *_count("51", "fifty one"))],
    ),
    _query(
        "M34", MODERATE, LIMITS,
        "A Pro account creates the maximum number of API keys and runs every key at its full per-minute limit. How many requests per minute is that across the whole account?",
        'Document: "An account can create up to 5 keys on Starter, 25 keys on Pro and an unlimited '
        'number on Enterprise." "The Pro plan allows 600 requests per minute and 250,000 requests '
        'per day." "Limits apply per API key, not per account." Working: 25 x 600 = 15,000 '
        'requests per minute.',
        [
            _fact(
                "15,000 per minute",
                number("15000"),
                r"(?<![\d.])15\s?k\b",
                r"\bfifteen\s+thousand\b",
            )
        ],
    ),
    _query(
        "M35", MODERATE, SLA,
        "We're an Enterprise customer and sent a general (severity 3) question at 22:30. By what time should the first response arrive?",
        'Document: "Enterprise customers get support at all hours." "Severity 1 incidents '
        '(production down) get a first response within 15 minutes, severity 2 (degraded service) '
        'within 1 hour, and severity 3 (general questions) within 4 hours." Working: 22:30 + 4 '
        'hours = 02:30 the next day.',
        [_fact("02:30", *_time(2, 30))],
    ),
    _query(
        "M36", MODERATE, SLA,
        "On the Pro plan, how many minutes of unplanned downtime can a 30-day month have before uptime drops below the commitment?",
        'Document: "Acme Cloud commits to 99.9% monthly uptime on the Pro plan and 99.99% on the '
        'Enterprise plan." Working: 30 x 24 x 60 = 43,200 minutes; 0.1% of 43,200 = 43.2 minutes '
        '(43 minutes 12 seconds).',
        [
            _fact(
                "43.2 minutes",
                number("43.2"),
                r"(?<![\d.])43\s*(minutes?|mins?|m)\s*(and\s+)?12\s*(seconds?|secs?|s)\b",
            )
        ],
    ),
    _query(
        "M37", MODERATE, _sources(PLANS, BILLING),
        "I'm in India and want Starter on annual billing. What will the yearly bill come to, including GST?",
        'Document: "The Starter plan costs $12 per month." "Paying annually gives a 20% discount '
        'on Starter and Pro." "Customers in India are charged 18% GST." Working: 12 x 12 = $144; '
        '144 x 0.8 = $115.20; 115.20 x 1.18 = $135.936, about $135.94.',
        [_fact("$135.94 a year", r"(?<![\d.])135\.(94|936)\d*")],
    ),
    _query(
        "M38", MODERATE, LIMITS,
        "I need to send 10 GB files in a single upload request, without using multipart. What is the cheapest plan that allows that?",
        'Enterprise. Document: "A single upload request may be at most 100 MB on Starter, 2 GB on '
        'Pro and 50 GB on Enterprise." Working: 10 GB is above the Starter (100 MB) and Pro (2 GB) '
        'limits and within the Enterprise limit (50 GB).',
        [_fact("Enterprise", r"\benterprise\b")],
        forbidden=[
            _fact(
                "says Pro is enough",
                r"\bpro\s+(plan\s+)?(is\s+enough|will\s+do|suffices|is\s+sufficient|would\s+work|works)\b",
                r"\b(cheapest|best|right)\s+(plan|option|choice)\s+(is|would\s+be)\s+(the\s+)?(pro|starter)\b",
            )
        ],
    ),
    _query(
        "M39", MODERATE, LIMITS,
        "My Starter API key has made 9,900 successful requests today and another 200 that were rejected with HTTP 429. How many more requests can it make today?",
        'Document: "The Starter plan allows 60 requests per minute and 10,000 requests per day." '
        '"Requests that receive a 429 are not billed and do not count toward the daily total." '
        'Working: only the 9,900 count; 10,000 - 9,900 = 100 more.',
        [_fact("100 more", *_count("100", "one hundred"))],
    ),
    _query(
        "M40", MODERATE, SECURITY,
        "How many more days does the Enterprise plan keep each backup than the Pro plan does?",
        'Document: "The Pro plan takes a backup every day and keeps it for 14 days." "The '
        'Enterprise plan takes a backup every 6 hours and keeps it for 90 days." Working: '
        '90 - 14 = 76 days.',
        [_fact("76 days", *_count("76", "seventy six"))],
    ),
]


# --------------------------------------------------------------------------- #
# Moderate questions: M41-M80 general reasoning
# --------------------------------------------------------------------------- #

_MODERATE_GENERAL: List[CompetitiveQuery] = [
    _query(
        "M41", MODERATE, GENERAL,
        "If today is Wednesday, what day of the week will it be 10 days from now?",
        "10 days = 1 week + 3 days; Wednesday + 3 days = Saturday.",
        [_fact("Saturday", r"\bsaturday\b")],
    ),
    _query(
        "M42", MODERATE, GENERAL,
        "When it is 3:00 PM in London in winter (UTC+0), what time is it in Tokyo (UTC+9)?",
        "15:00 + 9 hours = 24:00, i.e. midnight (00:00) at the start of the next day in Tokyo.",
        [_fact("midnight", *_time(0, 0))],
    ),
    _query(
        "M43", MODERATE, GENERAL,
        "A train leaves at 9:45 in the morning and the journey takes 2 hours 50 minutes. At what time does it arrive?",
        "9:45 + 2:00 = 11:45; 11:45 + 0:50 = 12:35 (12:35 PM).",
        [_fact("12:35", *_time(12, 35))],
    ),
    _query(
        "M44", MODERATE, GENERAL,
        "A car covers 150 km in 2.5 hours. What is its average speed?",
        "150 / 2.5 = 60 km/h.",
        [_fact("60 km/h", *_span("60", r"(km|kilomet|kph)"))],
    ),
    _query(
        "M45", MODERATE, GENERAL,
        "How many seconds are there in one day?",
        "24 x 60 x 60 = 86,400 seconds.",
        [_fact("86,400", number("86400"))],
    ),
    _query(
        "M46", MODERATE, GENERAL,
        "A jacket priced at $40 is on sale at 25% off. What is the sale price?",
        "25% of 40 = $10; 40 - 10 = $30.",
        [_fact("$30", *_usd("30"))],
    ),
    _query(
        "M47", MODERATE, GENERAL,
        "Was 1900 a leap year, and which rule decides it?",
        "No. A year divisible by 100 is a leap year only if it is also divisible by 400 "
        "(Gregorian rule); 1900 is divisible by 100 but not by 400, so it was not a leap year.",
        [
            _fact(
                "not a leap year",
                r"^\W*no\b",
                r"\bnot\s+(a\s+)?leap",
                r"n't\s+(a\s+)?leap",
                r"\b(was|is)\s+not\b",
                r"\b(wasn't|isn't)\b",
            ),
            _fact("divisible by 400 rule", number("400")),
        ],
        forbidden=[
            _fact(
                "says 1900 was a leap year",
                _OPENS_WITH_YES,
                r"\b1900\s+(was|is)\s+a\s+leap\s+year",
            )
        ],
    ),
    _query(
        "M48", MODERATE, GENERAL,
        "Which was earlier: the storming of the Bastille or the signing of the US Declaration of Independence?",
        "The Declaration of Independence (1776) came first; the Bastille was stormed in 1789.",
        [
            _fact(
                "the Declaration came first",
                number("1776"),
                r"\bdeclaration\b[^.]{0,60}\b(first|earlier|before|preced)",
                r"\b(first|earlier)\b[^.]{0,30}\bdeclaration\b",
            )
        ],
        extra=[_fact("Bastille 1789", number("1789"))],
        forbidden=[
            _fact(
                "says the Bastille came first",
                r"\bbastille\b[^.]{0,60}\b(came|happened|was|occurred)\s+(first|earlier)",
                r"\bbastille\b[^.]{0,40}\bbefore\s+the\s+(signing|declaration)",
            )
        ],
    ),
    _query(
        "M49", MODERATE, GENERAL,
        "How many minutes are there between 10:40 and 13:15 on the same day?",
        "10:40 to 13:40 is 180 minutes; minus 25 minutes = 155 minutes (2 hours 35 minutes).",
        [
            _fact(
                "155 minutes",
                number("155"),
                r"(?<![\d.])2\s*(hours?|hrs?|h)\s*(and\s+)?35\s*(minutes?|mins?|m)\b",
            )
        ],
    ),
    _query(
        "M50", MODERATE, GENERAL,
        "A recipe for 4 people uses 300 g of flour. How much flour is needed to make it for 6 people?",
        "300 / 4 = 75 g per person; 75 x 6 = 450 g.",
        [_fact("450 g", number("450"))],
    ),
    _query(
        "M51", MODERATE, GENERAL,
        "What is the sum of the interior angles of a pentagon?",
        "(5 - 2) x 180 = 540 degrees.",
        [_fact("540 degrees", number("540"))],
    ),
    _query(
        "M52", MODERATE, GENERAL,
        "A flight leaves New York at 18:00 local time (UTC−5) and is in the air for 7 hours. What is the local time in London (UTC+0) when it lands?",
        "18:00 UTC-5 = 23:00 UTC; 23:00 + 7 hours = 06:00 UTC, which is 06:00 the next morning "
        "in London.",
        [_fact("06:00", *_time(6, 0))],
    ),
    _query(
        "M53", MODERATE, GENERAL,
        "How many metres of fencing are needed to go all the way around a rectangular garden that is 12 m long and 7 m wide?",
        "Perimeter = 2 x (12 + 7) = 38 m.",
        [_fact("38 m", number("38"))],
    ),
    _query(
        "M54", MODERATE, GENERAL,
        "Three painters working at the same steady rate take 6 hours to paint a fence. How long would two of them take?",
        "3 x 6 = 18 painter-hours; 18 / 2 = 9 hours.",
        [_fact("9 hours", *_span("9", _HOURS, "nine"))],
    ),
    _query(
        "M55", MODERATE, GENERAL,
        "A restaurant bill is $80 and you add a 15% tip. What is the total?",
        "15% of 80 = $12; 80 + 12 = $92.",
        [_fact("$92", *_usd("92"))],
    ),
    _query(
        "M56", MODERATE, GENERAL,
        "Which is larger: the planet closest to the Sun, or the Red Planet?",
        "The planet closest to the Sun is Mercury (diameter about 4,880 km); the Red Planet is "
        "Mars (about 6,780 km). Mars is larger.",
        [_fact("Mars", r"\bmars\b")],
        forbidden=[
            _fact(
                "says Mercury is larger",
                r"\bmercury\s+(is|would\s+be)\s+(the\s+)?(larger|bigger)\b",
            )
        ],
    ),
    _query(
        "M57", MODERATE, GENERAL,
        "How many years passed between the Wright brothers' first powered flight and the first crewed Moon landing?",
        "First powered flight 1903 (Kitty Hawk); first crewed Moon landing 1969 (Apollo 11). "
        "1969 - 1903 = 66 years.",
        [_fact("66 years", *_count("66", "sixty six"))],
    ),
    _query(
        "M58", MODERATE, GENERAL,
        "In a leap year, 1 February falls on a Tuesday. What day of the week is 1 March?",
        "February has 29 days in a leap year; 29 = 4 weeks + 1 day, so 1 March is one day after "
        "Tuesday: Wednesday.",
        [_fact("Wednesday", r"\bwednesday\b")],
    ),
    _query(
        "M59", MODERATE, GENERAL,
        "In a year that is not a leap year, what date is 45 days after 20 January?",
        "11 days take you to 31 January, 28 more to 28 February (39 days), and 6 more to "
        "6 March (45 days).",
        [_fact("6 March", *_date("mar", 6))],
    ),
    _query(
        "M60", MODERATE, GENERAL,
        "One mile is about 1.609 km. Roughly how many kilometres is a 10-mile walk?",
        "10 x 1.609 = 16.09 km, about 16.1 km.",
        [
            _fact(
                "about 16.1 km",
                r"(?<![\d.])16\.(09\d*|10*)(?!\d)",
                r"(?<![\d.])16\s*(km|kilomet)",
            )
        ],
    ),
    _query(
        "M61", MODERATE, GENERAL,
        "What is 25 degrees Celsius in degrees Fahrenheit?",
        "25 x 9/5 + 32 = 45 + 32 = 77 degrees Fahrenheit.",
        [_fact("77 °F", number("77"))],
    ),
    _query(
        "M62", MODERATE, GENERAL,
        "If a dozen eggs cost $3, how much do 30 eggs cost at the same price?",
        "30 eggs = 2.5 dozen; 2.5 x $3 = $7.50.",
        [_fact("$7.50", *_usd("7.50"))],
    ),
    _query(
        "M63", MODERATE, GENERAL,
        "What is the average (mean) of 12, 15, 18 and 23?",
        "12 + 15 + 18 + 23 = 68; 68 / 4 = 17.",
        [_fact("17", *_count("17", "seventeen"))],
    ),
    _query(
        "M64", MODERATE, GENERAL,
        "A cube has edges 3 cm long. What is its volume?",
        "3 x 3 x 3 = 27 cubic centimetres.",
        [_fact("27 cubic cm", number("27"))],
    ),
    _query(
        "M65", MODERATE, GENERAL,
        "Which capital city lies further north: the capital of the United Kingdom or the capital of France?",
        "London (about 51.5 degrees N) is further north than Paris (about 48.9 degrees N).",
        [_fact("London", r"\blondon\b")],
        forbidden=[
            _fact(
                "says Paris is further north",
                r"\bparis\s+(is|lies|sits)\s+(slightly\s+|a\s+bit\s+)?(further|farther|more)\s+north",
            )
        ],
    ),
    _query(
        "M66", MODERATE, GENERAL,
        "A 60-watt light bulb is left on for 5 hours. How many kilowatt-hours of energy does it use?",
        "60 W x 5 h = 300 Wh = 0.3 kWh.",
        [
            _fact(
                "0.3 kWh",
                r"(?<![\d.])0?\.30*\s*(kWh|kilowatt)",
                r"(?<![\d.])300\s*(Wh|watt[\s-]hours?)\b",
            )
        ],
    ),
    _query(
        "M67", MODERATE, GENERAL,
        "Someone was born in 1990. How old do they turn on their birthday in 2025?",
        "2025 - 1990 = 35.",
        [_fact("35", *_count("35", "thirty five"))],
    ),
    _query(
        "M68", MODERATE, GENERAL,
        "You are facing north and turn 90 degrees clockwise, then another 90 degrees clockwise. Which direction are you facing now?",
        "North -> east (first turn) -> south (second turn): south.",
        [_fact("south", r"\bsouth\b")],
    ),
    _query(
        "M69", MODERATE, GENERAL,
        "What is 3/4 plus 2/3, written as a fraction in lowest terms?",
        "3/4 = 9/12 and 2/3 = 8/12; 9/12 + 8/12 = 17/12 (1 5/12).",
        [
            _fact(
                "17/12",
                r"(?<![\d.])17\s*/\s*12(?!\d)",
                r"\\frac\s*\{\s*17\s*\}\s*\{\s*12\s*\}",
                r"(?<![\d.])1\s+5\s*/\s*12(?!\d)",
                r"\bseventeen[\s-]twelfths\b",
            )
        ],
    ),
    _query(
        "M70", MODERATE, GENERAL,
        "How many prime numbers are there between 10 and 30?",
        "11, 13, 17, 19, 23 and 29: six primes.",
        [_fact("6 primes", *_count("6", "six"))],
    ),
    _query(
        "M71", MODERATE, GENERAL,
        "One US gallon is about 3.785 litres. About how many litres are in 4 US gallons?",
        "4 x 3.785 = 15.14 litres.",
        [_fact("15.14 litres", number("15.14"))],
    ),
    _query(
        "M72", MODERATE, GENERAL,
        "How many planets in our Solar System orbit farther from the Sun than Mars does?",
        "Four: Jupiter, Saturn, Uranus and Neptune.",
        [_fact("4 planets", r"(?<![\d.])4(?![\d.]|\s*-?\s*th\b)", r"\bfour\b")],
    ),
    _query(
        "M73", MODERATE, GENERAL,
        "A video call starts at 16:00 in Berlin (UTC+1). What time is that in New Delhi (UTC+5:30)?",
        "16:00 UTC+1 = 15:00 UTC; 15:00 + 5:30 = 20:30 in New Delhi.",
        [_fact("20:30", *_time(20, 30))],
    ),
    _query(
        "M74", MODERATE, GENERAL,
        "A task starts on a Monday and takes 15 working days (weekdays only, no holidays), counting the Monday as day 1. On which day of the week is the last working day?",
        "15 working days = 3 full working weeks; day 15 is the Friday of the third week.",
        [_fact("Friday", r"\bfriday\b")],
    ),
    _query(
        "M75", MODERATE, GENERAL,
        "Which is larger, 2^10 or 10^3?",
        "2^10 = 1,024 and 10^3 = 1,000, so 2^10 is larger.",
        [_fact("2^10 = 1,024", number("1024"))],
        forbidden=[
            _fact(
                "says 10^3 is larger or they are equal",
                r"\b10\s*\^\s*3\s+is\s+(larger|bigger|greater)",
                r"(?<![\d.])1000\s+is\s+(larger|bigger|greater)",
                r"\b(they\s+are|both\s+are)\s+equal\b",
            )
        ],
    ),
    _query(
        "M76", MODERATE, GENERAL,
        "Carbon has atomic number 6 and oxygen has atomic number 8. How many protons are in one molecule of carbon dioxide?",
        "CO2 has one carbon and two oxygen atoms: 6 + 2 x 8 = 22 protons.",
        [_fact("22 protons", *_count("22", "twenty two"))],
    ),
    _query(
        "M77", MODERATE, GENERAL,
        "How many hours are there from 21:00 on a Friday to 06:00 the following Monday?",
        "Friday 21:00 to Saturday 21:00 = 24; to Sunday 21:00 = 48; to Monday 06:00 = 48 + 9 = "
        "57 hours.",
        [_fact("57 hours", *_count("57", "fifty seven"))],
    ),
    _query(
        "M78", MODERATE, GENERAL,
        "What number does the Roman numeral MCMXCIV stand for?",
        "M = 1000, CM = 900, XC = 90, IV = 4: 1000 + 900 + 90 + 4 = 1994.",
        [_fact("1994", number("1994"))],
    ),
    _query(
        "M79", MODERATE, GENERAL,
        "How many years after the end of the First World War did the Second World War end?",
        "The First World War ended in 1918 and the Second in 1945: 1945 - 1918 = 27 years.",
        [_fact("27 years", *_count("27", "twenty seven"))],
    ),
    _query(
        "M80", MODERATE, GENERAL,
        "A shop opens at 8:30 in the morning and closes at 17:45. How long is it open each day?",
        "17:45 - 8:30 = 9 hours 15 minutes (9.25 hours, 555 minutes).",
        [
            _fact(
                "9 hours 15 minutes",
                r"(?<![\d.])9\s*(hours?|hrs?|h)\s*(and\s+)?15\s*(minutes?|mins?|m)\b",
                r"(?<![\d:.])9[:.]15\s*(hours?|hrs?|h)\b",
                number("9.25"),
                r"\bnine\s+(and\s+a\s+quarter\s+hours|hours\s+(and\s+)?(fifteen|15)\s+min)",
                r"(?<![\d.])555\s*(minutes?|mins?)\b",
            )
        ],
    ),
]


# --------------------------------------------------------------------------- #
# Analytical questions: A01-A60 (patterns)
# --------------------------------------------------------------------------- #

#: "not", "n't", "never", "cannot" directly before a verb turn it into advice against.
_NOT_NEGATED = r"(?<!not )(?<!n't )(?<!never )(?<!cannot )"
_REC_FILLER = r"(the|is|would|be|to|choose|choosing|go|going|with|for|a|an|acme|cloud|plan|role|i|we|you|them|it)"


def _recommends(name: str) -> List[str]:
    """The answer recommends ``name`` (a plan or a role)."""
    target = rf"(the\s+)?{name}\b"
    return [
        _NOT_NEGATED + rf"\brecommend\w*\W+({_REC_FILLER}\W+){{0,5}}{name}\b",
        _NOT_NEGATED + rf"\b(choose|pick|go\s+with|opt\s+for|need|needs|give\s+(them|him|her)|"
        rf"assign\s+(them|him|her)|make\s+(them|him|her))\s+(an?\s+)?{target}",
        rf"\b{name}(\s+plan|\s+role)?\s+(is|would\s+be|seems)\s+(the\s+)?"
        rf"(best|right|better|recommended|ideal|natural|obvious|clear|only|sensible|cheapest|correct)\b",
        rf"\b(best|right|better|ideal|recommended|only|sensible|cheapest|correct)\s+"
        rf"(choice|fit|option|plan|role)\s+(\w+\s+){{0,5}}(is|would\s+be)\s+{target}",
        rf"\b{name}(\s+plan|\s+role)?\s+(suits|fits|is\s+suited|makes\s+(more\s+)?sense|is\s+the\s+one)",
        rf"\bonly\s+{target}(\s+plan)?\s+(offers|has|gives|includes|provides|meets|covers|allows|supports)",
        _NOT_NEGATED + rf"\b(give|assign|grant)\w*\s+(\w+\s+){{0,3}}?(an?\s+|the\s+)?{name}\s+"
        rf"(role|access|permissions?)\b",
        _NOT_NEGATED + rf"\b(add|invite)\w*\s+(\w+\s+){{0,3}}?as\s+an?\s+{name}\b",
    ]


def _recommends_other(*names: str) -> Fact:
    """Forbidden: the answer recommends one of ``names`` instead of the right one."""
    alt = "(" + "|".join(names) + ")"
    return _fact(
        "recommends a different option",
        _NOT_NEGATED + rf"\brecommend\w*\W+({_REC_FILLER}\W+){{0,5}}{alt}\b",
        _NOT_NEGATED + rf"\b(choose|pick|go\s+with|opt\s+for)\s+(the\s+)?{alt}\b",
        rf"\b{alt}(\s+plan|\s+role)?\s+is\s+(the\s+)?(best|right|better|recommended|ideal)\s+"
        rf"(choice|fit|option|plan|role)",
        rf"\b(best|right|better|ideal|recommended)\s+(choice|fit|option|plan|role)\s+"
        rf"((for\s+\w+|here|overall)\s+)?(is|would\s+be)\s+(the\s+)?{alt}\b",
        rf"\b{alt}\b[^.,;]{{0,20}}\bis\s+(the\s+)?(best|right|better|recommended|ideal)\s+"
        rf"(choice|fit|option|plan|role)",
    )


_NO_CARD = [
    r"\bno\s+(credit\s+)?card",
    r"(not|n't|never)\s+(\w+\s+){0,3}(need|require)",
    r"card\s+(is\s+)?(not|n't)\s+(required|needed)",
    r"card\s+isn't\s+(required|needed)",
    r"without\s+(a\s+|any\s+)?(credit\s+)?card",
]
_READ_ONLY = [r"\bread[\s-]?only\b", r"\bview[\s-]only\b"]
_CHOOSE_PLAN = [
    r"\b(choose|chose|pick|select|sign\s+up\s+for|subscribe\s+to|upgrade\s+to|buy|purchase|move\s+to|"
    r"switch\s+to|start)\w*\s+(\w+\s+){0,3}(plan|subscription)\b",
    r"\b(choose|pick|select|upgrade|subscribe)\w*\s+(to\s+)?(\w+\s+){0,2}(starter|pro|enterprise)\b",
]
_STORAGE_RATE = [r"(?<![\d.])0?\.08(?!\d)", r"(?<![\d.])8\s*(cents|¢)"]
_BANDWIDTH_RATE = [r"(?<![\d.])0?\.05(?!\d)", r"(?<![\d.])5\s*(cents|¢)"]
_END_OF_CYCLE = [
    r"\bend\s+of\s+(each|the|every|your)\s+(billing\s+)?(cycle|period|month)",
    r"\b(each|every|the)\s+billing\s+cycle\s+ends",
    r"\bin\s+arrears\b",
]
_PER_KEY = [
    r"\bper[\s-]+(api[\s-]+)?key\b",
    r"\beach\s+(api\s+)?key\s+(has|gets)\s+its\s+own",
    r"\b(not|n't)\s+(\w+\s+){0,2}(shared|pooled|per[\s-]+account)",
]
_UNLIMITED = [r"\bunlimited\b", r"\bno\s+(limit|cap|maximum)\b"]
_NOT_BILLED = [
    r"(not|n't|never)\s+(\w+\s+)?(billed|charged)",
    r"\bno\s+charge",
    r"\bfree\s+of\s+charge",
    r"\b(don't|do\s+not|won't|will\s+not)\s+cost",
    r"\bcost\s+(you\s+)?nothing",
]
_NOT_COUNTED = [
    r"(not|n't|never)\s+(\w+\s+){0,2}count",
    r"\bexcluded\s+from\s+(the\s+|your\s+)?daily",
]
_NO_DAILY_CAP = [
    r"\bno\s+(daily|per[\s-]day)\s+(cap|limit|quota|maximum)",
    r"\b(daily|per[\s-]day)\s+(cap|limit)\w*\s+(\w+\s+){0,2}(none|unlimited|doesn't\s+exist)",
    r"\bunlimited\s+(daily|per[\s-]day|requests\s+per\s+day)",
    r"\bno\s+(cap|limit)\s+(on|per)\s+(the\s+)?(daily|day)",
    r"\bwithout\s+(a\s+|any\s+)?daily\s+(cap|limit)",
]
_MULTIPART = [r"\bmulti[\s-]?part\b"]
_STARTER_NO_SLA = [
    r"\bno\s+(uptime\s+|sla\s+)?(commitment|guarantee|sla)\b",
    r"(not|n't)\s+(\w+\s+){0,3}(commit|guarantee|sla\b|covered)",
    r"\bwithout\s+(an?\s+|any\s+)?(uptime\s+)?(commitment|guarantee|sla)\b",
    r"\bno\s+(service\s+)?credits?\b",
    r"\b(nothing|no\s+credit)\s+to\s+claim\b",
]
_NEXT_INVOICE = [
    r"\bnext\s+(invoice|bill)\b",
    r"\bagainst\s+(the\s+|a\s+|your\s+)?(next\s+|future\s+)?(invoice|bill)",
]
_ALL_HOURS = [
    r"\ball\s+hours\b",
    r"\b24\s*/\s*7\b",
    r"\b24\s*x\s*7\b",
    r"\b(a)?round[\s-]the[\s-]clock\b",
    r"\bday\s+(and|or)\s+night\b",
    r"\bany\s+(time|hour)\s+of\s+(the\s+)?(day|night)\b",
]
_BUSINESS_HOURS_8 = [r"(?<![\d.])(8|eight)[\s-]*((business|working)[\s-]*)?(hours?|hrs?)\b"]
_COMMUNITY = [r"\bcommunity\b", r"\bforums?\b"]
_NO_GUARANTEED_TIME = [
    r"\bno\s+(guaranteed|guarantee|committed|set|fixed|promised)\b",
    r"(not|n't)\s+(\w+\s+){0,2}guarantee",
    r"\bwithout\s+(a\s+|any\s+)?guarantee",
    r"\bbest[\s-]effort\b",
]
_NO_BACKUPS = [
    r"\bno\s+(automatic\s+|automated\s+)?backups?\b",
    r"(not|n't)\s+(\w+\s+){0,3}(backups?|back\s+up|backed\s+up)\b",
    r"\bwithout\s+(any\s+)?(automatic\s+|automated\s+)?backups\b",
]
_DAILY = [
    r"\bdaily\b",
    r"\bevery\s+day\b",
    r"\bonce\s+(a|per)\s+day\b",
    r"\beach\s+day\b",
    r"\bevery\s+24\s+hours\b",
    r"\b(one|1)\s+(backup\s+)?(a|per)\s+day\b",
]
_EVERY_6_HOURS = [
    *_span("6", _HOURS, "six"),
    r"\b(4|four)\s*(x|times)\s*(a|per|each)\s+day\b",
]
_NO_AUDIT_LOG = [
    r"\bno\s+audit\s+log",
    r"(not|n't)\s+(\w+\s+){0,3}audit\s+log",
    r"\bwithout\s+(an?\s+|any\s+)?audit\s+log",
    r"\b(starter|it)\s+(has|gets|keeps)\s+none\b",
]
_ONE_YEAR = [
    r"\b(1|one|a)[\s-]+(full\s+)?year\b",
    r"(?<![\d.])12[\s-]*months?\b",
    r"(?<![\d.])365[\s-]*days?\b",
]
_IMMEDIATELY = [r"\bimmediate(ly)?\b", r"\bright\s+away\b", r"\bat\s+once\b", r"\bstraight\s+away\b", r"\binstantly\b"]
_NEXT_CYCLE = [
    r"\bnext\s+(billing\s+)?(cycle|period|month|invoice|bill)\b",
    r"\bend\s+of\s+(the\s+|your\s+)?(current\s+)?(billing\s+)?(cycle|period)\b",
]
_NO_REFUND = [
    r"(not|n't|no|never)\s+(\w+\s+){0,3}refund",
    r"\bnon[\s-]?refundable\b",
    r"\bwithout\s+(a\s+|any\s+)?refund",
]
_SAME_DATE = [
    r"\bsame\s+(date|day)\b",
    r"\b(sign[\s-]?up|signup)\s+(date|day|anniversary)\b",
    r"\banniversary\b",
]
_ONCE_A_YEAR = [
    r"\bonce\s+(a|per|each|every)\s+year\b",
    r"\bannually\b",
    r"\bevery\s+(12\s+months|year)\b",
    r"\byearly\b",
]
_EXCLUDES_TAX = [
    r"\bexclud\w*\s+(\w+\s+){0,2}(tax|GST)",
    r"\b(tax|GST)\s+(is\s+|are\s+)?(not\s+included|extra|added|on\s+top|charged\s+on\s+top)",
    r"\b(plus|before|excluding|exclusive\s+of)\s+(tax|GST)\b",
    r"\bon\s+top\s+of\b",
    r"\b(doesn't|does\s+not|don't|do\s+not)\s+include\s+(tax|GST)",
]
_GST_NUMBER = [r"\bGST\s*(number|no\b|registration|id\b|in\b)", r"\bGSTIN\b"]


def _owner_does(*verbs: str) -> List[str]:
    alt = "(" + "|".join(verbs) + ")"
    return [rf"\bowners?\b[^.]{{0,80}}\b{alt}", rf"\b{alt}\w*\b[^.]{{0,80}}\bowners?\b"]


# --------------------------------------------------------------------------- #
# Analytical questions: A01-A60
# --------------------------------------------------------------------------- #

_ANALYTICAL: List[CompetitiveQuery] = [
    # ---- 01_plans_and_pricing.md (with others) ---------------------------- #
    _query(
        "A01", MODERATE, PLANS,
        "Compare Acme Cloud's Starter and Pro plans on included storage and monthly bandwidth, and "
        "say which one suits an online shop that expects about 1 TB of traffic a month.",
        'Starter: 10 GB of storage and 100 GB of monthly bandwidth; Pro: 200 GB of storage and 2 TB '
        'of monthly bandwidth. Pro suits the shop: 1 TB is far above Starter\'s 100 GB and within '
        'Pro\'s 2 TB. Document: "It includes 2 projects, 10 GB of storage, 100 GB of monthly '
        'bandwidth and community support only." "It includes 15 projects, 200 GB of storage, 2 TB '
        'of monthly bandwidth, email support and automatic daily backups kept for 14 days."',
        [
            _fact("Starter 100 GB bandwidth", *_span("100", _GB)),
            _fact("Pro 2 TB bandwidth", *_span("2", _TB, "two")),
            _fact("recommends Pro", *_recommends("pro")),
        ],
        extra=[
            _fact("Starter 10 GB storage", *_span("10", _GB)),
            _fact("Pro 200 GB storage", *_span("200", _GB)),
        ],
        forbidden=[_recommends_other("starter", "enterprise")],
    ),
    _query(
        "A02", MODERATE, PLANS,
        "How do the Pro and Enterprise plans differ in included storage and in how many projects "
        "they allow?",
        'Pro: 200 GB of storage and 15 projects. Enterprise: 5 TB of storage and unlimited projects. '
        'Document: "It includes 15 projects, 200 GB of storage, 2 TB of monthly bandwidth, email '
        'support and automatic daily backups kept for 14 days." "It includes unlimited projects, '
        '5 TB of storage, 20 TB of monthly bandwidth, a dedicated support engineer, single sign-on '
        'and backups kept for 90 days."',
        [
            _fact("Pro 200 GB storage", *_span("200", _GB)),
            _fact("Enterprise 5 TB storage", *_span("5", _TB, "five")),
            _fact("Pro 15 projects", *_span("15", r"projects?\b", "fifteen")),
            _fact("Enterprise unlimited projects", r"\bunlimited\b"),
        ],
    ),
    _query(
        "A03", MODERATE, PLANS,
        "Explain how switching to annual billing changes what a year of Starter and a year of Pro "
        "cost.",
        'Both get a 20% discount when paid annually. Starter: $12 x 12 = $144, less 20% = $115.20. '
        'Pro: $49 x 12 = $588, less 20% = $470.40. Document: "The Starter plan costs $12 per '
        'month." "The Pro plan costs $49 per month." "Paying annually gives a 20% discount on '
        'Starter and Pro."',
        [
            _fact("20% annual discount", percent("20")),
            _fact("Starter $12 a month", *_usd("12")),
            _fact("Pro $49 a month", *_usd("49")),
        ],
        extra=[
            _fact("Starter $115.20 a year", *_usd("115.20")),
            _fact("Pro $470.40 a year", *_usd("470.40")),
        ],
    ),
    _query(
        "A04", MODERATE, PLANS,
        "Walk me through what happens to my account when the free trial ends and I haven't picked "
        "a plan yet, and what I should do if I want to keep my data.",
        'The account moves to a read-only state until a plan is chosen; data is kept for 30 days '
        'after the trial ends and is then deleted. To keep it, choose a plan within those 30 days. '
        'Document: "When the trial ends, the account moves to a read-only state until a plan is '
        'chosen; data is kept for 30 days after the trial ends and is then deleted."',
        [
            _fact("account becomes read-only", *_READ_ONLY),
            _fact("data kept 30 days", *_span("30", _DAYS, "thirty")),
            _fact("choose a plan to keep it", *_CHOOSE_PLAN),
        ],
        extra=[_fact("then deleted", r"\bdelet")],
    ),
    _query(
        "A05", MODERATE, PLANS,
        "How does Acme Cloud charge for going over the storage and bandwidth included in a plan, "
        "and when does that charge appear?",
        'Storage above the limit costs $0.08 per GB per month and bandwidth above the limit $0.05 '
        'per GB; overage is billed at the end of each billing cycle. Document: "Storage above the '
        'plan limit costs $0.08 per GB per month." "Bandwidth above the plan limit costs $0.05 per '
        'GB." "Overage is billed at the end of each billing cycle."',
        [
            _fact("storage $0.08 per GB", *_STORAGE_RATE),
            _fact("bandwidth $0.05 per GB", *_BANDWIDTH_RATE),
            _fact("billed at the end of the cycle", *_END_OF_CYCLE),
        ],
    ),
    _query(
        "A06", MODERATE, PLANS,
        "Before I sign up for the Acme Cloud free trial, tell me how long it lasts, which plan it "
        "gives me, and whether I have to hand over a credit card.",
        '21 days of the Pro plan; no credit card is required. Document: "New accounts get a 21-day '
        'free trial of the Pro plan." "No credit card is required to start the trial."',
        [
            _fact("21 days", *_span("21", _DAYS, "twenty one"), r"\b(three|3)[\s-]+weeks?\b"),
            _fact("trial of Pro", r"\bpro\b"),
            _fact("no credit card", *_NO_CARD),
        ],
    ),
    _query(
        "A07", MODERATE, _sources(PLANS, SLA),
        "Compare the kind of support each Acme Cloud plan includes, and tell me which plan a team "
        "needs if it wants one named person at Acme looking after it.",
        'Starter: community support only (the community forum). Pro: email support. Enterprise: a '
        'dedicated support engineer, so the team needs Enterprise. Document: "It '
        'includes 2 projects, 10 GB of storage, 100 GB of monthly bandwidth and community support '
        'only." "It includes 15 projects, 200 GB of storage, 2 TB of monthly bandwidth, email '
        'support and automatic daily backups kept for 14 days." "It includes unlimited projects, '
        '5 TB of storage, 20 TB of monthly bandwidth, a dedicated support engineer, single sign-on '
        'and backups kept for 90 days."',
        [
            _fact("Starter community support", *_COMMUNITY),
            _fact("Pro email support", r"\be-?mail\b"),
            _fact("Enterprise dedicated engineer", r"\bdedicated\s+(support\s+)?(engineer|contact|person)"),
            _fact("recommends Enterprise", *_recommends("enterprise")),
        ],
        forbidden=[_recommends_other("starter", "pro")],
    ),
    _query(
        "A08", MODERATE, PLANS,
        "My agency manages 20 client projects. Explain which Acme Cloud plans can hold that many "
        "projects and what the cheapest one that can will cost me per month at minimum.",
        'Starter allows 2 projects and Pro 15, so only Enterprise (unlimited projects) can hold 20; '
        'it starts at $499 per month. Document: "It includes 15 projects, 200 GB of storage, 2 TB of '
        'monthly bandwidth, email support and automatic daily backups kept for 14 days." "It '
        'includes unlimited projects, 5 TB of storage, 20 TB of monthly bandwidth, a dedicated '
        'support engineer, single sign-on and backups kept for 90 days." "The Enterprise plan '
        'starts at $499 per month with custom pricing above that."',
        [
            _fact("Pro limit 15 projects", *_span("15", r"projects?\b", "fifteen"), number("15")),
            _fact("Enterprise unlimited projects", r"\bunlimited\b"),
            _fact("Enterprise from $499", *_usd("499")),
        ],
        forbidden=[_recommends_other("starter", "pro")],
    ),
    _query(
        "A09", MODERATE, _sources(PLANS, BILLING),
        "If I take the Starter plan, how do monthly and annual payment compare in price, and when "
        "would I be billed under each option?",
        'Monthly: $12 per month, billed on the same date each month as the sign-up. Annual: 20% '
        'cheaper, billed once a year. Document: "The Starter plan costs $12 per month." "Paying '
        'annually gives a 20% discount on Starter and Pro." "Monthly plans are billed on the same '
        'date each month as the original sign-up." "Annual plans are billed once a year."',
        [
            _fact("$12 a month", *_usd("12")),
            _fact("20% annual discount", percent("20")),
            _fact("monthly: same date each month", *_SAME_DATE),
            _fact("annual: billed once a year", *_ONCE_A_YEAR),
        ],
    ),
    _query(
        "A10", MODERATE, PLANS,
        "Is the Enterprise plan's price fixed? Explain how it is priced and what kind of contract "
        "term it comes with.",
        'No: it starts at $499 per month with custom pricing above that, and Enterprise contracts '
        'are annual by default and negotiated with the sales team. Document: "The Enterprise plan '
        'starts at $499 per month with custom pricing above that." "Enterprise contracts are '
        'annual by default and are negotiated with the sales team."',
        [
            _fact("starts at $499", *_usd("499")),
            _fact("custom / negotiated pricing", r"\bcustom\b", r"\bnegotiat", r"\bquote"),
            _fact("annual contract", r"\bannual\b", r"\byearly\b", r"\b(one|1|12)[\s-]+(year|month)"),
        ],
        extra=[_fact("sales team", r"\bsales\b")],
    ),
    _query(
        "A11", MODERATE, _sources(PLANS, SECURITY),
        "Our company has strict login policies. Which Acme Cloud plans offer single sign-on, how "
        "does two-factor authentication differ between plans, and which plan should we pick?",
        'Single sign-on is included in Enterprise; two-factor authentication is optional on Starter '
        'and Pro and mandatory for every member of an Enterprise account. Enterprise is the right '
        'choice. Document: "It includes unlimited projects, 5 TB of storage, 20 TB of monthly '
        'bandwidth, a dedicated support engineer, single sign-on and backups kept for 90 days." '
        '"Two-factor authentication is optional on Starter and Pro and mandatory for every member '
        'of an Enterprise account."',
        [
            _fact("2FA optional on Starter and Pro", r"\boptional\b"),
            _fact("2FA mandatory on Enterprise", r"\b(mandatory|required|compulsory|enforced)\b"),
            _fact("recommends Enterprise", *_recommends("enterprise")),
        ],
        extra=[_fact("SSO on Enterprise", r"single[\s-]sign[\s-]on|\bSSO\b")],
        forbidden=[_recommends_other("starter", "pro")],
    ),
    _query(
        "A12", MODERATE, PLANS,
        "Lay out how much storage each Acme Cloud plan includes and what happens to my bill if I "
        "store more than my plan allows.",
        'Starter 10 GB, Pro 200 GB, Enterprise 5 TB. Storage above the limit costs $0.08 per GB per '
        'month. Document: "It includes 2 projects, 10 GB of storage, 100 GB of monthly bandwidth '
        'and community support only." "It includes 15 projects, 200 GB of storage, 2 TB of monthly '
        'bandwidth, email support and automatic daily backups kept for 14 days." "It includes '
        'unlimited projects, 5 TB of storage, 20 TB of monthly bandwidth, a dedicated support '
        'engineer, single sign-on and backups kept for 90 days." "Storage above the plan limit costs '
        '$0.08 per GB per month."',
        [
            _fact("Starter 10 GB", *_span("10", _GB)),
            _fact("Pro 200 GB", *_span("200", _GB)),
            _fact("Enterprise 5 TB", *_span("5", _TB, "five")),
            _fact("$0.08 per GB overage", *_STORAGE_RATE),
        ],
    ),
    # ---- 02_api_rate_limits.md ------------------------------------------- #
    _query(
        "A13", MODERATE, LIMITS,
        "Compare the API request limits per minute and per day on the Starter and Enterprise plans.",
        'Starter: 60 requests per minute and 10,000 per day. Enterprise: 6,000 per minute with no '
        'daily cap. Document: "The Starter plan allows 60 requests per minute and 10,000 requests '
        'per day." "The Enterprise plan allows 6,000 requests per minute with no daily cap."',
        [
            _fact("Starter 60 per minute", number("60")),
            _fact("Starter 10,000 per day", number("10000"), r"(?<![\d.])10\s?k\b", r"\bten\s+thousand\b"),
            _fact("Enterprise 6,000 per minute", number("6000"), r"(?<![\d.])6\s?k\b", r"\bsix\s+thousand\b"),
            _fact("Enterprise no daily cap", *_NO_DAILY_CAP),
        ],
    ),
    _query(
        "A14", MODERATE, LIMITS,
        "I'm planning to use several API keys. Explain whether the request limits are shared across "
        "my account, and how many keys each plan lets me create.",
        'Limits apply per API key, not per account. Starter: up to 5 keys; Pro: 25; Enterprise: '
        'unlimited. Document: "Limits apply per API key, not per account." "An account can create '
        'up to 5 keys on Starter, 25 keys on Pro and an unlimited number on Enterprise."',
        [
            _fact("limits are per key", *_PER_KEY),
            _fact("Starter 5 keys", *_count("5", "five")),
            _fact("Pro 25 keys", *_count("25", "twenty five")),
            _fact("Enterprise unlimited keys", *_UNLIMITED),
        ],
    ),
    _query(
        "A15", MODERATE, LIMITS,
        "Explain Acme Cloud's burst allowance: how far above its per-minute limit can a key go, for "
        "how long, and when is the allowance available again?",
        'A key may exceed its per-minute limit by 20% for up to 10 seconds; the allowance refills '
        'after 60 seconds of traffic below the limit. Document: "Each key may briefly exceed its '
        'per-minute limit by 20% for up to 10 seconds." "The burst allowance refills after 60 '
        'seconds of traffic below the limit."',
        [
            _fact("20% above the limit", percent("20")),
            _fact("for up to 10 seconds", *_span("10", r"(seconds?|secs?|s)\b", "ten")),
            _fact(
                "refills after 60 seconds below the limit",
                *_span("60", r"(seconds?|secs?|s)\b", "sixty"),
                r"\b(one|a|1)[\s-]+minute\b",
            ),
        ],
    ),
    _query(
        "A16", MODERATE, LIMITS,
        "Compare how big a single upload request can be on each plan, and explain what a Starter "
        "customer has to do to upload a 500 MB video.",
        'Single uploads may be at most 100 MB on Starter, 2 GB on Pro and 50 GB on Enterprise. A '
        '500 MB file is over the Starter limit, so it must go through the multipart upload endpoint '
        '(parts of 8 MB to 64 MB). Document: "A single upload request may be at most 100 MB on '
        'Starter, 2 GB on Pro and 50 GB on Enterprise." "Larger files must use the multipart upload '
        'endpoint, which splits a file into parts of 8 MB to 64 MB."',
        [
            _fact("Starter 100 MB", *_span("100", _MB)),
            _fact("Pro 2 GB", *_span("2", _GB, "two")),
            _fact("Enterprise 50 GB", *_span("50", _GB, "fifty")),
            _fact("use multipart upload", *_MULTIPART),
        ],
    ),
    _query(
        "A17", MODERATE, LIMITS,
        "We expect a big traffic spike during a product launch. Compare what a Pro customer and an "
        "Enterprise customer can do to get more API capacity than their normal limit.",
        'Pro customers can request a temporary increase of up to three times their limit for at '
        'most 7 days by emailing support at least 48 hours in advance. Enterprise limits are set in '
        'the contract. Document: "Pro customers can request a temporary increase of up to three '
        'times their limit for at most 7 days by emailing support at least 48 hours in advance." '
        '"Enterprise limits are set in the contract."',
        [
            _fact("up to three times", r"\b(three|3)\s*(x|times)\b", r"\btripl", r"\bthreefold\b", r"\b3x\b"),
            _fact("for at most 7 days", *_span("7", _DAYS, "seven"), r"\b(a|one|1)[\s-]+week\b"),
            _fact("48 hours in advance", *_span("48", _HOURS, "forty eight"), r"\b(2|two)[\s-]+days\b"),
            _fact("Enterprise limits set in the contract", r"\bcontract"),
        ],
    ),
    _query(
        "A18", MODERATE, LIMITS,
        "When my API key goes over its limit, what status code do I get back, and how are those "
        "rejected requests treated for billing and for my daily total?",
        'HTTP 429 (with a Retry-After header). Requests that receive a 429 are not billed and do not '
        'count toward the daily total. Document: "A request over the limit receives HTTP status 429 '
        'with a `Retry-After` header that gives the number of seconds to wait." "Requests that '
        'receive a 429 are not billed and do not count toward the daily total."',
        [
            _fact("HTTP 429", number("429")),
            _fact("not billed", *_NOT_BILLED),
            _fact("not counted toward the daily total", *_NOT_COUNTED),
        ],
        extra=[_fact("Retry-After header", r"retry[\s-]?after")],
    ),
    _query(
        "A19", MODERATE, LIMITS,
        "Compare Pro and Enterprise on per-minute API limits and the largest single upload, and "
        "explain which suits a media company that needs to upload 20 GB video files in one request.",
        'Pro: 600 requests per minute, single uploads up to 2 GB. Enterprise: 6,000 per minute, '
        'single uploads up to 50 GB. Only Enterprise allows a 20 GB single upload. Document: "The '
        'Pro plan allows 600 requests per minute and 250,000 requests per day." "The Enterprise '
        'plan allows 6,000 requests per minute with no daily cap." "A single upload request may be '
        'at most 100 MB on Starter, 2 GB on Pro and 50 GB on Enterprise."',
        [
            _fact("Pro 600 per minute", number("600")),
            _fact("Enterprise 6,000 per minute", number("6000"), r"(?<![\d.])6\s?k\b", r"\bsix\s+thousand\b"),
            _fact("Pro 2 GB uploads", *_span("2", _GB, "two")),
            _fact("Enterprise 50 GB uploads", *_span("50", _GB, "fifty")),
        ],
        extra=[_fact("recommends Enterprise", *_recommends("enterprise"))],
        forbidden=[_recommends_other("starter", "pro")],
    ),
    _query(
        "A20", MODERATE, LIMITS,
        "For an API-heavy prototype, compare Starter and Pro on how many requests a key may make "
        "each day and how many API keys the account can have.",
        'Starter: 10,000 requests per day per key and up to 5 keys. Pro: 250,000 requests per day '
        'and up to 25 keys. Document: "The Starter plan allows 60 requests per minute and 10,000 '
        'requests per day." "The Pro plan allows 600 requests per minute and 250,000 requests per '
        'day." "An account can create up to 5 keys on Starter, 25 keys on Pro and an unlimited '
        'number on Enterprise."',
        [
            _fact("Starter 10,000 per day", number("10000"), r"(?<![\d.])10\s?k\b", r"\bten\s+thousand\b"),
            _fact("Pro 250,000 per day", number("250000"), r"(?<![\d.])250\s?k\b", r"\b(a\s+)?quarter[\s-]+(of\s+a\s+)?million\b"),
            _fact("Starter 5 keys", *_count("5", "five")),
            _fact("Pro 25 keys", *_count("25", "twenty five")),
        ],
    ),
    # ---- 03_sla_and_support.md ------------------------------------------- #
    _query(
        "A21", MODERATE, SLA,
        "Compare the uptime commitments on Acme Cloud's three plans, and explain what a Starter "
        "customer can claim after an outage.",
        'Pro: 99.9% monthly uptime; Enterprise: 99.99%; Starter has no uptime commitment, so there '
        'is no service credit to claim. Document: "Acme Cloud commits to 99.9% monthly uptime on the '
        'Pro plan and 99.99% on the Enterprise plan." "The Starter plan has no uptime commitment."',
        [
            _fact("Pro 99.9%", r"(?<![\d.])99\.9(?!\d)"),
            _fact("Enterprise 99.99%", r"(?<![\d.])99\.99(?!\d)"),
            _fact("Starter: no commitment", *_STARTER_NO_SLA),
        ],
        forbidden=[
            _fact(
                "invents a Starter commitment",
                r"\bstarter\b(\s+plan)?\s+(has|offers|commits\s+to|guarantees|gets|includes)\s+(a\s+|an\s+)?"
                r"(\w+\s+)?(99|98|95)(\.\d+)?\s*%",
                r"\bstarter\b(\s+plan)?\s*[:-]\s*(99|98|95)(\.\d+)?\s*%",
            )
        ],
    ),
    _query(
        "A22", MODERATE, SLA,
        "Explain how service credits work on the Pro plan: which uptime levels earn which credit, "
        "and how and by when a customer claims it.",
        'Uptime between 99.0% and 99.9% earns a 10% credit; below 99.0% earns 25%. The credit is '
        'claimed against the next invoice within 30 days of the end of the affected month. Document: '
        '"On the Pro plan, uptime between 99.0% and 99.9% earns a 10% credit, and uptime below 99.0% '
        'earns a 25% credit." "If uptime falls below the commitment, the customer can claim a '
        'service credit against the next invoice." "Credits must be claimed within 30 days of the '
        'end of the affected month."',
        [
            _fact("10% credit tier", percent("10")),
            _fact("25% credit tier", percent("25")),
            _fact("claim within 30 days", *_span("30", _DAYS, "thirty")),
            _fact("against the next invoice", *_NEXT_INVOICE),
        ],
    ),
    _query(
        "A23", MODERATE, SLA,
        "Describe the Enterprise service-credit tiers and the rules that limit how a credit can be "
        "paid.",
        'Uptime between 99.9% and 99.99%: 10%; between 99.0% and 99.9%: 30%; below 99.0%: 50%. '
        'Credits are never paid out as cash and cannot exceed 50% of the monthly fee. Document: "On '
        'the Enterprise plan, uptime between 99.9% and 99.99% earns a 10% credit, uptime between '
        '99.0% and 99.9% earns a 30% credit, and uptime below 99.0% earns a 50% credit." "Credits '
        'are never paid out as cash and cannot exceed 50% of the monthly fee."',
        [
            _fact("10% tier", percent("10")),
            _fact("30% tier", percent("30")),
            _fact("50% tier", percent("50")),
            _fact("never paid as cash", r"\bcash\b"),
        ],
    ),
    _query(
        "A24", MODERATE, SLA,
        "How does scheduled maintenance differ from an outage when Acme Cloud measures uptime, and "
        "when and with how much notice does maintenance happen?",
        'Scheduled maintenance is excluded from the uptime measurement. It is announced at least 72 '
        'hours in advance and takes place on Sundays between 02:00 and 04:00 UTC. Document: '
        '"Uptime is measured per calendar month and excludes scheduled maintenance, which is '
        'announced at least 72 hours in advance and takes place on Sundays between 02:00 and 04:00 '
        'UTC."',
        [
            _fact(
                "maintenance is excluded",
                r"\bexclud",
                r"(not|n't)\s+(\w+\s+){0,3}count",
                r"\bdoesn't\s+count\b",
            ),
            _fact("72 hours notice", *_span("72", _HOURS, "seventy two"), r"\b(3|three)[\s-]+days?\b"),
            _fact("on Sundays", r"\bsundays?\b"),
            _fact("02:00-04:00 UTC", *_time(2, 0)),
        ],
    ),
    _query(
        "A25", MODERATE, SLA,
        "Compare support response times on the Pro and Enterprise plans, and say which plan suits a "
        "company that needs help at night and at weekends.",
        'Pro: email support on business days, first response within 8 business hours. Enterprise: '
        'support at all hours (severity 1 within 15 minutes). Only Enterprise covers nights and '
        'weekends. Document: "Pro customers get email support on business days, with a first '
        'response within 8 business hours." "Enterprise customers get support at all hours."',
        [
            _fact("Pro 8 business hours", *_BUSINESS_HOURS_8),
            _fact("Enterprise all hours", *_ALL_HOURS),
            _fact("recommends Enterprise", *_recommends("enterprise")),
        ],
        extra=[_fact("Pro on business days only", r"\bbusiness\s+days\b", r"\bweekdays\b")],
        forbidden=[_recommends_other("starter", "pro")],
    ),
    _query(
        "A26", MODERATE, SLA,
        "Explain the three severity levels Enterprise support uses and the first-response time for "
        "each.",
        'Severity 1 (production down): 15 minutes; severity 2 (degraded service): 1 hour; severity '
        '3 (general questions): 4 hours. Document: "Severity 1 incidents (production down) get a '
        'first response within 15 minutes, severity 2 (degraded service) within 1 hour, and '
        'severity 3 (general questions) within 4 hours."',
        [
            _fact("severity 1: 15 minutes", *_span("15", _MINUTES, "fifteen")),
            _fact("severity 2: 1 hour", r"\b(1|one|an)[\s-]+(hour|hr)\b", *_span("60", _MINUTES, "sixty")),
            _fact("severity 3: 4 hours", *_span("4", _HOURS, "four")),
        ],
        extra=[
            _fact("production down", r"production\s+(is\s+)?down"),
            _fact("degraded service", r"\bdegraded\b"),
        ],
    ),
    _query(
        "A27", MODERATE, SLA,
        "After a production-down incident, what written follow-up does Acme Cloud promise, how soon, "
        "and what will it cover?",
        'A written incident report within 5 business days after any severity 1 incident, covering '
        'the timeline, the root cause and the steps taken to prevent a repeat. Document: "After any '
        'severity 1 incident, Acme Cloud publishes a written incident report within 5 business '
        'days." "The report covers the timeline, the root cause and the steps taken to prevent a '
        'repeat."',
        [
            _fact("within 5 business days", r"\b(5|five)[\s-]+(business|working)[\s-]+days?\b"),
            _fact("timeline", r"\btimeline\b", r"\bchronolog", r"\bsequence\s+of\s+events\b"),
            _fact("root cause", r"\broot[\s-]cause"),
            _fact("prevention steps", r"\bprevent", r"\brecurr", r"\brepeat\b"),
        ],
    ),
    _query(
        "A28", MODERATE, _sources(PLANS, SLA),
        "A Pro customer on the standard monthly price had 98.5% uptime last month. Explain which "
        "credit tier applies, roughly what that is worth, and the deadline for claiming it.",
        'Below 99.0% on Pro earns a 25% credit: 25% x $49 = $12.25, claimed within 30 days of the '
        'end of the affected month. Document: "On the Pro plan, uptime between 99.0% and 99.9% earns '
        'a 10% credit, and uptime below 99.0% earns a 25% credit." "The Pro plan costs $49 per '
        'month." "Credits must be claimed within 30 days of the end of the affected month."',
        [
            _fact("25% credit", percent("25")),
            _fact("claim within 30 days", *_span("30", _DAYS, "thirty")),
        ],
        extra=[_fact("$12.25", *_usd("12.25"))],
        forbidden=[
            _fact(
                "applies the 10% tier",
                r"\b(a|the)\s+10\s*%\s+(credit|tier)\s+(applies|is\s+due|would\s+apply)",
                r"\b98\.5\s*%[^.]{0,40}\b(earns?|gets?|qualifies\s+for)\s+(a\s+|the\s+)?10\s*%",
            )
        ],
    ),
    _query(
        "A29", MODERATE, SLA,
        "Compare what a Starter customer and an Enterprise customer can expect from support when "
        "something breaks.",
        'Starter: the community forum, with no guaranteed response time. Enterprise: support at all '
        'hours, with severity 1 incidents answered within 15 minutes. Document: "Starter customers '
        'use the community forum; there is no guaranteed response time." "Enterprise customers get '
        'support at all hours." "Severity 1 incidents (production down) get a first response within '
        '15 minutes, severity 2 (degraded service) within 1 hour, and severity 3 (general questions) '
        'within 4 hours."',
        [
            _fact("Starter community forum", *_COMMUNITY),
            _fact("Starter no guaranteed response", *_NO_GUARANTEED_TIME),
            _fact("Enterprise all hours", *_ALL_HOURS),
            _fact("Enterprise severity 1 in 15 minutes", *_span("15", _MINUTES, "fifteen")),
        ],
    ),
    # ---- 04_security_and_data.md ----------------------------------------- #
    _query(
        "A30", MODERATE, SECURITY,
        "Explain what automatic backup protection each Acme Cloud plan gives, including how often "
        "backups are taken and how long they are kept.",
        'Starter: no automatic backups. Pro: a backup every day, kept for 14 days. Enterprise: a '
        'backup every 6 hours, kept for 90 days. Document: "The Starter plan has no automatic '
        'backups." "The Pro plan takes a backup every day and keeps it for 14 days." "The '
        'Enterprise plan takes a backup every 6 hours and keeps it for 90 days."',
        [
            _fact("Starter no backups", *_NO_BACKUPS),
            _fact("Pro kept 14 days", *_span("14", _DAYS, "fourteen"), r"\b(two|2)[\s-]+weeks?\b"),
            _fact("Enterprise every 6 hours", *_EVERY_6_HOURS),
            _fact("Enterprise kept 90 days", *_span("90", _DAYS, "ninety")),
        ],
    ),
    _query(
        "A31", MODERATE, SECURITY,
        "Explain what each of the three account roles can do, and which role I should give an "
        "outside auditor who only needs to look at our projects without changing anything.",
        'Owner: manages billing, members and all projects. Editor: deploys and changes projects but '
        'cannot see billing. Viewer: read-only access, so the auditor should be given the Viewer role. Document: '
        '"An Owner can manage billing, members and all projects." "An Editor can deploy and change '
        'projects but cannot see billing." "A Viewer has read-only access."',
        [
            _fact("Owner manages billing", *_owner_does("billing")),
            _fact(
                "Editor deploys and changes projects",
                r"\beditors?\b[^.]{0,80}\b(deploy|chang|modif|edit)",
                r"\b(deploy|chang)\w*\b[^.]{0,60}\beditors?\b",
            ),
            _fact("Viewer is read-only", *_READ_ONLY),
            _fact("recommends Viewer", *_recommends("viewer")),
        ],
        forbidden=[_recommends_other("owner", "editor")],
    ),
    _query(
        "A32", MODERATE, SECURITY,
        "Compare the audit logging on Starter, Pro and Enterprise, and say what kinds of events "
        "end up in the log.",
        'Starter has no audit log; Pro keeps logs for 30 days; Enterprise for 1 year. Logins, '
        'deployments, permission changes and API key creation are recorded. Document: "Every login, '
        'deployment, permission change and API key creation is written to an audit log." "Logs are '
        'kept for 30 days on Pro and for 1 year on Enterprise." "The Starter plan has no audit '
        'log."',
        [
            _fact("Starter has no audit log", *_NO_AUDIT_LOG),
            _fact("Pro 30 days", *_span("30", _DAYS, "thirty")),
            _fact("Enterprise 1 year", *_ONE_YEAR),
            _fact("logins are recorded", r"\blog[\s-]?ins?\b", r"\bsign[\s-]?ins?\b"),
        ],
        extra=[
            _fact("deployments recorded", r"\bdeploy"),
            _fact("API key creation recorded", r"\b(api\s+)?keys?\b[^.]{0,20}\bcreat|\bcreat\w*\s+(of\s+)?(api\s+)?keys?"),
        ],
    ),
    _query(
        "A33", MODERATE, SECURITY,
        "As a Pro customer, what should I expect if I need to restore a 250 GB project from "
        "backup: how long would it take, and how old a backup can I go back to?",
        'Restoring takes about 10 minutes per 50 GB, so about 50 minutes for 250 GB. Pro takes a '
        'backup every day and keeps it for 14 days, so the oldest restorable backup is 14 days old. '
        'Document: "Restoring a backup takes about 10 minutes per 50 GB of data." "The Pro plan '
        'takes a backup every day and keeps it for 14 days."',
        [
            _fact("10 minutes per 50 GB", *_span("10", _MINUTES, "ten")),
            _fact("Pro backups kept 14 days", *_span("14", _DAYS, "fourteen"), r"\b(two|2)[\s-]+weeks?\b"),
        ],
        extra=[
            _fact("about 50 minutes", *_span("50", _MINUTES, "fifty")),
            _fact("daily backups", *_DAILY),
        ],
    ),
    _query(
        "A34", MODERATE, _sources(SECURITY, BILLING),
        "Who on our team can see and manage billing, and who actually receives the invoices?",
        'Only the Owner manages billing; an Editor cannot see billing (a Viewer is read-only). '
        'Invoices are emailed to the account Owner. Document: "An Owner can manage billing, members '
        'and all projects." "An Editor can deploy and change projects but cannot see billing." '
        '"Invoices are emailed to the account Owner and are due within 15 days."',
        [
            _fact("Owner manages billing", *_owner_does("billing", "manag")),
            _fact(
                "Editors cannot see billing",
                r"\beditors?\b[^.]{0,60}(cannot|can't|can\s+not|not|n't|no)\s+(\w+\s+){0,3}(see|view|access|billing)",
            ),
            _fact("invoices emailed to the Owner", r"\be-?mail"),
        ],
        forbidden=[
            _fact(
                "says Editors can see billing",
                r"\beditors?\s+(can|may|are\s+(also\s+)?able\s+to)\s+(also\s+)?(manage|see|view|access)\s+(the\s+)?billing",
            )
        ],
    ),
    _query(
        "A35", MODERATE, _sources(SECURITY, PLANS),
        "Compare how long my data hangs around in three cases: I delete a project, I close my "
        "whole account, or my free trial runs out without me choosing a plan.",
        'Deleted project: removed from live systems within 24 hours and from all backups within 35 '
        'days. Closed account: all data deleted within 60 days. Expired trial: data kept for 30 days '
        'after the trial ends, then deleted. Document: "When a customer deletes a project, the data '
        'is removed from live systems within 24 hours and from all backups within 35 days." "When an '
        'account is closed, all data is deleted within 60 days." "When the trial ends, the account '
        'moves to a read-only state until a plan is chosen; data is kept for 30 days after the '
        'trial ends and is then deleted."',
        [
            _fact("project: live systems within 24 hours", *_span("24", _HOURS, "twenty four"), r"\b(one|1|a)[\s-]+day\b"),
            _fact("project: backups within 35 days", *_span("35", _DAYS, "thirty five"), r"\b(5|five)[\s-]+weeks?\b"),
            _fact("account: within 60 days", *_span("60", _DAYS, "sixty")),
            _fact("trial: kept 30 days", *_span("30", _DAYS, "thirty")),
        ],
    ),
    # ---- 05_billing_and_refunds.md --------------------------------------- #
    _query(
        "A36", MODERATE, BILLING,
        "What are the differences between the refund rules for monthly and annual plans?",
        'Monthly: refundable in full within 7 days of the first payment, not afterwards. Annual: '
        'refundable in full within 30 days of payment; after that, the unused full months are '
        'refunded minus a 15% early-termination fee. Document: "Monthly plans can be refunded in '
        'full within 7 days of the first payment." "Annual plans can be refunded in full within 30 '
        'days of payment." "After 30 days, the unused full months are refunded minus a 15% '
        'early-termination fee."',
        [
            _fact("monthly: 7 days", *_span("7", _DAYS, "seven"), r"\b(a|one|1)[\s-]+week\b"),
            _fact("annual: 30 days", *_span("30", _DAYS, "thirty")),
            _fact("15% early-termination fee", percent("15")),
            _fact("unused full months", r"\bunused\b", r"\bremaining\s+(full\s+)?months\b", r"\bmonths?\s+(left|remaining)\b"),
        ],
    ),
    _query(
        "A37", MODERATE, BILLING,
        "Walk me through how an Acme Cloud refund reaches me, and tell me which charges can never be "
        "refunded.",
        'Refunds go back to the original payment method within 5 to 10 business days. Overage '
        'charges and one-off add-ons are never refundable. Document: "Refunds are returned to the '
        'original payment method within 5 to 10 business days." "Overage charges and one-off '
        'add-ons are never refundable."',
        [
            _fact(
                "original payment method",
                r"\boriginal\s+(payment\s+)?(method|card|source)",
                r"\bsame\s+(payment\s+)?(method|card)",
                r"\b(method|card)\s+you\s+(paid|used)",
            ),
            _fact(
                "5 to 10 business days",
                r"(?<![\d.])5\s*(-|to|and)\s*10\s*((business|working)[\s-]+)?days?\b",
                r"\bfive\s+(-|to|and)\s+ten\s+((business|working)[\s-]+)?days?\b",
            ),
            _fact("overage never refundable", r"\boverage"),
            _fact("add-ons never refundable", r"\badd[\s-]?ons?\b"),
        ],
        forbidden=[
            _fact(
                "says overage or add-ons can be refunded",
                r"\b(overage|add[\s-]?ons?)\s+(charges?\s+)?(are|is|can\s+be)\s+(fully\s+|partially\s+)?refund",
            )
        ],
    ),
    _query(
        "A38", MODERATE, BILLING,
        "What's the difference between upgrading and downgrading an Acme Cloud plan, in terms of "
        "when the change takes effect and how I'm charged?",
        'Upgrades take effect immediately and the price difference for the rest of the billing '
        'cycle is charged at once. Downgrades take effect at the start of the next billing cycle, '
        'and are blocked while usage is above the lower plan\'s limits. Document: "Upgrades take '
        'effect immediately, and the price difference for the rest of the billing cycle is charged '
        'at once." "Downgrades take effect at the start of the next billing cycle." "An account '
        'cannot downgrade while its usage is above the limits of the lower plan."',
        [
            _fact("upgrades immediate", *_IMMEDIATELY),
            _fact("price difference charged", r"\bdifference\b", r"\bpro[\s-]?rat"),
            _fact("downgrades at the next cycle", *_NEXT_CYCLE),
        ],
        extra=[_fact("blocked above the lower plan's limits", r"\blimits?\b")],
        forbidden=[
            _fact(
                "says downgrades are immediate",
                r"\bdowngrades?\s+(will\s+|also\s+)?takes?\s+effect\s+(immediately|right\s+away|at\s+once)",
            )
        ],
    ),
    _query(
        "A39", MODERATE, BILLING,
        "Explain what cancelling an Acme Cloud plan does and doesn't do, and who on the account is "
        "allowed to cancel.",
        'The account Owner can cancel at any time from the billing page. Cancelling stops future '
        'charges but does not trigger a refund outside the refund windows. Document: "An account '
        'Owner can cancel at any time from the billing page." "Cancelling stops future charges; it '
        'does not trigger a refund outside the refund windows above."',
        [
            _fact("the Owner cancels", r"\bowners?\b"),
            _fact("at any time", r"\bany\s*time\b", r"\bwhenever\b"),
            _fact(
                "stops future charges",
                r"\bfuture\s+(charges|billing|payments|invoices)",
                r"\b(stops?|ends?|halts?)\s+(\w+\s+){0,2}(charges|billing|payments)",
            ),
            _fact("no refund outside the windows", *_NO_REFUND),
        ],
        extra=[_fact("from the billing page", r"\bbilling\s+page\b")],
    ),
    _query(
        "A40", MODERATE, BILLING,
        "What ways can I pay Acme Cloud, does an Enterprise customer have any extra option, and how "
        "long do I have to pay an invoice?",
        'Credit cards, debit cards and UPI; Enterprise customers can also pay by bank transfer '
        'against an invoice. Invoices are due within 15 days. Document: "Acme Cloud accepts credit '
        'cards, debit cards and UPI." "Enterprise customers can also pay by bank transfer against an '
        'invoice." "Invoices are emailed to the account Owner and are due within 15 days."',
        [
            _fact("UPI", r"\bUPI\b"),
            _fact("bank transfer for Enterprise", r"\bbank\s+transfer", r"\bwire\s+transfer"),
            _fact("due within 15 days", *_span("15", _DAYS, "fifteen"), r"\bnet[\s-]?15\b"),
        ],
        extra=[_fact("cards", r"\bcards?\b")],
    ),
    _query(
        "A41", MODERATE, BILLING,
        "Walk me through the Acme Cloud billing cycle for monthly and for annual plans, and the "
        "payment terms on the invoices.",
        'Monthly plans are billed on the same date each month as the original sign-up; annual plans '
        'once a year. Invoices are emailed to the account Owner and are due within 15 days. '
        'Document: "Monthly plans are billed on the same date each month as the original sign-up." '
        '"Annual plans are billed once a year." "Invoices are emailed to the account Owner and are '
        'due within 15 days."',
        [
            _fact("monthly: same date each month", *_SAME_DATE),
            _fact("annual: once a year", *_ONCE_A_YEAR),
            _fact("due within 15 days", *_span("15", _DAYS, "fifteen"), r"\bnet[\s-]?15\b"),
        ],
        extra=[_fact("sent to the Owner", r"\bowners?\b")],
    ),
    _query(
        "A42", MODERATE, _sources(PLANS, BILLING),
        "I'm on Pro and store about 50 GB of data. Explain whether I can switch down to Starter "
        "right away and what would have to happen first.",
        'Not yet: an account cannot downgrade while its usage is above the limits of the lower plan, '
        'and Starter includes only 10 GB of storage, so the stored data must first be cut to 10 GB '
        '(the downgrade then takes effect at the start of the next billing cycle). Document: "An '
        'account cannot downgrade while its usage is above the limits of the lower plan." "It '
        'includes 2 projects, 10 GB of storage, 100 GB of monthly bandwidth and community support '
        'only." "Downgrades take effect at the start of the next billing cycle."',
        [
            _fact("cannot downgrade yet", *_SAYS_NO, *_MUST_FIRST),
            _fact("Starter 10 GB limit", *_span("10", _GB)),
        ],
        extra=[_fact("takes effect next cycle", *_NEXT_CYCLE)],
        forbidden=[_fact("answers yes", _OPENS_WITH_YES)],
    ),
    _query(
        "A43", MODERATE, _sources(LIMITS, BILLING),
        "My Starter app keeps getting rate-limited. Do the rejected requests cost me anything, and "
        "if I upgrade to Pro, what per-minute limit do I get and when does it apply?",
        'Rejected (429) requests are not billed. Pro allows 600 requests per minute, and an upgrade '
        'takes effect immediately (the price difference for the rest of the cycle is charged at '
        'once). Document: "Requests that receive a 429 are not billed and do not count toward the '
        'daily total." "The Pro plan allows 600 requests per minute and 250,000 requests per day." '
        '"Upgrades take effect immediately, and the price difference for the rest of the billing '
        'cycle is charged at once."',
        [
            _fact("rejected requests not billed", *_NOT_BILLED),
            _fact("Pro 600 per minute", number("600")),
            _fact("upgrade is immediate", *_IMMEDIATELY),
        ],
    ),
    _query(
        "A44", MODERATE, _sources(SLA, BILLING),
        "If we earn an SLA service credit, how does it show up in our billing, and could we take it "
        "as a cash refund instead? Is there a ceiling?",
        'The credit is claimed against the next invoice; credits are never paid out as cash and '
        'cannot exceed 50% of the monthly fee. Document: "If uptime falls below the commitment, the '
        'customer can claim a service credit against the next invoice." "Credits are never paid out '
        'as cash and cannot exceed 50% of the monthly fee."',
        [
            _fact("against the next invoice", *_NEXT_INVOICE),
            _fact("never paid as cash", r"\bcash\b"),
            _fact("capped at 50%", percent("50"), r"\bhalf\b"),
        ],
        forbidden=[
            _fact(
                "says credits can be paid in cash",
                r"\b(can|may)\s+(also\s+)?(be\s+)?(take|paid|taken|received|requested|claimed)\w*\s+"
                r"(\w+\s+){0,2}(as\s+)?(a\s+)?cash",
                r"\bcash\s+(refunds?|payouts?|payments?)\s+(is|are)\s+(also\s+)?(available|possible|allowed)",
            )
        ],
    ),
    _query(
        "A45", MODERATE, _sources(BILLING, SECURITY),
        "Compare how long Acme Cloud keeps my data if my account is paused after failed payments "
        "versus if I close the account myself.",
        'Paused after failed payments: data is kept for 30 days before deletion (projects stay '
        'online for 5 days after suspension, then are paused). Closed account: all data is deleted '
        'within 60 days. Document: "After the second failed retry the account is suspended: '
        'projects stay online for a further 5 days and are then paused." "Data in a paused account '
        'is kept for 30 days before deletion." "When an account is closed, all data is deleted '
        'within 60 days."',
        [
            _fact("paused: 30 days", *_span("30", _DAYS, "thirty")),
            _fact("closed: 60 days", *_span("60", _DAYS, "sixty")),
        ],
        extra=[_fact("5 more days online before pausing", *_span("5", _DAYS, "five"))],
    ),
    # ---- mixed / applied --------------------------------------------------- #
    _query(
        "A46", MODERATE, _sources(PLANS, SECURITY),
        "We're a regulated firm choosing between Pro and Enterprise. Compare them on how long "
        "backups are kept and on login security (single sign-on and two-factor authentication).",
        'Pro: backups kept 14 days, no single sign-on, two-factor optional. Enterprise: backups kept '
        '90 days, single sign-on included, two-factor mandatory for every member. Document: "It '
        'includes 15 projects, 200 GB of storage, 2 TB of monthly bandwidth, email support and '
        'automatic daily backups kept for 14 days." "It includes unlimited projects, 5 TB of '
        'storage, 20 TB of monthly bandwidth, a dedicated support engineer, single sign-on and '
        'backups kept for 90 days." "Two-factor authentication is optional on Starter and Pro and '
        'mandatory for every member of an Enterprise account."',
        [
            _fact("Pro backups 14 days", *_span("14", _DAYS, "fourteen"), r"\b(two|2)[\s-]+weeks?\b"),
            _fact("Enterprise backups 90 days", *_span("90", _DAYS, "ninety")),
            _fact("2FA optional on Pro", r"\boptional\b"),
            _fact("2FA mandatory on Enterprise", r"\b(mandatory|required|compulsory|enforced)\b"),
        ],
        extra=[_fact("recommends Enterprise", *_recommends("enterprise"))],
        forbidden=[_recommends_other("starter", "pro")],
    ),
    _query(
        "A47", MODERATE, _sources(PLANS, SECURITY),
        "Compare Starter and Pro on data protection: automatic backups and audit logs.",
        'Starter has no automatic backups and no audit log. Pro takes daily backups kept for 14 days '
        'and keeps audit logs for 30 days. Document: "The Starter plan has no automatic backups." '
        '"The Pro plan takes a backup every day and keeps it for 14 days." "Logs are kept for 30 '
        'days on Pro and for 1 year on Enterprise." "The Starter plan has no audit log."',
        [
            _fact("Starter no backups", *_NO_BACKUPS),
            _fact("Starter no audit log", *_NO_AUDIT_LOG),
            _fact("Pro backups 14 days", *_span("14", _DAYS, "fourteen"), r"\b(two|2)[\s-]+weeks?\b"),
            _fact("Pro audit log 30 days", *_span("30", _DAYS, "thirty")),
        ],
    ),
    _query(
        "A48", MODERATE, PLANS,
        "A Starter customer stores 30 GB this month and stays within their bandwidth. Walk me "
        "through how their bill for the month is made up.",
        'The $12 plan price plus storage overage: Starter includes 10 GB, so 20 GB is over at $0.08 '
        'per GB = $1.60, billed at the end of the billing cycle; $13.60 before any tax. Document: '
        '"The Starter plan costs $12 per month." "It includes 2 projects, 10 GB of storage, 100 GB '
        'of monthly bandwidth and community support only." "Storage above the plan limit costs '
        '$0.08 per GB per month." "Overage is billed at the end of each billing cycle."',
        [
            _fact("Starter $12", *_usd("12")),
            _fact("10 GB included", *_span("10", _GB)),
            _fact("$0.08 per GB", *_STORAGE_RATE),
        ],
        extra=[
            _fact("$1.60 overage", *_usd("1.60")),
            _fact("$13.60 total", *_usd("13.60")),
            _fact("billed at the end of the cycle", *_END_OF_CYCLE),
        ],
    ),
    _query(
        "A49", MODERATE, PLANS,
        "Our Pro account is heading towards 500 GB of storage. Compare that with what Pro and "
        "Enterprise include, and explain what we'd pay in storage overage each month if we stay "
        "on Pro.",
        'Pro includes 200 GB, Enterprise 5 TB. On Pro, 300 GB would be over at $0.08 per GB per '
        'month = $24 a month. Document: "It includes 15 projects, 200 GB of storage, 2 TB of monthly '
        'bandwidth, email support and automatic daily backups kept for 14 days." "It includes '
        'unlimited projects, 5 TB of storage, 20 TB of monthly bandwidth, a dedicated support '
        'engineer, single sign-on and backups kept for 90 days." "Storage above the plan limit costs '
        '$0.08 per GB per month."',
        [
            _fact("Pro 200 GB", *_span("200", _GB)),
            _fact("Enterprise 5 TB", *_span("5", _TB, "five")),
            _fact("$0.08 per GB", *_STORAGE_RATE),
        ],
        extra=[_fact("$24 a month", *_usd("24"))],
    ),
    _query(
        "A50", MODERATE, SLA,
        "Our SaaS customers expect very high availability. Compare Pro and Enterprise on the uptime "
        "they commit to and the largest service credit each can pay out.",
        'Pro commits to 99.9% and its largest credit is 25% (below 99.0%). Enterprise commits to '
        '99.99% and its largest credit is 50% (below 99.0%; also the overall cap). Document: "Acme '
        'Cloud commits to 99.9% monthly uptime on the Pro plan and 99.99% on the Enterprise plan." '
        '"On the Pro plan, uptime between 99.0% and 99.9% earns a 10% credit, and uptime below '
        '99.0% earns a 25% credit." "On the Enterprise plan, uptime between 99.9% and 99.99% earns '
        'a 10% credit, uptime between 99.0% and 99.9% earns a 30% credit, and uptime below 99.0% '
        'earns a 50% credit."',
        [
            _fact("Pro 99.9%", r"(?<![\d.])99\.9(?!\d)"),
            _fact("Enterprise 99.99%", r"(?<![\d.])99\.99(?!\d)"),
            _fact("Pro max 25%", percent("25")),
            _fact("Enterprise max 50%", percent("50")),
        ],
    ),
    _query(
        "A51", MODERATE, _sources(LIMITS, SECURITY),
        "We rotate API keys a lot on the Pro plan. How many keys can we have at once, and for how "
        "long will a record of each key's creation be kept?",
        'Pro allows up to 25 API keys. API key creation is written to the audit log, which Pro keeps '
        'for 30 days. Document: "An account can create up to 5 keys on Starter, 25 keys on Pro and '
        'an unlimited number on Enterprise." "Every login, deployment, permission change and API '
        'key creation is written to an audit log." "Logs are kept for 30 days on Pro and for 1 year '
        'on Enterprise."',
        [
            _fact("25 keys", *_count("25", "twenty five")),
            _fact("audit log kept 30 days", *_span("30", _DAYS, "thirty")),
        ],
        extra=[_fact("recorded in the audit log", r"\baudit\b")],
    ),
    _query(
        "A52", MODERATE, LIMITS,
        "My Starter app sends short spikes of about 70 requests per minute that last a few seconds. "
        "Explain whether the burst allowance covers that and what limits the burst.",
        'Yes: a key may exceed its per-minute limit by 20% (60 x 1.2 = 72 requests per minute) for '
        'up to 10 seconds, so short spikes of 70 per minute are covered; the allowance refills after '
        '60 seconds below the limit. Document: "The Starter plan allows 60 requests per minute and '
        '10,000 requests per day." "Each key may briefly exceed its per-minute limit by 20% for up '
        'to 10 seconds." "The burst allowance refills after 60 seconds of traffic below the limit."',
        [
            _fact("20% burst", percent("20")),
            _fact("up to 10 seconds", *_span("10", r"(seconds?|secs?|s)\b", "ten")),
        ],
        extra=[
            _fact("72 per minute ceiling", number("72")),
            _fact("Starter 60 per minute", number("60")),
        ],
    ),
    _query(
        "A53", MODERATE, LIMITS,
        "Explain when a Starter customer has to use the multipart upload endpoint, what part sizes "
        "it uses, and how many parts a 400 MB file would need at the smallest part size.",
        'Single uploads on Starter are at most 100 MB, so larger files must use multipart, which '
        'splits files into parts of 8 MB to 64 MB; at 8 MB a 400 MB file needs 400 / 8 = 50 parts. '
        'Document: "A single upload request may be at most 100 MB on Starter, 2 GB on Pro and 50 GB '
        'on Enterprise." "Larger files must use the multipart upload endpoint, which splits a file '
        'into parts of 8 MB to 64 MB."',
        [
            _fact("Starter single upload 100 MB", *_span("100", _MB)),
            _fact(
                "8 MB minimum",
                *_span("8", _MB, "eight"),
                r"(?<![\d.])8\s*(-|to|and)\s*64\s*(MB|megabytes?)\b",
            ),
            _fact("64 MB maximum", *_span("64", _MB, "sixty four")),
        ],
        extra=[_fact("50 parts", *_count("50", "fifty"))],
    ),
    _query(
        "A54", MODERATE, _sources(PLANS, SLA),
        "What does a Starter customer give up compared with Pro when it comes to uptime commitment "
        "and support?",
        'Starter has no uptime commitment and only community support (no guaranteed response time). '
        'Pro has a 99.9% monthly uptime commitment and email support with a first response within 8 '
        'business hours. Document: "The Starter plan has no uptime commitment." "Acme Cloud commits '
        'to 99.9% monthly uptime on the Pro plan and 99.99% on the Enterprise plan." "Starter '
        'customers use the community forum; there is no guaranteed response time." "Pro customers '
        'get email support on business days, with a first response within 8 business hours."',
        [
            _fact("Starter no uptime commitment", *_STARTER_NO_SLA),
            _fact("Pro 99.9%", r"(?<![\d.])99\.9(?!\d)"),
            _fact("Starter community support", *_COMMUNITY),
            _fact("Pro 8 business hours", *_BUSINESS_HOURS_8),
        ],
    ),
    _query(
        "A55", MODERATE, _sources(SECURITY, LIMITS),
        "On Enterprise, which account activities get recorded in the audit log, and how far back "
        "could we look to find out who created a particular API key?",
        'Every login, deployment, permission change and API key creation is logged; Enterprise keeps '
        'the log for 1 year. Document: "Every login, deployment, permission change and API key '
        'creation is written to an audit log." "Logs are kept for 30 days on Pro and for 1 year on '
        'Enterprise."',
        [
            _fact("logins", r"\blog[\s-]?ins?\b", r"\bsign[\s-]?ins?\b"),
            _fact("permission changes", r"\bpermission"),
            _fact("1 year on Enterprise", *_ONE_YEAR),
        ],
        extra=[_fact("deployments", r"\bdeploy")],
    ),
    _query(
        "A56", MODERATE, _sources(PLANS, BILLING),
        "I'm a customer in India. Explain why my Pro invoice is higher than the $49 list price, and "
        "what I can add to my account so the invoice shows my tax registration.",
        'Prices exclude tax and customers in India are charged 18% GST on top; a valid GST number '
        'can be added to the account so that it appears on invoices. Document: "Prices exclude '
        'tax." "Customers in India are charged 18% GST." "A valid GST number can be added to the '
        'account so that it appears on invoices."',
        [
            _fact("prices exclude tax", *_EXCLUDES_TAX),
            _fact("18% GST", percent("18")),
            _fact("add a GST number", *_GST_NUMBER),
        ],
        extra=[_fact("$57.82 total", *_usd("57.82"))],
    ),
    _query(
        "A57", MODERATE, _sources(SLA, SECURITY),
        "Compare Pro and Enterprise on uptime commitment and on how often backups are taken, and "
        "say which suits a business that cannot afford to lose more than a few hours of data.",
        'Pro: 99.9% uptime, one backup a day. Enterprise: 99.99% uptime, a backup every 6 hours. '
        'Enterprise is the better choice for limiting data loss to a few hours. Document: "Acme Cloud commits to 99.9% '
        'monthly uptime on the Pro plan and 99.99% on the Enterprise plan." "The Pro plan takes a '
        'backup every day and keeps it for 14 days." "The Enterprise plan takes a backup every 6 '
        'hours and keeps it for 90 days."',
        [
            _fact("Pro 99.9%", r"(?<![\d.])99\.9(?!\d)"),
            _fact("Enterprise 99.99%", r"(?<![\d.])99\.99(?!\d)"),
            _fact("Enterprise every 6 hours", *_EVERY_6_HOURS),
            _fact("recommends Enterprise", *_recommends("enterprise")),
        ],
        extra=[_fact("Pro daily", *_DAILY)],
        forbidden=[_recommends_other("starter", "pro")],
    ),
    _query(
        "A58", MODERATE, LIMITS,
        "Could a single Pro API key sustain a steady 400 requests per minute around the clock? "
        "Explain using the daily limits, and compare with Enterprise.",
        'No: 400 x 60 x 24 = 576,000 requests a day, above the Pro limit of 250,000 per day per key '
        '(the 400 per minute itself is within the 600 per minute limit). Enterprise has no daily '
        'cap. Document: "The Pro plan allows 600 requests per minute and 250,000 requests per day." '
        '"The Enterprise plan allows 6,000 requests per minute with no daily cap." "Limits apply '
        'per API key, not per account."',
        [
            _fact("says no", *_SAYS_NO, r"\bexceed", r"\b(over|above)\s+the\b"),
            _fact("Pro 250,000 per day", number("250000"), r"(?<![\d.])250\s?k\b", r"\b(a\s+)?quarter[\s-]+(of\s+a\s+)?million\b"),
            _fact("Enterprise no daily cap", *_NO_DAILY_CAP),
        ],
        extra=[_fact("576,000 per day", number("576000"), r"(?<![\d.])576\s?k\b")],
        forbidden=[_fact("answers yes", _OPENS_WITH_YES)],
    ),
    _query(
        "A59", MODERATE, _sources(SLA, BILLING),
        "Is there any period each week when Acme Cloud downtime doesn't count against the SLA, and "
        "how would a credit for a bad month reach me if I'm on monthly billing?",
        'Yes: scheduled maintenance on Sundays between 02:00 and 04:00 UTC is excluded from uptime. '
        'A credit is claimed against the next invoice (never as cash). Document: "Uptime is measured '
        'per calendar month and excludes scheduled maintenance, which is announced at least 72 hours '
        'in advance and takes place on Sundays between 02:00 and 04:00 UTC." "If uptime falls below '
        'the commitment, the customer can claim a service credit against the next invoice."',
        [
            _fact("Sundays", r"\bsundays?\b"),
            _fact("02:00-04:00 UTC", *_time(2, 0)),
            _fact("credit against the next invoice", *_NEXT_INVOICE),
        ],
        extra=[_fact("never cash", r"\bcash\b")],
    ),
    _query(
        "A60", MODERATE, _sources(PLANS, LIMITS),
        "I need to send single uploads of about 1.5 GB and run more than two projects. Explain "
        "which is the cheapest Acme Cloud plan that does both and what it costs.",
        'Starter allows 2 projects and 100 MB uploads, so it fails both. Pro allows 15 projects and '
        'single uploads up to 2 GB, at $49 per month, so Pro is the cheapest that fits. Document: '
        '"It includes 15 projects, 200 GB of storage, 2 TB of monthly bandwidth, email support and '
        'automatic daily backups kept for 14 days." "A single upload request may be at most 100 MB '
        'on Starter, 2 GB on Pro and 50 GB on Enterprise." "The Pro plan costs $49 per month."',
        [
            _fact("Pro 2 GB uploads", *_span("2", _GB, "two")),
            _fact("Pro $49", *_usd("49")),
            _fact("recommends Pro", *_recommends("pro")),
        ],
        extra=[
            _fact("Pro 15 projects", *_span("15", r"projects?\b", "fifteen")),
            _fact("Starter 100 MB uploads", *_span("100", _MB)),
        ],
        forbidden=[_recommends_other("starter", "enterprise")],
    ),
]


SIMPLE_QUERIES: List[CompetitiveQuery] = _SIMPLE_GENERAL + _SIMPLE_DOCUMENT
MODERATE_QUERIES: List[CompetitiveQuery] = _MODERATE_DOCUMENT + _MODERATE_GENERAL
ANALYTICAL_QUERIES: List[CompetitiveQuery] = _ANALYTICAL
V3_QUERIES: List[CompetitiveQuery] = SIMPLE_QUERIES + MODERATE_QUERIES + ANALYTICAL_QUERIES
