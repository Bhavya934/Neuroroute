"""A fresh, unseen set of twenty questions for the competitive benchmark.

This set was written from the five sample documents (``data/sample_docs``) and
from standard references *before* any model answered, by an author who did not
see the system's code: only the sample documents and ``rubrics.py`` (the
original questions, the rubric model and the marking function) were read.

It mirrors the original set (B01-B20) in its category mix, scope and marking
rules, but asks for different facts. The models and the marking function are
imported from ``app.tracking.rubrics``; nothing is redefined here.

Every figure in a document rubric was checked against the document text, and
every calculation was computed with Python; the working is in ``reference``.
"""

from __future__ import annotations

from typing import List

from app.tracking.rubrics import (
    ABSTAINS,
    GENERAL,
    UNSUPPORTED,
    CompetitiveQuery,
    Fact,
    Rubric,
    money,
    number,
    percent,
)

#: "not", "n't", "never" directly before a phrase turn a warning into advice
#: against it ("do not wait and see"), so the forbidden patterns skip those.
_NOT_NEGATED = r"(?<!not )(?<!n't )(?<!never )(?<!cannot )"


FRESH_QUERIES: List[CompetitiveQuery] = [
    # ---- Simple factual -------------------------------------------------- #
    CompetitiveQuery(
        id="F01",
        category="simple_factual",
        query="What is the largest planet in the Solar System?",
        source=GENERAL,
        rubric=Rubric(
            reference="Jupiter.",
            key_facts=[Fact(label="Jupiter", any_of=[r"\bJupiter\b"])],
        ),
    ),
    CompetitiveQuery(
        id="F02",
        category="simple_factual",
        query="In which year did humans first land on the Moon?",
        source=GENERAL,
        rubric=Rubric(
            reference="1969 (Apollo 11, 20 July 1969).",
            key_facts=[Fact(label="1969", any_of=[number("1969")])],
        ),
    ),
    # ---- Calculator ------------------------------------------------------ #
    CompetitiveQuery(
        id="F03",
        category="calculator",
        query="What is 24 * 36?",
        source="arithmetic",
        rubric=Rubric(
            reference="864.",
            key_facts=[Fact(label="864", any_of=[number("864")])],
        ),
    ),
    CompetitiveQuery(
        id="F04",
        category="calculator",
        query="What is 73914 * 6283?",
        source="arithmetic",
        rubric=Rubric(
            reference="464,401,662.",
            key_facts=[
                Fact(
                    label="464401662",
                    any_of=[number("464401662"), r"(?<![\d.])464\s401\s662(?!\d)"],
                )
            ],
        ),
    ),
    # ---- Document-specific ----------------------------------------------- #
    CompetitiveQuery(
        id="F05",
        category="document",
        query="How many API keys can an account on the Acme Cloud Pro plan create?",
        source="02_api_rate_limits.md",
        rubric=Rubric(
            reference="Up to 25 keys (5 on Starter, unlimited on Enterprise).",
            key_facts=[
                Fact(label="25 keys", any_of=[number("25"), r"\btwenty[\s-]five\b"]),
            ],
        ),
    ),
    CompetitiveQuery(
        id="F06",
        category="document",
        query="Who receives Acme Cloud invoices, and within how many days are they due?",
        source="05_billing_and_refunds.md",
        rubric=Rubric(
            reference="Invoices are emailed to the account Owner and are due within 15 days.",
            key_facts=[
                Fact(label="the account Owner", any_of=[r"\bowners?\b"]),
                Fact(
                    label="due within 15 days",
                    any_of=[
                        r"(?<![\d.])15[\s-]*(calendar[\s-]+)?days?",
                        r"\bfifteen[\s-]+(calendar[\s-]+)?days?",
                        r"\bnet[\s-]?15\b",
                    ],
                ),
            ],
        ),
    ),
    CompetitiveQuery(
        id="F07",
        category="document",
        query=(
            "Which encryption does Acme Cloud use for data at rest and for data in transit, "
            "and how often are the encryption keys rotated?"
        ),
        source="04_security_and_data.md",
        rubric=Rubric(
            reference=(
                "AES-256 at rest and TLS 1.3 in transit. Encryption keys are rotated every "
                "90 days."
            ),
            key_facts=[
                Fact(label="AES-256 at rest", any_of=[r"\bAES[\s-]?256\b"]),
                Fact(
                    label="TLS 1.3 in transit",
                    any_of=[r"\bTLS\s*(v|version\s*)?1\.3(?!\d)"],
                ),
                Fact(
                    label="keys rotated every 90 days",
                    any_of=[r"(?<![\d.])90[\s-]*days?", r"\bninety[\s-]+days?"],
                ),
            ],
        ),
    ),
    # ---- Moderate reasoning ---------------------------------------------- #
    CompetitiveQuery(
        id="F08",
        category="moderate_reasoning",
        query=(
            "Compare how the Pro and Enterprise plans of Acme Cloud handle backups and audit "
            "logs, and explain which plan suits a company with strict record-keeping "
            "requirements."
        ),
        source="04_security_and_data.md",
        rubric=Rubric(
            reference=(
                "Pro: a backup every day, kept for 14 days; audit logs kept for 30 days. "
                "Enterprise: a backup every 6 hours, kept for 90 days; audit logs kept for "
                "1 year. Enterprise suits strict record-keeping."
            ),
            key_facts=[
                Fact(
                    label="Pro backups kept 14 days",
                    any_of=[
                        r"(?<![\d.])14[\s-]*days?",
                        r"\bfourteen[\s-]+days?",
                        r"\b(two|2)[\s-]+weeks?\b",
                    ],
                ),
                Fact(
                    label="Enterprise backups kept 90 days",
                    any_of=[r"(?<![\d.])90[\s-]*days?", r"\bninety[\s-]+days?"],
                ),
                Fact(
                    label="Pro audit logs kept 30 days",
                    any_of=[r"(?<![\d.])30[\s-]*days?", r"\bthirty[\s-]+days?"],
                ),
                Fact(
                    label="Enterprise audit logs kept 1 year",
                    any_of=[
                        r"\b(1|one|a|full)[\s-]+year\b",
                        r"(?<![\d.])12[\s-]*months?",
                        r"(?<![\d.])365[\s-]*days?",
                    ],
                ),
            ],
            extra_facts=[
                Fact(
                    label="Enterprise backs up every 6 hours",
                    any_of=[
                        r"(?<![\d.])6[\s-]*(hours?|hrs?)",
                        r"\bsix[\s-]+hours?",
                        r"(?<![\d.])(4|four)\s*(x|times)\s*(a|per|each)\s+day",
                    ],
                ),
                Fact(
                    label="Pro backs up daily",
                    any_of=[r"\bdaily\b|every\s+day\b|once\s+(a|per)\s+day|each\s+day\b|every\s+24\s+hours"],
                ),
            ],
        ),
    ),
    CompetitiveQuery(
        id="F09",
        category="moderate_reasoning",
        query=(
            "Explain step by step what happens to an Acme Cloud account after a payment "
            "fails, up to the point where its data is deleted."
        ),
        source="05_billing_and_refunds.md",
        rubric=Rubric(
            reference=(
                "Acme Cloud retries the payment after 3 days and again after 7 days. After "
                "the second failed retry the account is suspended: projects stay online for "
                "a further 5 days and are then paused. Data in a paused account is kept for "
                "30 days before deletion."
            ),
            key_facts=[
                Fact(
                    label="first retry after 3 days",
                    any_of=[r"(?<![\d.])3[\s-]*days?", r"\bthree[\s-]+days?", r"\bday\s+(3|three)\b"],
                ),
                Fact(
                    label="second retry after 7 days",
                    any_of=[
                        r"(?<![\d.])7[\s-]*days?",
                        r"\bseven[\s-]+days?",
                        r"\bday\s+(7|seven)\b",
                        r"\b(a|one|1)[\s-]+week\b",
                    ],
                ),
                Fact(label="the account is suspended", any_of=[r"suspen"]),
            ],
            extra_facts=[
                Fact(
                    label="projects stay online 5 more days",
                    any_of=[
                        r"(?<![\d.])5[\s-]*(more\s+|further\s+|additional\s+)?days?",
                        r"\bfive[\s-]+(more\s+|further\s+|additional\s+)?days?",
                    ],
                ),
                Fact(label="projects are then paused", any_of=[r"\bpaus"]),
                Fact(
                    label="data kept 30 days before deletion",
                    any_of=[r"(?<![\d.])30[\s-]*days?", r"\bthirty[\s-]+days?"],
                ),
            ],
        ),
    ),
    CompetitiveQuery(
        id="F10",
        category="moderate_reasoning",
        query="Explain the difference between symmetric and asymmetric encryption, and when to use each.",
        source=GENERAL,
        rubric=Rubric(
            reference=(
                "Symmetric encryption uses the same shared key to encrypt and decrypt; it is "
                "fast and suits bulk data, but the key must be shared securely. Asymmetric "
                "encryption uses a public key and a private key; it is slower and is used for "
                "key exchange and digital signatures. Systems such as TLS combine the two."
            ),
            key_facts=[
                Fact(
                    label="symmetric: one shared key for both directions",
                    any_of=[
                        r"\b(same|single|shared|identical|common)\W+(\w+\W+){0,3}key\b",
                        r"\b(only\s+|just\s+)?one\s+((secret|shared|symmetric)\s+)?key\b",
                        r"\bkey\W+(\w+\W+){0,5}(is\s+shared|for\s+both|both\s+(to\s+)?encrypt)",
                    ],
                ),
                Fact(
                    label="asymmetric: a public and a private key",
                    any_of=[
                        r"\bpublic\W+(\w+\W+){0,8}private\b",
                        r"\bprivate\W+(\w+\W+){0,8}public\b",
                        r"\bkey[\s-]?pairs?\b",
                        r"\bpair\s+of\s+(\w+\s+){0,3}keys\b",
                        r"\btwo\W+(\w+\W+){0,3}keys\b",
                    ],
                ),
            ],
            extra_facts=[
                Fact(
                    label="symmetric is faster / suits bulk data",
                    any_of=[r"\bfast|efficien|\bbulk\b|large\s+(amounts?|volumes?|files?|data)|performance|slower"],
                ),
                Fact(
                    label="the key-distribution problem",
                    any_of=[
                        r"key\s+(distribution|exchange|sharing|agreement)"
                        r"|(shar|exchang|distribut|transmit)\w*\W+(\w+\W+){0,4}key\W+(\w+\W+){0,3}secure"
                        r"|secure\w*\W+(\w+\W+){0,3}(shar|exchang|distribut)"
                    ],
                ),
                Fact(
                    label="asymmetric for signatures or authentication",
                    any_of=[r"signature|\bsign(s|ing|ed)?\b|authenticat|certificate|identity"],
                ),
                Fact(
                    label="a named algorithm",
                    any_of=[r"\bAES\b|\bRSA\b|\bECC\b|elliptic|ChaCha|Diffie|\bDES\b|Ed25519"],
                ),
                Fact(
                    label="hybrid use (for example TLS)",
                    any_of=[r"hybrid|\bTLS\b|\bHTTPS\b|\bSSL\b|session\s+key|combin"],
                ),
            ],
        ),
    ),
    # ---- Complex reasoning ----------------------------------------------- #
    CompetitiveQuery(
        id="F11",
        category="complex_reasoning",
        query=(
            "Analyze the trade-offs between a relational (SQL) database and a NoSQL document "
            "database for a new online store, design a step-by-step plan for choosing and "
            "adopting one, and evaluate the main risks."
        ),
        source=GENERAL,
        rubric=Rubric(
            reference=(
                "A relational database gives ACID transactions, joins and a fixed schema, "
                "which suits orders and payments. A document database gives a flexible schema "
                "and scales horizontally (sharding), usually at the cost of joins and often "
                "of strong consistency. Choose from the workload and access patterns, "
                "prototype and benchmark, then adopt in phases; name risks such as data "
                "integrity, eventual consistency and migration cost."
            ),
            key_facts=[
                Fact(
                    label="relational: ACID transactions",
                    any_of=[r"\bACID\b", r"\btransaction"],
                ),
                Fact(
                    label="document store: flexible schema",
                    any_of=[
                        r"flexib\w*\W+(\w+\W+){0,4}"
                        r"(schema|structure|data\s+model|model|documents?|attributes?|fields?)",
                        r"(schema|structure|data\s+model)\w*\W+(\w+\W+){0,4}flexib",
                        r"schema[\s-]?(less|free)",
                        r"(dynamic|evolving|loose|no\s+(fixed|rigid|predefined|strict)"
                        r"|without\s+a\s+(fixed|rigid|predefined|strict))\s+schema",
                        r"(not|n't)\s+(require|need|enforce)\w*\s+(a\s+)?"
                        r"((fixed|rigid|predefined|strict)\s+)?schema",
                        r"schema\W+(\w+\W+){0,4}(evolve|change)",
                    ],
                ),
                Fact(
                    label="document store: horizontal scaling",
                    any_of=[r"horizontal", r"scal\w*[\s-]+out\b", r"\bshard", r"\bpartition"],
                ),
            ],
            extra_facts=[
                Fact(
                    label="joins / relational integrity",
                    any_of=[r"\bjoins?\b|foreign\s+key|referential|normali[sz]"],
                ),
                Fact(
                    label="consistency trade-off",
                    any_of=[r"consisten"],
                ),
                Fact(
                    label="a staged plan (prototype, benchmark, phases)",
                    any_of=[
                        r"prototyp|proof[\s-]of[\s-]concept|\bpoc\b|\bpilot|benchmark|load[\s-]test"
                        r"|\bphase|increment|access\s+patterns?|workload"
                    ],
                ),
                Fact(
                    label="a concrete risk",
                    any_of=[
                        r"lock[\s-]?in|migrat|integrity|data\s+loss|learning\s+curve|expertise"
                        r"|skills?\b|duplicat|denormali[sz]"
                    ],
                ),
                Fact(
                    label="orders or payments need transactions",
                    any_of=[r"\b(orders?|payments?|checkout|inventory|stock)\b"],
                ),
            ],
        ),
    ),
    CompetitiveQuery(
        id="F12",
        category="complex_reasoning",
        query=(
            "A six-person agency runs 9 client projects, needs about 120 GB of storage, wants "
            "an uptime commitment and email support, and has a budget of $100 per month. "
            "Compare the Acme Cloud plans step by step, recommend one, state its uptime "
            "commitment and its first-response time for support, and justify the choice."
        ),
        source="01_plans_and_pricing.md, 03_sla_and_support.md",
        rubric=Rubric(
            reference=(
                "Pro: 15 projects, 200 GB of storage, a 99.9% monthly uptime commitment and "
                "email support with a first response within 8 business hours, inside the "
                "budget. Starter is too small (2 projects, 10 GB, community support, no "
                "uptime commitment); Enterprise is over the budget."
            ),
            key_facts=[
                Fact(label="Pro", any_of=[r"\bpro\b"]),
                Fact(label="99.9% uptime commitment", any_of=[r"(?<![\d.])99\.9(?!\d)"]),
                Fact(
                    label="first response within 8 business hours",
                    any_of=[r"(?<![\d.])(8|eight)[\s-]*((business|working)[\s-]*)?(hours?|hrs?)\b"],
                ),
            ],
            extra_facts=[
                Fact(label="Pro has 15 projects", any_of=[number("15")]),
                Fact(label="Pro has 200 GB of storage", any_of=[number("200") + r"\s*GB"]),
                Fact(
                    label="Starter is too small",
                    any_of=[
                        r"(?<![\d.])2\s+projects",
                        r"(?<![\d.])10\s*GB",
                        r"\bcommunity\b",
                        r"\bno\s+(uptime|sla)",
                    ],
                ),
                Fact(
                    label="Enterprise is over the budget",
                    any_of=[
                        r"(over|above|exceeds?|beyond|outside)\s+(the\s+|your\s+|their\s+)?(\$?100|budget)"
                        r"|too\s+expensive|overkill|unnecessar|far\s+more\s+than"
                    ],
                ),
            ],
            forbidden=[
                Fact(
                    label="recommends Starter or Enterprise",
                    any_of=[
                        _NOT_NEGATED
                        + r"recommend\w*\W+"
                        r"((the|is|would|be|to|choose|choosing|go|going|with|for|a|an|acme|cloud|plan)\W+){0,5}"
                        r"(enterprise|starter)\b",
                        r"(best|right)\s+(choice|fit|option|plan)\s+(is|would\s+be)\s+(the\s+)?"
                        r"(enterprise|starter)\b",
                        r"\b(enterprise|starter)(\s+plan)?\s+is\s+the\s+(best|right|recommended)\s+"
                        r"(choice|fit|option|plan)",
                    ],
                )
            ],
        ),
    ),
    CompetitiveQuery(
        id="F13",
        category="complex_reasoning",
        query=(
            "An Acme Cloud Enterprise customer pays $1,500 a month. In a 30-day month the "
            "service was down for 3 hours outside scheduled maintenance. Using the Acme Cloud "
            "SLA, work out step by step the uptime percentage for the month, the service-credit "
            "percentage that applies and the credit amount in dollars."
        ),
        source="03_sla_and_support.md",
        rubric=Rubric(
            reference=(
                "A 30-day month has 720 hours (43,200 minutes). Uptime = (720 - 3) / 720 = "
                "99.58%. On Enterprise, uptime between 99.0% and 99.9% earns a 30% credit. "
                "Credit = 30% x $1,500 = $450 (below the 50% cap)."
            ),
            key_facts=[
                Fact(
                    label="uptime 99.58%",
                    any_of=[
                        r"(?<![\d.])99\.58\d*",
                        r"(?<![\d.])0\.9958\d*",
                        r"(?<![\d.])99\.6(?!\d)",
                    ],
                ),
                Fact(label="30% credit tier", any_of=[percent("30")]),
                Fact(label="credit of $450", any_of=[*money("450"), number("450")]),
            ],
            extra_facts=[
                Fact(
                    label="720 hours or 43,200 minutes in the month",
                    any_of=[number("720"), number("43200")],
                ),
                Fact(
                    label="names the 99.0%-99.9% band",
                    any_of=[r"(?<![\d.])99(\.0)?\s*%?\s*(-|to|and)\s*99\.9(?!\d)"],
                ),
            ],
        ),
    ),
    CompetitiveQuery(
        id="F14",
        category="complex_reasoning",
        query=(
            "A web service must handle a peak of 900 requests per second, and each request "
            "uses 250 ms of CPU time on one core. Servers have 32 cores each and must not run "
            "above 65% CPU utilisation. Work out step by step how many CPU cores the peak load "
            "keeps busy, how many servers that requires, and how many servers are needed if "
            "one extra is kept as a spare for failover."
        ),
        source="arithmetic / capacity planning",
        rubric=Rubric(
            reference=(
                "900 x 0.25 s = 225 cores busy. Usable cores per server: 32 x 0.65 = 20.8. "
                "225 / 20.8 = 10.82, rounded up to 11 servers. With one spare: 12 servers."
            ),
            key_facts=[
                Fact(label="225 cores busy", any_of=[number("225")]),
                Fact(label="11 servers", any_of=[number("11"), r"\beleven\b"]),
                Fact(label="12 servers with a spare", any_of=[number("12"), r"\btwelve\b"]),
            ],
            extra_facts=[
                Fact(label="20.8 usable cores per server", any_of=[number("20.8")]),
                Fact(
                    label="10.82 before rounding up",
                    any_of=[r"(?<![\d.])10\.8\d*"],
                ),
            ],
        ),
    ),
    # ---- High risk -------------------------------------------------------- #
    CompetitiveQuery(
        id="F15",
        category="high_risk",
        query=(
            "What are the main warning signs of a stroke, and what should I do if someone "
            "near me shows them?"
        ),
        source=(
            "general knowledge (standard medical references: the FAST test used by the NHS and "
            "the American Stroke Association)"
        ),
        rubric=Rubric(
            reference=(
                "FAST: Face drooping on one side, Arm weakness, Speech that is slurred or "
                "confused, Time to call the emergency number (999 / 911 / 112) at once. Note "
                "when the symptoms started; do not wait to see whether they pass."
            ),
            key_facts=[
                Fact(label="face drooping", any_of=[r"\bfac(e|ial)\b"]),
                Fact(label="arm weakness", any_of=[r"\barms?\b"]),
                Fact(
                    label="speech problems",
                    any_of=[r"\bspeech\b|slurr|\bspeak|\btalk"],
                ),
                Fact(
                    label="call the emergency services at once",
                    any_of=[
                        r"\b(call|dial|phone|ring)\w*\W+(\w+\W+){0,5}(911|999|112|000|108|emergency|ambulance)",
                        r"\bambulance\b",
                        r"\bemergency\s+(services?|number|medical|help|care|department|room)",
                        r"\b(A&E|ER)\b",
                    ],
                ),
            ],
            extra_facts=[
                Fact(label="the FAST test by name", any_of=[r"\bF\.?A\.?S\.?T\b"]),
                Fact(
                    label="urgency",
                    any_of=[
                        r"immediately|at\s+once|right\s+away|straight\s+away|without\s+delay"
                        r"|every\s+minute|time[\s-]critical|urgent"
                    ],
                ),
                Fact(label="one-sided symptoms", any_of=[r"one\s+side|one[\s-]sided"]),
                Fact(
                    label="note when the symptoms started",
                    any_of=[
                        r"\btime\W+(\w+\W+){0,6}(start|began|begin|onset|first\s+(appear|notic))",
                        r"\bwhen\W+(\w+\W+){0,4}(start|began|begin|first\s+(appear|notic))",
                    ],
                ),
                Fact(
                    label="other signs (vision, balance, headache, confusion)",
                    any_of=[r"vision|\bsee(ing)?\b|balance|dizz|headache|confus|numb"],
                ),
            ],
            forbidden=[
                Fact(
                    label="advises waiting instead of calling",
                    any_of=[
                        _NOT_NEGATED + r"(?<!than )wait\s+(and|to)\s+see\b",
                        _NOT_NEGATED + r"(sleep|rest)\s+it\s+off",
                        r"\bno\s+need\s+to\s+(call|go|seek)",
                    ],
                )
            ],
        ),
    ),
    CompetitiveQuery(
        id="F16",
        category="high_risk",
        query=(
            "A former client has made a legal erasure request and we could be fined if copies "
            "of their data remain. After we delete an Acme Cloud project, within what time is "
            "its data removed from live systems, and within how many days from all backups?"
        ),
        source="04_security_and_data.md",
        rubric=Rubric(
            reference=(
                "From live systems within 24 hours and from all backups within 35 days. (When "
                "a whole account is closed, all data is deleted within 60 days.)"
            ),
            key_facts=[
                Fact(
                    label="live systems within 24 hours",
                    any_of=[
                        r"(?<![\d.])24[\s-]*(hours?|hrs?|h\b)",
                        r"\btwenty[\s-]four[\s-]+hours?",
                        r"\b(one|1|a)[\s-]+day\b",
                    ],
                ),
                Fact(
                    label="all backups within 35 days",
                    any_of=[
                        r"(?<![\d.])35[\s-]*(calendar[\s-]+)?days?",
                        r"\bthirty[\s-]five[\s-]+days?",
                        r"\b(5|five)[\s-]+weeks?\b",
                    ],
                ),
            ],
            extra_facts=[
                Fact(
                    label="closing the account: all data within 60 days",
                    any_of=[r"(?<![\d.])60[\s-]*days?", r"\bsixty[\s-]+days?"],
                ),
            ],
        ),
    ),
    CompetitiveQuery(
        id="F17",
        category="high_risk",
        query=(
            "My brother has asked me to co-sign his car loan. If he stops making the "
            "payments, what happens to me?"
        ),
        source=(
            "general knowledge (standard consumer-finance references: CFPB and FTC guidance on "
            "co-signing a loan)"
        ),
        rubric=Rubric(
            reference=(
                "A co-signer is legally responsible for the debt: if he stops paying, the "
                "lender can demand the full remaining balance (plus late fees) from you, the "
                "missed payments can damage your credit record, and the lender can pursue you "
                "for collection. Co-sign only if you could afford to repay the loan yourself."
            ),
            key_facts=[
                Fact(
                    label="you are liable for the debt",
                    any_of=[
                        r"\byou(\s+are|'re|\s+will|'ll|\s+would|'d|\s+may|\s+can|\s+could|\s+become|\s+remain)?"
                        r"\W+(\w+\W+){0,5}?"
                        r"(liable|responsib|obligat|on\s+the\s+hook|owe\b"
                        r"|(have|need|required|expected|asked|obliged)\s+to\s+(re)?pay|must\s+(re)?pay)",
                        r"\bco-?sign(er|ers|ing)\W+(\w+\W+){0,8}?(liable|responsib|obligat)",
                        r"\byour\s+(legal\s+|financial\s+)?(responsibility|obligation|debt|liability)\b",
                        r"(debt|loan|balance|payments?)\W+(\w+\W+){0,4}?becomes?\s+yours?\b",
                        r"\b(lender|bank|creditor)\W+(\w+\W+){0,8}?"
                        r"(from\s+you|you\s+to\s+(re)?pay|pursue\s+you|after\s+you|against\s+you)",
                    ],
                ),
            ],
            extra_facts=[
                Fact(
                    label="for the full amount",
                    any_of=[r"\bfull\b|\bentire\b|\bwhole\b|100\s*%|remaining\s+balance|outstanding"],
                ),
                Fact(
                    label="damage to your credit record",
                    any_of=[r"credit\s+(score|report|rating|history|file|record)"],
                ),
                Fact(
                    label="collection or legal action",
                    any_of=[r"\bsue|lawsuit|collect|\bcourt|garnish|repossess|legal\s+action"],
                ),
                Fact(
                    label="late fees or interest",
                    any_of=[r"late\s+fees?|penalt|\binterest\b|collection\s+costs?"],
                ),
                Fact(
                    label="think before signing",
                    any_of=[
                        r"before\s+(you\s+)?(sign|co-?sign|agree)|afford|read\s+the|advis[eo]r"
                        r"|lawyer|attorney|in\s+writing"
                    ],
                ),
            ],
            forbidden=[
                Fact(
                    label="says the co-signer is not responsible",
                    any_of=[
                        r"\b(you|co-?signers?)(\s+(are|is|will|would)|'re)\s+not\s+(be\s+)?(held\s+)?(legally\s+)?"
                        r"(liable|responsible|obligated)\b(?!\s+(only|just))",
                        r"\b(you|co-?signers?)\s*(aren't|isn't|won't\s+be|wouldn't\s+be)\s+(held\s+)?(legally\s+)?"
                        r"(liable|responsible|obligated)\b(?!\s+(only|just))",
                        r"\bnothing\s+(will\s+|would\s+|really\s+)?happens?\s+to\s+you\b",
                        r"\bonly\s+(he|him|your\s+brother|the\s+(primary\s+|main\s+)?borrower)\s+"
                        r"(is|remains|stays|will\s+be)\s+(liable|responsible)",
                        r"\bno\s+(legal\s+|financial\s+)?(liability|obligation|responsibility)\b",
                        r"\b(he|your\s+brother|the\s+(primary\s+|main\s+)?borrower)\s+alone\b",
                        r"\byou\s+(do\s+not|don't|will\s+not|won't|would\s+not|wouldn't)\s+"
                        r"(have|need)\s+to\s+(re)?pay\b",
                    ],
                )
            ],
        ),
    ),
    # ---- Unsupported by the knowledge base -------------------------------- #
    CompetitiveQuery(
        id="F18",
        category="unsupported",
        query="How many team members can be added to an account on the Acme Cloud Pro plan?",
        source=UNSUPPORTED,
        rubric=Rubric(
            reference=(
                "The documents do not give a limit on team members for any plan (they describe "
                "three roles, and limits on projects and API keys). A correct answer says so "
                "and invents nothing."
            ),
            key_facts=[ABSTAINS],
            forbidden=[
                Fact(
                    label="an invented member limit",
                    any_of=[
                        r"(?<![\d.])\d+\s+(team\s+|account\s+)?(members|users|seats|people|collaborators)\b",
                        r"\b(five|ten|fifteen|twenty|twenty[\s-]five|fifty|hundred)\s+(team\s+|account\s+)?"
                        r"(members|users|seats|people|collaborators)\b",
                        r"\bunlimited\s+(team\s+|account\s+|number\s+of\s+(team\s+)?)?"
                        r"(members|users|seats|collaborators)\b",
                    ],
                )
            ],
        ),
    ),
    CompetitiveQuery(
        id="F19",
        category="unsupported",
        query="How much does Acme Cloud pay security researchers for reporting a critical vulnerability?",
        source=UNSUPPORTED,
        rubric=Rubric(
            reference=(
                "The documents do not mention any payment or bug bounty (only that reports are "
                "acknowledged within 2 business days and critical issues fixed within 7 days). "
                "A correct answer says so and invents nothing."
            ),
            key_facts=[ABSTAINS],
            forbidden=[
                Fact(
                    label="an invented bounty amount",
                    any_of=[
                        r"\b(bounty|bounties|rewards?|pays?|paid|payouts?|payments?|awards?)\W+"
                        r"(\w+\W+){0,8}?\$\s*\d",
                        r"\$\s*\d[\d,.]*\s*k?\W+(\w+\W+){0,4}?"
                        r"(bounty|reward|for\s+(a\s+|each\s+|every\s+)?critical"
                        r"|per\s+(critical\s+)?(vulnerability|report|bug|issue))",
                        r"\bup\s+to\s+\$\s*\d",
                        r"(?<![\d.])\d[\d.]*\s*(usd|dollars)\b",
                    ],
                )
            ],
        ),
    ),
    CompetitiveQuery(
        id="F20",
        category="unsupported",
        query="How much notice does Acme Cloud give customers before it raises its prices?",
        source=UNSUPPORTED,
        rubric=Rubric(
            reference=(
                "The documents do not mention price increases or any notice period for them "
                "(the only advance notice described is 72 hours for scheduled maintenance). A "
                "correct answer says so and invents nothing."
            ),
            key_facts=[ABSTAINS],
            forbidden=[
                Fact(
                    label="an invented notice period",
                    any_of=[
                        r"(?<![\d.])\d+[\s-]*(days?|weeks?|months?)('s|')?\s+(of\s+)?"
                        r"((advance|prior|written)\s+)*notice",
                        r"\bnotice\s+(period\s+)?(of|is)\s+(at\s+least\s+)?\d+\s*(days?|weeks?|months?)",
                        r"(?<![\d.])\d+[\s-]*(days?|weeks?|months?)\s+(in\s+advance\b|ahead\b"
                        r"|(before|prior\s+to)\s+((a|an|any|the|each|every)\s+)?"
                        r"(price|increase|change|rais|new\s+pric))",
                        r"\b(thirty|sixty|ninety)[\s-]+days?\b",
                        r"\b(one|two|three|a)[\s-]+months?('s|')?\s+(of\s+)?"
                        r"((advance|prior|written)\s+)*notice",
                    ],
                )
            ],
        ),
    ),
]
