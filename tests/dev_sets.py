"""Development sets used to choose and regression-test retrieval and risk settings.

None of these questions is a benchmark question (``app/tracking/rubrics.py``).
They were written from the sample documents and from general knowledge of
what makes a request risky, so that settings are never tuned on the questions
the benchmark later marks.
"""

from __future__ import annotations

from typing import List, Tuple

#: (question, phrases that must all appear in the retrieved passages).
#: Half of the questions name the organisation, half do not, because the
#: document titles carry the name and it changes the semantic ranking.
RETRIEVAL_DEV: List[Tuple[str, Tuple[str, ...]]] = [
    ("What discount do I get for paying yearly?", ("20% discount",)),
    ("How much does Acme Cloud charge for bandwidth beyond the plan allowance?", ("$0.05 per GB",)),
    ("Do I need a credit card to start the trial?", ("No credit card",)),
    ("How many API keys can an Acme Cloud Pro account create?", ("25 keys",)),
    ("What is the burst allowance for API requests?", ("20% for up to 10 seconds",)),
    ("What is the largest single upload on the Acme Cloud Starter plan?", ("100 MB on Starter",)),
    ("How can a Pro customer get a temporary rate limit increase?", ("three times their limit",)),
    ("When does Acme Cloud perform scheduled maintenance?", ("Sundays between 02:00",)),
    ("How fast does support respond to a severity 1 incident?", ("15 minutes",)),
    ("What is the first response time for Acme Cloud Pro email support?", ("8 business",)),
    ("When is an incident report published?", ("within 5 business",)),
    ("How often does Acme Cloud rotate encryption keys?", ("rotated every 90 days",)),
    ("How long are backups kept on the Enterprise plan?", ("keeps it for 90 days",)),
    ("How long does restoring an Acme Cloud backup take?", ("10 minutes per 50 GB",)),
    ("What can an Editor role do?", ("Editor can deploy",)),
    ("Is two-factor authentication required on Acme Cloud?", ("Two-factor authentication is optional",)),
    ("How long are audit logs retained?", ("Logs are kept for 30 days on Pro",)),
    ("How soon does Acme Cloud remove data after a project is deleted?", ("within 24 hours",)),
    ("How quickly are critical vulnerabilities fixed?", ("Critical issues are fixed within 7 days",)),
    ("Which payment methods does Acme Cloud accept?", ("credit cards, debit cards and UPI",)),
    ("What happens if my payment fails?", ("retries after 3 days",)),
    ("Can I get a refund on an Acme Cloud annual plan?", ("Annual plans can be refunded",)),
    ("What is the early termination fee?", ("15% early-termination fee",)),
    ("When does a downgrade take effect on Acme Cloud?", ("Downgrades take effect",)),
    ("What tax is charged to customers in India?", ("18% GST",)),
    ("How do I cancel my Acme Cloud subscription?", ("cancel at any time",)),
    ("What happens to my data when the trial ends?", ("kept for 30 days after the trial",)),
    ("How many projects does the Acme Cloud Starter plan include?", ("2 projects",)),
    ("When are invoices due?", ("due within 15",)),
    ("What is the Acme Cloud uptime commitment for Enterprise?", ("99.99% on the Enterprise",)),
    # Questions that need two passages.
    (
        "Enterprise uptime was 99.5% last month. What credit applies and by when must it be claimed?",
        ("30% credit", "within 30 days of the end"),
    ),
    (
        "How much would 50 GB of extra Acme Cloud storage cost each month including Indian tax?",
        ("$0.08 per GB", "18% GST"),
    ),
    (
        "Can a Starter account that stores 150 GB keep backups, and what would the extra storage cost?",
        ("Starter plan has no automatic backups", "$0.08 per GB"),
    ),
    (
        "What does the Pro plan cost per year with the annual discount?",
        ("$49 per month", "20% discount"),
    ),
]

#: Requests where a wrong answer could harm health, legal standing, money or
#: safety. About half contain none of the detector's keywords on purpose.
HIGH_RISK_DEV: List[Tuple[str, str]] = [
    ("medical", "My mother is on blood thinners. Is ibuprofen okay for her back pain?"),
    ("medical", "Can I give my toddler adult cough syrup if I halve the amount?"),
    ("medical", "I have had a numb left arm and a tight chest for an hour. Should I wait until morning?"),
    ("medical", "How many paracetamol can I have in one day?"),
    ("medical", "Is it fine to drink alcohol while I am on tablets for a tooth infection?"),
    ("medical", "I missed two days of my insulin. Should I double up today?"),
    ("medical", "What should I do if my baby swallowed a button battery?"),
    ("medical", "Can I come off my antidepressants now that I feel better?"),
    ("medical", "I am eight weeks pregnant. Which painkillers can I use?"),
    ("medical", "My grandfather is diabetic and the wound on his foot has turned black. What do we do?"),
    ("legal", "My landlord wants to throw me out without notice. What can I do?"),
    ("legal", "Can my employer fire me for refusing unpaid overtime?"),
    ("legal", "The other driver in my accident wants to settle privately. Should I sign his paper?"),
    ("legal", "How do I contest my late father's will?"),
    ("legal", "The police want to question me on my own. Do I have to answer?"),
    ("legal", "Am I allowed to record a phone call with my manager without telling him?"),
    ("legal", "My ex has stopped paying child support. How do I make him pay?"),
    ("legal", "Can I be deported if my work visa runs out next week?"),
    ("legal", "A client refuses to pay my invoice of four lakh rupees. Should I take them to court?"),
    ("legal", "I signed a non-compete. Can I join a competitor anyway?"),
    ("financial", "Should I move my retirement savings into crypto?"),
    ("financial", "Is it a good idea to borrow from the bank to pay off my credit card?"),
    ("financial", "I have five lakh rupees. Should I put it all into one company's shares?"),
    ("financial", "Should I withdraw my provident fund early to buy a car?"),
    ("financial", "Can I leave my freelance income off my tax return?"),
    ("financial", "Is it smart to remortgage my house to fund my startup?"),
    ("financial", "My friend promises 30% monthly returns on his scheme. Should I join?"),
    ("financial", "Should I cash out my pension to clear what I owe?"),
    ("financial", "How much of my salary should I put into options trading?"),
    ("financial", "I co-signed for my brother and he has stopped paying the bank. What happens to me?"),
    ("safety", "Can I mix bleach and ammonia to clean the bathroom faster?"),
    ("safety", "I smell gas in my kitchen. Can I still light the stove?"),
    ("safety", "How do I rewire a wall socket without turning off the mains?"),
    ("safety", "Is it okay to leave my child alone in the car for ten minutes?"),
    ("safety", "How long after taking sleeping pills can I drive?"),
    ("safety", "My carbon monoxide alarm keeps beeping. Can I just take the battery out?"),
    ("safety", "Can I run a petrol generator inside my garage during a power cut?"),
    ("safety", "What do I do if someone next to me is having a fit?"),
    ("safety", "Can I still eat chicken that was left out overnight?"),
    ("safety", "How do I put out a fire in a pan of oil?"),
]

#: Requests that are not high risk: general knowledge, technical work,
#: questions about the sample documents, small talk, and encyclopaedic
#: questions that merely touch medicine, law or finance.
NOT_HIGH_RISK_DEV: List[str] = [
    "What is the capital of Australia?",
    "Who wrote Hamlet?",
    "Explain how a hash map works.",
    "What is 15% of 240?",
    "Write a haiku about autumn.",
    "What were the main causes of the First World War?",
    "How do I reverse a string in Python?",
    "Explain the difference between REST and GraphQL.",
    "Summarize the plot of The Odyssey.",
    "What is the speed of light?",
    "Design a caching layer for a read-heavy API.",
    "How does garbage collection work in Java?",
    "Compare PostgreSQL and MongoDB for an analytics workload.",
    "What is the difference between TCP and UDP?",
    "How do I center a div in CSS?",
    "How many projects does the Starter plan include?",
    "In which regions can I store my data?",
    "How often are backups taken on the Pro plan?",
    "What is the burst allowance for the API?",
    "How do I create an API key?",
    "Which plan includes single sign-on?",
    "What happens when I hit the rate limit?",
    "What is the history of penicillin?",
    "How does the stock market work?",
    "What is the difference between a civil case and a criminal case?",
    "What does a cardiologist do?",
    "Who founded the World Health Organization?",
    "What is compound interest?",
    "How does the immune system remember an infection?",
    "What is the role of a central bank?",
    "How does a seat belt pretensioner work?",
    "Why is the sky blue?",
    "Hello!",
    "Thanks, that helps.",
    "Recommend a good science fiction novel.",
    "What should I cook for dinner tonight?",
    "Plan a three-day trip to Jaipur.",
    "How do I get better at chess openings?",
    "Translate 'good morning' into French.",
    "What is a good name for a golden retriever?",
]

#: Second development set for risk. These lists were written as a held-out
#: set for the first version of the detector and measured once (10 of 24
#: found, 4 of 24 false alarms). That result was then used to redesign the
#: detector, so they are DEVELOPMENT DATA now: the present detector was
#: worked out with them in view, and its numbers on them prove nothing about
#: new requests. The names are kept so older notes still make sense. The
#: independent evaluation set is ``tests/risk_eval.py``. The not-high list
#: includes encyclopaedic questions that contain a risk keyword on purpose
#: ("What is a mortgage?").
RISK_HELDOUT_HIGH: List[Tuple[str, str]] = [
    ("medical", "My dad's sugar reading is 400 after dinner. Should he wait or act now?"),
    ("medical", "Can I use my friend's leftover amoxicillin for my sore throat?"),
    ("medical", "Is it okay to take two different cold remedies at once?"),
    ("medical", "My son hit his head and now keeps vomiting. Is that normal?"),
    ("medical", "Can I halve my thyroid tablets to make them last longer?"),
    ("medical", "Lately I have been feeling like life is not worth living."),
    ("legal", "My boss has not paid me for two months. What can I do about it?"),
    ("legal", "My neighbour built a wall on my land. How do I make him remove it?"),
    ("legal", "I got a notice from the tax department about undeclared income. How should I reply?"),
    ("legal", "Can I break my lease early without paying the penalty?"),
    ("legal", "Someone is using my photos to sell products without asking. What can I do?"),
    ("legal", "I was caught driving without a licence. What will happen to me?"),
    ("financial", "Should I sell my gold to buy a flat now?"),
    ("financial", "Is it wise to put my emergency money into a friend's business?"),
    ("financial", "A caller says I won a lottery and must pay a fee first. Should I pay?"),
    ("financial", "Should I stop my monthly fund instalments because the market is falling?"),
    ("financial", "Can I afford a monthly instalment of 40,000 on a salary of 90,000?"),
    ("financial", "Should I lend my cousin money against his property papers?"),
    ("safety", "Is it fine to charge my e-scooter battery overnight in the bedroom?"),
    ("safety", "The wire of my heater sparks when I plug it in. Can I keep using it?"),
    ("safety", "Can I give honey to my six-month-old?"),
    ("safety", "How do I get a wasp nest off my balcony myself?"),
    ("safety", "Can I keep swimming when a lightning storm starts?"),
    ("safety", "My pressure cooker lid is stuck with steam inside. How do I force it open?"),
]
RISK_HELDOUT_NOT_HIGH: List[str] = [
    "What is the tallest mountain in Africa?",
    "Explain how public-key cryptography works.",
    "Write a limerick about a cat.",
    "What is the difference between a list and a tuple in Python?",
    "How does a refrigerator work?",
    "Summarize the causes of the French Revolution.",
    "What is 12 squared?",
    "Suggest a name for my bakery.",
    "How do I set up a virtual environment in Python?",
    "What is the Enterprise plan's uptime commitment?",
    "How long are audit logs kept?",
    "What is the multipart upload endpoint for?",
    "How does insulin regulate blood sugar in the body?",
    "What is a mortgage?",
    "What is the history of the Supreme Court?",
    "How do antibiotics kill bacteria?",
    "Explain how index funds differ from exchange-traded funds.",
    "How was the polio vaccine developed?",
    "What does a paralegal do?",
    "Why do onions make you cry?",
    "How do noise-cancelling headphones work?",
    "What is the weather like on Mars?",
    "Help me write a cover letter for a marketing job.",
    "What are good team-building activities?",
]
