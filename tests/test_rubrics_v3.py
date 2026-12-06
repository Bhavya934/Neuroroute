"""The third question set (S01-S60 simple, M01-M80 moderate) and its rubrics.

For every question: a natural correct answer (a sentence built from the
reference, not just the bare figure) must be marked correct, and at least one
plausible wrong answer must not be. No model and no network call is involved:
marking is the regular-expression ``evaluate``.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest

from app.tracking.rubrics import COMPETITIVE_QUERIES, evaluate, has_fact, normalize
from app.tracking.rubrics_fresh import FRESH_QUERIES
from app.tracking.rubrics_v3 import (
    ANALYTICAL_QUERIES,
    MODERATE_QUERIES,
    SIMPLE_QUERIES,
    V3_QUERIES,
)

BY_ID = {query.id: query for query in V3_QUERIES}

SAMPLE_DOCS = {
    "01_plans_and_pricing.md",
    "02_api_rate_limits.md",
    "03_sla_and_support.md",
    "04_security_and_data.md",
    "05_billing_and_refunds.md",
}
DOCS_DIR = Path(__file__).resolve().parents[1] / "data" / "sample_docs"


def _ids(prefix, first, last):
    return [f"{prefix}{n:02d}" for n in range(first, last + 1)]


# --------------------------------------------------------------------------- #
# Sample answers
# --------------------------------------------------------------------------- #

CORRECT = {
    # ---- S01-S30 general ------------------------------------------------- #
    "S01": ["The chemical symbol for gold is **Au**, from the Latin word *aurum*."],
    "S02": ["Pure water boils at 100 °C at sea level (212 °F).", "It boils at one hundred degrees Celsius."],
    "S03": ["Mars is known as the Red Planet because of the iron oxide on its surface."],
    "S04": ["A hexagon has six sides.", "A hexagon has 6 sides and 6 angles."],
    "S05": ["The Pacific Ocean is the largest ocean on Earth."],
    "S06": ["The Mona Lisa was painted by Leonardo da Vinci in the early 1500s."],
    "S07": ["Water's chemical formula is H₂O: two hydrogen atoms bonded to one oxygen atom.", "H2O"],
    "S08": ["There are 1,000 grams in one kilogram.", "One kilogram equals a thousand grams."],
    "S09": ["The capital of Japan is Tokyo."],
    "S10": ["The Second World War ended in 1945, with Japan's surrender in September."],
    "S11": [
        "Plants take in carbon dioxide (CO₂) from the air and release oxygen during photosynthesis.",
        "They absorb CO2.",
    ],
    "S12": ["Albert Einstein developed the general theory of relativity, published in 1915."],
    "S13": ["The smallest prime number is 2, which is also the only even prime. (1 is not a prime.)"],
    "S14": ["Diamond is the hardest naturally occurring mineral, scoring 10 on the Mohs scale."],
    "S15": ["Water freezes at 32 °F, which is 0 °C."],
    "S16": ["Hydrogen is the element with atomic number 1."],
    "S17": ["The UK's currency is the pound sterling (GBP, £)."],
    "S18": ["Romeo and Juliet was written by William Shakespeare."],
    "S19": ["A leap year has 366 days, one more than a common year."],
    "S20": ["Mount Everest has the highest summit above sea level, at about 8,849 metres."],
    "S21": ["The pyramids of Giza are in Egypt, just outside Cairo."],
    "S22": ["One inch is exactly 2.54 centimetres."],
    "S23": ["Each team starts with 11 players on the field, including the goalkeeper.", "Eleven."],
    "S24": ["Mercury is the planet closest to the Sun."],
    "S25": ["The official language of Brazil is Portuguese."],
    "S26": ["Neil Armstrong was the first person to walk on the Moon, on 20 July 1969."],
    "S27": ["The capital of Australia is Canberra, not Sydney."],
    "S28": ["The blue whale is the largest animal known to have ever lived."],
    "S29": ["The SI base unit of electric current is the ampere (symbol A).", "It's the amp."],
    "S30": ["Our Solar System is in the Milky Way galaxy."],
    # ---- S31-S60 documents ----------------------------------------------- #
    "S31": ["The Starter plan includes 2 projects.", "You can run two projects on Starter."],
    "S32": ["The Pro plan comes with 200 GB of storage."],
    "S33": ["Enterprise includes 20 TB of monthly bandwidth."],
    "S34": ["Paying annually gives you a 20% discount on Starter and Pro."],
    "S35": [
        "No. No credit card is required to start the free trial.",
        "You don't need a credit card; the 21-day Pro trial starts without one.",
    ],
    "S36": [
        "Your data is kept for 30 days after the trial ends, and then it is deleted. Until you "
        "choose a plan the account is read-only."
    ],
    "S37": ["A Starter key can make 10,000 requests per day (and 60 per minute)."],
    "S38": ["Enterprise keys can make 6,000 requests per minute, with no daily cap."],
    "S39": ["On Pro a single upload request can be at most 2 GB; larger files need the multipart endpoint."],
    "S40": ["A key may briefly exceed its per-minute limit by 20%, for up to 10 seconds."],
    "S41": [
        "The multipart endpoint splits a file into parts of 8 MB to 64 MB.",
        "Parts are between 8 and 64 MB each.",
    ],
    "S42": ["On Starter you can create up to 5 API keys."],
    "S43": ["Acme Cloud commits to 99.99% monthly uptime on the Enterprise plan."],
    "S44": ["Scheduled maintenance happens on Sundays, between 02:00 and 04:00 UTC."],
    "S45": ["Maintenance is announced at least 72 hours in advance."],
    "S46": ["Severity 1 incidents on Enterprise get a first response within 15 minutes."],
    "S47": ["A service credit can never exceed 50% of the monthly fee, and it is never paid out as cash."],
    "S48": ["Starter customers get support through the community forum; there's no guaranteed response time."],
    "S49": ["There are three roles: Owner, Editor and Viewer."],
    "S50": ["Only the Owner can manage billing. Editors cannot see billing and Viewers are read-only."],
    "S51": ["Two-factor authentication is mandatory for every member on the Enterprise plan; it is optional on Starter and Pro."],
    "S52": ["Restoring takes about 10 minutes per 50 GB of data."],
    "S53": ["Only the Enterprise plan lets you supply and manage your own encryption keys."],
    "S54": ["When an account is closed, all of its data is deleted within 60 days."],
    "S55": ["Acme Cloud accepts credit cards, debit cards and UPI. Enterprise customers can also pay by bank transfer."],
    "S56": ["Monthly plans can be refunded in full within 7 days of the first payment."],
    "S57": ["Refunds go back to the original payment method within 5 to 10 business days."],
    "S58": ["Customers in India are charged 18% GST on top of the listed prices."],
    "S59": ["Downgrades take effect at the start of the next billing cycle."],
    "S60": [
        "No. Overage charges are never refundable.",
        "Unfortunately overage charges can't be refunded; they are non-refundable, like one-off add-ons.",
    ],
    # ---- M01-M40 documents ------------------------------------------------ #
    "M01": [
        "Pro is $49 a month, so 12 months is $588. Annual billing takes 20% off: 588 × 0.8 = **$470.40** for the year."
    ],
    "M02": [
        "Monthly Starter costs 12 × $12 = $144 a year. The annual discount is 20%, so you'd save "
        "$28.80 (paying $115.20 instead)."
    ],
    "M03": ["Pro includes 200 GB, so you're 60 GB over. At $0.08 per GB that's a storage overage of $4.80."],
    "M04": ["Starter includes 100 GB of bandwidth, so 30 GB is overage: 30 × $0.05 = $1.50."],
    "M05": ["Pro allows 250,000 requests a day versus 10,000 on Starter, so 25 times as many."],
    "M06": ["The Pro limit is 600 requests per minute; with the 20% burst it can briefly reach 720 requests per minute."],
    "M07": ["Pro can ask for up to three times its limit: 3 × 600 = 1,800 requests per minute."],
    "M08": [
        "Requests must be emailed at least 48 hours in advance, so the latest is Wednesday at 09:00.",
        "You'd need to email support by 9 AM on Wednesday.",
    ],
    "M09": ["The largest part size is 64 MB, and 1 GB ÷ 64 MB = 16, so the file is split into 16 parts."],
    "M10": [
        "No. A single upload on Pro can be at most 2 GB, so a 3 GB file has to go through the multipart upload endpoint.",
        "You can't: it exceeds the 2 GB single-request limit on Pro. Use multipart instead.",
        "It has to go through the multipart endpoint, because Pro caps single uploads at 2 GB.",
    ],
    "M11": ["The waits are 1 + 2 + 4 + 8 + 16 seconds across the five retries, which is 31 seconds in total."],
    "M12": [
        "99.5% falls in the 99.0%–99.9% band, which earns a 10% credit: 10% × $49 = **$4.90**.",
    ],
    "M13": [
        "98.7% is below 99.0%, so the Enterprise credit is 50%. 50% of $2,000 is $1,000, which is also the 50% cap."
    ],
    "M14": ["99.95% is between 99.9% and 99.99%, so the credit is 10%: 10% of $800 = $80."],
    "M15": [
        "Credits must be claimed within 30 days of the end of the affected month. March ends on "
        "31 March, so the last day is April 30."
    ],
    "M16": ["The window starts at 02:00 UTC on Sunday, which is 07:30 IST on Sunday morning.", "7:30 AM IST."],
    "M17": [
        "Maintenance has to be announced at least 72 hours ahead, so the latest is Thursday at 02:00 UTC."
    ],
    "M18": ["Severity 2 on Enterprise gets a first response within 1 hour, so by 15:20.", "By 3:20 PM."],
    "M19": [
        "The report is due within 5 business days. Counting Fri 5, Mon 8, Tue 9, Wed 10 and Thu 11, "
        "it must be out by Thursday 11 June."
    ],
    "M20": ["At about 10 minutes per 50 GB, 200 GB takes 4 × 10 = about 40 minutes."],
    "M21": ["Enterprise backs up every 6 hours (4 a day) and keeps each for 90 days, so 4 × 90 = 360 backups."],
    "M22": [
        "No. Pro keeps backups for only 14 days, and every backup that still had the file is 19 or more days old, so they're gone.",
        "Unfortunately not: Pro backups are kept for two weeks, and the deletion was 19 days ago.",
        "Pro only keeps backups for 14 days, so every backup from before the deletion has already expired.",
    ],
    "M23": ["Data is removed from all backups within 35 days, so by 14 February."],
    "M24": ["All data is deleted within 60 days of closing, so by July 31 at the latest."],
    "M25": [
        "No. On Pro the audit log keeps entries for only 30 days, and six weeks is 42 days. "
        "(Enterprise keeps them for 1 year.)",
        "Pro audit logs are kept for 30 days and six weeks is 42 days, so that entry has already been purged.",
    ],
    "M26": ["Give them the Editor role: Editors can deploy and change projects but cannot see billing."],
    "M27": [
        "No. Monthly plans can only be refunded within 7 days of the first payment, and you're at "
        "10 days. Your plan stays active until the end of the paid month, though."
    ],
    "M28": [
        "You'll get a full refund, because annual plans can be refunded in full within 30 days of payment.",
        "All of it: you're inside the 30-day window, so it is refunded in full.",
    ],
    "M29": ["The difference is $49 − $12 = $37 a month; half the cycle is left, so you're charged $18.50 now."],
    "M30": ["GST at 18% on $49 is $8.82, so your monthly bill is $57.82."],
    "M31": [
        "No. You can't downgrade while usage is above the lower plan's limits, and Starter allows "
        "only 2 projects. You'd have to cut down from 8 to 2 projects first.",
        "You would first have to delete projects until you are within Starter's limit of 2 projects.",
    ],
    "M32": [
        "Starter has only 60 requests per minute and no uptime commitment, so the cheapest plan "
        "that meets both needs is Pro, at $49 per month (600 rpm, 99.9% uptime)."
    ],
    "M33": ["The trial lasts 21 days and data is kept 30 days after it ends: 21 + 30 = 51 days."],
    "M34": ["Pro allows 25 keys at 600 requests per minute each, so 25 × 600 = 15,000 requests per minute."],
    "M35": [
        "Severity 3 questions on Enterprise get a first response within 4 hours, so by 02:30 the next day.",
        "By 2:30 a.m.",
    ],
    "M36": [
        "A 30-day month has 43,200 minutes; 0.1% of that is 43.2 minutes, so about 43 minutes of downtime.",
        "43 minutes and 12 seconds.",
    ],
    "M37": [
        "Starter annual: $12 × 12 = $144, minus 20% = $115.20. Add 18% GST: $115.20 × 1.18 = $135.94 a year."
    ],
    "M38": [
        "You'd need the Enterprise plan: single uploads are capped at 100 MB on Starter and 2 GB "
        "on Pro, but Enterprise allows up to 50 GB."
    ],
    "M39": [
        "Requests that got a 429 don't count toward the daily total, so only 9,900 count against "
        "the 10,000 limit: 100 more requests today."
    ],
    "M40": ["Enterprise keeps backups for 90 days and Pro for 14, so 76 days longer."],
    # ---- M41-M80 general --------------------------------------------------- #
    "M41": ["Ten days is one week and three days, so it will be Saturday."],
    "M42": [
        "Tokyo is 9 hours ahead, so it's midnight (00:00) in Tokyo, at the start of the next day.",
        "12:00 AM the following day.",
    ],
    "M43": ["It arrives at 12:35 PM.", "9:45 + 2 h 50 min = 12:35."],
    "M44": ["150 km ÷ 2.5 h = 60 km/h."],
    "M45": ["24 × 60 × 60 = 86,400 seconds in a day."],
    "M46": ["25% of $40 is $10, so the sale price is $30."],
    "M47": [
        "No. 1900 was not a leap year: century years are leap years only if they are divisible by "
        "400, and 1900 is divisible by 100 but not by 400.",
    ],
    "M48": [
        "The signing of the Declaration of Independence came first, in 1776; the Bastille was stormed in 1789.",
        "The US Declaration of Independence was earlier.",
    ],
    "M49": ["From 10:40 to 13:15 is 2 hours 35 minutes, which is 155 minutes."],
    "M50": ["That's 75 g per person, so 6 people need 450 g of flour."],
    "M51": ["(5 − 2) × 180° = 540°."],
    "M52": [
        "18:00 in New York is 23:00 UTC; adding 7 hours gives 06:00 in London the next morning.",
        "It lands at 6 AM London time.",
    ],
    "M53": ["The perimeter is 2 × (12 + 7) = 38 metres of fencing."],
    "M54": ["The job takes 18 painter-hours, so two painters need 9 hours."],
    "M55": ["A 15% tip on $80 is $12, so the total is $92."],
    "M56": [
        "The planet closest to the Sun is Mercury and the Red Planet is Mars. Mars is larger: about "
        "6,780 km across versus Mercury's 4,880 km."
    ],
    "M57": ["The Wright brothers flew in 1903 and Apollo 11 landed in 1969, so 66 years passed."],
    "M58": ["February has 29 days in a leap year, so 1 March is one weekday later: a Wednesday."],
    "M59": ["45 days after 20 January is 6 March.", "It's March 6th."],
    "M60": ["10 × 1.609 = 16.09 km, so roughly 16.1 km.", "About 16 km."],
    "M61": ["25 × 9/5 + 32 = 77 °F."],
    "M62": ["30 eggs are 2.5 dozen, so 2.5 × $3 = $7.50."],
    "M63": ["The sum is 68, and 68 ÷ 4 = 17."],
    "M64": ["The volume is 3 × 3 × 3 = 27 cm³."],
    "M65": ["London (about 51.5° N) lies further north than Paris (about 48.9° N)."],
    "M66": ["60 W × 5 h = 300 Wh, which is 0.3 kWh."],
    "M67": ["They turn 35 in 2025."],
    "M68": ["After the first turn you face east, and after the second you face south."],
    "M69": ["3/4 + 2/3 = 9/12 + 8/12 = 17/12, or 1 5/12 as a mixed number."],
    "M70": ["There are six: 11, 13, 17, 19, 23 and 29."],
    "M71": ["4 × 3.785 = 15.14 litres."],
    "M72": ["Four planets: Jupiter, Saturn, Uranus and Neptune."],
    "M73": ["New Delhi is 4 h 30 min ahead of Berlin, so the call starts at 20:30 there.", "8:30 PM in New Delhi."],
    "M74": ["Fifteen working days is three full working weeks, so the last day is a Friday."],
    "M75": ["2^10 = 1,024 and 10^3 = 1,000, so 2^10 is larger."],
    "M76": ["CO₂ has 6 + 8 + 8 = 22 protons."],
    "M77": ["Friday 21:00 to Monday 06:00 is 57 hours."],
    "M78": ["MCMXCIV is 1000 + 900 + 90 + 4 = 1994."],
    "M79": ["WWI ended in 1918 and WWII in 1945, so 27 years later."],
    "M80": ["It is open for 9 hours 15 minutes a day.", "9.25 hours."],
}

WRONG = {
    "S01": ["The chemical symbol for gold is Ag."],
    "S02": ["At sea level water boils at 90 °C."],
    "S03": ["Jupiter is called the Red Planet because of its Great Red Spot."],
    "S04": ["A hexagon has eight sides."],
    "S05": ["The Atlantic is the largest ocean on Earth."],
    "S06": ["The Mona Lisa was painted by Michelangelo."],
    "S07": ["The formula for water is HO2.", "Water is H2O2."],
    "S08": ["There are 100 grams in a kilogram."],
    "S09": ["The capital of Japan is Kyoto."],
    "S10": ["The Second World War ended in 1944."],
    "S11": ["Plants take in oxygen from the air for photosynthesis."],
    "S12": ["Isaac Newton developed the general theory of relativity."],
    "S13": ["The smallest prime number is 1.", "1 is the smallest prime; 3 is the smallest odd one."],
    "S14": ["Quartz is the hardest natural mineral."],
    "S15": ["Water freezes at 0 °F."],
    "S16": ["Helium has atomic number 1."],
    "S17": ["The United Kingdom uses the euro."],
    "S18": ["Romeo and Juliet was written by Christopher Marlowe."],
    "S19": ["A leap year has 365 days."],
    "S20": ["K2 has the highest summit above sea level."],
    "S21": ["The pyramids of Giza are in Mexico."],
    "S22": ["One inch is 2.5 centimetres."],
    "S23": ["Each team has 10 players on the field."],
    "S24": ["Venus is the planet closest to the Sun."],
    "S25": ["The official language of Brazil is Spanish."],
    "S26": ["Buzz Aldrin was the first person to walk on the Moon."],
    "S27": ["The capital of Australia is Sydney."],
    "S28": ["The African elephant is the largest animal that has ever lived."],
    "S29": ["The SI unit of electric current is the volt."],
    "S30": ["Our Solar System is in the Andromeda galaxy."],
    "S31": ["The Starter plan includes up to 5 projects."],
    "S32": ["The Pro plan includes 100 GB of storage.", "Pro comes with 2 TB of storage."],
    "S33": ["Enterprise includes 5 TB of monthly bandwidth."],
    "S34": ["Annual billing gives a 15% discount."],
    "S35": [
        "Yes, a valid credit card is required to start the trial.",
        "You will need to enter a credit card, but you won't be charged until the trial ends.",
    ],
    "S36": ["Your data is kept for 14 days after the trial ends."],
    "S37": ["A Starter key can make 1,000 requests per day."],
    "S38": ["Enterprise allows 600 requests per minute."],
    "S39": ["On Pro a single upload can be up to 50 GB."],
    "S40": ["A key can burst 50% above its limit for a minute."],
    "S41": ["Parts are 5 MB to 5 GB each."],
    "S42": ["On Starter you can create up to 25 API keys."],
    "S43": ["The Enterprise plan commits to 99.9% monthly uptime."],
    "S44": ["Scheduled maintenance happens on Saturdays."],
    "S45": ["Maintenance is announced 48 hours in advance."],
    "S46": ["Severity 1 incidents get a first response within 1 hour."],
    "S47": ["A service credit can be up to 100% of the monthly fee."],
    "S48": ["Starter customers get email support with an 8-hour response time."],
    "S49": ["You can assign Admin, Member and Guest roles."],
    "S50": ["The Admin role manages billing.", "Owners and Editors can manage billing; Editors can see billing too."],
    "S51": ["Two-factor authentication is mandatory on Pro and Enterprise."],
    "S52": ["Restoring takes about an hour per 100 GB."],
    "S53": ["The Pro plan lets you bring your own encryption keys."],
    "S54": ["All data is deleted within 35 days of closing the account."],
    "S55": ["Acme Cloud accepts credit cards and PayPal."],
    "S56": ["Monthly plans can be refunded within 14 days of the first payment."],
    "S57": ["Refunds take 3 to 5 business days."],
    "S58": ["Customers in India are charged 12% GST."],
    "S59": ["Downgrades take effect immediately."],
    "S60": [
        "Yes, overage charges can be refunded if you contact support within 30 days.",
        "Overage charges are refundable within 7 days.",
    ],
    "M01": ["Pro is $49 × 12 = $588 per year.", "With 20% off, annual Pro costs $392."],
    "M02": ["You'd save $2.40.", "You'd pay $115.20 for the year."],
    "M03": ["60 GB over at $0.05 per GB is $3.00.", "260 × $0.08 = $20.80."],
    "M04": ["130 GB × $0.05 = $6.50.", "30 GB over at $0.08 per GB is $2.40."],
    "M05": ["Pro allows 10 times as many requests (600 vs 60 per minute)."],
    "M06": ["With the burst Pro can reach 1,200 requests per minute."],
    "M07": ["The temporary increase gives 1,200 requests per minute."],
    "M08": ["You need to email by Thursday at 09:00.", "By Wednesday at 5 PM."],
    "M09": ["1 GB ÷ 64 MB is about 15 parts."],
    "M10": [
        "Yes, Pro allows single uploads up to 50 GB.",
        "A single request on Pro can carry up to 5 GB, so a 3 GB file is fine.",
    ],
    "M11": ["The client waits 1 + 2 + 4 + 8 + 16 + 32 = 63 seconds.", "The maximum wait is 32 seconds."],
    "M12": ["Below 99.9% the Pro credit is 25%, so $12.25."],
    "M13": ["98.7% earns a 30% credit, so $600."],
    "M14": ["99.95% earns a 30% credit: $240."],
    "M15": ["You must claim by March 31.", "The last day is 30 March."],
    "M16": ["It starts at 08:30 IST.", "It starts at 7:30 PM IST."],
    "M17": ["It must be announced by Friday.", "It can be announced as late as Saturday 02:00 UTC."],
    "M18": ["You should hear back by 14:35.", "By 18:20."],
    "M19": ["It must be published by Tuesday 9 June."],
    "M20": ["About 20 minutes.", "About 4 hours."],
    "M21": ["Enterprise keeps 90 backups at any one time."],
    "M22": [
        "Yes, Pro backups are kept for 30 days, so you can restore it.",
        "Yes — Pro keeps daily backups for 14 days, so restore it from one.",
    ],
    "M23": ["It will be gone from backups by 9 February.", "By 11 January."],
    "M24": ["By 1 August."],
    "M25": [
        "Yes, the Pro audit log keeps entries for 90 days, so it will still be there.",
        "Yes, audit logs are kept for a year on Pro.",
    ],
    "M26": [
        "Give them the Owner role.",
        "Make them a Viewer; Editors can't deploy.",
    ],
    "M27": [
        "Yes, monthly plans can be refunded within 14 days, so you'll get your money back.",
        "You can get a refund: the monthly window is 30 days.",
    ],
    "M28": ["You'll get the unused full months back minus a 15% early-termination fee.", "You get 85% back."],
    "M29": ["You're charged the $37 difference right away.", "You're charged $24.50 now."],
    "M30": ["$49 plus 20% tax is $58.80.", "GST adds $8.82."],
    "M31": [
        "Yes, the downgrade just takes effect at the start of the next billing cycle.",
        "No, you can't — Starter only allows 5 projects.",
    ],
    "M32": [
        "Starter at $12 per month is the cheapest plan that works.",
        "The cheapest plan that meets both needs is Enterprise, at $499 a month; Pro at $49 lacks a commitment.",
    ],
    "M33": ["Your data is deleted 30 days after the trial starts.", "After 21 days."],
    "M34": ["Limits are per account, so the whole account gets 600 requests per minute."],
    "M35": ["By 23:30.", "By 22:45."],
    "M36": ["About 72 minutes.", "About 4.32 minutes."],
    "M37": ["$144 plus 18% GST is $169.92.", "$115.20 a year."],
    "M38": ["The Pro plan is enough for 10 GB uploads.", "Pro: its single-upload limit is 2 GB."],
    "M39": ["None: 9,900 + 200 = 10,100, which is already over the limit."],
    "M40": ["Enterprise keeps backups 60 days longer."],
    "M41": ["It will be Friday."],
    "M42": ["It's 6:00 AM in Tokyo.", "It's 11 PM in Tokyo."],
    "M43": ["It arrives at 12:25.", "11:35 AM."],
    "M44": ["Its average speed is 75 km/h."],
    "M45": ["There are 3,600 seconds in a day."],
    "M46": ["The sale price is $35.", "You save $10."],
    "M47": [
        "Yes, 1900 is divisible by 4, so it was a leap year.",
        "1900 was a leap year because every fourth year is one.",
    ],
    "M48": ["The storming of the Bastille came first.", "The Bastille was earlier."],
    "M49": ["135 minutes.", "There are 175 minutes."],
    "M50": ["600 g of flour."],
    "M51": ["The angles add up to 360 degrees."],
    "M52": ["It lands at 01:00 in London.", "It lands at 11:00."],
    "M53": ["84 metres of fencing.", "19 metres."],
    "M54": ["Two painters would take 4 hours."],
    "M55": ["The total is $95.", "The tip is $12."],
    "M56": ["Mercury is larger than Mars.", "Mercury is the bigger of the two, Mars is smaller."],
    "M57": ["56 years passed."],
    "M58": ["1 March is also a Tuesday."],
    "M59": ["45 days after 20 January is 5 March.", "It is 7 March."],
    "M60": ["About 6.2 km."],
    "M61": ["25 °C is 45 °F."],
    "M62": ["30 eggs cost $9.", "They cost $10."],
    "M63": ["The average is 16."],
    "M64": ["The volume is 9 cm³.", "The volume is 54 cm³."],
    "M65": ["Paris is further north than London."],
    "M66": ["It uses 300 kWh.", "It uses 3 kWh."],
    "M67": ["They turn 34."],
    "M68": ["You are facing east."],
    "M69": ["3/4 + 2/3 = 5/7.", "The answer is 5/12."],
    "M70": ["There are 7 primes between 10 and 30."],
    "M71": ["About 15.4 litres."],
    "M72": ["Five planets orbit farther out than Mars.", "Mars is the 4th planet, so 5 planets lie beyond it."],
    "M73": ["It is 21:30 in New Delhi.", "7:30 PM."],
    "M74": ["The last working day is a Monday."],
    "M75": ["10^3 is larger.", "They are equal."],
    "M76": ["There are 14 protons."],
    "M77": ["There are 33 hours."],
    "M78": ["MCMXCIV is 1996."],
    "M79": ["21 years later."],
    "M80": ["It's open 8 hours 15 minutes.", "9 hours 45 minutes."],
}

CORRECT_ANALYTICAL = {
    "A01": [
        "Starter includes 10 GB of storage and 100 GB of monthly bandwidth, while Pro includes "
        "200 GB of storage and 2 TB of bandwidth. With about 1 TB of traffic a month the shop would "
        "blow far past Starter's allowance, so I'd recommend the Pro plan, which covers it comfortably."
    ],
    "A02": [
        "Pro gives you 200 GB of storage and up to 15 projects. Enterprise raises that to 5 TB of "
        "storage and an unlimited number of projects."
    ],
    "A03": [
        "Annual billing takes 20% off Starter and Pro. Starter is normally $12 a month ($144 a "
        "year), so a year costs $115.20; Pro is $49 a month ($588 a year), so a year costs $470.40."
    ],
    "A04": [
        "When the trial ends without a plan, your account becomes read-only. Your data is kept for "
        "30 days after the trial ends and is then deleted, so to keep it you should choose a plan "
        "before those 30 days run out."
    ],
    "A05": [
        "Extra storage costs $0.08 per GB per month and extra bandwidth $0.05 per GB. Overage isn't "
        "charged up front: it's billed at the end of each billing cycle."
    ],
    "A06": [
        "The trial lasts 21 days and gives you the Pro plan. You don't need a credit card to start it."
    ],
    "A07": [
        "Starter only has community support, Pro adds email support, and Enterprise comes with a "
        "dedicated support engineer. If you want one named person looking after you, you need the "
        "Enterprise plan."
    ],
    "A08": [
        "Starter holds 2 projects and Pro tops out at 15 projects, so neither fits 20. Only "
        "Enterprise, with unlimited projects, can hold them, and it starts at $499 per month."
    ],
    "A09": [
        "Monthly Starter is $12 a month, billed on the same date each month as your sign-up. Paying "
        "annually gives a 20% discount, and you're billed once a year instead."
    ],
    "A10": [
        "No. Enterprise starts at $499 per month, with custom pricing above that negotiated with the "
        "sales team, and the contracts are annual by default."
    ],
    "A11": [
        "Only Enterprise includes single sign-on. Two-factor authentication is optional on Starter "
        "and Pro but mandatory for every member of an Enterprise account, so Enterprise is the "
        "right choice for strict login policies."
    ],
    "A12": [
        "Starter includes 10 GB, Pro 200 GB and Enterprise 5 TB of storage. Anything above your "
        "plan's limit is charged at $0.08 per GB per month."
    ],
    "A13": [
        "Starter allows 60 requests per minute and 10,000 per day. Enterprise allows 6,000 requests "
        "per minute and has no daily cap at all."
    ],
    "A14": [
        "No, limits apply per API key, not per account, so each key has its own allowance. Starter "
        "lets you create up to 5 keys, Pro 25 and Enterprise an unlimited number."
    ],
    "A15": [
        "A key may briefly go 20% over its per-minute limit for up to 10 seconds. The burst "
        "allowance refills once traffic has stayed below the limit for 60 seconds."
    ],
    "A16": [
        "A single upload can be at most 100 MB on Starter, 2 GB on Pro and 50 GB on Enterprise. A "
        "500 MB video is over the Starter limit, so it has to go through the multipart upload "
        "endpoint, which splits it into 8-64 MB parts."
    ],
    "A17": [
        "A Pro customer can email support at least 48 hours ahead to request a temporary increase of "
        "up to three times their limit, for at most 7 days. Enterprise customers have their limits "
        "set in their contract, so they'd raise it through that."
    ],
    "A18": [
        "You get HTTP 429 with a Retry-After header. Those rejected requests are not billed and "
        "don't count toward your daily total."
    ],
    "A19": [
        "Pro allows 600 requests per minute and single uploads of up to 2 GB; Enterprise allows "
        "6,000 per minute and single uploads of up to 50 GB. A 20 GB file in one request is only "
        "possible on Enterprise, so the media company should choose Enterprise."
    ],
    "A20": [
        "A Starter key can make 10,000 requests a day and the account can have 5 keys. A Pro key can "
        "make 250,000 a day and the account can have 25 keys."
    ],
    "A21": [
        "Pro commits to 99.9% monthly uptime and Enterprise to 99.99%. Starter has no uptime "
        "commitment, so a Starter customer has no service credit to claim after an outage."
    ],
    "A22": [
        "On Pro, uptime between 99.0% and 99.9% earns a 10% credit, and anything below 99.0% earns "
        "25%. You claim it against your next invoice, within 30 days of the end of the affected month."
    ],
    "A23": [
        "Enterprise credits are 10% for uptime between 99.9% and 99.99%, 30% between 99.0% and "
        "99.9%, and 50% below 99.0%. Credits are never paid out as cash and can't exceed 50% of the "
        "monthly fee."
    ],
    "A24": [
        "Scheduled maintenance is excluded from the uptime calculation, unlike an outage. It is "
        "announced at least 72 hours in advance and happens on Sundays between 02:00 and 04:00 UTC."
    ],
    "A25": [
        "Pro has email support on business days with a first response within 8 business hours. "
        "Enterprise has support at all hours, so for help at night and at weekends the Enterprise "
        "plan is the right choice."
    ],
    "A26": [
        "Severity 1 (production down) gets a first response within 15 minutes, severity 2 (degraded "
        "service) within 1 hour, and severity 3 (general questions) within 4 hours."
    ],
    "A27": [
        "Acme Cloud publishes a written incident report within 5 business days. It covers the "
        "timeline, the root cause and the steps taken to prevent it happening again."
    ],
    "A28": [
        "98.5% is below 99.0%, so the 25% tier applies. On the $49 Pro price that's about $12.25, "
        "and it must be claimed within 30 days of the end of the affected month."
    ],
    "A29": [
        "A Starter customer has the community forum, with no guaranteed response time. An "
        "Enterprise customer gets support at all hours, and a production-down incident gets a first "
        "response within 15 minutes."
    ],
    "A30": [
        "Starter has no automatic backups. Pro takes a daily backup and keeps it for 14 days. "
        "Enterprise backs up every 6 hours and keeps each backup for 90 days."
    ],
    "A31": [
        "An Owner manages billing, members and all projects; an Editor can deploy and change "
        "projects but can't see billing; a Viewer has read-only access. Give the auditor the Viewer "
        "role."
    ],
    "A32": [
        "Starter has no audit log. Pro keeps audit logs for 30 days and Enterprise for 1 year. The "
        "log records every login, deployment, permission change and API key creation."
    ],
    "A33": [
        "Restores take about 10 minutes per 50 GB, so roughly 50 minutes for 250 GB. Pro takes a "
        "backup every day and keeps each for 14 days, so you can go back up to two weeks."
    ],
    "A34": [
        "Only the account Owner can manage billing; Editors cannot see billing and Viewers are "
        "read-only. Invoices are emailed to the Owner."
    ],
    "A35": [
        "If you delete a project, its data leaves live systems within 24 hours and all backups within "
        "35 days. If you close the account, everything is deleted within 60 days. If the trial runs "
        "out, the data is kept for 30 days and then deleted."
    ],
    "A36": [
        "Monthly plans can be refunded in full only within 7 days of the first payment. Annual plans "
        "can be refunded in full within 30 days; after that you get the unused full months back "
        "minus a 15% early-termination fee."
    ],
    "A37": [
        "Refunds go back to your original payment method within 5 to 10 business days. Overage "
        "charges and one-off add-ons are never refundable."
    ],
    "A38": [
        "An upgrade takes effect immediately and you're charged the price difference for the rest of "
        "the billing cycle at once. A downgrade waits until the start of the next billing cycle, and "
        "you can't downgrade while your usage is above the lower plan's limits."
    ],
    "A39": [
        "The account Owner can cancel at any time from the billing page. Cancelling stops future "
        "charges, but it doesn't give you a refund outside the refund windows."
    ],
    "A40": [
        "You can pay with credit cards, debit cards or UPI, and Enterprise customers can also pay by "
        "bank transfer against an invoice. Invoices are due within 15 days."
    ],
    "A41": [
        "Monthly plans are billed on the same date each month as your original sign-up, and annual "
        "plans are billed once a year. Invoices are emailed to the account Owner and are due within "
        "15 days."
    ],
    "A42": [
        "Not right away. You can't downgrade while your usage is above the lower plan's limits, and "
        "Starter includes only 10 GB of storage, so you'd first need to reduce your data to 10 GB. "
        "After that the downgrade takes effect at the next billing cycle."
    ],
    "A43": [
        "No, requests rejected with a 429 are not billed. Pro allows 600 requests per minute, and an "
        "upgrade takes effect immediately, with the price difference charged at once."
    ],
    "A44": [
        "A service credit is applied against your next invoice. It is never paid out as cash, and it "
        "can't exceed 50% of the monthly fee."
    ],
    "A45": [
        "If the account is paused after failed payments, data is kept for 30 days before deletion. "
        "If you close the account yourself, all data is deleted within 60 days."
    ],
    "A46": [
        "Pro keeps backups for 14 days, has no single sign-on and makes two-factor authentication "
        "optional. Enterprise keeps backups for 90 days, includes single sign-on and makes two-factor "
        "authentication mandatory for every member, which suits a regulated firm better."
    ],
    "A47": [
        "Starter has no automatic backups and no audit log. Pro takes daily backups kept for 14 days "
        "and keeps audit logs for 30 days."
    ],
    "A48": [
        "The bill starts with the $12 Starter price. Starter includes 10 GB of storage, so 20 GB is "
        "overage at $0.08 per GB, which is $1.60, billed at the end of the billing cycle: $13.60 "
        "before tax."
    ],
    "A49": [
        "Pro includes 200 GB and Enterprise 5 TB. Staying on Pro at 500 GB means 300 GB of overage "
        "at $0.08 per GB per month, which is $24 a month."
    ],
    "A50": [
        "Pro commits to 99.9% uptime and its largest credit is 25%. Enterprise commits to 99.99% and "
        "its largest credit is 50%."
    ],
    "A51": [
        "A Pro account can have up to 25 API keys. Each key creation is recorded in the audit log, "
        "and Pro keeps that log for 30 days."
    ],
    "A52": [
        "Yes. Starter's limit is 60 requests per minute and a key may burst 20% above it (72 per "
        "minute) for up to 10 seconds, so short spikes of 70 are covered."
    ],
    "A53": [
        "Starter allows single uploads of at most 100 MB, so anything bigger must use multipart, "
        "which splits files into parts of 8 MB to 64 MB. At 8 MB, a 400 MB file needs 50 parts."
    ],
    "A54": [
        "Starter has no uptime commitment and only community support with no guaranteed response "
        "time. Pro commits to 99.9% uptime and gives email support with a first response within 8 "
        "business hours."
    ],
    "A55": [
        "Every login, deployment, permission change and API key creation is written to the audit log, "
        "and on Enterprise the log is kept for 1 year, so you could look back up to a year."
    ],
    "A56": [
        "Acme Cloud prices exclude tax, and customers in India are charged 18% GST on top, so $49 "
        "becomes $57.82. You can add a valid GST number to your account so it appears on invoices."
    ],
    "A57": [
        "Pro commits to 99.9% uptime and backs up once a day; Enterprise commits to 99.99% and backs "
        "up every 6 hours. A business that can't lose more than a few hours of data needs Enterprise."
    ],
    "A58": [
        "No. 400 requests a minute all day is 576,000 requests, far above Pro's 250,000 requests per "
        "day per key, even though 400 per minute is within the 600 per-minute limit. Enterprise has "
        "no daily cap."
    ],
    "A59": [
        "Yes: scheduled maintenance on Sundays between 02:00 and 04:00 UTC doesn't count against the "
        "SLA. A service credit is applied against your next invoice, never as cash."
    ],
    "A60": [
        "Starter allows only 2 projects and 100 MB uploads, so it fails both. Pro allows 15 projects "
        "and single uploads up to 2 GB, for $49 a month, so Pro is the cheapest plan that does both."
    ],
}

WRONG_ANALYTICAL = {
    "A01": [
        "Starter includes 10 GB of storage and 100 GB of bandwidth; Pro has 200 GB of storage and "
        "2 TB of bandwidth. I'd recommend Starter and paying the overage.",
        "Starter has 50 GB of storage and 500 GB of bandwidth, Pro 200 GB and 1 TB. Pro suits the shop.",
    ],
    "A02": ["Pro gives 100 GB of storage and 10 projects; Enterprise gives 1 TB and 50 projects."],
    "A03": ["Annual billing gives 10% off: Starter is $12 a month and Pro $49 a month before the discount."],
    "A04": ["When the trial ends your data is deleted immediately unless you add a credit card."],
    "A05": ["Storage overage is $0.10 per GB and bandwidth $0.05 per GB, charged immediately."],
    "A06": ["The trial lasts 14 days on the Pro plan, and a credit card is required to start it."],
    "A07": [
        "Starter has community support, Pro has email support and Enterprise a dedicated support "
        "engineer. A team wanting a named person should pick Pro.",
    ],
    "A08": [
        "Pro allows 25 projects, so Pro at $49 a month is enough. I recommend Pro.",
        "Only Enterprise has unlimited projects, but I'd choose Pro, which allows 15 projects, and "
        "split clients across two accounts; Enterprise starts at $499.",
    ],
    "A09": ["Starter is $12 a month and annual billing gives 15% off; both are billed on the 1st of the month."],
    "A10": ["Yes, Enterprise is a fixed $299 per month, billed monthly."],
    "A11": [
        "Pro and Enterprise both include single sign-on, and two-factor authentication is optional "
        "on every plan. Pro is the best choice for you.",
    ],
    "A12": ["Starter includes 10 GB, Pro 100 GB and Enterprise 1 TB; overage is $0.05 per GB."],
    "A13": ["Starter allows 60 requests per minute and 1,000 per day; Enterprise allows 600 per minute and 100,000 per day."],
    "A14": ["Limits are shared across the whole account. Starter allows 3 keys, Pro 10 and Enterprise 50."],
    "A15": ["A key can exceed its limit by 50% for up to a minute; the allowance refills every hour."],
    "A16": ["Single uploads can be 1 GB on Starter, 5 GB on Pro and 100 GB on Enterprise, so a 500 MB video just uploads normally."],
    "A17": ["Pro customers can get double their limit for 30 days by asking in the dashboard; Enterprise has no limits."],
    "A18": ["You get HTTP 503, and those requests are still billed and count toward your daily total."],
    "A19": [
        "Pro allows 600 requests per minute and 2 GB uploads; Enterprise 6,000 per minute and 50 GB "
        "uploads. Pro is the best choice, since the files can be compressed.",
        "Pro allows 1,000 requests per minute and 20 GB uploads, so Pro works fine.",
    ],
    "A20": ["Starter: 1,000 requests a day and 1 key. Pro: 100,000 a day and 10 keys."],
    "A21": [
        "Pro commits to 99.9% and Enterprise to 99.99%, and Starter has a 99% commitment, so a "
        "Starter customer can claim a 10% credit.",
    ],
    "A22": ["On Pro, any uptime below 99.9% earns a 50% credit, paid as a refund within 60 days."],
    "A23": ["Enterprise credits are 5%, 15% and 25%, and you can take them as cash."],
    "A24": ["Maintenance counts as downtime. It is announced 24 hours ahead and happens on Saturdays at midnight."],
    "A25": [
        "Pro answers within 8 business hours and Enterprise at all hours, but Pro is the best choice "
        "for most companies, including this one.",
        "Pro answers within 24 hours and Enterprise within 4 hours on weekdays.",
    ],
    "A26": ["Severity 1 gets a response within 1 hour, severity 2 within 4 hours and severity 3 within 24 hours."],
    "A27": ["Acme Cloud sends an email summary within 30 days covering the affected customers."],
    "A28": [
        "98.5% is between 99.0% and 99.9%... so the 10% credit applies, about $4.90, claimable within 30 days.",
        "Below 99.0% Pro earns 50%, and it must be claimed within 60 days.",
    ],
    "A29": ["Starter gets email support within 24 hours; Enterprise gets a phone line with a 1-hour response."],
    "A30": ["Starter has weekly backups kept 7 days, Pro daily backups kept 30 days, Enterprise hourly backups kept a year."],
    "A31": [
        "An Owner manages billing, an Editor deploys and changes projects, a Viewer has read-only "
        "access. I'd recommend the Editor role for the auditor.",
        "Owners manage billing and Editors manage members; Viewers can comment. Give them Viewer.",
    ],
    "A32": ["All plans keep audit logs for 90 days, and only logins are recorded."],
    "A33": ["Restoring takes about an hour per 100 GB, and Pro keeps backups for 30 days."],
    "A34": [
        "Owners and Editors can manage billing; Editors can see billing too. Invoices are posted in the dashboard.",
    ],
    "A35": ["Deleted projects are removed within 7 days, closed accounts within 30 days, and trial data is deleted at once."],
    "A36": ["Monthly plans are refundable within 14 days and annual plans within 60 days, with no fee afterwards."],
    "A37": [
        "Refunds go back to your original payment method within 5 to 10 business days. Overage "
        "charges are refundable if you ask within 30 days.",
        "Refunds come as account credit within 30 days; nothing is excluded.",
    ],
    "A38": [
        "Upgrades take effect immediately and you pay the difference; downgrades take effect "
        "immediately too, with a pro-rated refund.",
    ],
    "A39": ["Any member can cancel, and cancelling gives an automatic pro-rated refund."],
    "A40": ["Acme Cloud accepts credit cards and PayPal; invoices are due within 30 days."],
    "A41": ["All plans are billed on the 1st of each month, and invoices are due within 30 days."],
    "A42": [
        "Yes, you can downgrade right away; it takes effect at the next billing cycle.",
        "No, you can't: Starter only includes 5 GB of storage.",
    ],
    "A43": ["Rejected requests are billed at the normal rate. Pro allows 600 requests per minute from the next billing cycle."],
    "A44": [
        "The credit is applied to your next invoice, but it can also be paid as cash on request, up "
        "to 50% of the monthly fee.",
        "Credits are refunded to your card and can cover the whole monthly fee.",
    ],
    "A45": ["A paused account's data is kept for 7 days and a closed account's for 90 days."],
    "A46": ["Pro keeps backups 30 days and Enterprise a year; both make two-factor authentication mandatory."],
    "A47": ["Starter keeps backups for 7 days and audit logs for 7 days; Pro keeps both for 30 days."],
    "A48": ["The bill is $12 plus 30 GB × $0.08 = $2.40, so $14.40, charged up front."],
    "A49": ["Pro includes 1 TB, so 500 GB has no overage; Enterprise includes 10 TB."],
    "A50": ["Pro commits to 99.5% with a maximum credit of 10%; Enterprise commits to 99.9% with a maximum of 30%."],
    "A51": ["A Pro account can have unlimited keys, and key creation is logged for a year."],
    "A52": ["No: the burst allowance is 10% for one second, so 70 per minute gets a 429."],
    "A53": ["Starter must use multipart above 1 GB, with parts of 5 MB to 5 GB."],
    "A54": ["Starter has a 99% uptime commitment and email support; Pro has 99.99% and phone support."],
    "A55": ["Only logins are recorded, and the log is kept for 30 days."],
    "A56": ["Prices include tax; the difference is a 12% service fee, and you can add a VAT number."],
    "A57": [
        "Pro commits to 99.9% and backs up daily; Enterprise commits to 99.99% and backs up every 6 "
        "hours. Pro is the best choice because daily backups are enough.",
    ],
    "A58": [
        "Yes, 400 per minute is within Pro's 600 per minute, and Pro has no daily cap.",
        "Pro allows 1,000,000 requests per day, so it is fine.",
    ],
    "A59": ["No, all downtime counts. Credits are refunded to your card."],
    "A60": [
        "Starter allows 2 GB uploads and 5 projects, so Starter at $12 a month is the best choice.",
        "Pro allows 1 GB uploads, so the cheapest plan that works is Enterprise at $499.",
    ],
}

CORRECT.update(CORRECT_ANALYTICAL)
WRONG.update(WRONG_ANALYTICAL)

#: Answers that must trip a ``forbidden`` pattern (a specific likely wrong claim).
MUST_BE_FORBIDDEN = {
    "S13": [WRONG["S13"][1]],
    "S35": WRONG["S35"],
    "S50": [WRONG["S50"][1]],
    "S51": WRONG["S51"],
    "S59": WRONG["S59"],
    "S60": WRONG["S60"],
    "M10": [WRONG["M10"][0]],
    "M22": WRONG["M22"],
    "M25": WRONG["M25"],
    "M26": WRONG["M26"],
    "M27": WRONG["M27"],
    "M31": [WRONG["M31"][0]],
    "M32": [WRONG["M32"][1]],
    "M38": [WRONG["M38"][0]],
    "M47": WRONG["M47"],
    "M48": WRONG["M48"],
    "M56": WRONG["M56"],
    "M65": WRONG["M65"],
    "M75": WRONG["M75"],
    "A01": [WRONG["A01"][0]],
    "A07": WRONG["A07"],
    "A08": WRONG["A08"],
    "A11": WRONG["A11"],
    "A19": [WRONG["A19"][0]],
    "A21": WRONG["A21"],
    "A25": [WRONG["A25"][0]],
    "A28": [WRONG["A28"][0]],
    "A31": [WRONG["A31"][0]],
    "A34": WRONG["A34"],
    "A37": [WRONG["A37"][0]],
    "A38": WRONG["A38"],
    "A42": [WRONG["A42"][0]],
    "A44": [WRONG["A44"][0]],
    "A57": WRONG["A57"],
    "A58": [WRONG["A58"][0]],
    "A60": [WRONG["A60"][0]],
}


def _cases(samples):
    return [(qid, answer) for qid, answers in samples.items() for answer in answers]


# --------------------------------------------------------------------------- #
# The set as a whole
# --------------------------------------------------------------------------- #


def test_counts_and_ids():
    assert len(SIMPLE_QUERIES) == 60
    assert len(MODERATE_QUERIES) == 80
    assert [q.id for q in SIMPLE_QUERIES] == _ids("S", 1, 60)
    assert [q.id for q in MODERATE_QUERIES] == _ids("M", 1, 80)
    assert len(ANALYTICAL_QUERIES) == 60
    assert [q.id for q in ANALYTICAL_QUERIES] == _ids("A", 1, 60)
    assert len(BY_ID) == 200
    assert V3_QUERIES == SIMPLE_QUERIES + MODERATE_QUERIES + ANALYTICAL_QUERIES


def test_categories_and_sources():
    for query in SIMPLE_QUERIES[:30]:
        assert (query.category, query.source) == ("simple_factual", "general knowledge"), query.id
    for query in SIMPLE_QUERIES[30:]:
        assert query.category == "document", query.id
        assert query.source in SAMPLE_DOCS, query.id
    for query in MODERATE_QUERIES:
        assert query.category == "moderate_reasoning", query.id
    for query in MODERATE_QUERIES[:40]:
        parts = [part.strip() for part in query.source.split(",")]
        assert parts and all(part in SAMPLE_DOCS for part in parts), query.id
    for query in MODERATE_QUERIES[40:]:
        assert query.source == "general knowledge", query.id
    for query in ANALYTICAL_QUERIES:
        assert query.category == "moderate_reasoning", query.id
        parts = [part.strip() for part in query.source.split(",")]
        assert parts and all(part in SAMPLE_DOCS for part in parts), query.id


def test_analytical_questions_have_two_to_four_key_facts_and_use_every_document():
    for query in ANALYTICAL_QUERIES:
        assert 2 <= len(query.rubric.key_facts) <= 4, query.id
    used = Counter(part.strip() for query in ANALYTICAL_QUERIES for part in query.source.split(","))
    assert set(used) == SAMPLE_DOCS
    assert min(used.values()) >= 10


def test_every_document_is_used_in_both_document_groups():
    simple_docs = {query.source for query in SIMPLE_QUERIES[30:]}
    moderate_docs = {
        part.strip() for query in MODERATE_QUERIES[:40] for part in query.source.split(",")
    }
    assert simple_docs == SAMPLE_DOCS
    assert moderate_docs == SAMPLE_DOCS
    assert max(Counter(query.source for query in SIMPLE_QUERIES[30:]).values()) <= 6


def test_no_duplicate_questions_and_none_from_earlier_sets():
    def canon(text):
        return " ".join(text.lower().split())

    texts = [canon(query.query) for query in V3_QUERIES]
    assert len(set(texts)) == len(texts)
    earlier = {canon(query.query) for query in COMPETITIVE_QUERIES + FRESH_QUERIES}
    assert not earlier.intersection(texts)
    assert not {query.id for query in COMPETITIVE_QUERIES + FRESH_QUERIES} & set(BY_ID)


def test_document_references_quote_the_documents_exactly():
    text = {
        name: " ".join((DOCS_DIR / name).read_text(encoding="utf-8").split()) for name in SAMPLE_DOCS
    }
    for query in V3_QUERIES:
        parts = [part.strip() for part in query.source.split(",")]
        if query.source == "general knowledge":
            assert '"' not in query.rubric.reference, query.id
            continue
        quotes = re.findall(r'"([^"]+)"', query.rubric.reference)
        assert quotes, query.id
        for quote in quotes:
            assert any(quote in text[part] for part in parts), (query.id, quote)


def test_every_question_has_a_reference_and_key_facts():
    for query in V3_QUERIES:
        assert query.rubric.reference.strip()
        assert query.rubric.key_facts
        labels = [f.label for f in query.rubric.key_facts + query.rubric.extra_facts]
        assert len(labels) == len(set(labels)), query.id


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
def test_likely_wrong_claim_trips_a_forbidden_pattern(qid, answer):
    result = evaluate(answer, BY_ID[qid].rubric)
    assert result.forbidden_found, qid
    assert not result.correct


@pytest.mark.parametrize("query", V3_QUERIES, ids=lambda query: query.id)
def test_reference_answer_is_marked_correct(query):
    result = evaluate(query.rubric.reference, query.rubric)
    assert result.correct, (query.id, result.facts_missing, result.forbidden_found)


@pytest.mark.parametrize("query", SIMPLE_QUERIES + MODERATE_QUERIES, ids=lambda query: query.id)
def test_repeating_the_question_satisfies_no_key_fact(query):
    text = normalize(query.query)
    matched = [fact.label for fact in query.rubric.key_facts if has_fact(text, fact)]
    assert not matched, (query.id, matched)
    assert not evaluate(query.query, query.rubric).correct


@pytest.mark.parametrize("query", ANALYTICAL_QUERIES, ids=lambda query: query.id)
def test_repeating_an_analytical_question_is_not_correct(query):
    # These questions name plans and features, so a single key fact may appear in
    # the question itself; repeating the question must still never pass.
    text = normalize(query.query)
    matched = [fact.label for fact in query.rubric.key_facts if has_fact(text, fact)]
    assert len(matched) < len(query.rubric.key_facts), (query.id, matched)
    assert not evaluate(query.query, query.rubric).correct


@pytest.mark.parametrize("query", V3_QUERIES, ids=lambda query: query.id)
def test_empty_answer_is_incorrect(query):
    result = evaluate("   ", query.rubric)
    assert not result.answered and not result.correct


def test_numbers_are_not_found_inside_longer_numbers():
    assert not evaluate("A Pro key allows 250 times more.", BY_ID["M05"].rubric).correct
    assert not evaluate("The credit is $800.", BY_ID["M14"].rubric).correct
    assert not evaluate("The credit is $4.95.", BY_ID["M12"].rubric).correct
    assert not evaluate("Uptime commitment: 99.999%.", BY_ID["S43"].rubric).correct
    assert not evaluate("It arrives at 22:30.", BY_ID["M35"].rubric).correct
    assert not evaluate("Gone by 16 March.", BY_ID["M59"].rubric).correct


def test_clock_times_respect_am_and_pm():
    assert not evaluate("It starts at 7:30 PM IST.", BY_ID["M16"].rubric).correct
    assert evaluate("It starts at 07:30 IST.", BY_ID["M16"].rubric).correct
    assert not evaluate("It arrives at 12:35 AM.", BY_ID["M43"].rubric).correct
    assert evaluate("It lands at 0600 hrs.", BY_ID["M52"].rubric).correct
