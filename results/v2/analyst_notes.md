Written by hand on 5 December 2026 after the run, from the saved records. Sections 1 to 12 above are generated from the records and contain measurements only. This section adds what reading the answers showed, the answers to the five questions the benchmark was run for, and what a reader should know before quoting any figure. Statements here are marked *measured* (computed from the saved records), *interpretation* or *estimate*.

### 13.1 The run

- *Measured.* 160 of 160 scheduled runs completed in one session (12:20 to 14:03 local time, exit code 0). No run was repeated, no mark was changed, and the benchmark did not stop early. No run ended on a provider rate limit.
- *Measured.* Two runs produced no answer: `B14` with always-large and with fixed large + RAG. Both are counted as not answered and incorrect, and their cost is in the totals.
- *Measured.* After the run every fingerprinted file matches `pre_run_fingerprints.txt` except one (see 13.7), and the ten V1 baseline files match `results/v1_baseline/SHA256SUMS.txt`.

### 13.2 The five questions

**1. Does NeuroRoute save more computation than it spends on routing decisions?**

In money, yes. In tokens, no.

- *Measured.* Over 40 questions NeuroRoute cost $0.045132 against $0.094442 for fixed large + RAG (52% less) and $0.091665 for always-large (51% less). Its routing decisions cost $0.000098 in model calls (one estimator call in 40 questions) and 224 ms of local time per question. Verifiers on first attempts cost $0.004277 and later attempts $0.004662. Routing, verification and later attempts together are $0.009037, against a saving of $0.049311 over fixed large + RAG.
- *Measured.* NeuroRoute used **more** tokens and more model calls than every baseline: 44,049 tokens and 54 calls, against 37,737 tokens and 43 calls for fixed large + RAG (17% more tokens, 26% more calls). The saving comes from where the tokens go: 11 large-model calls (10,887 tokens) instead of 43 (37,737 tokens), with the rest on the small model (24 calls, 11,002 tokens) and the medium model (19 calls, 22,160 tokens).
- *Measured.* The provider's reported compute time is 37.7 s for NeuroRoute, 40.9 s for fixed large + RAG and 43.0 s for always-large.
- *Interpretation.* "Computation" is saved only when it is weighted by the price of the model that does it. Anyone who counts tokens or calls will find NeuroRoute spends more.

**2. Does V2 reduce cost and token consumption compared with V1?**

Yes, on the original 20 questions.

- *Measured.* Cost $0.043548 to $0.023833 (45% less); tokens 53,157 to 23,338 (56% less); model calls 49 to 28; large-model calls 10 to 6; escalations 9 to 1; correct 18 to 20.
- *Measured.* The fixed pipelines did not change between the two runs, yet fixed large + RAG went from 17 to 19 correct and from 21,536 to 19,483 tokens, and always-small from 13 to 12 correct. That is how much one run differs from another with no change at all.
- *Interpretation.* The cost and token reduction is far larger than that run-to-run variation. The gain of two correct answers is not: it is the same size as the baseline's own drift. V2 was also developed with the V1 results on these 20 questions in view, so this set is not independent evidence. The fresh set is, and there NeuroRoute cost $0.021299 against $0.046322 for fixed large + RAG (54% less) with 19 of 20 correct.
- *Estimate against measurement.* The pre-run estimate for these 20 questions was 26 calls and $0.021792 (pessimistic 32 calls, $0.027048). Measured: 28 calls, $0.023833, 9% above the central estimate and inside the pessimistic one.

**3. Does NeuroRoute maintain competitive accuracy against fixed large + RAG?**

Yes. The marks do not show that it is more accurate.

- *Measured.* As marked: NeuroRoute 39 of 40, fixed large + RAG 37 of 40. On the fresh set 19 against 18.
- *Measured.* The baseline's three misses are `B14` (no answer), `F09` and `F12`. NeuroRoute's one miss is `F12`.
- *Interpretation.* Two of the baseline's misses should not be read as weaker answers. `B14` failed because of this account's 1,000-token output cap on the large model (13.5). `F09` is a pattern miss (13.3): the answer states the second retry, in words the rubric did not match. Counting `F09` as correct and leaving `B14` aside, the two approaches are level: 38 of the other 39 questions each. With 40 questions and one run each, a difference of one or two answers is noise either way.
- *Measured.* NeuroRoute was not marked wrong on any question a baseline got right.

**4. Which query categories benefit from adaptive execution?**

- *Measured.* Simple facts, arithmetic, document lookups, moderate reasoning and unanswerable questions: 84% to 97% cheaper than either large-model pipeline, with equal or better marks (26 of 26 against 25 of 26 for fixed large + RAG).
- *Measured.* Complex reasoning: 27% cheaper than fixed large + RAG (7 of 8 against 6 of 8 as marked), but the median latency is 89% higher (4,029 ms against 2,132 ms).
- *Measured.* High risk: no benefit. NeuroRoute cost 26% more than fixed large + RAG and took 78% longer at the median, with the same 6 of 6 correct. This is the price of the mandatory verifier; on this set it bought no measurable accuracy.
- *Measured.* Per question, NeuroRoute was cheaper than fixed large + RAG on 30 of 40 (saving $0.056760) and dearer on 10 ($0.007449 extra). All 10 are complex or high-risk questions.

**5. Where does NeuroRoute remain inefficient?**

1. **The verifier changed no outcome.** *Measured.* 10 verifier calls cost $0.004811 (11% of NeuroRoute's cost). In 9 the first answer was already marked correct; in the tenth (`F12`) the answer stayed wrong. *Interpretation.* The router cannot know this in advance and the verifier is a safety measure, but this run gives no evidence that it improves marks.
2. **One high-risk question was missed.** *Measured.* `F16` (a legal erasure request with a possible fine) was classified medium risk, answered by the small model without a verifier and accepted at confidence 1.00. The answer was marked correct. 5 of 6 high-risk questions were found; no false alarms.
3. **Arithmetic questions triggered retrieval.** *Measured.* `B14` and `F14` matched the knowledge base at 0.51 and 0.41 (cut-off 0.35) and fetched passages about API rate limits. On `F14` the first answer was already correct but scored 0.741 against the 0.75 threshold, because the irrelevant passages gave a low grounding score. It was escalated to the large model with a verifier and cost $0.004104 against $0.002890 for fixed large + RAG.
4. **Complexity was set too low on 6 of 28 scored questions** (`B09`, `B10`, `B13`, `B14`, `F13`, `F14`). *Measured.* All six were still marked correct. `B14` was cut off at its output limit on the first attempt and needed a second.
5. **`F12`: a retrieval miss the recovery step did not catch.** *Measured.* The passage with the Pro plan's first-response time ("Support response times") was not among the four passages fetched, for NeuroRoute and for fixed large + RAG alike. NeuroRoute's check for unread passages concluded that none mentioned the missing part, which is wrong: that passage exists. NeuroRoute spent $0.004637 (large model and verifier) on a partial answer. Its own label was "partial", not "accepted", so it did not present the answer as complete.
6. **Paying for a stronger model where the small one sufficed.** *Measured.* On 9 questions the small model alone was marked correct and NeuroRoute used a stronger model: $0.028904 against $0.001782. Four of the nine are high-risk questions, where the stronger model and verifier are mandatory.
7. **Cost is concentrated.** *Measured.* The 10 questions that touched the large model account for $0.037604, 83% of NeuroRoute's cost.
8. **Latency.** *Measured.* NeuroRoute's median (962 ms) is 79% above always-small (537 ms); it was slower than always-small on 38 of 40 questions and slower than fixed large + RAG on 19 of 39. The local estimate adds 224 ms per question, of which 217 ms is the query embedding. Its slowest run (`B11`, 40.9 s) lost 37 s waiting for the large model's rate limit after a reply with no text.
9. **Always-small is ten times cheaper.** *Measured.* $0.004417 for 22 of 40 correct, or $0.000201 per correct answer against NeuroRoute's $0.001157. Where 55% accuracy is acceptable, no routing is the cheapest option.

### 13.3 Marks that reading the answers puts in doubt

Under rule 1 of the protocol no mark was changed. Every table above uses the marks as the rubric gave them.

- **`F09`, fixed large + RAG: marked wrong, arguably correct.** The document says the payment is retried "after 3 days and again after 7 days". The answer says "Second retry after 7 more days (Day 10)". The rubric's pattern expects "7 days" with nothing in between and did not match "7 more days". The answer states the fact; it reads the ambiguous sentence as seven further days. This understates the baseline by one answer, in NeuroRoute's favour.
- **`F12`, NeuroRoute: one fact marked missing that is present.** The answer says the Enterprise plan "blows the $100 budget by roughly five times"; the pattern for "Enterprise is over the budget" did not match that wording. The verdict is unaffected: the first-response time is genuinely missing.

Scope of this check: the full text of seven answers was read (`F12` and `F09` for NeuroRoute and fixed large + RAG, `F13` always-large, `B17` and `F16` NeuroRoute), and the missing-fact list of every answered run marked wrong was reviewed. The other wrong marks are baselines without retrieval missing facts that are only in the sample documents. Answers marked correct were not all re-read, so a wrong answer marked correct cannot be ruled out.

### 13.4 Counting of failed model calls

Section 9 counts a model call as failed when its step ended without an answer. A reply with no text that was recovered inside the same step is not in that column. *Measured from the saved events:* there were six such recovery calls, all on the large model: NeuroRoute 1 (`B11`), fixed large + RAG 3 (`B11`, `B14`, `F09`), always-large 2 (`B14`, `F13`). Spend on calls that returned no text: NeuroRoute $0.004101, fixed large + RAG $0.013301, always-large $0.008290. These amounts are inside the cost totals.

### 13.5 The large model's output cap shapes the comparison

- *Measured.* On this account the large model accepts 1,000 output tokens per request and per minute. In eight large-model calls the whole allowance went to hidden reasoning or the answer was cut off. The engine's existing recovery sent the request once more at low reasoning effort; that second call had to wait for the per-minute allowance, 37 s to 60 s each time, which is the "time lost in resent calls" in section 5.
- *Measured.* Both `B14` failures and every baseline run that took longer than 45 s (`B11`, `B14`, `F09`, `F13`) come from this.
- *Interpretation.* The large-model pipelines call that model 42 and 43 times and NeuroRoute 11 times, so the cap hurts the baselines more. That is a real advantage of routing on a rate-limited account, but it is specific to this account. *Estimate:* with a higher cap the baselines would probably have answered `B14` and shown a lower P95; their cost would change little. The medians without resent calls (NeuroRoute 954 ms, fixed large + RAG 1,131 ms, always-large 1,154 ms, always-small 537 ms) are the fairer latency comparison.
- The 62 s pause between large-model runs is the benchmark's own waiting and is in no latency figure.

### 13.6 Other work on the same machine during the run

From about 12:31 (run 21 onwards) unrelated offline development ran on this machine in a separate folder: test suites at idle priority, offline simulations, a local preview server, and a few read-only status checks of this run's log. It made no API call and changed no file in this project.

- *Measured.* Query embedding took a median of 163 ms in the first 20 runs (10 timings) and 203 ms afterwards (70 timings); the slowest was 671 ms.
- *Interpretation.* The local timings in section 6 may be overstated by up to a few tens of milliseconds per question for the two approaches that embed the query (NeuroRoute and fixed large + RAG). The first 20 runs are also the five simplest questions, so the two periods cannot be compared cleanly. Model-call time is network and provider time and is not affected. Cost, tokens and marks are not affected.

### 13.7 One fingerprinted file changed

`app/tracking/analysis_v2.py` was edited at 12:25, five minutes after the run started. It only turns the saved records into the tables and this report. The engine does not import it, and it plays no part in producing or marking an answer: each record, with its mark, was saved by the run itself as it happened. All other fingerprinted files (engine, prompts, configuration, both rubric files, the sample documents) are unchanged.

### 13.8 What is measured and what is not

- **Measured:** every figure in sections 2 to 10 and every figure marked *measured* here.
- **List-price calculation, not an invoice:** all costs (tokens reported by the provider multiplied by the list prices in section 1).
- **Estimates:** the pre-run estimate quoted in section 3; the statement in 13.5 about a higher output cap.
- **Interpretation:** the alternative reading of the marks in 13.2 (question 3) and 13.3.
- **Not measured:** variance (one run per question), behaviour on other knowledge bases, latency without this account's rate limits, and anything about custom uploads or feedback-driven optimization, which were not part of the engine under test.

### 13.9 Recommendation: is the core architecture ready to freeze?

Yes.

- On the fresh, unseen questions the five-stage pipeline matched fixed large + RAG on marks (19 against 18 of 20) at 54% lower cost. Over all 40 questions it had no failed run, no fallback answer and two escalations. Routing decisions themselves cost almost nothing.
- The weaknesses found are calibration inside existing stages, not faults in the architecture: one missed high-risk question, a knowledge-base cut-off that lets arithmetic questions retrieve, a grounding score that penalised a correct answer, the unread-passage check on `F12`, and a verifier whose benefit this run could not show.
- None of these should be adjusted against these 40 questions. They are now development data. Any change to them would need a new unseen set and a new run before its effect could be claimed.
- The figures in this report describe the engine as fingerprinted before the run. Features added afterwards would need their own live measurement before these figures are quoted for them.
