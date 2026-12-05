Written by hand after the run of 4 December 2026, from the saved answers. These notes change no mark and no figure above.

**What the run shows**

- Quality: NeuroRoute 18/20, fixed large + RAG 17/20, always-small 13/20. On the 19 questions all three answered, NeuroRoute and the fixed large pipeline are level at 17/19. The one-question lead comes from B14, where the fixed pipeline returned nothing. Twenty questions cannot separate 17 from 18.
- Cost: NeuroRoute cost 5% less than the fixed large pipeline over all questions (11% less on the paired 19). That is a small saving, and it is the net of two opposite effects:
  - 83% to 96% cheaper on simple, calculator and moderate questions, where it avoided the large model. On the 10 questions it answered without any large-model call it spent $0.0020 against $0.0172.
  - 33% dearer on complex questions and 63% dearer on unsupported ones, where it paid for the large model plus a verifier, or climbed through all three tiers.
- Always-small is about 19 times cheaper and about 3 times faster than NeuroRoute, and gets 5 fewer questions right. It failed every document lookup it had to guess (0/3) and invented a GPU price (B20).
- Latency: NeuroRoute was not faster than the fixed large pipeline. Its median was 46% higher (2,471 ms against 1,692 ms). Its lower P95 and mean are an effect of provider throttling, not of routing: see the next point.
- Tokens: NeuroRoute used about 2.5 times the tokens of the fixed pipeline (53,157 against 21,536), because verification, escalation and repeated retrieval context add calls. It made half as many large-model calls (10 against 20) and used 34% fewer large-model tokens, which is why its cost is still slightly lower.

**Throttling affected the latency figures**

Eight calls to the large model had to be resent by the SDK: 6 from the fixed pipeline, 2 from NeuroRoute. Those runs took 17 to 42 seconds. The benchmark records that a call was resent but not why (rate limit, timeout or server error), so the cause is not established; the pattern (only the large model, only from B11 on, where answers are long) points to the provider's limit on that model. The 20-second pause was therefore not long enough for the large model. With those runs left out, the fixed pipeline's median is 1,477 ms and P95 2,192 ms; NeuroRoute's are 2,301 ms and 5,780 ms. Either way NeuroRoute is the slower of the two. The fixed pipeline was hit more often because it calls the large model on every question.

**Weaknesses of NeuroRoute seen in this run**

1. Escalation on questions the documents cannot answer. On B06, B18, B19 and B20 it ran three attempts each (small, medium + verifier, large + verifier) and returned the same "not in the documents" answer the first attempt could have given. Those four questions cost $0.0145, a third of NeuroRoute's whole bill, against $0.0089 for the fixed pipeline.
2. A high-risk question was not recognised. B17 (warfarin and aspirin) contains none of the estimator's risk keywords, so it was treated as a simple, low-risk question and answered by the small model with no verifier. The answer was correct, but that was not ensured by the router.
3. Retrieval missed facts that are in the documents. On B06 (free trial length) and B13 (overage prices and GST) the four retrieved passages did not include the passage with the answer, so both retrieval pipelines said the information was missing. Both were marked wrong. This is a retrieval problem shared with the fixed pipeline, not a routing one.
4. The large model's 1,000-token output cap. On B14 the large model spent the whole allowance on hidden reasoning and returned no text, in both pipelines. NeuroRoute recovered by falling back to the small model with a verifier; the fixed pipeline has no fallback and failed. B11 was returned by NeuroRoute labelled "incomplete" for the same reason.
5. Complex and high-risk questions cost more than the fixed pipeline, by design: NeuroRoute adds a verifier call there.

**What NeuroRoute's label added**

All 14 answers NeuroRoute labelled "accepted" were marked correct. Both of its wrong answers (B06, B13) were labelled "low confidence". It also flagged four correct answers (the three unsupported questions and B11). The baselines return every answer, right or wrong, with no such signal. With 20 questions this is an observation, not a calibration result.

**Audit of the automatic marking**

I read 32 of the 59 answers: every run marked wrong, every answer to B06, B13, B15, B17, B18, B19 and B20, and a selection of the rest (including the cases where the small model was marked correct without documents). I found no answer marked against its content. Three marks flatter the always-small baseline and are left as marked:

- B16: it stated "25%" and "30 days" without access to the SLA. The figures match, so it is marked correct, but it was a guess.
- B18: it asserted that there is no student discount. The rubric accepts a denial; the model had no basis for it.
- B09: marked correct on the two key facts (HTTP 429, backoff) with 33% completeness; the details specific to Acme Cloud are missing.

The other 27 answers were not read; their marks rest on the patterns alone.

**Not done**

- One run per question. No repeat runs, so no variance estimate.
- No second, throttle-free run. A pause of 60 to 70 seconds would be needed to keep the large model from being resent, and would take over an hour.
- No change was made to routing, retrieval, models or rubrics after seeing these results.
