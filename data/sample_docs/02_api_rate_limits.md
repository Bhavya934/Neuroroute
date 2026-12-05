# Acme Cloud: API Rate Limits

## Limits per plan

Every API key has a request limit that depends on the plan.

The Starter plan allows 60 requests per minute and 10,000 requests per day.
The Pro plan allows 600 requests per minute and 250,000 requests per day.
The Enterprise plan allows 6,000 requests per minute with no daily cap.

Limits apply per API key, not per account. An account can create up to 5 keys on Starter,
25 keys on Pro and an unlimited number on Enterprise.

## What happens when the limit is reached

A request over the limit receives HTTP status 429 with a `Retry-After` header that gives the
number of seconds to wait. Requests that receive a 429 are not billed and do not count
toward the daily total.

Clients should retry with exponential backoff: wait 1 second, then 2, then 4, up to a
maximum of 32 seconds. After five failed retries the request should be reported as failed.

## Burst allowance

Each key may briefly exceed its per-minute limit by 20% for up to 10 seconds. The burst
allowance refills after 60 seconds of traffic below the limit.

## Upload limits

A single upload request may be at most 100 MB on Starter, 2 GB on Pro and 50 GB on
Enterprise. Larger files must use the multipart upload endpoint, which splits a file into
parts of 8 MB to 64 MB.

## Requesting a higher limit

Pro customers can request a temporary increase of up to three times their limit for at most
7 days by emailing support at least 48 hours in advance. Enterprise limits are set in the
contract.
