"""Worst-case cost arithmetic shared by the graph planner and the executor.

The cost of a model call has two parts:

* **Input** - known only roughly before the call. The local estimate is
  "characters / 4", padded here because the tokenizer and the hidden chat
  template add tokens we cannot see. In live calls (4 Dec 2026) the real
  input count was at most 71 tokens above the estimate for short prompts and
  within 5% of it for long ones.
* **Output** - never more than the ``max_completion_tokens`` allowance sent
  with the request, because the provider stops the model there. Hidden
  reasoning tokens are part of the completion tokens that are reported and
  billed, so the allowance covers them and they are not added a second time.

So ``padded input x input price + allowance x output price`` is an upper bound
on what a call can cost: exact on the output side, padded on the input side.
The real cost always comes from the token counts returned after the call.
"""

from __future__ import annotations

from app.config import ModelConfig

#: Smallest visible verdict worth paying a verifier for. The verifier model's
#: reasoning reserve is added on top.
VERIFIER_MIN_OUTPUT_TOKENS = 96

#: Multiplier and fixed padding applied to a local input-token estimate.
INPUT_TOKEN_MARGIN = 1.10
INPUT_TOKEN_PAD = 80


def padded_input_tokens(estimated_tokens: int) -> int:
    """Return a cautious input-token figure for budgeting."""
    return int(estimated_tokens * INPUT_TOKEN_MARGIN) + INPUT_TOKEN_PAD


def max_call_cost(model: ModelConfig, estimated_input_tokens: int, output_allowance: int) -> float:
    """Return the most one call can cost (USD), given its output allowance."""
    return model.estimate_cost(padded_input_tokens(estimated_input_tokens), output_allowance)


def affordable_output_tokens(
    model: ModelConfig,
    estimated_input_tokens: int,
    cost_available: float,
    fixed_cost_after: float = 0.0,
    cost_per_output_token_after: float = 0.0,
) -> int:
    """Return the largest output allowance whose worst-case cost fits ``cost_available``.

    Args:
        model: The model about to be called.
        estimated_input_tokens: Local estimate of the prompt size.
        cost_available: Budget left for this call and whatever must follow it.
        fixed_cost_after: Cost already committed to later calls (the input and
            output of a verifier), independent of the output of this call.
        cost_per_output_token_after: Extra cost each output token causes later
            (a verifier reads the answer, so every answer token is also a
            verifier input token).
    """
    fixed = max_call_cost(model, estimated_input_tokens, 0) + fixed_cost_after
    per_token = model.output_price_per_m / 1_000_000 + cost_per_output_token_after
    if per_token <= 0:
        return model.output_cap
    return int((cost_available - fixed) / per_token)
