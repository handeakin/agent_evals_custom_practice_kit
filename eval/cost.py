"""What the LLM calls would cost on the paid tier (the free tier bills $0, but the number is
still the right way to compare prompt versions).

Prices: USD per 1M tokens, standard paid tier, text input.
Source: https://ai.google.dev/gemini-api/docs/pricing (checked 2026-12-11).
Output price includes thinking tokens. Add a row when you switch models.
"""

PRICES = {
    #                          input  output
    "gemini-3.1-flash-lite": (0.25, 1.50),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """None if we don't know the model's price (add it to PRICES)."""
    if model not in PRICES:
        return None
    price_in, price_out = PRICES[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000
