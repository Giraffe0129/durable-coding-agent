"""Order discount and tax calculation for the offline mini billing fixture."""

# benchmark marker: alpha

TAX_RATE = 0.08
DISCOUNT_THRESHOLD = 100.0
DISCOUNT_AMOUNT = 10.0


def discount_for(subtotal: float) -> float:
    """Return the full-reduction discount: 满 100 减 10."""
    # BUG: 满减边界写错，恰好 100 元时也应该减 10 元。
    if subtotal > DISCOUNT_THRESHOLD:
        return DISCOUNT_AMOUNT
    return 0.0


def calculate_total(subtotal: float) -> float:
    """Calculate the tax-inclusive total after the threshold discount."""
    discounted = subtotal - discount_for(subtotal)
    return round(discounted * (1 + TAX_RATE), 2)
