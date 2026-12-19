"""Bill text formatting helpers for the offline mini billing fixture."""

CURRENCY_SYMBOL = "¥"


def format_amount(amount: float) -> str:
    """Format a monetary amount with the currency symbol and two decimals."""
    # BUG: 只保留 1 位小数，12.5 会显示成 ¥12.5 而不是 ¥12.50。
    return f"{CURRENCY_SYMBOL}{amount:.1f}"


def format_invoice(customer: str, subtotal: float, total: float) -> str:
    """Return a small invoice block for *customer*."""
    return (
        f"客户: {customer}\n"
        f"小计: {format_amount(subtotal)}\n"
        f"合计: {format_amount(total)}"
    )
