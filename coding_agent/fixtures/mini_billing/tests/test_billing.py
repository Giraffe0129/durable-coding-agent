"""Behavioral tests for the offline mini billing fixture."""

import pytest

from billing.calculator import calculate_total, discount_for
from billing.formatter import format_amount, format_invoice


def test_small_order_has_no_discount_and_correct_tax():
    assert discount_for(60.0) == 0.0
    assert calculate_total(60.0) == pytest.approx(64.8)


def test_discount_applies_at_exact_threshold():
    assert discount_for(100.0) == 10.0
    assert calculate_total(100.0) == pytest.approx(97.2)


def test_format_amount_keeps_two_decimal_places():
    assert format_amount(12.5) == "¥12.50"
    assert format_amount(0) == "¥0.00"


def test_invoice_includes_customer_and_labels():
    invoice = format_invoice("小明", 60.0, 64.8)
    assert "客户: 小明" in invoice
    assert "小计" in invoice and "合计" in invoice
