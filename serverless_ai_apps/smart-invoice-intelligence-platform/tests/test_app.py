import os
import sys
from decimal import Decimal
from types import SimpleNamespace

os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as invoice_app  # noqa: E402


class FakeMessages:
    def __init__(self, text):
        self.text = text
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=self.text)])


def test_extract_and_validate(monkeypatch):
    fake = FakeMessages('Here you go: {"invoice_number": "INV-1", "vendor_name": "Acme", '
                        '"invoice_date": "2026-01-01", "due_date": "2026-01-31", "currency": "USD", '
                        '"subtotal": 100, "tax_amount": 10, "total_amount": 110, "po_number": null, '
                        '"line_items": [{"description": "Widget", "quantity": 2, "unit_price": 50, '
                        '"total": 100}], "confidence": 0.95}')
    monkeypatch.setattr(invoice_app, "_claude_client", SimpleNamespace(messages=fake))

    fields = invoice_app.extract_invoice_fields("INVOICE INV-1 Acme total 110")
    assert fake.calls[0]["model"] == invoice_app.BEDROCK_MODEL_ID
    invoice = invoice_app.build_invoice("inv-1", fields)
    assert invoice.total_amount == Decimal("110")
    assert invoice_app.validate_invoice(invoice) == []

    invoice.total_amount = Decimal("999")
    assert "total_mismatch" in invoice_app.validate_invoice(invoice)


def test_refusal_raises(monkeypatch):
    refusing = SimpleNamespace(create=lambda **k: SimpleNamespace(stop_reason="refusal", content=[]))
    monkeypatch.setattr(invoice_app, "_claude_client", SimpleNamespace(messages=refusing))
    try:
        invoice_app.extract_invoice_fields("x")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_upload_requires_auth():
    from fastapi.testclient import TestClient
    client = TestClient(invoice_app.app)
    assert client.get("/health").status_code == 200
    assert client.post("/invoices/upload").status_code in (401, 403)
