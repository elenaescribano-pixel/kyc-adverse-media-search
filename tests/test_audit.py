"""Unit tests for the exportable SHA-256 audit trail."""

import csv
from datetime import datetime, timezone
import io
import json

import pytest

from kyc_search.audit import (
    DISPOSITIONS,
    AuditLogger,
    AuditValidationError,
    build_audit_record,
    verify_record,
)

FIXED_NOW = datetime(2026, 12, 24, 0, 30, 0, tzinfo=timezone.utc)


def _record(**overrides):
    base = dict(
        sequence=1,
        query="money laundering shell companies",
        index_sha256="e9a1c0d8",
        top_cited_paragraph_ids=["doj_sample_0010#P01", "doj_sample_0117#P01"],
        kyc_traffic_light="AMBER",
        analyst_disposition="Escalate EDD",
        rationale_note="Nearby acquittal reviewed by analyst.",
        now=FIXED_NOW,
    )
    base.update(overrides)
    return build_audit_record(**base)


def test_record_has_utc_and_madrid_timestamps_and_hashes():
    r = _record()
    assert r.timestamp_utc == "2026-12-24T00:30:00+00:00"
    assert r.timestamp_madrid == "2026-12-24T01:30:00+01:00"
    assert r.audit_id.startswith("AUD-") and len(r.audit_id) == 20
    assert len(r.query_sha256) == 64
    assert verify_record(r)
    assert len(r.eu_ai_act_controls_verified) == 5


def test_audit_id_is_deterministic_for_same_inputs():
    assert _record().audit_id == _record().audit_id
    assert _record().record_sha256 == _record().record_sha256
    assert _record(sequence=2).audit_id != _record().audit_id


def test_tampering_is_detected():
    r = _record()
    r.analyst_disposition = "Clear / False Positive"
    assert verify_record(r) is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"rationale_note": "short"},
        {"rationale_note": "   "},
        {"analyst_disposition": "Approve"},
        {"kyc_traffic_light": "BLUE"},
        {"query": "  "},
    ],
)
def test_invalid_signoff_is_rejected(overrides):
    with pytest.raises(AuditValidationError):
        _record(**overrides)


def test_all_three_dispositions_are_accepted():
    for d in DISPOSITIONS:
        assert _record(analyst_disposition=d).analyst_disposition == d
    assert DISPOSITIONS == ("Escalate EDD", "Clear / False Positive", "Request Ownership Docs")


def test_logger_sequence_and_json_csv_export():
    logger = AuditLogger(index_sha256="idx-sha")
    logger.log(
        query="sanctions evasion ofac",
        kyc_traffic_light="RED",
        analyst_disposition="Escalate EDD",
        rationale_note="Sanctions evasion hits confirmed.",
        top_cited_paragraph_ids=["doj_sample_0027#P01"],
        now=FIXED_NOW,
    )
    logger.log(
        query="securities fraud ponzi",
        kyc_traffic_light="AMBER",
        analyst_disposition="Request Ownership Docs",
        rationale_note="Ownership structure unclear, request documents.",
        now=FIXED_NOW,
    )
    assert len(logger) == 2
    assert [r.sequence for r in logger.records] == [1, 2]
    assert all(r.index_sha256 == "idx-sha" for r in logger.records)
    assert logger.verify_chain()

    payload = json.loads(logger.export_json())
    assert payload["record_count"] == 2
    assert payload["records"][0]["top_cited_paragraph_ids"] == ["doj_sample_0027#P01"]

    rows = list(csv.DictReader(io.StringIO(logger.export_csv())))
    assert len(rows) == 2
    assert rows[0]["analyst_disposition"] == "Escalate EDD"
    assert rows[1]["timestamp_madrid"].endswith("+01:00")


def test_empty_logger_exports_valid_files():
    logger = AuditLogger(index_sha256="idx-sha")
    assert json.loads(logger.export_json())["record_count"] == 0
    assert logger.export_csv().startswith("audit_id,")
