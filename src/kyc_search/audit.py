"""Exportable, SHA-256 fingerprinted audit trail for analyst KYC decisions (stdlib only, no Spark/Java)."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import io
import json
from typing import Any, Iterable
from zoneinfo import ZoneInfo

from kyc_search.compliance import EU_AI_ACT_CONTROL_IDS, query_fingerprint

MADRID = ZoneInfo("Europe/Madrid")

DISPOSITIONS: tuple[str, ...] = (
    "Escalate EDD",
    "Clear / False Positive",
    "Request Ownership Docs",
)

TRAFFIC_LIGHTS: tuple[str, ...] = ("RED", "AMBER", "GREEN")

MIN_RATIONALE_CHARS = 10

CSV_COLUMNS: tuple[str, ...] = (
    "audit_id",
    "sequence",
    "timestamp_utc",
    "timestamp_madrid",
    "analyst_id",
    "query",
    "query_sha256",
    "index_sha256",
    "topic_filter",
    "top_k",
    "top_cited_paragraph_ids",
    "kyc_traffic_light",
    "kyc_base_level",
    "rules_fired",
    "eu_ai_act_controls_verified",
    "analyst_disposition",
    "rationale_note",
    "rules_version",
    "record_sha256",
)


class AuditValidationError(ValueError):
    """Raised when an analyst decision is missing a mandatory field."""


@dataclass
class AuditRecord:
    """One immutable analyst decision record."""

    audit_id: str
    sequence: int
    timestamp_utc: str
    timestamp_madrid: str
    analyst_id: str
    query: str
    query_sha256: str
    index_sha256: str
    topic_filter: str
    top_k: int
    top_cited_paragraph_ids: list[str]
    kyc_traffic_light: str
    kyc_base_level: str
    rules_fired: list[str]
    eu_ai_act_controls_verified: list[str]
    analyst_disposition: str
    rationale_note: str
    rules_version: str = "kyc-traffic-light-v1"
    record_sha256: str = field(default="")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_csv_row(self) -> dict[str, Any]:
        row = self.to_dict()
        for key in ("top_cited_paragraph_ids", "rules_fired", "eu_ai_act_controls_verified"):
            row[key] = "; ".join(row[key])
        return row


def _canonical(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_record_hash(record: AuditRecord) -> str:
    """SHA-256 over the canonical JSON of the record excluding the hash field itself."""
    payload = record.to_dict()
    payload.pop("record_sha256", None)
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def build_audit_record(
    *,
    sequence: int,
    query: str,
    index_sha256: str,
    top_cited_paragraph_ids: Iterable[str] = (),
    kyc_traffic_light: str,
    analyst_disposition: str,
    rationale_note: str,
    analyst_id: str = "analyst-session",
    topic_filter: str = "All Topics",
    top_k: int = 10,
    kyc_base_level: str | None = None,
    rules_fired: Iterable[str] = (),
    eu_ai_act_controls_verified: Iterable[str] = EU_AI_ACT_CONTROL_IDS,
    rules_version: str = "kyc-traffic-light-v1",
    now: datetime | None = None,
) -> AuditRecord:
    """Validate inputs and build a deterministic, hashed audit record.

    The audit_id is derived from SHA-256 of the sequence, timestamps, query hash, index hash and
    decision, so the same inputs always produce the same ID and any edit changes it.
    """
    disposition = (analyst_disposition or "").strip()
    if disposition not in DISPOSITIONS:
        raise AuditValidationError(f"Disposition must be one of: {', '.join(DISPOSITIONS)}.")
    rationale = " ".join((rationale_note or "").split())
    if len(rationale) < MIN_RATIONALE_CHARS:
        raise AuditValidationError(
            f"A rationale note of at least {MIN_RATIONALE_CHARS} characters is required for analyst sign-off."
        )
    if kyc_traffic_light not in TRAFFIC_LIGHTS:
        raise AuditValidationError("KYC traffic light must be RED, AMBER or GREEN.")
    if not (query or "").strip():
        raise AuditValidationError("Query must not be empty.")

    ts = now or datetime.now(timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    ts_utc = ts.astimezone(timezone.utc)
    ts_madrid = ts.astimezone(MADRID)

    record = AuditRecord(
        audit_id="",
        sequence=int(sequence),
        timestamp_utc=ts_utc.isoformat(timespec="seconds"),
        timestamp_madrid=ts_madrid.isoformat(timespec="seconds"),
        analyst_id=(analyst_id or "analyst-session").strip(),
        query=query.strip(),
        query_sha256=query_fingerprint(query),
        index_sha256=index_sha256,
        topic_filter=topic_filter or "All Topics",
        top_k=int(top_k),
        top_cited_paragraph_ids=list(dict.fromkeys(top_cited_paragraph_ids)),
        kyc_traffic_light=kyc_traffic_light,
        kyc_base_level=kyc_base_level or kyc_traffic_light,
        rules_fired=list(rules_fired),
        eu_ai_act_controls_verified=list(eu_ai_act_controls_verified),
        analyst_disposition=disposition,
        rationale_note=rationale,
        rules_version=rules_version,
    )
    id_material = _canonical(
        {
            "sequence": record.sequence,
            "timestamp_utc": record.timestamp_utc,
            "query_sha256": record.query_sha256,
            "index_sha256": record.index_sha256,
            "disposition": record.analyst_disposition,
            "rationale": record.rationale_note,
        }
    )
    record.audit_id = "AUD-" + hashlib.sha256(id_material.encode("utf-8")).hexdigest()[:16].upper()
    record.record_sha256 = compute_record_hash(record)
    return record


def verify_record(record: AuditRecord) -> bool:
    """Return True if the record hash matches its content (tamper-evidence check)."""
    return compute_record_hash(record) == record.record_sha256


class AuditLogger:
    """In-memory append-only session audit log with JSON and CSV export."""

    def __init__(self, index_sha256: str) -> None:
        self.index_sha256 = index_sha256
        self._records: list[AuditRecord] = []

    @property
    def records(self) -> list[AuditRecord]:
        return list(self._records)

    def __len__(self) -> int:
        return len(self._records)

    def log(self, **kwargs: Any) -> AuditRecord:
        kwargs.setdefault("index_sha256", self.index_sha256)
        kwargs.setdefault("sequence", len(self._records) + 1)
        record = build_audit_record(**kwargs)
        self._records.append(record)
        return record

    def to_rows(self) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self._records]

    def export_json(self) -> str:
        payload = {
            "schema": "kyc-audit-trail-v1",
            "index_sha256": self.index_sha256,
            "record_count": len(self._records),
            "exported_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "records": self.to_rows(),
        }
        return json.dumps(payload, indent=2, ensure_ascii=False)

    def export_csv(self) -> str:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(CSV_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for r in self._records:
            writer.writerow(r.to_csv_row())
        return buf.getvalue()

    def verify_chain(self) -> bool:
        """Check every record hash and that sequence numbers are contiguous."""
        return all(verify_record(r) for r in self._records) and [
            r.sequence for r in self._records
        ] == list(range(1, len(self._records) + 1))
