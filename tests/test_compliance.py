"""Unit tests for the deterministic KYC + EU AI Act traffic light and index provenance."""

import hashlib
from pathlib import Path

from kyc_search.citations import cite_hits
from kyc_search.compliance import (
    AMBER,
    EU_AI_ACT_CONTROL_IDS,
    GREEN,
    RED,
    assess_kyc_risk,
    eu_ai_act_controls,
    index_fingerprint,
    query_fingerprint,
)
from kyc_search.search import KYCAdverseMediaSearchEngine, TYPOLOGY_PRESETS

SAMPLE_INDEX = Path("data/sample_index")


def _assess(query: str, top_k: int = 10):
    engine = KYCAdverseMediaSearchEngine.from_index_dir(SAMPLE_INDEX)
    resp = engine.search(query, top_k=top_k)
    return assess_kyc_risk(engine, resp, cite_hits(engine, resp.hits, query))


def test_sanctions_preset_is_red_with_rule_trace():
    a = _assess(TYPOLOGY_PRESETS["Sanctions Evasion (OFAC / Export Controls)"])
    assert a.level == RED
    assert "KYC-R1" in [r.rule_id for r in a.reasons]
    assert a.review_required is True


def test_money_laundering_preset_downgraded_to_amber_by_nearby_acquittal():
    a = _assess(TYPOLOGY_PRESETS["Money Laundering (AML)"])
    assert a.base_level == RED
    assert a.level == AMBER
    assert a.downgraded is True
    finding = next(f for f in a.negation_findings if f.doc_id == "doj_sample_0117")
    assert "doj_sample_0117#P01" in finding.citation_ids
    assert "acquitted" in finding.cues
    assert "KYC-N1" in [r.rule_id for r in a.reasons]


def test_wire_securities_fraud_is_amber_elevated_typology():
    a = _assess(TYPOLOGY_PRESETS["Wire & Securities Fraud"])
    assert a.level == AMBER
    assert "KYC-R2" in [r.rule_id for r in a.reasons]


def test_oov_only_query_is_green_and_not_a_clearance():
    a = _assess("football weather recipe")
    assert a.level == GREEN
    ids = [r.rule_id for r in a.reasons]
    assert "KYC-R0" in ids and "DQ-OOV" in ids
    assert any("not a clearance" in r.reason for r in a.reasons)


def test_negation_never_downgrades_to_green():
    a = _assess("antitrust")
    assert a.level in (AMBER, RED)


def test_assessment_is_deterministic():
    q = TYPOLOGY_PRESETS["Money Laundering (AML)"]
    assert _assess(q).to_dict() == _assess(q).to_dict()


def test_index_fingerprint_matches_file_hashes_and_is_stable():
    fp1 = index_fingerprint(SAMPLE_INDEX)
    fp2 = index_fingerprint(SAMPLE_INDEX)
    assert fp1 == fp2
    assert len(fp1["index_sha256"]) == 64
    for name, digest in fp1["files"].items():
        assert hashlib.sha256((SAMPLE_INDEX / name).read_bytes()).hexdigest() == digest
    assert "metadata.json" in fp1["files"]


def test_query_fingerprint_normalizes_case_and_whitespace():
    assert query_fingerprint("Money  Laundering ") == query_fingerprint("money laundering")
    assert query_fingerprint("money laundering") != query_fingerprint("sanctions evasion")


def test_eu_ai_act_controls_cover_articles_9_10_12_13_14():
    engine = KYCAdverseMediaSearchEngine.from_index_dir(SAMPLE_INDEX)
    fp = index_fingerprint(SAMPLE_INDEX)
    controls = eu_ai_act_controls(engine.index_meta, fp["index_sha256"])
    assert [c["article"] for c in controls] == ["Art. 9", "Art. 10", "Art. 12", "Art. 13", "Art. 14"]
    assert len(EU_AI_ACT_CONTROL_IDS) == 5
    art12 = next(c for c in controls if c["article"] == "Art. 12")
    assert any(fp["index_sha256"] in item for item in art12["implementation"])
    art13 = next(c for c in controls if c["article"] == "Art. 13")
    assert any("windowSize=3" in item for item in art13["implementation"])
