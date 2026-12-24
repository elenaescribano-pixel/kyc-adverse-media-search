"""Unit tests for verifiable paragraph-level citations."""

from pathlib import Path

from kyc_search.citations import (
    EVIDENCE_NEGATION,
    EVIDENCE_RISK,
    cite_document,
    cite_hits,
    detect_negation_cues,
    document_text,
    highlight_terms,
    split_into_paragraphs,
    split_sentences,
)
from kyc_search.search import KYCAdverseMediaSearchEngine

SAMPLE_INDEX = Path("data/sample_index")
ML_QUERY = "money laundering shell companies wire transfers offshore accounts structuring"


def test_single_block_article_falls_back_to_sentence_groups_with_stable_ids():
    text = (
        "First sentence about charges. Second sentence about shell companies. "
        "Third sentence about wire transfers. Fourth sentence about forfeiture."
    )
    paras = split_into_paragraphs("doc_x", text)
    assert [p.citation_id for p in paras] == ["doc_x#P01", "doc_x#P02"]
    assert all(p.segmentation == "sentence_group" for p in paras)
    assert paras[0].text == "First sentence about charges. Second sentence about shell companies."
    # Stable across repeated calls
    assert [p.citation_id for p in split_into_paragraphs("doc_x", text)] == ["doc_x#P01", "doc_x#P02"]


def test_paragraph_breaks_are_respected_and_offsets_match_source_text():
    text = "Paragraph one text.\n\nParagraph two text. More here.\n\nParagraph three."
    paras = split_into_paragraphs("doc_y", text)
    assert [p.citation_id for p in paras] == ["doc_y#P01", "doc_y#P02", "doc_y#P03"]
    assert all(p.segmentation == "paragraph_break" for p in paras)
    for p in paras:
        assert text[p.char_start : p.char_end] == p.text


def test_abbreviation_us_is_not_split_as_sentence_boundary():
    spans = split_sentences("Indicted for violating U.S. sanctions law. Next sentence starts.")
    assert len(spans) == 2


def test_every_indexed_document_has_at_least_one_citation():
    engine = KYCAdverseMediaSearchEngine.from_index_dir(SAMPLE_INDEX)
    assert len(engine.metadata) == 120
    for meta in engine.metadata:
        body = document_text(meta)
        paras = split_into_paragraphs(str(meta["id"]), body)
        assert paras, meta["id"]
        for p in paras:
            assert body[p.char_start : p.char_end] == p.text
        cites = cite_document(engine, str(meta["id"]), body, ML_QUERY)
        assert 1 <= len(cites) <= 2


def test_top_citations_rank_by_score_and_report_matched_terms():
    engine = KYCAdverseMediaSearchEngine.from_index_dir(SAMPLE_INDEX)
    resp = engine.search(ML_QUERY, top_k=5)
    cites = cite_hits(engine, resp.hits, ML_QUERY)
    for hit in resp.hits:
        doc_cites = cites[hit.doc_id]
        assert 1 <= len(doc_cites) <= 2
        assert doc_cites[0].score >= doc_cites[-1].score
        assert all(c.citation_id.startswith(hit.doc_id + "#P") for c in doc_cites)
    top = cites[resp.hits[0].doc_id][0]
    assert "laundering" in top.matched_terms
    assert top.evidence_type == EVIDENCE_RISK
    assert len(top.text_sha256) == 64


def test_acquittal_paragraph_is_flagged_as_negation_not_risk_evidence():
    engine = KYCAdverseMediaSearchEngine.from_index_dir(SAMPLE_INDEX)
    meta = next(m for m in engine.metadata if m["id"] == "doj_sample_0117")
    cites = cite_document(engine, "doj_sample_0117", document_text(meta), ML_QUERY)
    flagged = [c for c in cites if c.evidence_type == EVIDENCE_NEGATION]
    assert flagged
    assert "acquitted" in flagged[0].negation_cues
    assert flagged[0].citation_id == "doj_sample_0117#P01"


def test_negation_cue_detection_covers_required_phrases():
    for phrase in ["acquitted", "not guilty", "dismissed", "exonerated", "cleared of all charges", "charges dropped"]:
        assert detect_negation_cues(f"The defendant was {phrase} yesterday.")
    assert detect_negation_cues("Executives charged with money laundering.") == []


def test_highlight_terms_bolds_whole_words_case_insensitively():
    out = highlight_terms("Money laundering via Shell companies; moneyless.", ["money", "shell"])
    assert "**Money**" in out and "**Shell**" in out
    assert "moneyless" in out and "**moneyless**" not in out
