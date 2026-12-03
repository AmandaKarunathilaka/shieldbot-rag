"""Ingestion: metadata, cleaning and structure-aware chunking (R1, R2)."""
from datetime import date

from langchain_core.documents import Document

from shieldbot import ingest

TABLE = "| Condition | Waiting period |\n|---|---|\n| Pre-existing | 12 months |\n| Maternity | 9 months |"


def make_doc(body: str, **meta) -> Document:
    metadata = {"doc_id": "T1", "title": "Test Policy", "product": "health", "doc_type": "policy_terms",
                "effective_date": "2026-01-01", "status": "active", "audience": "public", "source_file": "t.md"}
    metadata.update(meta)
    return Document(page_content=body, metadata=metadata)


def test_clean_value_makes_chroma_safe_types():
    assert ingest.clean_value(date(2026, 1, 1)) == "2026-01-01"
    assert ingest.clean_value(["a", "b"]) == "a, b"
    assert ingest.clean_value(None) == ""
    assert ingest.clean_value(True) is True


def test_clean_text_removes_dividers_but_keeps_table_rows():
    cleaned = ingest.clean_text("Intro\n\n---\n\n" + TABLE + "\n\nSign: ________")
    assert "\n---\n" not in cleaned
    assert "|---|---|" in cleaned
    assert "____" not in cleaned


def test_split_blocks_keeps_a_table_as_one_block():
    blocks = ingest.split_blocks("Text before.\n\n" + TABLE + "\n\nText after.")
    tables = [b for b in blocks if b.startswith("|")]
    assert tables == [TABLE]


def test_pack_blocks_never_leaves_a_heading_alone():
    pieces = ingest.pack_blocks(["## 5. Rates", "| A | B |\n|---|---|\n" + "| x | 1 |\n" * 80], size=200)
    assert pieces[0].startswith("## 5. Rates\n\n| A | B |")


def test_long_text_is_split_between_sentences():
    pieces = ingest.split_long_text("This is a sentence about cover. " * 80, size=500)
    assert len(pieces) > 1 and all(len(p) <= 500 for p in pieces)


def test_chunks_have_context_header_and_whole_tables():
    body = "# Test Policy\n\n## 4. Waiting Periods\nThese apply:\n\n" + TABLE + "\n"
    chunks = ingest.make_chunks(make_doc(body))
    table_chunks = [c for c in chunks if c.metadata["has_table"]]
    assert len(table_chunks) == 1
    text = table_chunks[0].page_content
    assert text.startswith("Document: Test Policy\nProduct: health")
    assert "Section: Test Policy > 4. Waiting Periods" in text
    assert TABLE in text
    assert table_chunks[0].metadata["section"] == "4. Waiting Periods"


def test_short_facts_are_kept_but_title_only_chunks_are_skipped():
    chunks = ingest.make_chunks(make_doc("# Test Policy\n\n## Commission\nLife: 20%.\n"))
    assert any("Life: 20%." in c.page_content for c in chunks)
    assert all(ingest.real_text_length(c.page_content.split("\n\n", 1)[1]) > 0 for c in chunks)


def test_check_chunks_catches_a_cut_table():
    bad = make_doc("Document: x\n\n| Pre-existing | 12 months |")
    bad.metadata.update({"chunk_id": "T1::000", "has_table": True})
    try:
        ingest.check_chunks([bad])
    except AssertionError as error:
        assert "Tables were cut" in str(error)
    else:
        raise AssertionError("a table without its header row must be rejected")
