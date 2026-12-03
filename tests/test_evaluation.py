"""Evaluation helpers (R10)."""
from shieldbot import evaluation


def test_parse_sources_drops_paths_and_notes():
    assert evaluation.parse_sources("a.md; 02_health/b.md") == ["a.md", "b.md"]
    assert evaluation.parse_sources("agent_handbook.md (internal)") == ["agent_handbook.md"]
    assert evaluation.parse_sources(float("nan")) == []


def test_ids_are_normalised():
    assert [evaluation._normalise_id(v) for v in [1, "q7", "Q16"]] == ["Q01", "Q07", "Q16"]


def test_retrieval_metrics_for_one_question():
    chunks = [{"metadata": {"source_file": "x.md", "audience": "public", "status": "active"}},
              {"metadata": {"source_file": "a.md", "audience": "internal", "status": "active"}}]
    row = evaluation.retrieval_row(chunks, {"id": "Q06", "expected_files": ["a.md", "b.md"]})
    assert row["hit"] and row["rank"] == 2 and row["reciprocal_rank"] == 0.5
    assert row["all_found"] is False and row["leaked_internal"] is True


def test_q16_and_q17_are_left_out_of_retrieval_metrics():
    row = evaluation.retrieval_row([], {"id": "Q16", "expected_files": ["agent_handbook.md"]})
    assert row["in_retrieval_metrics"] is False and row["hit"] is None
