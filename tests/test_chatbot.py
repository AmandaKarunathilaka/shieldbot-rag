"""Calculator (B4), citations (R8), "I don't know" (R9c) and feedback (B5)."""
import pytest
from langchain_core.documents import Document

from shieldbot import chatbot


def chunk(title="Policy", section="4. Waiting Periods", has_table=False):
    return Document(page_content="x", metadata={"title": title, "section": section, "has_table": has_table})


@pytest.mark.parametrize("expression, expected", [
    ("0.0275 * 8000000", 220000), ("2.75% * 8,000,000", 220000), ("(55000 + 98000) / 2", 76500), ("-5 + 2", -3),
])
def test_safe_eval_does_arithmetic(expression, expected):
    assert chatbot.safe_eval(expression) == pytest.approx(expected)


@pytest.mark.parametrize("expression", ["__import__('os').remove('x')", "2**100", "open('f')", "abs(-1)"])
def test_safe_eval_refuses_anything_else(expression):
    with pytest.raises(Exception):
        chatbot.safe_eval(expression)


def test_calculate_tool_formats_and_reports_errors():
    assert chatbot.calculate.invoke({"expression": "0.0275 * 8000000"}) == "220,000"
    assert chatbot.calculate.invoke({"expression": "1/0"}).startswith("Error")


def test_calculation_note_shows_only_real_maths_used_in_the_answer():
    answer = "The cost is LKR 11,800. Premium: 2.75% x 8,000,000 = LKR 220,000."
    note = chatbot.calculation_note([("7500", "7,500"), ("0.0275 * 8000000", "220,000"), ("1+1", "2")], answer)
    assert "220,000" in note and "7,500" not in note and "`1+1`" not in note


def test_needs_calculation_requires_a_table_and_an_amount():
    with_table = [(1.0, chunk(has_table=True))]
    assert chatbot.needs_calculation("How much is the premium?", with_table)
    assert not chatbot.needs_calculation("Is the branch open on Saturday?", with_table)
    assert not chatbot.needs_calculation("How much is the premium?", [(1.0, chunk())])


def test_source_list_uses_metadata_and_ignores_invalid_numbers():
    chunks = [chunk("A", "1. One"), chunk("B", "2. Two")]
    sources = chatbot.source_list("Fact [2]. Bad [9].", chunks)
    assert "[2] B — 2. Two" in sources and "A — 1. One" not in sources


def test_dont_know_answers_are_detected_only_without_citations():
    chunks = [chunk()]
    assert chatbot.is_dont_know("I don't know. Please call the hotline.", chunks)
    assert chatbot.is_dont_know("I don’t know. Please call the hotline.", chunks)   # curly apostrophe
    assert not chatbot.is_dont_know("I don't know the date, but it is 12 months [1].", chunks)
    assert not chatbot.is_dont_know("The waiting period is 12 months [1].", chunks)


def test_history_drops_old_sources_lists():
    history = [{"role": "user", "content": "Q?"},
               {"role": "assistant", "content": [{"type": "text", "text": "A [1].\n\n**Sources:**\n- [1] X"}]}]
    messages = chatbot.history_to_messages(history)
    assert [m.content for m in messages] == ["Q?", "A [1]."]


def test_feedback_is_logged_with_question_answer_and_sources(tmp_path):
    history = [{"role": "user", "content": "Is it open?"},
               {"role": "assistant", "content": "No [1].\n\n**Sources:**\n- [1] Branch Directory — Hours"}]
    log = tmp_path / "feedback.jsonl"
    record = chatbot.handle_feedback(history, "Customer", index=1, liked=False, path=log)
    assert record["rating"] == "down" and record["question"] == "Is it open?"
    assert record["sources"] == ["[1] Branch Directory — Hours"]
    assert len(chatbot.read_feedback(log)) == 1