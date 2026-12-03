"""Version and audience control (R3, R4, B1) and BM25 tokenising (R5)."""
from shieldbot import retrieval


def test_unknown_modes_get_the_lowest_access():
    assert retrieval.normalise_mode("STAFF") == "staff"
    assert retrieval.normalise_mode(None) == "customer"
    assert retrieval.normalise_mode("admin") == "customer"


def test_customer_filter_requires_active_and_public():
    assert retrieval.chroma_filter("customer") == {"$and": [{"status": "active"}, {"audience": "public"}]}
    assert retrieval.chroma_filter("staff") == {"status": "active"}


def test_superseded_is_blocked_in_every_mode():
    old = {"status": "superseded", "audience": "public"}
    assert not retrieval.is_allowed(old, "customer")
    assert not retrieval.is_allowed(old, "staff")


def test_internal_is_blocked_for_customers_only():
    internal = {"status": "active", "audience": "internal"}
    assert not retrieval.is_allowed(internal, "customer")
    assert retrieval.is_allowed(internal, "staff")


def test_tokenize_drops_stopwords_but_keeps_negation():
    assert retrieval.tokenize("Is the Batticaloa branch open on Saturday?") == ["batticaloa", "branch", "open", "saturday"]
    assert "no" in retrieval.tokenize("What No Claim Bonus do I get?")
