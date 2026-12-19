"""Exercise multi-turn plans, varied wording and the actual catalog/grounding layers."""
import pytest

from app.services.catalog_reply import render_reply
from app.services.conversation_service import conversation_service
from app.services.grounding_service import grounding_service
from app.services.retrieval_service import retrieval_service
from tests.test_verified_answers import ask, setup_chat


def items(*ids):
    return retrieval_service.get_products_by_ids(list(ids))


@pytest.mark.parametrize("ids,gap", [
    (["COIN-003", "COIN-005"], "1,355"),
    (["COIN-023", "COIN-038"], "70"),
    (["COIN-033", "COIN-013"], "35"),
])
def test_tradeoffs_use_actual_pair_and_grounded_arithmetic(monkeypatch, ids, gap):
    setup_chat(monkeypatch, {"intent": "comparison", "reference_scope": "previous_results"})
    coins = items(*ids)
    conversation_service.set_last_results("demo", coins)
    result = ask("How do those two stack up against each other?")
    assert f"price difference is AED {gap}." in result.answer
    assert all(p["name"] in result.answer for p in coins)
    assert "N/A" not in result.answer
    if gap == "1,355":
        assert "twice" in result.answer and "99.99%" in result.answer
    for bad in [f"One costs AED {gap}.", "The price difference is AED 777."]:
        assert grounding_service.ground_response(bad, coins, "catalog") != bad


def test_recap_uses_all_previous_items_not_a_new_search(monkeypatch):
    setup_chat(monkeypatch, {"intent": "product_search", "goal": "recap", "count": 1})
    coins = items("COIN-003", "COIN-013", "COIN-033", "COIN-027")
    conversation_service.set_last_results("demo", coins)
    result = ask("Could you give me the highlights again?")
    assert "AED 85 to AED 7,100" in result.answer
    assert "lowest price" in result.answer
    assert "purity" not in result.answer
    assert {p.product_id for p in result.products} == {p["product_id"] for p in coins}


@pytest.mark.parametrize("relationship,occasion", [("sister", "graduation"), ("father", "birthday"),
                                                    ("mentor", "promotion")])
def test_personal_gift_reason_survives_followup(monkeypatch, relationship, occasion):
    context = dict(goal="gift", recipient=relationship, occasion=occasion)
    setup_chat(monkeypatch, dict(intent="recommendation", count=1, **context),
               dict(intent="product_detail", reference_scope="focused_product",
                    fields=["collector_appeal"], **context))
    first = ask(f"I want something for my {relationship} to celebrate a {occasion}.")
    follow = ask("What makes that a thoughtful choice?")
    for result in (first, follow):
        assert relationship in result.answer and occasion in result.answer
        assert first.products[0].name in result.answer
    assert first.answer != follow.answer


def test_no_invented_recipient_or_occasion(monkeypatch):
    setup_chat(monkeypatch, dict(intent="recommendation", goal="gift", recipient="mother",
                                 occasion="wedding", answer="Guaranteed profit."))
    answer = ask("Pick a keepsake for me.").answer
    assert all(word not in answer for word in ("mother", "wedding", "profit"))


@pytest.mark.parametrize("metal", ["platinum", "palladium", "titanium"])
def test_material_miss_is_actionable(monkeypatch, metal):
    setup_chat(monkeypatch, dict(intent="product_search", filters={"material": metal}))
    result = ask(f"Anything struck in {metal}?")
    assert not result.products
    assert all(m in result.answer.lower() for m in (metal, "silver", "gold", "bronze"))


def test_optional_motif_can_change_but_never_material_or_budget(monkeypatch):
    setup_chat(monkeypatch, dict(intent="recommendation", goal="alternative",
                                 preferred_design="falcon", filters={"material": "silver", "max_price": 300}),
               dict(intent="availability", reference_scope="focused_product"))
    conversation_service.set_focused_product("demo", items("COIN-013")[0])
    result = ask("Is there a sterling or fine silver option along those lines under AED 300?")
    assert "different design" in result.answer
    assert len(result.products) == 1
    assert result.products[0].material == "Silver" and result.products[0].price < 300
    assert ask("Is it in stock?").products == result.products


def test_matching_theme_wins_and_strict_motif_is_never_dropped(monkeypatch):
    setup_chat(monkeypatch, dict(intent="recommendation", goal="alternative",
                                 preferred_design="falcon", filters={"material": "gold"}),
               dict(intent="recommendation", goal="alternative", preferred_design="falcon",
                    filters={"material": "silver", "required_terms": ["falcon"]}))
    conversation_service.set_focused_product("demo", items("COIN-013")[0])
    result = ask("I'd prefer that bird in gold.")
    assert "Falcon" in result.products[0].name and result.products[0].material == "Gold"
    assert not ask("Only silver, and the falcon is a must.").products


def test_ties_do_not_create_a_winner():
    pair = [dict(name=name, currency="AED", price=150) for name in ("X", "Y")]
    answer = render_reply({"intent": "comparison"}, pair)
    assert "AED 150 each" in answer and "cheaper" not in answer


def test_personal_interpretation_limited_to_supported_motif(monkeypatch):
    setup_chat(monkeypatch, dict(intent="product_detail", reference_scope="focused_product",
                                 goal="gift", motif="falcon", recipient="dad", occasion="birthday",
                                 associations=["strength", "guaranteed profit", "freedom"]))
    conversation_service.set_focused_product("demo", items("COIN-013")[0])
    reply = ask("How could I make this personal for my dad's birthday?")
    assert "strength and freedom" in reply.answer and "profit" not in reply.answer


def test_gift_budget_survives_explanation_and_material_change(monkeypatch):
    setup_chat(monkeypatch,
               dict(intent="recommendation", goal="gift", filters={"material":"bronze", "required_terms":["falcon"]}),
               dict(intent="product_detail", goal="gift", reference_scope="focused_product"),
               dict(intent="recommendation", goal="alternative", preferred_design="falcon",
                    filters={"material":"silver"}))
    ask("A bronze falcon as a gift under AED 250 please.")
    ask("What makes this a good present?")
    result = ask("A similar piece in silver perhaps?")
    assert len(result.products) == 1
    assert result.products[0].material == "Silver" and result.products[0].price < 250


def test_recap_after_empty_material_search_cannot_revive_old_cards(monkeypatch):
    setup_chat(monkeypatch, dict(intent="product_search", filters={"material": "palladium"}),
               dict(intent="follow_up", goal="recap"))
    conversation_service.set_last_results("demo", items("COIN-001", "COIN-002"))
    assert not ask("Do you carry palladium?").products
    assert not ask("Recap those options.").products


def test_direct_question_beats_gift_context(monkeypatch):
    setup_chat(monkeypatch, dict(intent="product_detail", goal="gift", fields=["price"],
                                 reference_scope="focused_product"))
    conversation_service.set_focused_product("demo", items("COIN-023")[0])
    assert ask("How much does that gift cost?").answer == "2023 Desert Moon Silver Coin – AED 245"
