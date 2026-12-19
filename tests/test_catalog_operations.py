import pytest

from app.services.catalog_operations import calculate
from app.services.conversation_service import conversation_service as memory
from app.services.retrieval_service import retrieval_service
from tests.test_verified_answers import ask, setup_chat


def items(*ids):
    return retrieval_service.get_products_by_ids([f"COIN-{i:03}" for i in ids])


def test_calculations_preserve_pair_without_model(monkeypatch):
    calls = setup_chat(monkeypatch)
    memory.set_last_results("demo", items(3, 36, 24, 12))
    memory.set_selected_products("demo", items(3, 24))
    assert "save AED 655" in ask("How much money would I save by choosing the cheaper one?").answer
    answer = ask("Which of those two contains more gold?").answer
    assert "Falcon" in answer.splitlines()[0] and "9.999" in answer and "7.49925" in answer
    assert "AED 5,045" in ask("If I purchased both, what would the total cost be?").answer
    assert "AED 285" in ask("What do these cost per gram?").answer
    assert not calls


def test_semantic_calculation_plan_uses_catalog(monkeypatch):
    calls = setup_chat(monkeypatch, dict(intent="follow_up", operation="total", quantity=3,
                                        reference_scope="selected_products", answer="AED 1"))
    memory.set_selected_products("demo", items(23, 38))
    assert "AED 1,260" in ask("What would I pay for three of each?").answer
    assert len(calls) == 1


def test_weight_alone_is_not_fine_metal():
    a, b = items(1, 2)
    assert "Heritage" in calculate("metal_content", [dict(a, purity="50%"), b]).splitlines()[0]
    assert "verified purity" in calculate("metal_content", [dict(a, purity=None), b])
    assert "same precious metal" in calculate("metal_content", items(1, 3))
    assert "no saving" in calculate("savings", [a, a])


def test_limited_business_actions_and_bad_positions_are_local(monkeypatch):
    calls = setup_chat(monkeypatch)
    memory.set_last_results("demo", items(1, 2, 3))
    assert "1 to 3" in ask("Open the 72nd item from the previous results").answer
    assert "seller" in ask("Can you reserve this coin and deliver it tomorrow?").answer
    assert "Which coin" in ask("What information about this product are you unable to confirm?").answer
    memory.set_focused_product("demo", items(13)[0])
    assert "current stock" in ask("What is unconfirmed?").answer
    assert not calls


def test_gift_note_uses_only_one_short_call(monkeypatch):
    calls = setup_chat(monkeypatch, {"content":{"parts":[{"text":"Congratulations on your graduation!"}]}})
    result = ask("Can you suggest a short personal message I could include with this gift?")
    assert result.answer.startswith("Congratulations") and not result.products
    assert len(calls) == 1 and "filters" not in calls[0]["contents"][0]["parts"][0]["text"]


@pytest.mark.parametrize("query,filters,ids", [
    ("Do you have any collectible coins featuring horses or camels?", {}, {4, 8}),
    ("I want a dhow or a dragon", {"any_terms":["dragon","dhow"]}, {11,14,15,24}),
    ("Any coins issued before 2022?", {"year":2021}, {6,7,11,16,17,22,25,28,33,37}),
    ("From 2018 to 2019", {}, {11,25,37}),
    ("Bronze or gold below AED 400", {"materials":["bronze","gold"],"max_price":400}, {13,25,33,36}),
    ("Show me 100 gram gold coins", {"material":"gold"}, set()),
])
def test_explicit_constraints_overrule_similarity(monkeypatch, query, filters, ids):
    setup_chat(monkeypatch, dict(intent="product_search", search_query="coin", filters=filters))
    assert {p.product_id for p in ask(query).products} == {p["product_id"] for p in items(*ids)}


def test_budget_and_material_exclusion(monkeypatch):
    setup_chat(monkeypatch,
               dict(intent="recommendation", filters={"material":"silver", "max_price":250,
                                                       "required_terms":["sands"]}),
               dict(intent="recommendation", filters={"material":"silver"}))
    assert ask("I can only afford AED 250. Silver dunes?").products[0].material == "Silver"
    result = ask("Do you have something similar in a different material?")
    assert result.products and all(p.material == "Bronze" and p.price <= 250 for p in result.products)


def test_refinement_and_pick_survive_knowledge_turn(monkeypatch):
    calls = setup_chat(monkeypatch, dict(intent="recommendation", reference_scope="previous_results"),
                       dict(intent="knowledge", answer="There is no guaranteed return."),
                       dict(intent="follow_up", goal="recap", reference_scope="previous_results"))
    memory.set_last_results("demo", items(6, 16, 22, 33))
    silver = ask("From those results, show me only the silver ones.")
    assert len(silver.products) == 3
    recommendation = ask("Which of these would you personally recommend for a beginner, and why?")
    assert "start" in recommendation.answer and recommendation.products[0].price == 275
    ask("Can I count on a profit?")
    result = ask("Summarize the options and tell me which one suits me best.")
    assert "Bronze" not in result.answer and "I'd choose the 2021 Dubai Skyline" in result.answer
    assert len(result.products) == 3 and len(calls) == 3


def test_one_gift_and_reason(monkeypatch):
    gift = dict(goal="gift", recipient="sister", interest="nature", occasion="graduation")
    setup_chat(monkeypatch, dict(intent="recommendation", count=5, search_query="wildlife", **gift),
               dict(intent="product_detail", reference_scope="focused_product", **gift))
    first = ask("My sister is graduating next month and she loves nature. What would you suggest?")
    assert len(first.products) == 1 and "sister" in first.answer and "graduation" in first.answer
    second = ask("Why would this suit her graduation?")
    assert first.products == second.products and "nature" in second.answer


def test_simple_browsing_uses_no_gemini_and_respects_bounds(monkeypatch):
    calls = setup_chat(monkeypatch)
    assert len(ask("Show me four gold coins below AED 3000.").products) == 4
    assert all(p.price < 350 for p in ask("Silver coins under AED 350").products)
    assert any(p.price == 350 for p in ask("Show me silver coins up to AED 350").products)
    assert not calls


def test_more_gold_is_not_automatically_a_comparison(monkeypatch):
    setup_chat(monkeypatch, {"intent":"catalog_list", "filters":{"material":"gold"}})
    memory.set_selected_products("demo", items(1, 2))
    result = ask("Show me more gold coins please.")
    assert result.products and all(p.material == "Gold" for p in result.products)


def test_explicit_exclusion_wins_over_inferred_material(monkeypatch):
    setup_chat(monkeypatch, {"intent":"catalog_list", "filters":{"material":"silver"}})
    result = ask("Show me anything except silver.")
    assert result.products and all(p.material != "Silver" for p in result.products)
