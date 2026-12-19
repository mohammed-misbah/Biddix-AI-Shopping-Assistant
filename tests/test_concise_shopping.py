import pytest
from app.services.catalog_operations import calculate
from app.services.conversation_service import conversation_service
from tests.test_catalog_operations import items
from tests.test_verified_answers import ask, setup_chat


@pytest.mark.parametrize("words,occasion", [
    ("retiring next month", "retirement"),
    ("graduating this year", "graduation"),
])
def test_occasion_is_a_noun(monkeypatch, words, occasion):
    setup_chat(monkeypatch, dict(intent="recommendation", goal="gift", recipient="mother",
                                 interest="Arabian culture", occasion=words, count=1,
                                 filters={"required_terms":["calligraphy"]}))
    result = ask(f"My mother is {words}. She loves Arabian culture. Suggest a gift.")
    assert words not in result.answer
    assert occasion in result.answer and "mother" in result.answer
    assert "calligraphy" in result.answer.lower()


def test_pick_then_brief_recap_preserves_shortlist(monkeypatch):
    plan = dict(intent="follow_up", goal="recap", reference_scope="selected_products")
    setup_chat(monkeypatch, plan, plan)
    coins = items(6, 7, 11, 16, 17, 22, 28, 37)
    conversation_service.set_last_results("demo", coins)
    choice = ask("Which of these would be the best choice for a beginner, and why?")
    assert len(choice.products) == 1 and choice.products[0].price == 275
    assert "lowest-priced" in choice.answer
    summary = ask("Give me a brief summary of those silver coins and tell me which one you would choose.")
    assert not summary.products and len(summary.answer.split()) < 48
    assert "8 silver coins from 2019 to 2021" in summary.answer
    assert "AED 275 to AED 625" in summary.answer
    assert choice.products[0].name in summary.answer
    assert len(conversation_service.get_last_result_product_ids("demo")) == 8


def test_unit_price_names_winner_or_tie():
    falcon, camel = items(3, 8)
    answer = calculate("price_per_gram", [camel, falcon])
    assert falcon["name"] in answer.splitlines()[0]
    assert "AED 285" in answer and "AED 286.25" in answer
    assert "equal" in calculate("price_per_gram", [falcon, dict(camel, price=2280)])


def test_demo_coin_is_identified():
    coin, = items(22)
    assert "demo collection" in coin["description"]
    assert "chatbot testing" not in coin["description"]
