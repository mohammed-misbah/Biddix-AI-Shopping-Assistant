import asyncio
import json

from app.services.chat_service import chat_service
from app.services.conversation_service import conversation_service
from app.services.llm_service import llm_service
from app.services.retrieval_service import retrieval_service
from tests.test_chat_regression import FakeRedis


def seed_gifts(monkeypatch, *plans):
    monkeypatch.setenv("BIDDIX_GEMINI_FIRST", "1")
    monkeypatch.setattr(conversation_service, "redis", FakeRedis())
    gifts = retrieval_service.get_products_by_ids(["COIN-007", "COIN-030"])
    assert len(gifts) == 2 and min(p["price"] for p in gifts) > 300
    conversation_service.set_selected_products("demo", gifts)
    responses = iter(plans)

    async def gemini(prompt, json_mode):
        assert json_mode
        return json.dumps(next(responses))

    monkeypatch.setattr(llm_service, "_request_gemini", gemini)


def ask(message):
    return asyncio.run(chat_service.chat(message, session_id="demo"))


def test_lower_budget_reopens_catalog_then_stock_uses_new_coin(monkeypatch):
    seed_gifts(monkeypatch, {
        "intent": "follow_up", "reference_scope": "selected_products",
        "filters": {"max_price": 300, "material": "silver"},
        "search_query": "birthday gift",
    }, {"intent": "availability", "reference_scope": "focused_product"})
    cheaper = ask("Can you suggest something cheaper, preferably under AED 300?")
    assert len(cheaper["products"]) == 1
    coin = cheaper["products"][0]
    assert coin["price"] < 300 and coin["material"].lower() == "silver"
    stock = ask("Is that coin currently in stock?")
    assert stock["products"] == [coin]
    assert "unconfirmed" in stock["answer"].lower()


def test_ambiguous_stock_asks_which_coin(monkeypatch):
    seed_gifts(monkeypatch, {"intent": "availability", "reference_scope": "selected_products"})
    reply = ask("Is that coin currently in stock?")
    assert not reply["products"]
    assert "which coin" in reply["answer"].lower()


def test_explicit_previous_only_does_not_expand(monkeypatch):
    seed_gifts(monkeypatch, {
        "intent": "follow_up", "reference_scope": "selected_products",
        "previous_only": True,
    })
    assert not ask("Of those only, are any under AED 300?")["products"]
