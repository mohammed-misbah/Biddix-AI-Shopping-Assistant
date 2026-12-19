import asyncio
import json

import httpx
import pytest

from app.services.chat_service import chat_service
from app.services.conversation_service import conversation_service, CatalogFilters
from app.services.llm_service import llm_service
from app.services.retrieval_service import retrieval_service
from app.services.verified_answers import country_values, today
from schemas.chat import ChatResponse
from tests.test_chat_regression import FakeRedis


def setup_chat(monkeypatch, *replies):
    monkeypatch.setenv("BIDDIX_GEMINI_FIRST", "1")
    monkeypatch.setattr(conversation_service, "redis", FakeRedis())
    calls = []
    responses = iter(replies)

    async def post(url, **kwargs):
        calls.append(kwargs["json"])
        response = next(responses)
        if response is None:
            raise httpx.ReadTimeout("timeout")
        if "intent" in response:
            response = {"content": {"parts": [{"text": json.dumps(response)}]}}
        return httpx.Response(200, request=httpx.Request("POST", url),
                              json={"candidates": [response]})

    monkeypatch.setattr(llm_service.client, "post", post)
    return calls


def ask(message):
    result = asyncio.run(chat_service.chat(message, session_id="demo"))
    return ChatResponse(**result)


@pytest.mark.parametrize("message,filters,expected", [
    ("i need american coin", {}, "United States"),
    ("I need American coins", {"country": "USA"}, "United States"),
    ("Coins from Japan?", {"country": "Japan"}, "Japan"),
    ("Show me a penguin coin", {"required_terms": ["penguin"]}, "penguin"),
])
def test_no_unrelated_list_or_stale_focus(monkeypatch, message, filters, expected):
    calls = setup_chat(monkeypatch, {"intent": "catalog_list", "count": 5},
                       {"intent": "catalog_list", "filters": filters})
    first = ask("Show five products")
    assert len(first.products) == 5
    conversation_service.set_focused_product("demo", first.products[0].model_dump())
    response = ask(message)
    assert expected in response.answer and not response.products
    assert "out of stock" not in response.answer.lower()
    assert not conversation_service.get_last_result_product_ids("demo")
    assert not conversation_service.get_focused_product_id("demo")
    assert len(calls) == 2


def test_origin_requires_evidence_not_eagle_art():
    filters = CatalogFilters(facets={"country": country_values("United States")})
    product = {"name": "American Eagle design", "price": 350}
    matches = retrieval_service._passes_filters
    assert not matches(product, filters)
    assert not matches(dict(product, country="Canada"), filters)
    assert matches(dict(product, country="USA"), filters)


def test_required_design_and_budget(monkeypatch):
    setup_chat(monkeypatch, {"intent": "product_search", "search_query": "dragon",
                             "filters": {"required_terms": ["dragon"], "max_price": 500}})
    result = ask("Dragon coins under 500")
    assert result.products
    assert all(p.price < 500 and "dragon" in p.name.lower() for p in result.products)


@pytest.mark.parametrize("question,direct", [
    ("Who is the current president of USA?", True),
    ("Which team is leading today?", False),
])
def test_search_answer_and_sources_replace_stale_draft(monkeypatch, question, direct):
    answer = "Verified test answer."
    evidence = {
        "webSearchQueries": ["current officeholder"],
        "groundingChunks": [{"web": {"uri": "https://example.org/office", "title": "Office"}}],
        "groundingSupports": [{"segment": {"text": answer}, "groundingChunkIndices": [0]}],
        "searchEntryPoint": {"renderedContent": "<div>Suggestions</div>"},
    }
    replies = [{"content": {"parts": [{"text": answer}]}, "groundingMetadata": evidence}]
    if not direct:
        replies.insert(0, {"intent": "knowledge", "answer": "As of 2024..."})
    calls = setup_chat(monkeypatch, *replies)
    response = ask(question)
    assert response.answer == answer and not response.products
    assert response.sources[0].url == "https://example.org/office"
    assert response.search_suggestions == "<div>Suggestions</div>"
    assert len(calls) == (1 if direct else 2)
    assert calls[-1]["tools"] == [{"googleSearch": {}}]
    assert today() in calls[-1]["contents"][0]["parts"][0]["text"]
    assert conversation_service.get_history("demo")[-1].content == answer


@pytest.mark.parametrize("reply", [
    None,
    {"content": {"parts": [{"text": "Unsupported answer"}]}},
    {"content": {"parts": [{"text": "False claim. Other fact."}]},
     "groundingMetadata": {"webSearchQueries": ["office"],
                           "groundingChunks": [{"web": {"uri": "https://example.org"}}],
                           "groundingSupports": [{"segment": {"text": "Other fact."},
                                                  "groundingChunkIndices": [0]}]}},
])
def test_freshness_failure_never_returns_stale_text(monkeypatch, reply):
    setup_chat(monkeypatch, {"intent": "knowledge", "answer": "Old fact",
                             "needs_live_search": True, "public_question": "Who leads the team?"},
               reply)
    response = ask("Who leads the team?")
    assert "couldn't verify" in response.answer
    assert not response.products and not response.sources


def test_stable_knowledge_stays_one_call(monkeypatch):
    calls = setup_chat(monkeypatch, {"intent": "knowledge", "answer": "A themed coin."})
    assert ask("What is a commemorative coin?").answer == "A themed coin."
    assert len(calls) == 1


@pytest.mark.parametrize("flag", ["0", "1"])
def test_demo_sequence_without_planner_constraints(monkeypatch, flag):
    calls = setup_chat(monkeypatch, *([{"intent": "catalog_list"}] * 3 if flag == "1" else []),
                       None, None, None)
    monkeypatch.setenv("BIDDIX_GEMINI_FIRST", flag)
    for question, keyword in [
        ("I need American coins.", "United States"),
        ("Do you have any Japanese coins?", "Japan"),
        ("Show me coins featuring penguins.", "penguin"),
    ]:
        result = ask(question)
        assert keyword in result.answer and not result.products
    for question in [
        "Who is the current president of the USA?",
        "Who is the current prime minister of the United Kingdom?",
        "What is the latest gold price in Dubai today?",
    ]:
        result = ask(question)
        assert "couldn't verify" in result.answer and not result.products
        assert calls[-1]["tools"] == [{"googleSearch": {}}]


@pytest.mark.parametrize("flag", ["0", "1"])
def test_existing_design_not_suppressed(monkeypatch, flag):
    setup_chat(monkeypatch, {"intent": "catalog_list"})
    monkeypatch.setenv("BIDDIX_GEMINI_FIRST", flag)
    result = ask("Show me coins featuring falcons.")
    assert result.products and all("falcon" in p.name.lower() for p in result.products)


@pytest.mark.parametrize("confirmed,count,status", [
    (False, 12, "Availability unconfirmed"),
    (True, 0, "Out of stock"),
    (True, 3, "In stock"),
    (True, None, "Availability unconfirmed"),
    (True, -1, "Availability unconfirmed"),
])
def test_stock_matches_card_without_exposing_counts(confirmed, count, status):
    from app.services.catalog_reply import render_reply
    from schemas.chat import ProductReference
    item = {"name": "Test Coin", "product_id": "test", "stock": count,
            "availability_confirmed": confirmed}
    data = chat_service._serialize_product(item)
    assert "stock" not in data
    assert ProductReference(**data).availability_status == status
    answer = render_reply({"intent": "availability"}, [item]).lower()
    assert ("unconfirmed" if "unconfirmed" in status else status.lower()) in answer


def test_country_guidance_is_specific_and_never_assumes_stock():
    from app.services.catalog_reply import render_reply
    for country, hint in [("Japan", "yen"), ("United States", "series"), ("Canada", "denomination")]:
        reply = render_reply({"intent": "product_search", "requested_country": country}, [])
        assert country in reply and hint in reply and "stock" not in reply
