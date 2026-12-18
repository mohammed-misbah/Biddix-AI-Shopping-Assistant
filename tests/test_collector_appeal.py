import asyncio
import json

from app.services.catalog_reply import render_reply
from app.services.chat_service import chat_service
from app.services.conversation_service import conversation_service
from app.services.llm_service import llm_service
from app.services.retrieval_service import retrieval_service
from tests.test_chat_regression import FakeRedis


def test_explain_second_coin_in_one_call_per_turn(monkeypatch):
    monkeypatch.setenv("BIDDIX_GEMINI_FIRST", "1")
    monkeypatch.setattr(conversation_service, "redis", FakeRedis())
    coins = retrieval_service.get_products_by_ids(["COIN-001", "COIN-023"])
    conversation_service.set_last_results("demo", coins)
    calls = []

    async def gemini(prompt, json_mode):
        calls.append(prompt)
        if len(calls) == 1:
            return json.dumps(dict(intent="product_detail", referenced_product_ids=["COIN-023"]))
        assert "a crescent moon over desert dunes" in prompt
        assert "collector_appeal" in prompt
        return json.dumps(dict(
            intent="product_detail", reference_scope="focused_product",
            fields=["collector_appeal"], motif="a crescent moon over desert dunes",
            collection_themes=["landscapes", "the night sky"],
            answer="Only AED 1, in stock!",
        ))

    monkeypatch.setattr(llm_service, "_request_gemini", gemini)
    asyncio.run(chat_service.chat("Tell me more about the second one.", session_id="demo"))
    result = asyncio.run(chat_service.chat("Why would someone collect this coin?", session_id="demo"))
    assert len(calls) == 2
    assert [p["product_id"] for p in result["products"]] == ["COIN-023"]
    answer = result["answer"]
    for phrase in ("crescent moon over desert dunes", "collection focused on landscapes",
                   "the night sky", "AED 245", "99.9%"):
        assert phrase in answer
    assert "in stock" not in answer and "AED 1" not in answer
    assert conversation_service.get_history("demo")[-1].content == answer


def test_invented_design_is_discarded_and_price_stays_direct():
    coins = retrieval_service.get_products_by_ids(["COIN-023"])
    plan = llm_service._validate_intent(dict(
        intent="follow_up", fields=["collector_appeal"], motif="a rare diamond",
        collection_themes=["guaranteed profit"], answer="Guaranteed profit!",
    ))
    answer = render_reply(plan, coins)
    assert "diamond" not in answer and "profit" not in answer
    assert "crescent moon" in answer
    assert render_reply(dict(intent="product_detail", fields=["price"]), coins) == (
        "2023 Desert Moon Silver Coin – AED 245"
    )
