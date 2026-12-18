import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

from app.services.chat_service import chat_service
from app.services.conversation_service import conversation_service
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import llm_service
from app.services.retrieval_service import retrieval_service
from tests.test_chat_regression import FakeRedis


def test_concurrent_embeddings_reuse_only_vectors(monkeypatch):
    model = Mock()
    model.encode.return_value = [1, 2]
    monkeypatch.setattr(
        "app.services.embedding_service.SentenceTransformer", lambda name: model
    )
    service = EmbeddingService()
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(service.embed_text, ["silver"] * 8))
    assert model.encode.call_count == 1
    results[0][0] = 7
    assert service.embed_text("silver").tolist() == [1, 2]
    service.embed_text("gold")
    assert model.encode.call_count == 2


def test_chat_io_off_loop_and_single_context_read(monkeypatch):
    main_thread = threading.get_ident()
    redis = FakeRedis()
    get = redis.get
    reads = []

    def checked_get(key):
        assert threading.get_ident() != main_thread
        reads.append(key)
        return get(key)

    async def intent(**kwargs):
        assert len(reads) == 1
        return {"intent": "cheapest", "search_query": "coins"}

    def retrieve(**kwargs):
        assert threading.get_ident() != main_thread
        return retrieval_service.list_products(limit=5)

    async def answer(**kwargs):
        return kwargs["products"][0]["name"]

    monkeypatch.setenv("BIDDIX_GEMINI_FIRST", "1")
    monkeypatch.setattr(redis, "get", checked_get)
    monkeypatch.setattr(conversation_service, "redis", redis)
    monkeypatch.setattr(llm_service, "interpret_request", intent)
    monkeypatch.setattr(retrieval_service, "retrieve", retrieve)
    monkeypatch.setattr(llm_service, "generate_response", answer)
    result = asyncio.run(chat_service.chat("Which coin costs least?"))
    monkeypatch.setattr(redis, "get", get)
    session = conversation_service.get_session(result["session_id"])
    assert session.focused_product_id == result["products"][0]["product_id"]
    assert len(session.last_result_product_ids) == 5


def test_same_session_turns_stay_in_order(monkeypatch):
    monkeypatch.setenv("BIDDIX_GEMINI_FIRST", "1")
    monkeypatch.setattr(conversation_service, "redis", FakeRedis())

    async def intent(**kwargs):
        await asyncio.sleep(0.01)
        return {"intent": "knowledge", "answer": "Reply " + kwargs["user_message"]}

    monkeypatch.setattr(llm_service, "interpret_request", intent)

    async def run():
        await asyncio.gather(
            chat_service.chat("first", session_id="shared"),
            chat_service.chat("second", session_id="shared"),
        )

    asyncio.run(run())
    assert [t.content for t in conversation_service.get_history("shared")] == [
        "first", "Reply first", "second", "Reply second"
    ]
