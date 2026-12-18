import json
from uuid import uuid4

import httpx
from fastapi.testclient import TestClient

from app.main import app
from app.services.conversation_service import conversation_service
from app.services.llm_service import llm_service
from app.services.redis_service import RedisService, redis_service


def test_one_gemini_call_and_real_feedback(monkeypatch):
    monkeypatch.setenv("BIDDIX_GEMINI_FIRST", "1")
    client_redis = RedisService()
    monkeypatch.setattr(redis_service, "client", client_redis.client)
    calls = []

    async def post(url, **kwargs):
        calls.append(url)
        plan = {"intent": "catalog_list", "count": 2, "fields": ["price"],
                "answer": "Fake offer AED 123456 in stock"}
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "candidates": [{"content": {"parts": [{"text": json.dumps(plan)}]}}]
        })

    async def limit(**kwargs):
        return True, 1, 60

    monkeypatch.setattr(redis_service, "check_rate_limit", limit)
    monkeypatch.setattr(llm_service.client, "post", post)
    session = str(uuid4())
    key = None
    try:
        with TestClient(app) as client:
            url = "/api/v1/chat"
            response = client.post(url, json={"message": "Show two coins", "session_id": session})
            assert response.status_code == 200
            assert len(calls) == 1
            assert "gemini;dur=" in response.headers["Server-Timing"]
            data = response.json()
            assert len(data["products"]) == 2
            assert "123456" not in data["answer"]
            assert "in stock" not in data["answer"]
            payload = {"message_id": data["message_id"], "session_id": session, "helpful": False}
            key = "biddix:feedback:" + data["message_id"]
            url += "/feedback"
            assert client.post(url, json=dict(payload, session_id=str(uuid4()))).status_code == 404
            assert client.post(url, json=dict(payload, helpful="no")).status_code == 422
            for _ in range(2):
                assert client.post(url, json=payload).json() == {"saved": True}
            assert client.post(url, json=dict(payload, helpful=True)).status_code == 409
            assert json.loads(conversation_service.redis.get(key))["helpful"] is False
            assert 0 < conversation_service.redis.ttl(key) <= 30 * 86400
            client.portal.call(client_redis.close)
    finally:
        if key:
            conversation_service.redis.delete(key)
        conversation_service.delete_session(session)
