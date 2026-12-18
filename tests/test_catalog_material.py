from app.services.catalog_reply import render_reply


BRONZE = {
    "name": "2022 Falcon Heritage Bronze Coin",
    "material": "Bronze",
    "price": 120,
    "currency": "AED",
    "description": "An affordable bronze collectible featuring a heritage falcon design.",
}


def test_gift_recommendation_uses_the_retrieved_coin():
    plan = {
        "intent": "recommendation",
        "answer": "Here is a thoughtful silver collectible coin for a birthday gift.",
    }
    answer = render_reply(plan, [BRONZE])
    assert "silver" not in answer.lower()
    assert BRONZE["name"] in answer and "AED 120" in answer
    assert BRONZE["description"] in answer


def test_catalog_lead_cannot_invent_a_different_material():
    for kind in ("follow_up", "product_search", "product_detail", "catalog_list"):
        plan = {"intent": kind, "answer": "A gold collectible.", "fields": ["material"]}
        assert render_reply(plan, [BRONZE]) == BRONZE["name"] + " – Bronze"


def test_knowledge_keeps_the_model_explanation():
    plan = {"intent": "knowledge", "answer": "Gold and silver are different metals."}
    assert render_reply(plan, []) == plan["answer"]
