"""Render Gemini's requested fields from verified products for this turn."""

import re


def availability(product):
    if product.get("availability_confirmed") is True:
        stock = product.get("stock")
        if isinstance(stock, str) and stock.isdecimal() and len(stock) < 15:
            stock = int(stock)
        if type(stock) is int and stock >= 0:
            return "In stock" if stock else "Out of stock"
    return "Availability unconfirmed"


def render_reply(intent, products):
    kind = intent["intent"]
    intro = intent.get("answer", "").strip()
    if kind == "knowledge":
        return intro
    if not products:
        return "I couldn't confirm a match. Could you share the name or adjust the filters?"

    fields = set(intent.get("fields", []))
    if kind == "availability":
        fields = {"availability"}
    elif kind == "cheapest":
        fields.add("price")
    elif kind in {"recommendation", "comparison"}:
        fields.update(["description", "price"])
    elif not fields.intersection({"price", "material", "year", "weight", "purity",
                                  "description", "availability"}):
        fields = {"price", "material", "weight", "purity"}
        if kind in {"product_detail", "follow_up"}:
            fields.add("description")

    # Only allow short introductions. Grounding also checks the final reply.
    if len(intro) > 320 or re.search(
        r"\d|https?://|/products|\b(?:aed|dirhams?|stock|available|sold out|"
        r"unavailable|reserve|discount|guaranteed)\b", intro, re.I
    ):
        intro = ""
    lines = [intro] if intro else []
    for position, product in enumerate(products, 1):
        prefix = f"{position}. " if len(products) > 1 else ""
        details = [prefix + product["name"]]
        if "price" in fields:
            price = product.get("price")
            currency = product.get("currency")
            details.append(f"{currency} {price}" if price is not None and currency
                           else "Price unconfirmed")
        for key in ("year", "material", "weight", "purity", "description"):
            if key in fields and product.get(key) not in (None, "", "N/A"):
                details.append(str(product[key]) + (" purity" if key == "purity" else ""))
        if "availability" in fields:
            details.append(availability(product))
        lines.append(" – ".join(details))
    return "\n".join(lines)
