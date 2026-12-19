"""Render Gemini's requested fields from verified products for this turn."""

import re

from app.services.shopping_guidance import amount, brief_summary, gift, no_match, overview


def availability(product):
    if product.get("availability_confirmed") is True:
        stock = product.get("stock")
        if isinstance(stock, str) and stock.isdecimal() and len(stock) < 15:
            stock = int(stock)
        if type(stock) is int and stock >= 0:
            return "In stock" if stock else "Out of stock"
    return "Availability unconfirmed"


# These are suggestions for organizing a collection, never claims about
# provenance, scarcity, future value or stock.
COLLECTION_THEMES = (
    "landscapes", "the night sky", "wildlife", "architecture", "local history",
    "maritime traditions", "cultural heritage", "national symbols", "sport",
    "historic events", "transport", "plants", "art and design",
)


def collector_reply(intent, product):
    name = product["name"]
    description = str(product.get("description") or "").strip()
    motif = intent.get("motif")
    # Only quote a continuous phrase from the product actually selected.
    # Ignore any free-form model claims, including those from earlier turns.
    match = None
    if isinstance(motif, str) and 3 <= len(motif) <= 120:
        match = re.search(r"(?<!\w)" + re.escape(motif) + r"(?!\w)",
                          description, re.IGNORECASE)

    if match:
        lines = [f"The {name} stands out for its depiction of {match.group()}."]
        themes = intent.get("collection_themes", [])
        if themes:
            lines.append("It would fit nicely in a collection focused on "
                         + " or ".join(themes) + ".")
        else:
            lines.append("For someone who collects coin art, that design could "
                         "be the reason to choose this piece.")
    else:
        lines = [f"Someone who collects coins for their designs might choose the {name}."]
        if description:
            lines.append(description.rstrip(".") + ".")

    if intent.get("response_style") not in {"brief", "very_brief"}:
        price, currency = product.get("price"), product.get("currency")
        material, purity = product.get("material"), product.get("purity")
        if price is not None and currency and material and purity not in (None, "", "N/A"):
            lines.append(f"At {currency} {price}, it could also be a starting point "
                         f"for a collection of {purity} pure {material.lower()} coins.")
    return " ".join(lines)


def render_reply(intent, products):
    kind = intent["intent"]
    if kind == "knowledge":
        return intent.get("answer", "").strip()
    if intent.get("goal") == "recap":
        summary = brief_summary(products) if intent.get("brief_recap") else overview(products, recap=True)
        if products and intent.get("pick"):
            chosen = next((p for p in products if p["product_id"] == intent.get("preferred_id")), None)
            chosen = chosen or min(products, key=amount)
            why = ("it has the lowest listed price in this group" if amount(chosen) == min(map(amount, products))
                   else "it matches the piece you were exploring most recently")
            summary += f"\nI'd choose the {chosen['name']} because {why}."
        return summary
    if kind == "unknowns":
        if len(products) != 1:
            return "Which coin do you mean? Please give its name or list number so I can check what’s missing."
        item = products[0]
        missing = [k for k in ("weight", "purity", "year", "country") if item.get(k) in (None, "", "N/A")]
        if availability(item) == "Availability unconfirmed":
            missing.append("current stock")
        missing.extend(["delivery date", "future resale value"])
        return f"For the {item['name']}, I can't confirm " + ", ".join(missing[:-1]) + " or " + missing[-1] + "."
    if not products:
        country = intent.get("requested_country")
        if country:
            article = "the " if country in {"United States", "United Kingdom", "United Arab Emirates"} else ""
            if country == "United States":
                return ("I couldn't confirm a coin issued by the United States in our catalog. "
                        "An eagle design alone doesn't establish its origin. "
                        "Do you have a specific series or year in mind?")
            if country == "Japan":
                return ("I couldn't find a listing that confirms Japan as the issuing country. "
                        "If you know the denomination in yen or the coin’s name, I can check that too.")
            return (f"I couldn't verify a matching coin issued by {article}{country}. "
                    "Do you know the coin’s name or denomination?")
        return no_match(intent)

    if kind == "recommendation" and intent.get("beginner") and len(products) == 1:
        item = products[0]
        if intent.get("beginner_pool", 0) > 1:
            return (f"I'd start with the {item['name']} at {item['currency']} {item['price']}. "
                    "It’s the lowest-priced option in this selection, so you can try collecting "
                    f"without spending more up front. {item.get('description') or ''}")
        return (f"I'd start with the {item['name']} at {item['currency']} {item['price']}. "
                f"{item.get('description') or ''} It lets you start with a single design and "
                "learn how the metal, finish and artwork affect your preferences before spending more.")
    if kind == "comparison":
        return overview(products)
    if intent.get("goal") == "gift" and len(products) > 1 and kind in {"follow_up", "product_detail"}:
        return "Which design are you considering as a gift? Please give its name or list number."
    if intent.get("goal") == "gift" and len(products) == 1 and kind in {
            "recommendation", "product_detail", "follow_up", "product_search"}:
        return gift(intent, products[0])

    fields = set(intent.get("fields", []))
    if (len(products) == 1 and "collector_appeal" in fields
            and kind in {"product_detail", "follow_up", "product_search"}):
        return collector_reply(intent, products[0])
    if kind == "availability":
        if len(products) == 1:
            product = products[0]
            status = availability(product)
            if status == "Availability unconfirmed":
                return (f"Availability is unconfirmed for the {product['name']}. "
                        "Please check with the seller before ordering.")
            return f"The {product['name']} is {status.lower()}."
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

    # The plan precedes retrieval. Its prose may describe a different coin.
    # Render every catalog claim from the final selection, including the lead.
    lines = []
    if intent.get("match_count", 0) > len(products):
        lines.append(f"Showing {len(products)} of {intent['match_count']} matches.")
    if intent.get("alternative_note"):
        lines.append(intent["alternative_note"])
        fields.update(["price", "material", "description"])
    if kind == "recommendation":
        fields.add("material")
        if len(products) > 1:
            lines.append("I'd recommend these pieces:")
    for position, product in enumerate(products, 1):
        prefix = f"{position}. " if len(products) > 1 else ""
        if kind == "recommendation" and len(products) == 1:
            prefix = "I'd recommend the "
        details = [prefix + product["name"]]
        if "price" in fields:
            price = product.get("price")
            currency = product.get("currency")
            details.append(f"{currency} {price}" if price is not None and currency
                           else "Price unconfirmed")
        for key in ("year", "material", "weight", "purity", "description"):
            if key == "year" and str(product.get(key)) in product["name"].split():
                continue
            if key in fields and product.get(key) not in (None, "", "N/A"):
                details.append(str(product[key]) + (" purity" if key == "purity" else ""))
        if "availability" in fields:
            details.append(availability(product))
        lines.append(" – ".join(details))
    return "\n".join(lines)
