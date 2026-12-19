"""Turn shopping goals into explanations using only session and catalog facts."""
import re
from decimal import Decimal, InvalidOperation


def prepare_goal(plan, message, turns):
    """Carry context only when the planner says it belongs to this request."""
    kind = plan["intent"]
    if kind in {"knowledge", "availability", "cheapest", "comparison"}:
        plan.pop("goal", None)
        return
    goal = plan.get("goal")
    if not goal:
        if re.search(r"\b(?:recap|summari[sz]e|summary|roundup|shortlist again)\b", message, re.I):
            goal = "recap"
        elif re.search(r"\b(?:similar|something like|alternative to|along those lines)\b", message, re.I):
            goal = "alternative"
        elif re.search(r"\b(?:gift|present|birthday|anniversary|graduation|wedding)\b", message, re.I):
            goal = "gift"
    plan["goal"] = goal
    if goal == "recap":
        plan.update(intent="follow_up", previous_only=True)
        return
    if (goal == "gift" and kind in {"product_detail", "follow_up"}
            and plan.get("fields") and set(plan["fields"]) <= {
                "price", "material", "weight", "purity", "availability", "year"
            } and not re.search(r"\b(?:why|meaningful|suitable|special|thoughtful)\b", message, re.I)):
        plan.pop("goal", None)
        return
    if goal != "gift":
        return
    # Never put model-invented personal information into a recommendation.
    customer = " ".join([t.content for t in turns if t.role == "user"] + [message])
    # Use an occasion noun, never a raw verb phrase with dates attached.
    occasions = re.findall(
        r"\b(?:birthday|anniversary|graduat(?:ion|ing|ed)|wedding|retir(?:ement|ing|ed)|"
        r"engagement|promotion|housewarming|christmas|eid|diwali)\b", customer, re.I)
    plan["occasion"] = ""
    if occasions:
        event = occasions[-1].lower()
        plan["occasion"] = ("retirement" if event.startswith("retir") else
                            "graduation" if event.startswith("graduat") else event)
    for key, pattern in (
        ("interest", None),
        ("recipient", r"father|mother|dad|mom|mum|partner|wife|husband|son|daughter|friend|colleague|brother|sister"),
    ):
        value = plan.get(key, "")
        if value and re.fullmatch(r"[a-zA-Z -]{2,35}", value) and re.search(
                r"\b" + re.escape(value) + r"\b", customer, re.I):
            continue
        if pattern is None:
            plan.pop(key, None)
            continue
        matches = re.findall(r"\b(" + pattern + r")\b", message, re.I)
        plan[key] = matches[-1].lower() if matches else ""


def gift(plan, item):
    recipient = plan.get("recipient")
    occasion = plan.get("occasion")
    person = f"your {recipient}" if recipient else "the recipient"
    occasion_text = f"{occasion} " if occasion else ""
    subject = re.sub(r"^\d{4}\s+|\s+(?:gold |silver |bronze )?coin$", "", item["name"], flags=re.I)
    # Only use an interest copied from the customer's own words.
    interest = plan.get("interest", "")
    price = f" at {item['currency']} {item['price']}" if item.get("currency") and item.get("price") is not None else ""
    design = str(item.get("description") or "").strip()
    match = re.search(r"(?:featuring|depicting|inspired by|showing) (.+?)[.]?$", design, re.I)
    feature = match[1] if match else subject
    milestone = f"{person}’s {occasion}" if occasion else "the occasion"
    if interest and plan["intent"] != "recommendation":
        return (f"The {item['name']} brings {person}’s interest in {interest} into the gift "
                f"through {feature}. To mark {milestone}, you could include a note about "
                "a moment you’re proud of or a memory you share.")
    if plan["intent"] == "recommendation":
        lead = f"I'd choose the {item['name']}{price} for {person}."
        if interest:
            return (f"{lead} The design draws on {feature}, a connection to {person}’s "
                    f"interest in {interest}. A handwritten note about a favorite shared memory "
                    f"would make this {occasion_text}gift more personal.")
        reason = f"The {subject} theme gives you a way to connect the {occasion_text}gift to a shared memory."
        return " ".join(filter(None, (lead, design, reason)))
    motif = plan.get("motif")
    if motif and plan.get("associations") and re.search(
            r"(?<!\w)" + re.escape(motif) + r"(?!\w)", design, re.I):
        meaning = " and ".join(plan["associations"])
        return (f"The {item['name']} could make a meaningful {occasion_text}gift for {person}. "
                f"You could use the design to express {meaning} in your own way. "
                f"A handwritten note explaining why you chose {feature} would make it personal.")
    connection = (f"Think about what {person} enjoys about {interest}." if interest else
                  f"Does the design remind you of something you admire about {person}?")
    return (f"The appeal of the {item['name']} as a {occasion_text}gift is the story behind your choice. "
            f"{connection} You could write a short note explaining why you chose "
            f"{feature} and what it means to you both.")


def amount(item):
    try:
        value = Decimal(str(item["price"]))
        return value if value.is_finite() and value >= 0 else None
    except (InvalidOperation, KeyError):
        return None


def number(value):
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def price_gap(items):
    if len(items) != 2 or any(p.get("currency") != "AED" or amount(p) is None for p in items):
        return ""
    difference = abs(amount(items[0]) - amount(items[1]))
    return f"The price difference is AED {number(difference)}." if difference else ""


def overview(items, recap=False):
    if not items:
        return "I don't have a recent selection to summarize. What would you like to explore?"
    if len(items) == 1:
        if not recap:
            return f"I only have the {items[0]['name']} to compare. Which other coin should I use?"
        p = items[0]
        return f"We looked at the {p['name']}" + (f" at AED {number(amount(p))}." if amount(p) is not None and p.get("currency") == "AED" else ".")
    lines = []
    priced = all(p.get("currency") == "AED" and amount(p) is not None for p in items)
    if priced:
        low, high = min(items, key=amount), max(items, key=amount)
        if amount(low) == amount(high):
            lines.append(f"All {len(items)} coins cost AED {number(amount(low))} each.")
        elif recap or len(items) > 2:
            lines.append(f"The {len(items)} coins range from AED {number(amount(low))} to AED {number(amount(high))}.")
        else:
            first, second = items
            lines.append(f"The {first['name']} costs AED {number(amount(first))}, compared with "
                         f"AED {number(amount(second))} for the {second['name']}. "
                         f"The {low['name']} is the less expensive option.")
            lines.append(price_gap(items))
    if len(items) == 2 and not recap:
        a, b = items
        for key, label in (("material", "material"), ("purity", "purity"), ("weight", "weight")):
            x, y = a.get(key), b.get(key)
            if x and y and "N/A" not in (x, y) and x == y:
                lines.append(f"Both weigh {x}." if key == "weight" else
                             f"Both are {x.lower()}." if key == "material" else f"Both have {x} purity.")
            elif x != y:
                if key == "weight" and all(re.fullmatch(r"\d+(?:\.\d+)? grams?", str(v)) for v in (x, y)):
                    weights = [Decimal(v.split()[0]) for v in (x, y)]
                    if min(weights) > 0 and max(weights) == 2 * min(weights):
                        lines.append(f"The {items[weights.index(max(weights))]['name']} weighs twice as much.")
        for p in items:
            facts = [str(p[k]) + (" purity" if k == "purity" else "")
                     for k in ("material", "weight", "purity")
                     if p.get(k) and p[k] != "N/A" and a.get(k) != b.get(k)]
            if p.get("description"):
                facts.append(p["description"])
            if facts:
                lines.append(f"{p['name']} — " + " · ".join(facts))
    else:
        groups = {}
        for p in items:
            label = p["name"]
            if priced:
                label += f" (AED {number(amount(p))})"
            if not recap:
                label += " · " + " · ".join(str(p[k]) for k in ("weight", "purity") if p.get(k) and p[k] != "N/A")
            groups.setdefault(p.get("material") or "Other", []).append(label)
        for material, labels in groups.items():
            lines.append(material + " — " + ", ".join(labels))
        if priced and amount(low) < amount(high):
            lines.append(f"The lowest price is AED {number(amount(low))} for the {low['name']}.")
    return "\n".join(lines)


def no_match(plan):
    filters = plan.get("filters") or {}
    material = filters.get("material")
    terms = filters.get("required_terms") or []
    materials = plan.get("catalog_materials", [])
    if material and materials and material.casefold() not in {m.casefold() for m in materials}:
        return (f"I couldn't find any {material.lower()} coins in our catalog. "
                f"The listed materials are {', '.join(materials)}. Would you like to explore one of those?")
    target = " ".join(str(v) for v in (filters.get("year"), material, *terms) if v)
    if target or filters.get("max_price") is not None or filters.get("min_price") is not None:
        budget = " within your budget" if any(filters.get(k) is not None for k in ("min_price", "max_price")) else ""
        return (f"I couldn't find a match for {target or 'those coins'}{budget} in our catalog. "
                "Which preference would you like to change?")
    return "I couldn't confirm a match. Could you share the name or adjust the filters?"


def alternatives(plan, anchor, filters, catalog):
    """Rank eligible substitutes by design. Never loosen a mandatory filter."""
    from app.services.retrieval_service import retrieval_service

    eligible = [p for p in catalog if p["product_id"] != anchor["product_id"]
                and retrieval_service._passes_filters(p, filters)]
    if not eligible:
        return []
    def words(item):
        return set(re.findall(r"[a-z]{3,}", (item["name"] + " " + str(item.get("description") or "")).lower()))

    subject = plan.get("preferred_design", "").lower()
    ignored = {"gold", "silver", "bronze", "coin", "collectible", "commemorative",
               "golden", "heritage", "the", "royal", "traditional", "design"}
    if not subject or subject not in words(anchor) or subject in ignored:
        tokens = [token for token in re.findall(r"[a-z]{3,}", anchor["name"].lower()) if token not in ignored]
        subject = tokens[-1] if tokens else ""
    exact = [p for p in eligible if subject and subject in words(p)]
    if exact:
        return sorted(exact, key=amount)
    if subject:
        metal = f"{filters.material.lower()} " if filters.material else ""
        plan["alternative_note"] = (
            f"I couldn't find a matching {metal}coin with the {subject} theme under those constraints. "
            "Here's a different design you could consider.")
    else:
        plan["alternative_note"] = "Here’s another option with a different design."
    # Use the existing semantic ranking within the already filtered pool.
    ranked = retrieval_service.retrieve(
        query=anchor.get("description") or anchor["name"], filters=filters, limit=10,
    )
    order = {p["product_id"]: i for i, p in enumerate(ranked)}
    return sorted(eligible, key=lambda p: (order.get(p["product_id"], len(order)), amount(p)))

def brief_summary(items):
    if len(items) < 2:
        return overview(items, recap=True)
    metals = {p.get("material") for p in items}
    material = next(iter(metals)) if len(metals) == 1 else None
    label = f"{material.lower()} coins" if material else "coins"
    years = [p.get("year") for p in items]
    if all(type(y) is int for y in years):
        label += f" from {min(years)}"
        if min(years) != max(years):
            label += f" to {max(years)}"
    if all(p.get("currency") == "AED" and amount(p) is not None for p in items):
        prices = list(map(amount, items))
        label += f", priced at AED {number(min(prices))}"
        if min(prices) != max(prices):
            label += f" to AED {number(max(prices))}"
    return f"We looked at {len(items)} {label}."
