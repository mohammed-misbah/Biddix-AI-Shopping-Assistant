"""Bounded, deterministic operations on trusted catalog records."""
import re
from decimal import Decimal

from app.services.shopping_guidance import amount, number

OPERATIONS = ("total", "savings", "metal_content", "weight", "purity", "price_per_gram")
ORDINAL = re.compile(r"\b(\d{1,10})(?:st|nd|rd|th)\b", re.I)


def local_plan(message, previous, selected, focused):
    """Only skip the planner when the action and its operands are unambiguous."""
    text = message.lower().strip()
    # Only handle a complete, standalone search. Any other qualifier needs interpretation.
    browse = re.fullmatch(
        r"(?:please )?(?:(?:show|find|give|list)(?: me)? |i want |i need )?"
        r"(?:(one|two|three|four|five|six|seven|eight|nine|ten|[1-9]|1[0-9]|20) )?"
        r"(silver|gold|bronze) coins?"
        r"(?: (under|below|up to|at most) (?:aed *)?(\d{1,7}(?:\.\d{1,2})?)(?: *aed| dirhams)?)?"
        r"(?: please)?[?.!]?", text,
    )
    if browse:
        count, metal, bound, value = browse.groups()
        words = "one two three four five six seven eight nine ten".split()
        limit = words.index(count) + 1 if count in words else int(count or 5)
        return {"intent": "catalog_list", "count": limit, "local": True,
                "filters": {"material": metal, "max_price": float(value) if bound else None}}

    if re.search(r"\b(?:reserve|deliver|ship|dispatch|book|purchase)\s+(?:me |my |this |that |these |those |it\b|them\b|the )", text) and not re.search(r"\b(?:if|would cost|how much|total|price)\b", text):
        return {"intent": "knowledge", "local": True, "answer":
                "I can help you compare products, but I can’t place orders, reserve items or arrange delivery. "
                "Please contact the seller to confirm stock and delivery dates."}
    ordinals = [int(m) for m in ORDINAL.findall(text)]
    if ordinals and re.search(r"\b(?:previous|list|results|option|item|one)\b", text) and not re.search(
            r"\b(?:anniversary|birthday|century|edition)\b", text):
        if any(i < 1 or i > len(previous) for i in ordinals):
            n = len(previous)
            return {"intent": "knowledge", "local": True, "answer":
                    f"The last list had {n} items. Please choose a number from 1 to {n}."
                    if n else "I don’t have a previous list. Which coins would you like to see?"}
    if re.search(r"\b(?:unable to confirm|cannot confirm|can’t confirm|unconfirmed|missing information|not verified)\b", text):
        if focused or previous:
            return {"intent": "unknowns", "local": True}
    if re.search(r"\b(?:write|compose|suggest|draft|include|add)\b", text) and re.search(
            r"\b(?:message|note|inscription|greeting|dedication|card text)\b", text):
        return {"intent": "writing"}
    if (len(selected) == 2 and not ordinals and not re.search(
            r"\b(?:first|second|third|last|each of|except|excluding|instead|discount|percent|tax|shipping|fees)\b|[%\d]", text)
            and re.search(r"\b(?:both|these|those|two|pair|cheaper one|them)\b", text)):
        op = operation(text)
        if op:
            return {"intent": "comparison", "operation": op, "reference_scope": "selected_products",
                    "comparison_count": 2, "local": True}
    if re.search(r"\b(?:from|of|among) (?:these|those|the previous) (?:results|options|ones|coins|items)\b", text):
        material = re.search(r"\bonly (?:the )?(silver|bronze|gold)\b", text)
        if material and not re.search(r"\d|\b(?:or|and|except|under|over|before|after|why)\b", text):
            return {"intent":"follow_up", "reference_scope":"previous_results", "previous_only":True,
                    "filters":{"material":material[1]}, "local":True, "refinement":True}
    return None


def operation(text):
    for op, pattern in (
        ("price_per_gram", r"\b(?:per gram|price/g)\b"),
        ("savings", r"\b(?:savings?|save money|money (?:would|could|can) i save|how much (?:would|could|can) i save|difference in (?:cost|price)|price gap|how much (?:more|less|cheaper))\b"),
        ("total", r"\b(?:total (?:cost|price|bill)|grand total|combined (?:price|cost)|cost (?:together|altogether)|sum of (?:their |the )?prices)\b"),
        ("metal_content", r"\b(?:contains?|has|holds?|have|with) (?:the )?(?:more|most|higher|greater) (?:pure |fine )?(?:gold|silver|metal)\b"),
        ("weight", r"\b(?:heavier|heaviest|weighs? more)\b"),
        ("purity", r"\b(?:purer|purest|higher purity)\b"),
    ):
        if re.search(pattern, text, re.I):
            return op
    return None


def measurement(p, field):
    suffix = r"\s*(?:g|grams?)" if field == "weight" else "%"
    match = re.fullmatch(r"(\d+(?:\.\d+)?)" + suffix, str(p.get(field, "")), re.I)
    if match:
        value = Decimal(match[1])
        if value > 0 and (field != "purity" or value <= 100):
            return value
    return None


def calculate(op, items, quantity=1):
    if not items or (len(items) < 2 and op not in {"total", "price_per_gram"}):
        return "Which coins should I use? Please give their names or list numbers."
    prices = [amount(p) for p in items]
    if op in {"savings", "total", "price_per_gram"}:
        if any(p.get("currency") != "AED" for p in items) or None in prices:
            return "I need a confirmed AED price for each item to calculate that."
        if op == "total":
            basis = "one of each" if quantity == 1 else f"{quantity} of each"
            return f"The catalog total for {basis} is AED {number(sum(prices) * quantity)}, before any additional fees."
        if op == "savings":
            if len(items) != 2:
                return "Which two coins should I compare for savings?"
            if prices[0] == prices[1]:
                return "Both have the same price, so there is no saving."
            return f"You would save AED {number(max(prices)-min(prices))} by choosing the {items[prices.index(min(prices))]['name']}."
    weights = [measurement(p, "weight") for p in items]
    purities = [measurement(p, "purity") for p in items]
    if op != "purity" and None in weights:
        return "I need a verified weight in grams for each coin."
    if op in {"purity", "metal_content"} and None in purities:
        return "I can’t compare fine metal content without a verified purity for each coin."
    if op == "price_per_gram":
        rates = [price / weight for price, weight in zip(prices, weights)]
        details = [f"{p['name']} — AED {number(rate)} per gram of total weight"
                   for p, rate in zip(items, rates)]
        if len(items) > 1:
            winners = [p["name"] for p, rate in zip(items, rates) if rate == min(rates)]
            if len(winners) == len(items):
                details.insert(0, "The prices per gram are equal.")
            else:
                verb = "has" if len(winners) == 1 else "share"
                details.insert(0, f"{' and '.join(winners)} {verb} the lowest price per gram.")
        return "\n".join(details)
    if op == "metal_content":
        metals = {str(p.get("material") or "").lower() for p in items}
        if len(metals) != 1 or not metals <= {"gold", "silver", "platinum", "palladium"}:
            return "Please select coins made of the same precious metal to compare fine metal content."
        values = [w * purity / 100 for w, purity in zip(weights, purities)]
        unit, label = " g", "fine " + metals.pop() + " content"
    elif op == "purity":
        values, unit, label = purities, "%", "purity"
    else:
        values, unit, label = weights, " g", "weight"
    winners = [p["name"] for p, v in zip(items, values) if v == max(values)]
    lead = (" and ".join(winners) + (" tie for" if len(winners) > 1 else " has") + f" the highest {label}.")
    details = [f"{p['name']} — {v.normalize():f}{unit}" for p, v in zip(items, values)]
    return "\n".join([lead, *details])


def apply_facets(message, raw, filters):
    text = message.lower().strip()
    # Only handle a complete, standalone search. Any other qualifier needs interpretation.
    browse = re.fullmatch(
        r"(?:please )?(?:(?:show|find|give|list)(?: me)? |i want |i need )?"
        r"(?:(one|two|three|four|five|six|seven|eight|nine|ten|[1-9]|1[0-9]|20) )?"
        r"(silver|gold|bronze) coins?"
        r"(?: (under|below|up to|at most) (?:aed *)?(\d{1,7}(?:\.\d{1,2})?)(?: *aed| dirhams)?)?"
        r"(?: please)?[?.!]?", text,
    )
    if browse:
        count, metal, bound, value = browse.groups()
        words = "one two three four five six seven eight nine ten".split()
        limit = words.index(count) + 1 if count in words else int(count or 5)
        return {"intent": "catalog_list", "count": limit, "local": True,
                "filters": {"material": metal, "max_price": float(value) if bound else None}}

    for key, pattern, offset in (("min_year", r"\bafter (\d{4})\b", 1),
                                 ("max_year", r"\b(?:before |prior to |pre-)(\d{4})\b", -1)):
        match = re.search(pattern, text)
        bound = int(match[1]) + offset if match else raw.get(key)
        if type(bound) is int:
            filters.year = None
            filters.facets[key] = {str(bound)}
    span = re.search(r"\b(?:between|from) ((?:18|19|20)\d\d) (?:and|to) ((?:18|19|20)\d\d)\b", text)
    if span and not re.search(r"\b(?:aed|dirhams?)\b", text):
        filters.year = None
        filters.facets.update(min_year={span[1]}, max_year={span[2]})
    weight = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:grams?|g)\b", text)
    if weight and not re.search(r"\b(?:over|under|above|below|at least|at most|more than|less than)\s+\d+(?:\.\d+)?\s*(?:g|grams?)\b", text):
        filters.facets["grams"] = {weight[1]}
    elif raw.get("grams"):
        filters.facets["grams"] = {str(raw["grams"])}
    options = raw.get("any_terms", [])
    design = re.search(r"\b(?:featuring|depicting|showing|portraying|with)\s+([^?.!,;]+)", text)
    if design and " or " in design[1]:
        phrase = re.split(r"\s+(?:under|below|over|above|for|priced|please|from)\b", design[1])[0]
        options = [re.sub(r"^(?:a|an|the) ", "", word.strip()) for word in phrase.split(" or ")]
        filters.facets.pop("required_terms", None)
        raw["required_terms"] = []
    if options:
        filters.facets["any_terms"] = set(options)
    for excluded in re.findall(r"\b(?:except|excluding|without|not|no) (silver|bronze|gold)\b", text):
        filters.facets.setdefault("exclude_materials", set()).add(excluded)
        if (filters.material or "").lower() == excluded:
            filters.material = None
    if raw.get("exclude_materials"):
        filters.facets.setdefault("exclude_materials", set()).update(raw["exclude_materials"])
    if raw.get("materials"):
        filters.facets["materials"] = set(raw["materials"])
        filters.material = None


def facet_matches(p, field, values):
    if field in {"min_year", "max_year"}:
        try:
            year, bound = int(p.get("year")), int(next(iter(values)))
        except (TypeError, ValueError, StopIteration):
            return False
        return year >= bound if field == "min_year" else year <= bound
    if field == "grams":
        return measurement(p, "weight") == Decimal(next(iter(values)))
    if field in {"materials", "exclude_materials"}:
        member = str(p.get("material", "")).lower() in values
        return member if field == "materials" else not member
    if field == "any_terms":
        text = " ".join(str(p.get(k) or "") for k in ("name", "description", "theme")).lower()
        return any(re.search(r"(?<!\w)" + re.escape(word.removesuffix("s")) + r"s?(?!\w)", text)
                   for word in values if word)
    return None
