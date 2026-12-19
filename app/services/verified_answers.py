"""Evidence requirements for catalog searches and time-sensitive public facts."""
import re
from datetime import datetime, timedelta, timezone
from urllib.parse import urlsplit


def today():
    return datetime.now(timezone(timedelta(hours=4))).date().isoformat()


def current_question(message, plan):
    # Semantic classification covers indirect questions and other languages.
    # Explicit freshness requests still take precedence over a stale draft.
    return plan.get("needs_live_search") is True or bool(re.search(
        r"\b(?:current(?:ly)?|today|tonight|latest|now|yesterday|tomorrow|"
        r"this (?:week|month|year)|right now|as of|present day|up.to.date)\b",
        message, re.I,
    ))


def public_evidence(candidate, answer):
    """Accept only web sources linked to an actual passage in this reply."""
    meta = candidate.get("groundingMetadata") or {}
    chunks = meta.get("groundingChunks") or []
    sources = {}
    supported_lead = False
    if not meta.get("webSearchQueries") or candidate.get("finishReason", "STOP") != "STOP":
        return {}
    for support in meta.get("groundingSupports") or []:
        segment = (support.get("segment") or {}).get("text", "").strip()
        if not segment or segment not in answer:
            continue
        for index in support.get("groundingChunkIndices") or []:
            if type(index) is not int or not 0 <= index < len(chunks):
                continue
            web = chunks[index].get("web") or {}
            uri = web.get("uri", "")
            parsed = urlsplit(uri)
            if parsed.scheme != "https" or not parsed.hostname or parsed.username:
                continue
            if answer.lstrip("*# ").startswith(segment.lstrip("*# ")):
                supported_lead = True
            sources[uri] = {"url": uri, "title": web.get("title") or parsed.hostname}
    if not sources or not supported_lead:
        return {}
    return {
        "sources": list(sources.values()),
        "search_suggestions": (meta.get("searchEntryPoint") or {}).get("renderedContent", ""),
    }


# Alias normalization is separate from intent classification. These cover
# common abbreviations; other countries use the planner's canonical name.
COUNTRIES = {
    "Japan": ("Japan", "Japanese"),
    "Canada": ("Canada", "Canadian"),
    "Australia": ("Australia", "Australian"),
    "India": ("India", "Indian"),
    "Germany": ("Germany", "German"),
    "France": ("France", "French"),
    "China": ("China", "Chinese"),
    "United States": ("United States", "United States of America", "USA", "U.S.A.", "US", "U.S.", "American"),
    "United Arab Emirates": ("United Arab Emirates", "UAE", "Emirati"),
    "United Kingdom": ("United Kingdom", "UK", "British"),
}


def origin_filter(raw, query):
    country = raw.get("country")
    country = country.strip() if isinstance(country, str) else ""
    for name, aliases in COUNTRIES.items():
        if country.lower() in {a.lower() for a in aliases}:
            return name
    if country:
        return country
    # Backstop for missing origin in an otherwise valid shopping plan.
    # Avoid matching the pronoun "us" or a name like "UAE Heritage Coin".
    if re.search(r"\b(?:north|south|latin|central) american\b", query, re.I):
        return ""
    for name, aliases in COUNTRIES.items():
        for alias in aliases:
            flags = 0 if alias == "US" else re.I
            token = re.escape(alias)
            if re.search(r"\b" + token + r"\s+(?:(?:gold|silver|bronze|collectible|commemorative)\s+){0,2}coins?\b"
                         r"|\bcoins? (?:issued |minted )?(?:from|in|by) (?:the )?" + token + r"(?!\w)",
                         query, flags):
                return name
    return ""


def country_values(country):
    return {s.lower() for s in COUNTRIES.get(country, (country,))}


def design_terms(message):
    """Recover an explicit motif when the planner omits the constraint."""
    match = re.search(
        r"\bcoins?\s+(?:featuring|depicting|showing|portraying)\s+"
        r"(?:(?:a|an|the)\s+)?([^?.!,;]+)", message, re.I,
    )
    if not match:
        return []
    motif = re.split(r"\s+(?:under|below|over|above|for|priced|please|from|with)\b",
                     match[1], maxsplit=1, flags=re.I)[0].strip().lower()
    if not motif or " or " in motif:
        return []
    return [word.removesuffix("s") if word.endswith("s") and not word.endswith(("ss", "us", "is")) else word
            for word in motif.split(" and ") if word]


def public_update(message):
    """Keep explicit public updates independent of the previous shopping turn."""
    return current_question(message, {}) and not re.search(
        r"\b(?:coins?|stock|available|availability|catalog|collection|your|this|that|it|these|those|items?|products?)\b",
        message, re.I,
    ) and bool(re.search(
        r"\b(?:who|president|prime minister|election|weather|news|rates?|spot|market|gold price|silver price)\b",
        message, re.I,
    ))
