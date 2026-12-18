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
    if re.search(r"\b(?:american|usa|united states|u\.s\.a?)\s+(?:\w+\s+){0,2}coins?\b"
                 r"|\bcoins? (?:issued |minted )?(?:from|in|by) (?:the )?(?:usa|united states)\b",
                 query, re.I) or re.search(r"\bUS coins?\b", query):
        return "United States"
    return ""


def country_values(country):
    return {s.lower() for s in COUNTRIES.get(country, (country,))}
