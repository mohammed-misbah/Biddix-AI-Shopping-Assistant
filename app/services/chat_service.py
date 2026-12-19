import asyncio
import logging
import os
import re
import time
import uuid
from typing import Any
from weakref import WeakValueDictionary

from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.core.exceptions import RetrievalServiceError
from app.services.catalog_operations import apply_facets, calculate, local_plan, operation
from app.services.shopping_guidance import prepare_goal, alternatives
from app.services.catalog_reply import availability, render_reply
from app.services.verified_answers import (
    country_values, origin_filter, current_question, design_terms, public_update,
)
from app.services.conversation_service import (
    CatalogFilters,
    conversation_service,
)
from app.services.grounding_service import grounding_service
from app.services.llm_service import llm_service
from app.services.product_service import product_service
from app.services.query_router import query_router
from app.services.retrieval_service import retrieval_service


logger = logging.getLogger(__name__)


class ChatService:

    def __init__(self):
        # Only concurrent turns for the same session wait for each other.
        # Idle locks disappear automatically. Redis remains the state store.
        self._turns = WeakValueDictionary()

    async def chat(
        self,
        message: str,
        session_id: str | None = None,
        request_id: str | None = None,
        current_product_id: str | None = None,
    ) -> dict[str, Any]:

        session_id = session_id or str(uuid.uuid4())
        key = (asyncio.get_running_loop(), session_id)
        lock = self._turns.setdefault(key, asyncio.Lock())
        async with lock:
            return await self._chat_turn(
                message, session_id, request_id or "unknown", current_product_id
            )

    async def _chat_turn(
        self,
        message: str,
        session_id: str,
        request_id: str,
        current_product_id: str | None,
    ) -> dict[str, Any]:
        started = time.perf_counter()

        # Read one consistent snapshot instead of fetching the same JSON
        # for history, mode, previous results, selection and focus.
        session = await run_in_threadpool(conversation_service.get_session, session_id)
        history_text = self._format_history(session.turns[-settings.MAX_TURNS:])
        previous_mode = session.last_mode
        result_ids = session.last_result_product_ids
        selected_ids = session.selected_product_ids
        focused_id = session.focused_product_id

        previous_products = retrieval_service.get_products_by_ids(
            result_ids
        )
        selected_products = retrieval_service.get_products_by_ids(
            selected_ids
        )
        focused_products = (
            retrieval_service.get_products_by_ids([focused_id])
            if focused_id
            else []
        )
        focused_product = (
            focused_products[0] if focused_products else None
        )

        if current_product_id:
            requested = retrieval_service.get_products_by_ids(
                [current_product_id]
            )
            if requested:
                focused_product = requested[0]

        gemini_first = (
            os.getenv("BIDDIX_GEMINI_FIRST", "0").strip().lower()
            in {"1", "true", "yes"}
        )

        retrieval_ms = 0.0
        intent_ms = 0.0
        gemini_ms = 0.0
        evidence = {}

        intent = None
        # Preserve the configured retrieval path for legacy integrations.
        quick = local_plan(message, previous_products, selected_products, focused_product) if gemini_first else None
        if not quick and public_update(message):
            products, mode, action, limit = [], "knowledge", "none", None
            route_name = "public_update"
        elif gemini_first:
            intent_started = time.perf_counter()

            if quick and quick["intent"] == "writing":
                quick = {"intent": "knowledge", "local": True,
                         "answer": await llm_service.write_note(message, history_text)}
            intent = quick or await llm_service.interpret_request(
                user_message=message,
                conversation_history=history_text,
                previous_products=previous_products,
                selected_products=selected_products,
                focused_product=focused_product,
            )

            prepare_goal(intent, message, session.turns[-settings.MAX_TURNS:])
            if intent["intent"] not in {"knowledge", "unknowns", "availability"}:
                intent["operation"] = intent.get("operation") or operation(message)
                if intent.get("operation") == "total" and re.search(r"\bboth\b", message, re.I):
                    intent["quantity"] = 1
                if intent.get("different_material") or re.search(
                        r"\b(?:different|another|other) (?:metal|material)\b", message, re.I):
                    intent.update(goal="alternative", different_material=True, intent="recommendation")
                if intent.get("goal") == "gift" and intent["intent"] == "recommendation":
                    if not re.search(r"\b(?:\d{1,2}|two|three|four|five|some|several|options|suggestions|few)\b", message, re.I):
                        intent["count"] = 1
                if re.search(r"\b(?:beginner|novice|starting out|first.time collector)\b", message, re.I):
                    intent["beginner"] = True
                recap = re.search(r"\b(?:recap|summar(?:y|ise|ize)|roundup|overview)\b", message, re.I)
                pick = re.search(r"\b(?:best|pick|recommend|choose|suits?|choice|start with)\b", message, re.I)
                if previous_products and intent.get("beginner") and pick and not recap and re.search(
                        r"\b(?:these|those|which one|of them|among them)\b", message, re.I):
                    intent.update(intent="recommendation", goal=None, count=1, previous_only=True,
                                  reference_scope="previous_results", referenced_product_ids=[])
                if intent.get("goal") == "recap":
                    if pick:
                        intent["pick"] = True
                    if intent.get("response_style") in {"brief", "very_brief"} or re.search(
                            r"\b(?:brief|short|quick|concise|briefly)\b", message, re.I):
                        intent["brief_recap"] = True
                        if re.search(r"\b(?:those|these|list|options|coins)\b", message, re.I):
                            intent["reference_scope"] = "previous_results"
            if intent.get("goal") == "alternative":
                # A relative price ceiling from the last turn is not a new budget.
                raw = intent.setdefault("filters", {})
                if raw.get("max_price") is None and not re.search(r"\d|no (?:limit|budget)|any price", message, re.I):
                    # Only look back through the current selection, never an unrelated older search.
                    for turn in reversed(session.turns[-settings.MAX_TURNS:]):
                        if turn.role != "user":
                            continue
                        ceiling = self._explicit_max_price(turn.content)
                        inclusive = re.search(r"\b(?:afford|budget(?: is| of)?|up to|at most)\s*(?:aed\s*)?([\d,]+(?:\.\d+)?)", turn.content, re.I)
                        if ceiling is None and inclusive and inclusive[1].replace(",", "").replace(".", "").isdigit():
                            raw["max_price"] = float(inclusive[1].replace(",", ""))
                            break
                        if ceiling is not None:
                            raw["max_price"] = ceiling
                            intent["strict_ceiling"] = ceiling
                            break
                        if re.search(r"\b(?:show|recommend|find|suggest|list|budget|price)\b", turn.content, re.I):
                            break
            intent_ms = (
                time.perf_counter() - intent_started
            ) * 1000

            retrieval_started = time.perf_counter()

            products, mode, action, limit = await run_in_threadpool(
                self._gemini_products,
                message=message,
                intent=intent,
                previous_products=previous_products,
                selected_products=selected_products,
                focused_product=focused_product,
                session_id=session_id,
            )

            retrieval_ms = (
                time.perf_counter() - retrieval_started
            ) * 1000

            response_style = intent.get(
                "response_style", "normal"
            )
            route_name = intent.get(
                "intent", "unknown"
            )

        else:
            route = query_router.route(
                message=message,
                previous_mode=previous_mode,
            )

            retrieval_started = time.perf_counter()

            if route.mode != "knowledge" and (origin_filter({}, message) or design_terms(message)):
                intent = {"intent": "product_search", "filters": {}}
                products = await run_in_threadpool(
                    self._constrained_products, message, intent, session_id
                )
            else:
                products = await run_in_threadpool(
                    self._legacy_products,
                    message=message,
                    session_id=session_id,
                    route=route,
                    session=session,
                    previous_products=previous_products,
                    selected_products=selected_products,
                    focused_product=focused_product,
                )

            retrieval_ms = (time.perf_counter() - retrieval_started) * 1000

            mode = route.mode
            action = route.product_action
            limit = route.selection_limit
            response_style = route.response_style

            route_name = (
                route.follow_up_type
                if route.is_follow_up
                else "new"
            )

        logger.info(
            "CHAT ROUTE | request_id=%s | "
            "session_id=%s | mode=%s | "
            "action=%s | route=%s | gemini_first=%s",
            request_id,
            session_id,
            mode,
            action,
            route_name,
            gemini_first,
        )

        await run_in_threadpool(
            conversation_service.add_user_message,
            session_id=session_id,
            message=message,
            mode=mode,
        )

        if action == "calculate":
            # The only input to arithmetic is the validated list of catalog records.
            answer = calculate(intent["operation"], products, intent.get("quantity", 1))
            gemini_ms = intent_ms
        elif mode == "knowledge" and not (intent or {}).get("local") and current_question(message, intent or {}):
            started_search = time.perf_counter()
            answer, evidence = await llm_service.current_answer(
                (intent or {}).get("public_question") or message
            )
            gemini_ms = intent_ms + (time.perf_counter() - started_search) * 1000
        elif intent is not None:
            answer = (
                "Which coin do you mean? You can give its name or list number."
                if action in {"clarify_stock", "clarify_gift"} else render_reply(intent, products)
            )
            gemini_ms = intent_ms
        else:
            gemini_started = time.perf_counter()
            answer = await llm_service.generate_response(
                user_message=message,
                products=products,
                mode=mode,
                conversation_history=history_text,
                response_style=response_style,
            )
            gemini_ms = (time.perf_counter() - gemini_started) * 1000

        if action != "calculate":
            # The checked answer is saved in Redis.
            answer = grounding_service.ground_response(
                answer=answer,
                products=products,
                mode=mode,
                request_id=request_id,
            )

        message_id = str(uuid.uuid4())
        await run_in_threadpool(
            conversation_service.add_assistant_message,
            message_id=message_id,
            session_id=session_id,
            message=answer,
        )

        if mode == "knowledge" or action == "brief_recap":
            visible_products = []

        else:
            visible_products = self._order_products_by_answer(
                products,
                answer,
            )

            if action == "choose" and limit:
                mentioned = self._recommended_products_in_answer(
                    visible_products,
                    answer,
                    limit,
                )

                # If no product was explicitly mentioned,
                # retain one real product as a safe default.
                if not mentioned:
                    mentioned = visible_products[:1]

                visible_products = mentioned

                if len(visible_products) == 1:
                    await run_in_threadpool(
                        conversation_service.set_focused_product,
                        session_id=session_id,
                        product=visible_products[0],
                    )

                else:
                    await run_in_threadpool(
                        conversation_service.set_selected_products,
                        session_id=session_id,
                        products=visible_products,
                    )

        total_ms = (
            time.perf_counter() - started
        ) * 1000

        logger.info(
            "CHAT METRICS | request_id=%s | "
            "session_id=%s | mode=%s | "
            "products=%s | intent_ms=%.2f | "
            "retrieval_ms=%.2f | gemini_ms=%.2f | "
            "chat_total_ms=%.2f",
            request_id,
            session_id,
            mode,
            len(visible_products),
            intent_ms,
            retrieval_ms,
            gemini_ms,
            total_ms,
        )

        return {
            "answer": answer,
            "message_id": message_id,
            "_gemini_ms": gemini_ms,
            **evidence,
            "session_id": session_id,
            "products": [
                self._serialize_product(product)
                for product in visible_products
            ],
        }

    # --------------------------------------------------
    # NUMERIC PRICE SAFETY GUARD
    # --------------------------------------------------

    @staticmethod
    def _explicit_max_price(
        message: str,
    ) -> float | None:
        """
        Protect clear numeric upper-price requests.

        Examples:
        - below 300 AED
        - under AED 500
        - less than 250 dirhams

        Gemini still performs intent interpretation.
        """

        pattern = (
            r"\b(?:under|below|less\s+than|cheaper\s+than)"
            r"\s*(?:AED|DHS?|dirhams?)?\s*"
            r"([\d,]+(?:\.\d+)?)"
            r"\s*(?:AED|DHS?|dirhams?)?\b"
        )

        match = re.search(
            pattern,
            message,
            re.IGNORECASE,
        )

        if not match:
            return None

        try:
            return float(
                match.group(1).replace(",", "")
            )
        except ValueError:
            return None

    # --------------------------------------------------
    # GEMINI-FIRST PRODUCT SELECTION
    # --------------------------------------------------

    def _gemini_products(
        self,
        message: str,
        intent: dict[str, Any],
        previous_products: list[dict[str, Any]],
        selected_products: list[dict[str, Any]],
        focused_product: dict[str, Any] | None,
        session_id: str,
    ) -> tuple[
        list[dict[str, Any]],
        str,
        str,
        int | None,
    ]:

        kind = intent.get(
            "intent", "product_search"
        )
        scope = intent.get(
            "reference_scope", "none"
        )
        search_query = intent.get(
            "search_query", ""
        ).strip()

        count = intent.get("count")
        comparison_count = intent.get(
            "comparison_count"
        )
        requested_ids = intent.get(
            "referenced_product_ids", []
        )

        limit = count or 5
        limit = max(1, min(limit, 20))

        mode = (
            "knowledge"
            if kind == "knowledge"
            else "catalog"
        )

        if mode == "knowledge":
            return [], mode, "none", None

        if kind == "unknowns":
            return ([focused_product] if focused_product else previous_products if len(previous_products) == 1 else []), mode, "none", None

        if intent.get("goal") == "recap":
            if focused_product:
                intent["preferred_id"] = focused_product["product_id"]
            recent = selected_products if scope == "selected_products" else previous_products
            if not recent and scope != "selected_products":
                recent = selected_products or ([focused_product] if focused_product else [])
            if intent.get("brief_recap"):
                return list(recent), mode, "brief_recap", None
            return list(recent), mode, "none", None

        products: list[dict[str, Any]] = []
        used_previous = False

        # Resolve product IDs only from trusted
        # products in this customer's session.
        if requested_ids:
            allowed = {
                str(p.get("product_id"))
                for p in (
                    previous_products
                    + selected_products
                    + (
                        [focused_product]
                        if focused_product
                        else []
                    )
                )
            }

            safe_ids = [
                product_id
                for product_id in requested_ids
                if product_id in allowed
            ]

            if safe_ids:
                products = (
                    retrieval_service.get_products_by_ids(
                        safe_ids
                    )
                )
                used_previous = True

        # Restore the customer's referenced products.
        if not products:
            if scope == "focused_product":
                products = (
                    [focused_product]
                    if focused_product
                    else []
                )
                used_previous = True

            elif scope == "selected_products":
                products = list(selected_products)
                used_previous = True

            elif scope == "previous_results":
                products = list(previous_products)
                used_previous = True

        if (
            not products
            and scope != "named_products"
            and kind in {
                "follow_up",
                "comparison",
                "cheapest",
                "availability",
                "product_detail",
            }
        ):
            products = (
                list(selected_products)
                or (
                    [focused_product]
                    if focused_product
                    else []
                )
                or list(previous_products)
            )
            used_previous = bool(products)

        if intent.get("operation") and scope != "named_products":
            if requested_ids and len({p["product_id"] for p in products}) != len(requested_ids):
                return [], mode, "calculate", None
            if not requested_ids and scope in {"none", "selected_products"}:
                products = selected_products or previous_products
            return products, mode, "calculate", None

        # Get structured filters from Gemini.
        raw_filters = intent.get("filters") or {}
        filters = self._intent_filters(raw_filters)
        self._apply_constraints(message, intent, filters)

        # Enforce an explicit upper-price limit
        # even if Gemini forgets to extract it.
        explicit_max = self._explicit_max_price(message)
        if explicit_max is None:
            explicit_max = intent.get("strict_ceiling")

        # A relative request imposes a second strict ceiling. Use the
        # verified reference price even when the stated budget is higher.
        relative = intent.get("cheaper_than_reference") or re.search(
            r"\b(?:cheaper|less expensive|more affordable)\b"
            r"(?!\s+than\s*(?:aed|dhs?|dirhams?)?\s*\d)",
            message, re.IGNORECASE,
        )
        if relative and kind in {"recommendation", "product_search", "follow_up",
                                 "catalog_list", "cheapest"}:
            reference = products[0] if requested_ids and len(products) == 1 else focused_product
            if not reference and len(selected_products or previous_products) == 1:
                reference = (selected_products or previous_products)[0]
            if reference and reference.get("currency") == "AED":
                try:
                    price = float(reference["price"])
                except (KeyError, TypeError, ValueError):
                    return [], mode, "none", None
                explicit_max = price if explicit_max is None else min(price, explicit_max)
                if not intent.get("previous_only"):
                    # The reference is a comparison point, not a candidate.
                    products = []
                    used_previous = False
                    kind = "recommendation"
                    limit = count or 1

        if explicit_max is not None:
            if filters.max_price is None:
                filters.max_price = explicit_max
            else:
                filters.max_price = min(
                    float(filters.max_price),
                    explicit_max,
                )

        if explicit_max is not None and filters.max_price == explicit_max:
            filters.max_price_inclusive = False

        if kind == "availability":
            filters.in_stock = False
            if not intent.get("multiple_stock") and scope != "named_products":
                if len(products) != 1:
                    if focused_product and not requested_ids:
                        products = [focused_product]
                    else:
                        return [], mode, "clarify_stock", None

        if (intent.get("goal") == "alternative" and scope != "named_products"
                and not intent.get("previous_only")):
            anchor = focused_product or (products[0] if len(products) == 1 else None)
            if anchor:
                if intent.get("different_material"):
                    old = str(anchor.get("material") or "").lower()
                    filters.facets.setdefault("exclude_materials", set()).add(old)
                    if (filters.material or "").lower() == old:
                        filters.material = None
                choices = alternatives(intent, anchor, filters, product_service.products)
                products = choices[:count or 1]
                conversation_service.set_search_state(
                    session_id=session_id, products=products, filters=filters,
                    semantic_query=search_query or message,
                )
                return products, mode, "choose", count or 1

        # New budget suggestions may need a wider search. Never substitute
        # products for a named item or a question limited to earlier cards.
        budget_search = (
            filters.max_price is not None
            and kind in {"follow_up", "recommendation", "product_search", "catalog_list"}
            and scope != "named_products"
            and not intent.get("previous_only")
        )
        if products:
            products = [p for p in products if retrieval_service._passes_filters(p, filters)]
            if not products:
                if not budget_search and (not filters.facets or intent.get("previous_only")):
                    return [], mode, "none", None
                used_previous = False
                if kind == "follow_up":
                    kind = "recommendation"
        elif intent.get("previous_only"):
            return [], mode, "none", None
        elif budget_search:
            used_previous = False

        # Fetch real catalog products.
        if not products:
            if (filters.facets.keys() & {"min_year", "max_year", "any_terms", "materials", "grams"}
                    and scope != "named_products"):
                matches = self._catalog_list(len(product_service.products), filters)
                products = matches[:count or 20]
                intent["match_count"] = len(matches)
            elif kind == "catalog_list" and not search_query:
                products = self._catalog_list(
                    limit=limit,
                    filters=filters,
                )
            else:
                products = self._retrieve_products(
                    query=search_query or message,
                    filters=filters,
                    limit=limit,
                    strict_match=scope == "named_products",
                )

                if (
                    not products
                    and kind == "catalog_list"
                ):
                    products = self._catalog_list(
                        limit=limit,
                        filters=filters,
                    )

        # Recheck hard constraints at the boundary, including any fallback list.
        if filters.facets or filters.material or filters.year or filters.min_price is not None or filters.max_price is not None:
            products = [p for p in products if retrieval_service._passes_filters(p, filters)]

        # Final price check applies even when
        # product candidates came from conversation memory.
        if explicit_max is not None:
            verified_products = []

            for product in products:
                try:
                    price = float(product["price"])
                except (
                    KeyError,
                    TypeError,
                    ValueError,
                ):
                    continue

                if price < explicit_max:
                    verified_products.append(product)

            products = verified_products

        if intent.get("operation"):
            return products, mode, "calculate", None
        if intent.get("goal") == "gift" and kind == "product_detail" and len(products) > 1 and not requested_ids:
            return [], mode, "clarify_gift", None
        if kind == "recommendation" and intent.get("beginner") and products:
            intent["beginner_pool"] = len(products)
            products = self._choose_cheapest(products)
        if kind == "recommendation":
            intent["intent"] = kind
            products = products[:count or 1]

        # New searches clear old selections. Save them before setting focus.
        refined = intent.get("refinement") or (
            scope == "previous_results" and not requested_ids
            and kind in {"follow_up", "product_search", "catalog_list"}
            and (filters.material or filters.year or filters.facets
                 or filters.min_price is not None or filters.max_price is not None)
        )
        if refined or (not used_previous and (products or filters.facets or filters.material)):

            conversation_service.set_search_state(
                session_id=session_id,
                products=products,
                filters=filters,
                semantic_query=search_query or message,
            )

        action = "none"
        selection_limit = None

        if kind == "cheapest":
            products = self._choose_cheapest(products)

            if products:
                conversation_service.set_focused_product(
                    session_id=session_id,
                    product=products[0],
                )

        elif kind == "comparison":
            selection_limit = comparison_count or 2

            if len(products) > selection_limit:
                products = products[:selection_limit]

            if products:
                conversation_service.set_selected_products(
                    session_id=session_id,
                    products=products,
                )

        elif kind == "recommendation":
            action = "choose"

            # Allow multiple genuine recommendations.
            selection_limit = count or 5

        elif kind in {
            "availability",
            "product_detail",
        }:
            if len(products) == 1:
                conversation_service.set_focused_product(
                    session_id=session_id,
                    product=products[0],
                )

        return (
            products,
            mode,
            action,
            selection_limit,
        )

    # --------------------------------------------------
    # CATALOG AND FILTER HELPERS
    # --------------------------------------------------

    def _constrained_products(self, message, intent, session_id):
        filters = retrieval_service.extract_filters(query=message)
        self._apply_constraints(message, intent, filters)
        products = self._catalog_list(5, filters)
        conversation_service.set_search_state(
            session_id=session_id, products=products, filters=filters,
            semantic_query=message,
        )
        return products

    @staticmethod
    def _apply_constraints(message, intent, filters):
        raw = intent.setdefault("filters", {})
        intent["catalog_materials"] = sorted(retrieval_service.material_values)
        country = origin_filter(raw, message)
        if country:
            intent["requested_country"] = country
            filters.facets["country"] = country_values(country)
        terms = design_terms(message) or raw.get("required_terms")
        if terms:
            raw["required_terms"] = terms
            filters.facets["required_terms"] = set(terms)
        apply_facets(message, raw, filters)

    def _catalog_list(
        self,
        limit: int,
        filters: CatalogFilters | None = None,
    ) -> list[dict[str, Any]]:

        catalog = product_service.products

        if filters is None:
            return [
                dict(product)
                for product in catalog[:limit]
            ]

        return [
            dict(product)
            for product in catalog
            if retrieval_service._passes_filters(
                product,
                filters,
            )
        ][:limit]

    @staticmethod
    def _intent_filters(
        raw: dict[str, Any],
    ) -> CatalogFilters:

        if not isinstance(raw, dict):
            raw = {}

        filters = CatalogFilters()

        filters.material = raw.get("material")
        filters.year = raw.get("year")
        filters.min_price = raw.get("min_price")
        filters.max_price = raw.get("max_price")

        if raw.get("in_stock") is True:
            filters.in_stock = True

        return filters

    # --------------------------------------------------
    # LEGACY ROUTER COMPATIBILITY
    # --------------------------------------------------

    def _legacy_products(
        self,
        message: str,
        session_id: str,
        route,
        session,
        previous_products: list[dict[str, Any]],
        selected_products: list[dict[str, Any]],
        focused_product: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:

        if route.mode == "knowledge":
            return []

        matched = self._match_named_product_reference(
            message,
            previous_products,
        )

        if (
            matched
            and route.follow_up_type != "refine_search"
        ):
            products = matched

            conversation_service.set_focused_product(
                session_id=session_id,
                product=products[0],
            )

        elif route.follow_up_type == "reuse_focus":
            products = (
                [focused_product]
                if focused_product
                else []
            )

        elif route.follow_up_type == "reuse_selection":
            products = list(selected_products)

        elif route.follow_up_type == "reuse_results":
            products = list(previous_products)

        elif route.follow_up_type == "refine_search":
            filters = retrieval_service.extract_filters(
                query=message,
                base_filters=session.active_filters,
            )

            previous_query = session.semantic_query

            query = self._merge_semantic_query(
                previous_query,
                message,
            )

            products = self._retrieve_products(
                query=query,
                filters=filters,
                limit=5,
                strict_match=route.strict_catalog_match,
            )

            conversation_service.set_search_state(
                session_id=session_id,
                products=products,
                filters=filters,
                semantic_query=query,
            )

        else:
            filters = retrieval_service.extract_filters(
                query=message
            )

            products = self._retrieve_products(
                query=message,
                filters=filters,
                limit=5,
                strict_match=route.strict_catalog_match,
            )

            conversation_service.set_search_state(
                session_id=session_id,
                products=products,
                filters=filters,
                semantic_query=message,
            )

        if route.product_action == "cheapest":
            products = self._choose_cheapest(products)

            if products:
                conversation_service.set_focused_product(
                    session_id=session_id,
                    product=products[0],
                )

        elif route.product_action == "availability":
            products = self._resolve_referenced_products(
                message,
                products,
            )

            if len(products) == 1:
                conversation_service.set_focused_product(
                    session_id=session_id,
                    product=products[0],
                )

        return products

    # --------------------------------------------------
    # RETRIEVAL ERROR HANDLING
    # --------------------------------------------------

    @staticmethod
    def _retrieve_products(
        query: str,
        filters: CatalogFilters,
        limit: int,
        strict_match: bool,
    ) -> list[dict[str, Any]]:

        try:
            return retrieval_service.retrieve(
                query=query,
                filters=filters,
                limit=limit,
                strict_match=strict_match,
            )

        except RetrievalServiceError:
            raise

        except Exception as exc:
            logger.exception(
                "PRODUCT RETRIEVAL ERROR | error_type=%s",
                type(exc).__name__,
            )

            raise RetrievalServiceError(
                "Product retrieval failed."
            ) from exc

    # --------------------------------------------------
    # CONVERSATION AND PRODUCT HELPERS
    # --------------------------------------------------

    @staticmethod
    def _format_history(history) -> str:
        if not history:
            return ""

        return "\n".join(
            (
                "Customer"
                if turn.role == "user"
                else "Assistant"
            ) + ": " + turn.content
            for turn in history
        )

    @staticmethod
    def _choose_cheapest(
        products: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:

        priced = []

        for product in products:
            try:
                price = float(product.get("price"))
            except (TypeError, ValueError):
                continue

            priced.append((price, product))

        if not priced:
            return []

        return [
            min(
                priced,
                key=lambda item: item[0],
            )[1]
        ]

    @staticmethod
    def _merge_semantic_query(
        previous_query: str,
        message: str,
    ) -> str:

        if not previous_query:
            return message

        return (
            previous_query.strip()
            + " "
            + message.strip()
        )

    @staticmethod
    def _match_named_product_reference(
        message: str,
        products: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:

        ignored = {
            "coin",
            "coins",
            "product",
            "products",
            "piece",
            "pieces",
            "silver",
            "gold",
            "the",
            "and",
            "2023",
            "2024",
            "2025",
            "2026",
        }

        words = set(
            re.findall(
                r"[a-z0-9]+",
                message.lower(),
            )
        )

        matches = []

        for product in products:
            name = str(
                product.get("name", "")
            ).lower()

            tokens = set(
                re.findall(
                    r"[a-z0-9]+",
                    name,
                )
            ) - ignored

            if tokens and len(tokens & words) >= 1:
                matches.append(product)

        return (
            matches
            if len(matches) == 1
            else []
        )

    def _resolve_referenced_products(
        self,
        message: str,
        products: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:

        text = message.lower()

        if (
            "cheaper one" in text
            or "cheapest one" in text
        ):
            return self._choose_cheapest(products)

        if (
            "expensive one" in text
            or "most expensive" in text
        ):
            try:
                return [
                    max(
                        products,
                        key=lambda p: float(p["price"]),
                    )
                ]
            except (
                ValueError,
                KeyError,
                TypeError,
            ):
                return []

        if "first one" in text:
            return products[:1]

        if "second one" in text:
            return products[1:2]

        return products

    @staticmethod
    def _products_mentioned_in_answer(
        products: list[dict[str, Any]],
        answer: str,
        limit: int,
    ) -> list[dict[str, Any]]:

        lower = answer.lower()

        return [
            product
            for product in products
            if str(
                product.get("name", "")
            ).lower() in lower
        ][:limit]

    @staticmethod
    def _recommended_products_in_answer(
        products: list[dict[str, Any]],
        answer: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        """
        Select real product cards mentioned by
        name or by an actual catalog price.

        This is only for card selection.
        It does not replace grounding_service.
        """

        lower = answer.lower()
        mentioned_prices: set[float] = set()

        patterns = (
            r"\bAED\s*([\d,]+(?:\.\d+)?)",
            r"\b([\d,]+(?:\.\d+)?)\s*AED\b",
        )

        for pattern in patterns:
            for match in re.finditer(
                pattern,
                answer,
                re.IGNORECASE,
            ):
                try:
                    mentioned_prices.add(
                        round(
                            float(
                                match.group(1).replace(",", "")
                            ),
                            2,
                        )
                    )
                except ValueError:
                    continue

        matches = []

        for product in products:
            name = str(
                product.get("name", "")
            ).lower()

            try:
                price = round(
                    float(product["price"]),
                    2,
                )
            except (
                KeyError,
                TypeError,
                ValueError,
            ):
                price = None

            name_matches = (
                bool(name)
                and name in lower
            )
            price_matches = (
                price is not None
                and price in mentioned_prices
            )

            if name_matches or price_matches:
                matches.append(product)

            if len(matches) >= limit:
                break

        return matches

    @staticmethod
    def _order_products_by_answer(
        products: list[dict[str, Any]],
        answer: str,
    ) -> list[dict[str, Any]]:

        lower = answer.lower()
        indexed = list(enumerate(products))

        indexed.sort(
            key=lambda item: (
                0
                if str(
                    item[1].get("name", "")
                ).lower() in lower
                else 1,
                lower.find(
                    str(
                        item[1].get("name", "")
                    ).lower()
                )
                if str(
                    item[1].get("name", "")
                ).lower() in lower
                else item[0],
                item[0],
            )
        )

        return [
            product
            for _, product in indexed
        ]

    @staticmethod
    def _serialize_product(
        product: dict[str, Any],
    ) -> dict[str, Any]:

        fields = (
            "product_id",
            "name",
            "category",
            "year",
            "material",
            "weight",
            "purity",
            "price",
            "currency",
            "description",
            "product_url",
        )

        result = {field: product.get(field) for field in fields}
        result["availability_status"] = availability(product)
        return result


chat_service = ChatService()
