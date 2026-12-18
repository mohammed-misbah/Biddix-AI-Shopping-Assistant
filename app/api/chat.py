import logging

from fastapi import (
    APIRouter,
    HTTPException,
    Request,
    Response,
)

from schemas.chat import (
    ChatRequest,
    FeedbackRequest,
    ChatResponse,
)

from app.core.config import settings

from app.core.exceptions import (
    LLMServiceError,
    LLMTimeoutError,
    RedisServiceError,
    RetrievalServiceError,
)

from app.services.conversation_service import conversation_service
from app.services.chat_service import (
    chat_service,
)

from app.services.redis_service import (
    redis_service,
)


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/chat",
    tags=["Chat"],
)


@router.post(
    "",
    response_model=ChatResponse,
)
async def chat(
    request: Request,
    payload: ChatRequest,
    response: Response,
):

    request_id = getattr(
        request.state,
        "request_id",
        "unknown",
    )

    client_ip = (
        request.client.host
        if request.client
        else "unknown"
    )

    try:

        (
            allowed,
            current_count,
            retry_after_seconds,
        ) = await redis_service.check_rate_limit(
            identifier=client_ip,
            max_requests=settings.RATE_LIMIT_REQUESTS,
            window_seconds=settings.RATE_LIMIT_WINDOW_SECONDS,
        )

        response.headers[
            "X-RateLimit-Limit"
        ] = str(
            settings.RATE_LIMIT_REQUESTS
        )

        remaining = max(
            settings.RATE_LIMIT_REQUESTS
            - current_count,
            0,
        )

        response.headers[
            "X-RateLimit-Remaining"
        ] = str(
            remaining
        )

        if not allowed:

            logger.warning(
                "RATE LIMIT BLOCKED | "
                "request_id=%s | "
                "client_ip=%s | "
                "count=%s | "
                "limit=%s | "
                "retry_after=%s",
                request_id,
                client_ip,
                current_count,
                settings.RATE_LIMIT_REQUESTS,
                retry_after_seconds,
            )

            raise HTTPException(
                status_code=429,
                detail=(
                    "Too many chat requests. "
                    "Please try again shortly."
                ),
                headers={
                    "Retry-After": str(
                        retry_after_seconds
                    ),
                    "X-RateLimit-Limit": str(
                        settings.RATE_LIMIT_REQUESTS
                    ),
                    "X-RateLimit-Remaining": "0",
                },
            )

        logger.info(
            "RATE LIMIT OK | "
            "request_id=%s | "
            "client_ip=%s | "
            "count=%s | "
            "limit=%s | "
            "remaining=%s",
            request_id,
            client_ip,
            current_count,
            settings.RATE_LIMIT_REQUESTS,
            remaining,
        )

        result = await chat_service.chat(
            message=payload.message,
            session_id=payload.session_id,
            current_product_id=payload.current_product_id,
            request_id=request_id,
        )

        duration = result.pop("_gemini_ms", None)
        if duration is not None:
            response.headers["Server-Timing"] = f"gemini;dur={duration:.2f}"
        return ChatResponse(
            **result
        )

    except LLMTimeoutError:

        logger.warning(
            "LLM TIMEOUT | "
            "request_id=%s | "
            "client_ip=%s",
            request_id,
            client_ip,
        )

        raise HTTPException(
            status_code=503,
            detail=(
                "The AI service is taking too long "
                "to respond. Please try again shortly."
            ),
        )

    except LLMServiceError:

        logger.error(
            "LLM SERVICE ERROR | "
            "request_id=%s | "
            "client_ip=%s",
            request_id,
            client_ip,
        )

        raise HTTPException(
            status_code=503,
            detail=(
                "The AI service is temporarily unavailable. "
                "Please try again shortly."
            ),
        )

    except RedisServiceError:

        logger.error(
            "REDIS SERVICE ERROR | "
            "request_id=%s | "
            "client_ip=%s",
            request_id,
            client_ip,
        )

        raise HTTPException(
            status_code=503,
            detail=(
                "The chat service is temporarily unavailable. "
                "Please try again shortly."
            ),
        )

    except RetrievalServiceError:

        logger.error(
            "RETRIEVAL SERVICE ERROR | "
            "request_id=%s | "
            "client_ip=%s",
            request_id,
            client_ip,
        )

        raise HTTPException(
            status_code=503,
            detail=(
                "Product search is temporarily unavailable. "
                "Please try again shortly."
            ),
        )

    except HTTPException:

        raise

    except Exception as exc:

        logger.exception(
            "CHAT ENDPOINT ERROR | "
            "request_id=%s | "
            "client_ip=%s | "
            "error_type=%s | "
            "error=%s",
            request_id,
            client_ip,
            type(exc).__name__,
            exc,
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Unable to process chat request."
            ),
        ) from exc


@router.post("/feedback")
async def feedback(request: Request, payload: FeedbackRequest):
    ip = request.client.host if request.client else "unknown"
    try:
        allowed, _, retry = await redis_service.check_rate_limit(
            identifier=f"feedback:{ip}",
            max_requests=settings.RATE_LIMIT_REQUESTS,
            window_seconds=settings.RATE_LIMIT_WINDOW_SECONDS,
        )
        if not allowed:
            raise HTTPException(
                429, "Too many votes.", headers={"Retry-After": str(retry)}
            )
        status = await redis_service.record_feedback(
            conversation_service._session_key(payload.session_id),
            str(payload.message_id),
            payload.helpful,
        )
    except RedisServiceError as exc:
        raise HTTPException(503, "Could not save feedback. Please try again.") from exc
    if status == 0:
        raise HTTPException(404, "This response has expired or is unknown.")
    if status == -1:
        raise HTTPException(409, "This response already has a vote.")
    return {"saved": True}
