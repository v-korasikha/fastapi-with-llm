# ─────────────────────────────────────────────────────────────
# 1. Imports
# ─────────────────────────────────────────────────────────────
import json
import logging
import os
import time
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI, OpenAIError
from pydantic import BaseModel, Field, field_validator

# ─────────────────────────────────────────────────────────────
# 2. Logging and application setup
# ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

MODEL = "gpt-4.1-mini"

app = FastAPI(title="ChatGPT API Service")

# ─────────────────────────────────────────────────────────────
# 3. Request logging middleware
# ─────────────────────────────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.perf_counter()

    try:
        response = await call_next(request)
    except Exception:
        duration_ms = (time.perf_counter() - start_time) * 1000
        logger.exception(
            "%s %s failed after %.2fms",
            request.method,
            request.url.path,
            duration_ms,
        )
        raise

    duration_ms = (time.perf_counter() - start_time) * 1000
    logger.info(
        "%s %s -> %s in %.2fms",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    return response

# ─────────────────────────────────────────────────────────────
# 4. Request and response models
# ─────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10_000)

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, message: str) -> str:
        message = message.strip()
        if not message:
            raise ValueError("message must not be blank")
        return message


class ChatResponse(BaseModel):
    response: str

# ─────────────────────────────────────────────────────────────
# 5. OpenAI client dependency
# ─────────────────────────────────────────────────────────────
async def get_openai_client() -> AsyncIterator[AsyncOpenAI]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.error("OPENAI_API_KEY is not configured.")
        raise HTTPException(
            status_code=503,
            detail="The service is not configured with an OPENAI_API_KEY.",
        )

    client = AsyncOpenAI(api_key=api_key)
    try:
        yield client
    finally:
        await client.close()

# ─────────────────────────────────────────────────────────────
# 6. Standard chat endpoint
# ─────────────────────────────────────────────────────────────
@app.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    client: Annotated[AsyncOpenAI, Depends(get_openai_client)],
) -> ChatResponse:
    try:
        result = await client.responses.create(
            model=MODEL,
            input=request.message,
        )
    except OpenAIError as error:
        logger.exception("OpenAI API request failed (%s).", type(error).__name__)
        raise HTTPException(
            status_code=502,
            detail="The upstream AI provider request failed.",
        ) from error

    return ChatResponse(response=result.output_text)

# ─────────────────────────────────────────────────────────────
# 7. Streaming chat endpoint
# ─────────────────────────────────────────────────────────────
@app.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    client: Annotated[AsyncOpenAI, Depends(get_openai_client)],
) -> StreamingResponse:
    try:
        stream = await client.responses.create(
            model=MODEL,
            input=request.message,
            stream=True,
        )
    except OpenAIError as error:
        logger.exception("OpenAI API request failed (%s).", type(error).__name__)
        raise HTTPException(
            status_code=502,
            detail="The upstream AI provider request failed.",
        ) from error

    async def stream_response() -> AsyncIterator[str]:
        try:
            async with stream:
                async for event in stream:
                    if event.type == "response.output_text.delta":
                        yield f"data: {json.dumps(event.delta)}\n\n"
                    elif event.type in ("response.failed", "response.incomplete"):
                        logger.error("OpenAI streaming response did not complete.")
                        yield (
                            "event: error\n"
                            'data: {"detail":"The upstream AI provider request failed."}\n\n'
                        )
                        return
        except OpenAIError as error:
            logger.exception(
                "OpenAI response stream failed (%s).",
                type(error).__name__,
            )
            yield (
                "event: error\n"
                'data: {"detail":"The upstream AI provider request failed."}\n\n'
            )
            return

        yield "data: [DONE]\n\n"

    return StreamingResponse(
        stream_response(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
