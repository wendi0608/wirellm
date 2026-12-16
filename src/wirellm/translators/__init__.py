"""多协议请求与响应转换器（OpenAI Responses / Anthropic Messages / Gemini <-> OpenAI Chat Completions）。"""

from wirellm.translators.anthropic import (
    AnthropicStreamTranslator,
    anthropic_error_response,
    anthropic_to_openai_request,
    openai_to_anthropic_response,
)
from wirellm.translators.gemini import (
    gemini_error_response,
    gemini_to_openai_request,
    openai_sse_line_to_gemini_chunk,
    openai_to_gemini_response,
)
from wirellm.translators.responses import (
    ResponsesStreamTranslator,
    chat_to_responses_response,
    responses_error_response,
    responses_to_chat_request,
)

__all__ = [
    "AnthropicStreamTranslator",
    "ResponsesStreamTranslator",
    "anthropic_error_response",
    "anthropic_to_openai_request",
    "chat_to_responses_response",
    "gemini_error_response",
    "gemini_to_openai_request",
    "openai_sse_line_to_gemini_chunk",
    "openai_to_anthropic_response",
    "openai_to_gemini_response",
    "responses_error_response",
    "responses_to_chat_request",
]
