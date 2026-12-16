"""OpenAI Responses API (/v1/responses) <-> Chat Completions 双向协议转换器（支持 Tool Calling 与流式 SSE）。"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any


def _extract_input_content(content: Any) -> str | list[dict[str, Any]]:
    """将 Responses API 消息 content 转为 Chat Completions 格式。"""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content) if content is not None else ""

    parts: list[dict[str, Any]] = []
    texts: list[str] = []
    has_image = False

    for part in content:
        if isinstance(part, str):
            texts.append(part)
            parts.append({"type": "text", "text": part})
            continue
        if not isinstance(part, dict):
            continue
        ptype = part.get("type", "")
        if ptype in ("input_text", "output_text", "text"):
            txt = str(part.get("text", ""))
            texts.append(txt)
            parts.append({"type": "text", "text": txt})
        elif ptype == "input_image":
            img_url = part.get("image_url")
            if isinstance(img_url, dict):
                img_url = img_url.get("url")
            if img_url:
                parts.append({"type": "image_url", "image_url": {"url": str(img_url)}})
                has_image = True

    if has_image:
        return parts
    return "\n".join(texts)


def responses_to_chat_request(body: dict[str, Any]) -> dict[str, Any]:
    """将 OpenAI /v1/responses 请求转换为 /v1/chat/completions 格式。"""
    messages: list[dict[str, Any]] = []

    instructions = body.get("instructions")
    if isinstance(instructions, str) and instructions.strip():
        messages.append({"role": "system", "content": instructions})

    raw_input = body.get("input")
    if isinstance(raw_input, str):
        messages.append({"role": "user", "content": raw_input})
    elif isinstance(raw_input, list):
        for item in raw_input:
            if isinstance(item, str):
                messages.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                continue

            itype = item.get("type")
            if itype == "function_call":
                args = item.get("arguments", "{}")
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": str(item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                                "type": "function",
                                "function": {
                                    "name": str(item.get("name", "")),
                                    "arguments": args,
                                },
                            }
                        ],
                    }
                )
            elif itype == "function_call_output":
                out_val = item.get("output", "")
                if not isinstance(out_val, str):
                    out_val = json.dumps(out_val, ensure_ascii=False)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(item.get("call_id", "")),
                        "content": out_val,
                    }
                )
            else:
                role = str(item.get("role") or "user")
                if role == "developer":
                    role = "system"
                messages.append(
                    {
                        "role": role,
                        "content": _extract_input_content(item.get("content", "")),
                    }
                )

    req: dict[str, Any] = {
        "model": body.get("model", ""),
        "messages": messages,
        "stream": bool(body.get("stream", False)),
    }

    if body.get("max_output_tokens") is not None:
        req["max_tokens"] = body["max_output_tokens"]
    elif body.get("max_tokens") is not None:
        req["max_tokens"] = body["max_tokens"]

    for key in ("temperature", "top_p"):
        if key in body and body[key] is not None:
            req[key] = body[key]

    raw_tools = body.get("tools")
    if isinstance(raw_tools, list) and raw_tools:
        oai_tools: list[dict[str, Any]] = []
        for tool in raw_tools:
            if not isinstance(tool, dict):
                continue
            if tool.get("type") == "function":
                if isinstance(tool.get("function"), dict):
                    oai_tools.append({"type": "function", "function": tool["function"]})
                elif tool.get("name"):
                    fn: dict[str, Any] = {
                        "name": tool["name"],
                        "parameters": tool.get("parameters")
                        or {"type": "object", "properties": {}},
                    }
                    if tool.get("description"):
                        fn["description"] = tool["description"]
                    oai_tools.append({"type": "function", "function": fn})
        if oai_tools:
            req["tools"] = oai_tools

    tc = body.get("tool_choice")
    if isinstance(tc, str):
        req["tool_choice"] = tc
    elif isinstance(tc, dict) and tc.get("type") == "function" and tc.get("name"):
        req["tool_choice"] = {"type": "function", "function": {"name": tc["name"]}}

    return req


def chat_to_responses_response(
    resp: dict[str, Any], req_model: str, *, resp_id: str | None = None
) -> dict[str, Any]:
    """将 OpenAI Chat Completions 响应转换为 OpenAI Responses API 响应对象。"""
    first = (resp.get("choices") or [{}])[0]
    message = first.get("message") or {}
    output_items: list[dict[str, Any]] = []

    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        output_items.append(
            {
                "id": f"rs_{uuid.uuid4().hex[:16]}",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": reasoning}],
            }
        )

    text = message.get("content") or ""
    if text or not message.get("tool_calls"):
        output_items.append(
            {
                "id": f"msg_{uuid.uuid4().hex[:16]}",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": str(text),
                        "annotations": [],
                    }
                ],
            }
        )

    for tc in message.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        args = fn.get("arguments", "{}")
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        output_items.append(
            {
                "id": f"fc_{uuid.uuid4().hex[:16]}",
                "type": "function_call",
                "status": "completed",
                "call_id": str(tc.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                "name": str(fn.get("name", "")),
                "arguments": args,
            }
        )

    usage = resp.get("usage") or {}
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", 0))
    return {
        "id": resp_id or f"resp_{uuid.uuid4().hex[:20]}",
        "object": "response",
        "created_at": int(time.time()),
        "status": "completed",
        "model": req_model or resp.get("model", "local"),
        "output": output_items,
        "output_text": str(text),
        "usage": {
            "input_tokens": pt,
            "output_tokens": ct,
            "total_tokens": pt + ct,
        },
    }


def responses_error_response(status_code: int, message: str) -> dict[str, Any]:
    """构造 OpenAI Responses API 标准错误体。"""
    err_type = {
        400: "invalid_request_error",
        401: "authentication_error",
        403: "permission_error",
        404: "not_found_error",
        429: "rate_limit_error",
    }.get(status_code, "server_error")
    return {
        "error": {
            "message": message,
            "type": err_type,
            "code": str(status_code),
        }
    }


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class ResponsesStreamTranslator:
    """有状态的 Chat Completions SSE -> OpenAI Responses API SSE 流式转换器。"""

    def __init__(self, model: str, resp_id: str | None = None) -> None:
        self.model = model
        self.resp_id = resp_id or f"resp_{uuid.uuid4().hex[:20]}"
        self.created_at = int(time.time())
        self.started = False
        self.finished = False
        self._msg_item_id: str | None = None
        self._msg_output_index: int | None = None
        self._next_output_index = 0
        self._tool_items: dict[int, dict[str, Any]] = {}
        self.text_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.prompt_tokens = 0
        self.completion_tokens = 0

    @property
    def has_tool_calls(self) -> bool:
        """本次流式输出是否包含函数调用。"""
        return bool(self._tool_items)

    def _ensure_started(self, events: list[str]) -> None:
        if not self.started:
            self.started = True
            events.append(
                _sse(
                    "response.created",
                    {
                        "type": "response.created",
                        "response": {
                            "id": self.resp_id,
                            "object": "response",
                            "created_at": self.created_at,
                            "status": "in_progress",
                            "model": self.model,
                            "output": [],
                        },
                    },
                )
            )

    def _ensure_message_item(self, events: list[str]) -> None:
        if self._msg_item_id is None:
            self._msg_item_id = f"msg_{uuid.uuid4().hex[:16]}"
            self._msg_output_index = self._next_output_index
            self._next_output_index += 1
            events.append(
                _sse(
                    "response.output_item.added",
                    {
                        "type": "response.output_item.added",
                        "output_index": self._msg_output_index,
                        "item": {
                            "id": self._msg_item_id,
                            "type": "message",
                            "status": "in_progress",
                            "role": "assistant",
                            "content": [],
                        },
                    },
                )
            )
            events.append(
                _sse(
                    "response.content_part.added",
                    {
                        "type": "response.content_part.added",
                        "item_id": self._msg_item_id,
                        "output_index": self._msg_output_index,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": "", "annotations": []},
                    },
                )
            )

    def feed_line(self, line: str) -> list[str]:
        """消费一行 Chat Completions SSE 数据并返回对应的 Responses API SSE 事件列表。"""
        if not line.startswith("data:"):
            return []
        raw = line[5:].strip()
        if not raw:
            return []
        if raw == "[DONE]":
            return self.finalize()

        try:
            chunk = json.loads(raw)
        except json.JSONDecodeError:
            return []

        usage = chunk.get("usage")
        if isinstance(usage, dict):
            if usage.get("prompt_tokens"):
                self.prompt_tokens = int(usage["prompt_tokens"])
            if usage.get("completion_tokens"):
                self.completion_tokens = int(usage["completion_tokens"])

        choices = chunk.get("choices") or []
        if not choices:
            return []

        delta = (choices[0]).get("delta") or {}
        events: list[str] = []

        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        if isinstance(reasoning, str) and reasoning:
            self._ensure_started(events)
            self.reasoning_parts.append(reasoning)

        text = delta.get("content")
        if isinstance(text, str) and text:
            self._ensure_started(events)
            self._ensure_message_item(events)
            self.text_parts.append(text)
            events.append(
                _sse(
                    "response.output_text.delta",
                    {
                        "type": "response.output_text.delta",
                        "item_id": self._msg_item_id,
                        "output_index": self._msg_output_index,
                        "content_index": 0,
                        "delta": text,
                    },
                )
            )

        for td in delta.get("tool_calls") or []:
            if not isinstance(td, dict):
                continue
            self._ensure_started(events)
            oai_idx = int(td.get("index", 0))
            fn = td.get("function") or {}
            if oai_idx not in self._tool_items:
                item_id = f"fc_{uuid.uuid4().hex[:16]}"
                call_id = str(td.get("id") or f"call_{uuid.uuid4().hex[:12]}")
                name = str(fn.get("name", ""))
                out_idx = self._next_output_index
                self._next_output_index += 1
                self._tool_items[oai_idx] = {
                    "id": item_id,
                    "call_id": call_id,
                    "name": name,
                    "output_index": out_idx,
                    "arguments": [],
                }
                events.append(
                    _sse(
                        "response.output_item.added",
                        {
                            "type": "response.output_item.added",
                            "output_index": out_idx,
                            "item": {
                                "id": item_id,
                                "type": "function_call",
                                "status": "in_progress",
                                "call_id": call_id,
                                "name": name,
                                "arguments": "",
                            },
                        },
                    )
                )

            arg_piece = fn.get("arguments")
            if isinstance(arg_piece, str) and arg_piece:
                ti = self._tool_items[oai_idx]
                ti["arguments"].append(arg_piece)
                events.append(
                    _sse(
                        "response.function_call_arguments.delta",
                        {
                            "type": "response.function_call_arguments.delta",
                            "item_id": ti["id"],
                            "output_index": ti["output_index"],
                            "delta": arg_piece,
                        },
                    )
                )

        return events

    def finalize(self) -> list[str]:
        """结束流并输出收尾与 response.completed 事件（幂等）。"""
        if self.finished:
            return []
        self.finished = True
        events: list[str] = []
        self._ensure_started(events)

        full_text = "".join(self.text_parts)
        if self._msg_item_id is not None:
            events.append(
                _sse(
                    "response.output_text.done",
                    {
                        "type": "response.output_text.done",
                        "item_id": self._msg_item_id,
                        "output_index": self._msg_output_index,
                        "content_index": 0,
                        "text": full_text,
                    },
                )
            )
            events.append(
                _sse(
                    "response.content_part.done",
                    {
                        "type": "response.content_part.done",
                        "item_id": self._msg_item_id,
                        "output_index": self._msg_output_index,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": full_text, "annotations": []},
                    },
                )
            )
            events.append(
                _sse(
                    "response.output_item.done",
                    {
                        "type": "response.output_item.done",
                        "output_index": self._msg_output_index,
                        "item": {
                            "id": self._msg_item_id,
                            "type": "message",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": full_text, "annotations": []}
                            ],
                        },
                    },
                )
            )

        for ti in self._tool_items.values():
            full_args = "".join(ti["arguments"])
            events.append(
                _sse(
                    "response.function_call_arguments.done",
                    {
                        "type": "response.function_call_arguments.done",
                        "item_id": ti["id"],
                        "output_index": ti["output_index"],
                        "arguments": full_args,
                    },
                )
            )
            events.append(
                _sse(
                    "response.output_item.done",
                    {
                        "type": "response.output_item.done",
                        "output_index": ti["output_index"],
                        "item": {
                            "id": ti["id"],
                            "type": "function_call",
                            "status": "completed",
                            "call_id": ti["call_id"],
                            "name": ti["name"],
                            "arguments": full_args,
                        },
                    },
                )
            )

        events.append(
            _sse(
                "response.completed",
                {
                    "type": "response.completed",
                    "response": self.summary_payload(),
                },
            )
        )
        return events

    def estimated_output_tokens(self) -> int:
        """返回上游上报或按字符估算的输出 token 数。"""
        if self.completion_tokens > 0:
            return self.completion_tokens
        total_chars = sum(len(s) for s in self.text_parts) + sum(
            len(s) for s in self.reasoning_parts
        )
        for ti in self._tool_items.values():
            total_chars += len(ti["name"]) + sum(len(a) for a in ti["arguments"])
        return max(1, total_chars // 4) if total_chars > 0 else 0

    def summary_payload(self) -> dict[str, Any]:
        """构造完整的 Responses API 摘要对象用于抓包落库与完成事件。"""
        output_items: list[dict[str, Any]] = []
        if self.reasoning_parts:
            output_items.append(
                {
                    "id": f"rs_{uuid.uuid4().hex[:16]}",
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "".join(self.reasoning_parts)}],
                }
            )
        full_text = "".join(self.text_parts)
        if full_text or not self._tool_items:
            output_items.append(
                {
                    "id": self._msg_item_id or f"msg_{uuid.uuid4().hex[:16]}",
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": full_text, "annotations": []}],
                }
            )
        for ti in self._tool_items.values():
            output_items.append(
                {
                    "id": ti["id"],
                    "type": "function_call",
                    "status": "completed",
                    "call_id": ti["call_id"],
                    "name": ti["name"],
                    "arguments": "".join(ti["arguments"]),
                }
            )
        out_tok = self.estimated_output_tokens()
        return {
            "id": self.resp_id,
            "object": "response",
            "created_at": self.created_at,
            "status": "completed",
            "model": self.model,
            "output": output_items,
            "output_text": full_text,
            "usage": {
                "input_tokens": self.prompt_tokens,
                "output_tokens": out_tok,
                "total_tokens": self.prompt_tokens + out_tok,
            },
        }
