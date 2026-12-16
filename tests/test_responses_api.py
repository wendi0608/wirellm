"""OpenAI Responses API (/v1/responses) 契约与端到端测试。"""

from __future__ import annotations

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from wirellm.app import create_app
from wirellm.config import Settings
from wirellm.translators import (
    ResponsesStreamTranslator,
    chat_to_responses_response,
    responses_to_chat_request,
)


@pytest.fixture()
def client() -> TestClient:
    settings = Settings(db_path=":memory:", auto_discover=False)
    app = create_app(settings)
    with TestClient(app) as tc:
        yield tc


def test_responses_to_chat_request_multi_turn_and_tools() -> None:
    body = {
        "model": "ollama/qwen2.5-coder:14b",
        "instructions": "Be terse.",
        "max_output_tokens": 256,
        "tools": [
            {
                "type": "function",
                "name": "run_shell",
                "description": "Execute a shell command",
                "parameters": {
                    "type": "object",
                    "properties": {"cmd": {"type": "string"}},
                    "required": ["cmd"],
                },
            }
        ],
        "tool_choice": {"type": "function", "name": "run_shell"},
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": "List files"}]},
            {
                "type": "function_call",
                "call_id": "call_ls_1",
                "name": "run_shell",
                "arguments": '{"cmd":"ls"}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_ls_1",
                "output": "README.md\nsrc/",
            },
        ],
    }

    req = responses_to_chat_request(body)
    assert req["messages"][0] == {"role": "system", "content": "Be terse."}
    assert req["messages"][1] == {"role": "user", "content": "List files"}
    assert req["messages"][2]["role"] == "assistant"
    assert req["messages"][2]["tool_calls"][0]["id"] == "call_ls_1"
    assert req["messages"][3] == {
        "role": "tool",
        "tool_call_id": "call_ls_1",
        "content": "README.md\nsrc/",
    }
    assert req["max_tokens"] == 256
    assert req["tools"][0]["function"]["name"] == "run_shell"
    assert req["tool_choice"] == {"type": "function", "function": {"name": "run_shell"}}


def test_chat_to_responses_and_stream_translator() -> None:
    oai_resp = {
        "model": "qwen2.5-coder:14b",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "reasoning_content": "Inspecting files first.",
                    "content": "Running ls now.",
                    "tool_calls": [
                        {
                            "id": "call_99",
                            "type": "function",
                            "function": {"name": "run_shell", "arguments": '{"cmd":"ls"}'},
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 50, "completion_tokens": 18},
    }
    res = chat_to_responses_response(oai_resp, "codex-local")
    assert res["object"] == "response"
    assert res["status"] == "completed"
    assert res["output_text"] == "Running ls now."
    assert res["usage"] == {"input_tokens": 50, "output_tokens": 18, "total_tokens": 68}
    types = [item["type"] for item in res["output"]]
    assert types == ["reasoning", "message", "function_call"]

    # 流式状态机测试
    tr = ResponsesStreamTranslator(model="codex-local", resp_id="resp_stream1")
    lines = [
        'data: {"choices":[{"delta":{"content":"Hi "},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"bash","arguments":"{\\"cmd\\":\\"pwd\\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":12,"completion_tokens":9}}',
        "data: [DONE]",
    ]
    events: list[str] = []
    for ln in lines:
        events.extend(tr.feed_line(ln))
    joined = "".join(events)
    assert "event: response.created" in joined
    assert "event: response.output_text.delta" in joined
    assert "event: response.function_call_arguments.delta" in joined
    assert "event: response.completed" in joined
    assert tr.has_tool_calls is True


def test_v1_responses_sync_stream_replay_and_curl_e2e(client: TestClient) -> None:
    with respx.mock(assert_all_called=False) as mock:
        mock.post("http://127.0.0.1:11434/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "model": "qwen2.5-coder:14b",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "Responses sync OK"},
                        }
                    ],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 7},
                },
            )
        )
        mock.post("http://127.0.0.1:8000/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "model": "deepseek-v3",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "Replayed on vLLM"},
                        }
                    ],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 6},
                },
            )
        )

        # 1. 同步 /v1/responses
        r = client.post(
            "/v1/responses",
            json={"model": "ollama/qwen2.5-coder:14b", "input": "Ping responses API"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["object"] == "response"
        assert body["output_text"] == "Responses sync OK"

        logs = client.get("/api/logs?protocol=responses").json()["logs"]
        assert len(logs) == 1
        log_id = logs[0]["id"]

        # 2. cURL 导出指向 /v1/responses
        curl_out = client.get(f"/api/logs/{log_id}/curl").json()["curl"]
        assert "/v1/responses" in curl_out

        # 3. 跨模型 Replay 对比
        replay = client.post(
            "/api/replay",
            json={"log_id": log_id, "target_model": "vllm/deepseek-v3"},
        )
        assert replay.status_code == 200
        assert replay.json()["original"]["text"] == "Responses sync OK"
        assert replay.json()["replay"]["text"] == "Replayed on vLLM"

    # 4. 流式 /v1/responses SSE
    sse_body = (
        'data: {"choices":[{"delta":{"content":"Streamed "},"finish_reason":null}]}\n\n'
        'data: {"choices":[{"delta":{"content":"Responses"},"finish_reason":"stop"}]}\n\n'
        "data: [DONE]\n\n"
    )
    with respx.mock(assert_all_called=False) as mock:
        mock.post("http://127.0.0.1:11434/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse_body.encode("utf-8"),
            )
        )
        sr = client.post(
            "/v1/responses",
            json={"model": "ollama/qwen2.5-coder:14b", "input": "stream", "stream": True},
        )
        assert sr.status_code == 200
        assert "response.output_text.delta" in sr.text
        assert "Streamed " in sr.text
        assert "response.completed" in sr.text
