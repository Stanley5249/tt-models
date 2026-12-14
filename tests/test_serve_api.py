from unittest.mock import Mock

import httpx
import pytest
from pydantic import ValidationError
from serve import api
from serve.api import chunks
from serve.replay import replay


def test_wait_idle_follows_a_queued_request_into_execution(
    monkeypatch: pytest.MonkeyPatch,
):
    samples = Mock(
        side_effect=[
            {"vllm:num_requests_waiting": 1, "vllm:num_requests_running": 0},
            {"vllm:num_requests_waiting": 0, "vllm:num_requests_running": 1},
            {"vllm:num_requests_waiting": 0, "vllm:num_requests_running": 0},
        ]
    )
    monkeypatch.setattr(api, "metrics", samples)
    api.wait_idle("http://test")
    assert samples.call_count == 3


STREAM = (
    'data: {"choices":[{"index":0,"text":"Hi","token_ids":[5]}]}\n\n'
    'data: {"choices":[{"delta":{"content":null,"tool_calls":null}}]}\n\n'
    'data: {"choices":[{"delta":{"tool_calls":[{"index":1,"function":'
    '{"name":"f","arguments":"{}"}}]}}]}\n\n'
    'data: {"choices":[],"usage":{"prompt_tokens":3,"prompt_tokens_details":null}}\n\n'
    "data: [DONE]\n\n"
)


def test_chunks_reads_both_endpoints_and_stops_at_done():
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text=STREAM))
    with (
        httpx.Client(transport=transport) as client,
        client.stream("POST", "http://test/v1/completions") as r,
    ):
        got = list(chunks(r))
    assert [len(c.choices) for c in got] == [1, 1, 1, 0]
    assert got[0].choices[0].text == "Hi"
    assert got[0].choices[0].token_ids == [5]
    delta = got[2].choices[0].delta
    assert delta is not None
    assert delta.tool_calls is not None
    call = delta.tool_calls[0]
    assert (call.index, call.function and call.function.name) == (1, "f")
    assert got[3].usage == {"prompt_tokens": 3, "prompt_tokens_details": None}


def test_complete_response_preserves_usage_and_rejects_bad_tool_arguments():
    call = {"function": {"name": "weather", "arguments": "[]"}}
    response = api.Completion.model_validate(
        {
            "choices": [{"message": {"tool_calls": [call]}, "token_ids": [7]}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1},
        }
    )
    assert response.token_ids == [7]
    assert response.usage.completion_tokens == 1
    assert not response.message.tool_calls[0].has_object_arguments


def test_missing_usage_is_not_a_zero_token_measurement():
    with pytest.raises(ValidationError, match="usage"):
        api.Completion.model_validate({"choices": [{"message": {"content": "Hi"}}]})


def test_replay_rejects_an_empty_stream():

    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, text="data: [DONE]\n\n")
    )
    with (
        httpx.Client(transport=transport) as client,
        pytest.raises(ValueError, match="without a token"),
    ):
        replay(client, "http://test", {})


def test_replay_counts_a_tool_call_as_first_output():

    stream = STREAM.replace(
        '"prompt_tokens":3', '"prompt_tokens":3,"completion_tokens":1'
    )
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text=stream))
    with httpx.Client(transport=transport) as client:
        turn = replay(client, "http://test", {})
    assert turn["first"] == turn["last"]
    assert turn["message"]["tool_calls"] == [{"name": "f", "arguments": "{}"}]
    assert turn["usage"].completion_tokens == 1


def test_replay_joins_reasoning_and_ignores_empty_deltas():
    stream = (
        'data: {"choices":[{"delta":{"reasoning":"a"}}]}\n\n'
        'data: {"choices":[{"delta":{"reasoning_content":"b","content":"answer"}}]}\n\n'
        'data: {"choices":[{"delta":{}}],"usage":{"prompt_tokens":1,"completion_tokens":3}}\n\n'
    )
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text=stream))
    with httpx.Client(transport=transport) as client:
        message = replay(client, "http://test", {})["message"]
    assert message["reasoning"] == "ab"
    assert message["content"] == "answer"
