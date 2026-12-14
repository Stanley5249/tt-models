import httpx
from serve.api import chunks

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
