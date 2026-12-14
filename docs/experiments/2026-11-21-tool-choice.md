# Enforcing required and named Gemma 4 tool calls

A greeting with `tool_choice="required"` could get a prose reply because the choice reached the model only as text. See the upstream reports ([#50477](https://github.com/vllm-project/vllm/issues/50477), [#53363](https://github.com/vllm-project/vllm/issues/53363)). We enforced the choice with an xgrammar tag without patching vLLM.

`99f2c6c`, `3f95544`. vLLM 0.32's chat path turns a parser's `structural_tag_model` into an xgrammar structural tag. xgrammar 0.2.9 added the `gemma_4` tag (the native `<|tool_call>call:name{...}<tool_call|>` envelope and Gemma's `<|"|>` strings). Checked with `scripts/serve_check.py tools`: `auto` with and without a needed tool, `required` for a greeting, and a named tool for a question that fits the other tool, with thinking on and off.

With the tag, `required` always produces a call and a named choice exactly that function; the streamed `required` call parses too. Parsing is the stock gemma4 parser, so `auto` is unchanged. A non-strict tool's arguments must still be an object, because xgrammar would otherwise accept a call with no argument block, which the parser cannot read (found in review, fixed in `3f95544`).

At these revisions, `pixi.toml` overrode vLLM's `xgrammar==0.2.8` pin with 0.2.9, and `gemma4_tt/tool_parser.py` registered the tag and the `gemma4_tt` parser. We planned to remove both once vLLM sets `structural_tag_model` for gemma4 and pins xgrammar >= 0.2.9.
