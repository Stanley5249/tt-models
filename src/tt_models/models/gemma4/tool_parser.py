"""Gemma 4 tool parser for the vLLM Python frontend.

It replaces vLLM's `gemma4` parser, because eager registrations win over lazy
ones, and adds xgrammar's `gemma_4` structural tag, so required and named tool
choices are enforced. The Rust frontend ignores Python plugins and keeps the
native parser. Drop this file once vLLM sets `structural_tag_model` for gemma4.
"""

from typing import TYPE_CHECKING

from vllm.tool_parsers import ToolParserManager
from vllm.tool_parsers.gemma4_engine_tool_parser import Gemma4EngineToolParser
from vllm.tool_parsers.structural_tag_registry import (
    SimplifiedToolChoice,
    register_vllm_structural_tag,
)
from xgrammar.builtin_structural_tag import get_gemma_4_structural_tag

if TYPE_CHECKING:
    from xgrammar import StructuralTag
    from xgrammar.openai_tool_call_schema import BuiltinToolParam, FunctionToolParam

TAG_MODEL = "gemma_4"


def _object_arguments(tool: "FunctionToolParam") -> "FunctionToolParam":
    """A non-strict tool as a strict one whose arguments are any object."""
    if tool.function.strict is not False:
        return tool
    function = tool.function.model_copy(
        update={"strict": True, "parameters": {"type": "object"}}
    )
    return tool.model_copy(update={"function": function})


@register_vllm_structural_tag(TAG_MODEL)
def gemma4_structural_tag(
    function_tools: list["FunctionToolParam"],
    builtin_tools: list["BuiltinToolParam"],
    tool_choice: SimplifiedToolChoice,
    reasoning: bool,
    token_suffix: str,
) -> "StructuralTag":
    """Build the xgrammar Gemma 4 tag using vLLM's signature.

    This tag format takes no token suffix.
    """
    if token_suffix:
        raise ValueError(
            f"the Gemma 4 structural tag takes no token suffix, got {token_suffix!r}"
        )
    return get_gemma_4_structural_tag(
        tools=[_object_arguments(t) for t in function_tools],
        builtin_tools=builtin_tools,
        tool_choice=tool_choice,
        reasoning="enabled" if reasoning else "disabled",
    )


@ToolParserManager.register_module("gemma4")
class Gemma4ToolParser(Gemma4EngineToolParser):
    """Parse Gemma 4 tool calls and provide guided decoding tags."""

    structural_tag_model = TAG_MODEL
