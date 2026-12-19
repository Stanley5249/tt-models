"""Captured sessions of the Pi coding agent, as token ids."""

import gzip
import json
from dataclasses import dataclass
from itertools import islice, pairwise
from pathlib import Path
from typing import cast

import torch
from transformers import PreTrainedTokenizerBase


@dataclass
class Turn:
    """One request: the conversation up to `prompt`, then `reply` tokens."""

    prompt: int
    reply: int


def conversation(
    tokenizer: PreTrainedTokenizerBase, path: Path, turns: int
) -> tuple[torch.Tensor, list[Turn]]:
    """The tokens of a captured session and its requests."""
    prompts: list[list[int]] = []
    replies: list[int] = []
    with gzip.open(path, "rt") as lines:
        records = [json.loads(line) for line in islice(lines, turns + 1)]
    for record in records:
        messages = record["request"]["messages"]
        for message in messages:
            for call in message.get("tool_calls") or []:
                call["function"]["arguments"] = json.loads(
                    call["function"]["arguments"]
                )
        prompt = tokenizer.apply_chat_template(
            messages,
            tools=record["request"].get("tools"),
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
        )
        prompts.append(cast("list[int]", prompt))
        replies.append(record["completion_tokens"])
    for a, b in pairwise(prompts):
        assert b[: len(a)] == a, "a prompt does not continue the last one"
    return torch.tensor(prompts[-1]), [
        Turn(len(a), min(reply, len(b) - len(a)))
        for a, b, reply in zip(prompts, prompts[1:], replies, strict=False)
    ]
