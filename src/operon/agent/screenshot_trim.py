"""Send the model only its recent screenshots (KAN-85, ``OPERON_KEEP_SCREENSHOTS``).

Both functions return what to SEND. The stored conversation and the saved model I/O are never changed, so a
run's files stay complete. ``keep <= 0`` returns the input itself (today's behaviour).
"""

from __future__ import annotations

from typing import Any

PLACEHOLDER = "(earlier screenshot omitted)"


def _is_image(block: Any) -> bool:
    return isinstance(block, dict) and block.get("type") == "image"


def _count_images(messages: list[dict]) -> int:
    total = 0
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if _is_image(block):
                total += 1
            elif isinstance(block, dict) and block.get("type") == "tool_result" and isinstance(block.get("content"), list):
                total += sum(1 for inner in block["content"] if _is_image(inner))
    return total


def claude_dropped_count(total: int, keep: int) -> int:
    """How many of the oldest images to drop out of ``total``: a multiple of ``keep``, leaving ``keep`` to ``2*keep - 1``.

    Anthropic's prompt cache keys on the prefix of the request. Dropping one image per turn would change the
    prefix every turn and miss the cache every time. Dropping ``keep`` at once, only when ``2*keep`` images have
    piled up, leaves the prefix byte-identical for ``keep`` consecutive turns.
    """
    if keep <= 0 or total < 2 * keep:
        return 0
    return (total - keep) // keep * keep


def claude_messages_for_model(messages: list[dict], keep: int) -> list[dict]:
    """Copy of Claude ``messages`` with the oldest screenshots (top-level or inside tool results) replaced by text."""
    if keep <= 0:
        return messages
    drop = claude_dropped_count(_count_images(messages), keep)
    if drop == 0:
        return messages
    placeholder = {"type": "text", "text": PLACEHOLDER}
    out: list[dict] = []
    for message in messages:
        content = message.get("content")
        if drop == 0 or not isinstance(content, list):
            out.append(message)
            continue
        blocks: list[Any] = []
        for block in content:
            if drop and _is_image(block):
                blocks.append(dict(placeholder))
                drop -= 1
            elif (
                drop
                and isinstance(block, dict)
                and block.get("type") == "tool_result"
                and isinstance(block.get("content"), list)
            ):
                inner_blocks: list[Any] = []
                for inner in block["content"]:
                    if drop and _is_image(inner):
                        inner_blocks.append(dict(placeholder))
                        drop -= 1
                    else:
                        inner_blocks.append(inner)
                blocks.append({**block, "content": inner_blocks})
            else:
                blocks.append(block)
        out.append({**message, "content": blocks})
    return out
