"""Neutral actions to executor payloads, coordinate spaces and image resizing."""

from __future__ import annotations

import json

import pytest

from operon.agent.actions.translation import calls_run, key_action
from operon.agent.backends.base import BackendCompatibilityError
from operon.agent.backends.model_adapter.actions import (
    CoordinateMapper,
    InvalidAction,
    NeutralAction,
    to_payload,
)
from operon.agent.backends.model_adapter.images import smart_resize, target_size
from operon.agent.backends.model_adapter.registry import ImageRule


def _mapper(space: str = "pixels", sent: tuple[int, int] = (640, 400)) -> CoordinateMapper:
    return CoordinateMapper(space=space, sent_width=sent[0], sent_height=sent[1], screen_width=1280, screen_height=800)


@pytest.mark.parametrize(
    ("space", "point", "expected"),
    [
        ("pixels", (320, 200), (640, 400)),
        ("relative_1000", (500, 250), (640, 200)),
        ("normalized", (0.25, 0.5), (320, 400)),
        ("relative_1000", (1000, 1000), (1279, 799)),  # clamped onto the screen
        ("pixels", (-5, 9999), (0, 799)),
    ],
)
def test_coordinate_spaces_map_to_screen_pixels(space, point, expected) -> None:
    assert _mapper(space).point(*point) == expected


def test_click_then_type_becomes_one_atomic_type() -> None:
    payload = to_payload(
        [NeutralAction("click", {"x": 100, "y": 50}), NeutralAction("type", {"text": "hello", "press_enter": True})],
        _mapper(),
    )
    assert payload == {
        "action_type": "type", "text": "hello", "clear_before_typing": False, "press_enter": True, "x": 200, "y": 100,
    }


def test_several_actions_become_a_batch() -> None:
    payload = to_payload(
        [NeutralAction("key", {"keys": "ctrl+a"}), NeutralAction("scroll", {"direction": "down", "amount": 2})],
        _mapper(),
    )
    assert payload["action_type"] == "batch"
    assert payload["actions"][0] == {"action_type": "hotkey", "key": "Control+a"}
    assert payload["actions"][1] == {"action_type": "scroll", "x": 640, "y": 400, "scroll_amount": -200}


def test_key_names_follow_the_executor() -> None:
    assert to_payload([NeutralAction("key", {"keys": "Return"})], _mapper()) == {"action_type": "press_key", "key": "Enter"}
    assert to_payload([NeutralAction("key", {"keys": ["alt", "Left"]})], _mapper()) == {"action_type": "hotkey", "key": "alt+left"}


@pytest.mark.parametrize(("raw", "expected"), [(" ", "Space"), ("\t", "Tab"), ("\n", "Enter"), ("\r", "Enter")])
def test_key_accepts_lone_whitespace(raw: str, expected: str) -> None:
    assert to_payload([NeutralAction("key", {"keys": raw})], _mapper()) == {"action_type": "press_key", "key": expected}


def test_click_with_right_button_is_a_right_click() -> None:
    assert to_payload([NeutralAction("click", {"x": 1, "y": 1, "button": "right"})], _mapper())["action_type"] == "right_click"


def test_bare_newline_is_an_enter_key_press() -> None:
    # UI-TARS type(content='\\n') and OpenCUA write('\\n') parse to empty text plus press_enter.
    payload = to_payload([NeutralAction("type", {"text": "", "press_enter": True})], _mapper())
    assert payload["action_type"] == "press_key" and "enter" in str(payload).lower()


def test_screenshot_alone_is_a_short_wait() -> None:
    assert to_payload([NeutralAction("screenshot")], _mapper()) == {"action_type": "wait", "wait_ms": 250}


@pytest.mark.parametrize(
    "action",
    [
        NeutralAction("click", {"x": 1}),
        NeutralAction("click", {"x": "left", "y": 2}),
        NeutralAction("type", {"text": ""}),
        NeutralAction("scroll", {"direction": "sideways"}),
        NeutralAction("middle_click", {"x": 1, "y": 1}),  # executors have no middle button
        NeutralAction("click", {"x": 1, "y": 1, "button": "middle"}),
        NeutralAction("click", {"x": "NaN", "y": 2}),
        NeutralAction("click", {"x": "inf", "y": 2}),
        NeutralAction("teleport", {}),
        NeutralAction("drag", {"start_x": 1, "start_y": 1}),
        NeutralAction("done", {}),
    ],
)
def test_unusable_actions_are_invalid_not_crashes(action) -> None:
    with pytest.raises(InvalidAction):
        to_payload([action], _mapper())


def test_long_edge_rule_scales_down_only() -> None:
    rule = ImageRule(resize="long_edge", max_long_edge=1280)
    assert target_size(1920, 1080, rule) == (1280, 720)
    assert target_size(800, 600, rule) == (800, 600)


def test_smart_resize_matches_qwen() -> None:
    # Qwen2.5-VL's reference implementation gives (1092, 1932) for a 1080x1920 frame
    # at factor 28 under its default 12845056 max pixels.
    assert smart_resize(1080, 1920, factor=28, min_pixels=3136, max_pixels=12845056) == (1092, 1932)
    h, w = smart_resize(1080, 1920, factor=32, min_pixels=3136, max_pixels=1310720)
    assert h % 32 == 0 and w % 32 == 0 and h * w <= 1310720
    assert target_size(1920, 1080, ImageRule(resize="smart", factor=32, max_pixels=1310720)) == (w, h)


def test_type_at_the_clicked_point_merges_into_one_type() -> None:
    payload = to_payload(
        [NeutralAction("click", {"x": 100, "y": 50}), NeutralAction("type", {"text": "mug", "x": 100, "y": 50})],
        _mapper(),
    )
    assert payload["action_type"] == "type" and payload["text"] == "mug"


def test_type_elsewhere_keeps_the_click() -> None:
    payload = to_payload(
        [NeutralAction("click", {"x": 100, "y": 50}), NeutralAction("type", {"text": "mug", "x": 400, "y": 300})],
        _mapper(),
    )
    assert [a["action_type"] for a in payload["actions"]] == ["click", "type"]


def test_a_sideways_scroll_is_horizontal() -> None:
    payload = to_payload([NeutralAction("scroll", {"direction": "left", "amount": 2})], _mapper())

    assert payload == {"action_type": "scroll", "x": 640, "y": 400, "scroll_amount": -200, "horizontal": True}


def test_scroll_notches_are_pixels_at_the_backend_step() -> None:
    from operon.agent.backends.model_adapter.actions import SCROLL_STEP_PX

    mapper = CoordinateMapper(
        space="pixels", sent_width=100, sent_height=100, screen_width=100, screen_height=100, scroll_step=SCROLL_STEP_PX
    )
    payload = to_payload([NeutralAction("scroll", {"x": 5, "y": 5, "direction": "down", "amount": 3})], mapper)
    assert SCROLL_STEP_PX == 100
    assert payload["scroll_amount"] == -300  # pixels on every environment, 100 a notch


@pytest.mark.parametrize(
    ("action", "kind"),
    [
        (NeutralAction("click", {"x": 100, "y": 50}, held=("SHIFT",)), "click"),
        (NeutralAction("double_click", {"x": 100, "y": 50}, held=("SHIFT",)), "double_click"),
        (NeutralAction("triple_click", {"x": 100, "y": 50}, held=("SHIFT",)), "triple_click"),
        (NeutralAction("right_click", {"x": 100, "y": 50}, held=("SHIFT",)), "right_click"),
        (NeutralAction("hover", {"x": 100, "y": 50}, held=("SHIFT",)), "hover"),
        (NeutralAction("scroll", {"x": 100, "y": 50}, held=("SHIFT",)), "scroll"),
        (
            NeutralAction("drag", {"start_x": 1, "start_y": 1, "end_x": 9, "end_y": 9}, held=("SHIFT",)),
            "drag",
        ),
    ],
)
def test_modifiers_pass_through_to_the_payload(action, kind) -> None:
    payload = to_payload([action], _mapper())
    assert payload["action_type"] == kind
    assert payload["modifiers"] == ["SHIFT"]


def test_no_modifiers_leaves_the_payload_plain() -> None:
    assert "modifiers" not in to_payload([NeutralAction("click", {"x": 1, "y": 1}, held=())], _mapper())


def test_a_shift_click_is_not_merged_into_the_type_after_it() -> None:
    payload = to_payload(
        [
            NeutralAction("click", {"x": 100, "y": 50}, held=("SHIFT",)),
            NeutralAction("type", {"text": "mug", "x": 100, "y": 50}),
        ],
        _mapper(),
    )
    assert [a["action_type"] for a in payload["actions"]] == ["click", "type"]
    assert payload["actions"][0]["modifiers"] == ["SHIFT"]


@pytest.mark.parametrize("held", [("shift", "SHIFT"), ("",), ("  ",), (5,)])
def test_bad_held_on_an_action_is_invalid_not_a_crash(held) -> None:
    with pytest.raises(InvalidAction):
        to_payload([NeutralAction("click", {"x": 1, "y": 1}, held=held)], _mapper())


@pytest.mark.parametrize("modifiers", [["shift", "shift"], [5], 5, "ctrl+shift", ["shift"]])
def test_a_text_format_cannot_set_held_keys_through_its_arguments(modifiers) -> None:
    from types import SimpleNamespace

    from operon.agent.backends.model_adapter.formats.neutral_tools import (
        NeutralToolsFormat,
    )

    arguments = json.dumps({"x": 100, "y": 50, "modifiers": modifiers})
    message = {"tool_calls": [{"id": "c1", "function": {"name": "click", "arguments": arguments}}]}
    reply = NeutralToolsFormat().parse(message, SimpleNamespace(environment="browser"))
    assert reply.invalid is None
    payload = to_payload(reply.actions, _mapper())
    assert payload == {"action_type": "click", "x": 200, "y": 100}


@pytest.mark.parametrize("name", ["click", "hover", "scroll"])
def test_a_huge_coordinate_is_invalid_not_a_crash(name) -> None:
    with pytest.raises(InvalidAction):
        to_payload([NeutralAction(name, {"x": 10**400, "y": 1})], _mapper())


@pytest.mark.parametrize("space", ["pixels", "normalized"])
def test_a_huge_finite_coordinate_is_invalid_not_clamped(space) -> None:
    with pytest.raises(InvalidAction, match="finite"):
        _mapper(space).point(1e308, 1)
    with pytest.raises(InvalidAction, match="finite"):
        _mapper(space).point(1, -1e308)


def test_a_huge_gpt_click_and_drag_are_invalid() -> None:
    from operon.agent.backends.model_adapter.openai_native import computer_actions

    click = {"type": "click", "x": 1e308, "y": 1}
    drag = {"type": "drag", "path": [[1, 1], [1e308, 1e308]]}
    for action in (click, drag):
        with pytest.raises(InvalidAction):
            to_payload(computer_actions({"actions": [action]}), _mapper("normalized"))


@pytest.mark.parametrize("seconds", ["nan", float("nan"), "inf", 10**400, "soon", True])
def test_a_bad_wait_is_invalid_not_a_crash(seconds) -> None:
    with pytest.raises(InvalidAction, match="wait seconds"):
        to_payload([NeutralAction("wait", {"seconds": seconds})], _mapper())


@pytest.mark.parametrize("amount", ["nan", "inf", 10**400, True, False])
def test_a_bad_scroll_amount_is_invalid_not_a_crash(amount) -> None:
    with pytest.raises(InvalidAction, match="scroll amount"):
        to_payload([NeutralAction("scroll", {"amount": amount})], _mapper())


@pytest.mark.parametrize(("raw", "kind", "expected"), [
    ("ctrl++", "hotkey", "Control++"),
    ("ctrl+ +", "hotkey", "Control++"),
    ("ctrl+ +s", "hotkey", "Control+plus+s"),
    ("+", "press_key", "+"),
    ("ctrl+shift++", "hotkey", "Control+Shift++"),
    ("ctrl+minus", "hotkey", "Control+minus"),
    ("page down", "press_key", "PageDown"),
    ("Page Down", "press_key", "PageDown"),
    ("ctrl+Page Up", "hotkey", "Control+PageUp"),
    (" ", "press_key", "Space"),
])
def test_key_translation_retains_punctuation(raw: str, kind: str, expected: str) -> None:
    payload = {"action_type": kind, "key": expected}
    assert key_action(raw) == payload
    assert to_payload([NeutralAction("key", {"keys": raw})], _mapper()) == payload


@pytest.mark.parametrize("raw", ["ctrl+", "ctrl+++", "ctrl++a"])
def test_key_translation_refuses_empty_chord_parts(raw: str) -> None:
    with pytest.raises(BackendCompatibilityError, match="Empty key name"):
        key_action(raw)
    with pytest.raises(InvalidAction, match="Empty key name"):
        to_payload([NeutralAction("key", {"keys": raw})], _mapper())


def test_key_translation_retains_literal_plus_in_key_list() -> None:
    assert to_payload([NeutralAction("key", {"keys": ["ctrl", "+", "a"]})], _mapper()) == {
        "action_type": "hotkey", "key": "Control+plus+a",
    }


def test_action_ends_has_one_entry_per_call_the_model_made() -> None:
    ends: list[int] = []
    to_payload(
        [
            NeutralAction("screenshot"),
            NeutralAction("click", {"x": 100, "y": 50}),
            NeutralAction("type", {"text": "hello"}),
            NeutralAction("screenshot"),
            NeutralAction("type", {"text": "", "press_enter": True}),
        ],
        _mapper(),
        ends,
    )
    assert ends == [0, 1, 1, 1, 2]


@pytest.mark.parametrize(
    ("ends", "ran", "calls"),
    [([1, 1, 1, 2], 0, 0), ([0, 1, 2], 0, 0), ([1, 1, 1, 2], 1, 3), ([0, 1, 2], 1, 2), ([1, 1, 2], 2, 3), ([], 2, 2)],
)
def test_calls_run_counts_the_models_calls(ends: list[int], ran: int, calls: int) -> None:
    assert calls_run(ends, ran) == calls
