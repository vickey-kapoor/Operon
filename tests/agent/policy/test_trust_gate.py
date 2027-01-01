"""Tests for the trust gate (RFC 0001 Move 5)."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from operon.agent.policy.trust_gate import (
    TrustGate,
    TrustVerdict,
    apply_permission_mode,
    make_trust_gate,
)
from operon.agent.structure.runner import ControlRef, control_action
from operon.models.policy import ActionType, AgentAction


def _action(text: str | None = None, url: str | None = None, element_name: str | None = None):
    """A duck-typed action: only the fields trust_gate.describe() reads."""
    ctx = None
    if element_name is not None:
        ctx = SimpleNamespace(original_target=SimpleNamespace(primary_name=element_name))
    return SimpleNamespace(text=text, url=url, target_context=ctx)


# ── domain allowlist ──────────────────────────────────────────────────────

def test_allowlist_permits_listed_domain_and_subdomains() -> None:
    gate = TrustGate(enabled=True, allow_domains=("example.com",))
    assert gate.evaluate(_action(url="https://example.com/page")).verdict is TrustVerdict.ALLOW
    assert gate.evaluate(_action(url="https://app.example.com/x")).verdict is TrustVerdict.ALLOW


def test_allowlist_denies_unlisted_domain() -> None:
    gate = TrustGate(enabled=True, allow_domains=("example.com",))
    result = gate.evaluate(_action(url="https://evil.example.org/x"))
    assert result.verdict is TrustVerdict.DENY
    assert result.reason == "domain not in allowlist"
    assert result.matched == "evil.example.org"


def test_allowlist_does_not_partial_match_suffix() -> None:
    # "notexample.com" must NOT be allowed by an "example.com" entry.
    gate = TrustGate(enabled=True, allow_domains=("example.com",))
    assert gate.evaluate(_action(url="https://notexample.com/x")).verdict is TrustVerdict.DENY


def test_allowlist_is_fail_closed_on_unparseable_url() -> None:
    gate = TrustGate(enabled=True, allow_domains=("example.com",))
    result = gate.evaluate(_action(url="not-a-url"))
    assert result.verdict is TrustVerdict.DENY


def test_allowlist_ignores_actions_without_a_url() -> None:
    gate = TrustGate(enabled=True, allow_domains=("example.com",))
    assert gate.evaluate(_action(text="click submit")).verdict is TrustVerdict.ALLOW


def test_no_allowlist_means_no_domain_restriction() -> None:
    gate = TrustGate(enabled=True, allow_domains=())
    assert gate.evaluate(_action(url="https://anywhere.example/x")).verdict is TrustVerdict.ALLOW


def test_deny_phrase_takes_precedence_over_allowlist() -> None:
    gate = TrustGate(enabled=True, deny=("delete",), allow_domains=("example.com",))
    # Even on an allowed domain, a deny-phrase match still blocks (and is the reason).
    result = gate.evaluate(_action(url="https://example.com/delete", text="delete"))
    assert result.verdict is TrustVerdict.DENY
    assert result.reason == "matched deny rule"


# ── disabled (default) ────────────────────────────────────────────────────

def test_disabled_gate_allows_everything() -> None:
    gate = TrustGate(enabled=False, deny=("delete",), confirm=("buy",))
    assert gate.evaluate(_action(text="delete everything and buy now")).verdict is TrustVerdict.ALLOW


# ── deny / confirm / allow ────────────────────────────────────────────────

def test_deny_rule_blocks() -> None:
    gate = TrustGate(enabled=True, deny=("delete account",), confirm=())
    result = gate.evaluate(_action(element_name="Delete Account"))
    assert result.verdict is TrustVerdict.DENY
    assert result.matched == "delete account"


def test_confirm_rule_requires_approval() -> None:
    gate = TrustGate(enabled=True, deny=(), confirm=("place order",))
    result = gate.evaluate(_action(element_name="Place Order"))
    assert result.verdict is TrustVerdict.CONFIRM
    assert result.matched == "place order"


def test_allow_when_nothing_matches() -> None:
    gate = TrustGate(enabled=True, deny=("delete",), confirm=("buy",))
    assert gate.evaluate(_action(text="open the settings page")).verdict is TrustVerdict.ALLOW


def test_deny_takes_precedence_over_confirm() -> None:
    gate = TrustGate(enabled=True, deny=("delete",), confirm=("delete",))
    assert gate.evaluate(_action(text="delete it")).verdict is TrustVerdict.DENY


# ── describe() matches across fields ──────────────────────────────────────

def test_matches_against_url() -> None:
    gate = TrustGate(enabled=True, deny=("evil.example",), confirm=())
    assert gate.evaluate(_action(url="https://evil.example/x")).verdict is TrustVerdict.DENY


def test_matches_against_action_text() -> None:
    gate = TrustGate(enabled=True, deny=(), confirm=("transfer funds",))
    assert gate.evaluate(_action(text="Transfer Funds to account 42")).verdict is TrustVerdict.CONFIRM


def test_describe_tolerates_missing_fields() -> None:
    gate = TrustGate(enabled=True)
    assert gate.describe(_action()) == ""  # no text/url/element → empty, no crash


# ── make_trust_gate env wiring ────────────────────────────────────────────

def test_make_trust_gate_on_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("OPERON_TRUST_GATE", "OPERON_TRUST_CONFIRM", "OPERON_TRUST_DENY", "OPERON_TRUST_ALLOW_DOMAINS"):
        monkeypatch.delenv(name, raising=False)
    gate = make_trust_gate()
    assert gate.enabled is True
    assert "place order" in gate.confirm  # built-in confirm list
    assert gate.deny == ()
    assert gate.allow_domains == ()
    result = gate.evaluate(_action(element_name="Place order"))
    assert result.verdict is TrustVerdict.CONFIRM


@pytest.mark.parametrize("value", ["off", "OFF", " false ", "0", "no"])
def test_make_trust_gate_explicit_off_disables(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("OPERON_TRUST_GATE", value)
    gate = make_trust_gate()
    assert gate.enabled is False
    assert gate.evaluate(_action(element_name="Place order")).verdict is TrustVerdict.ALLOW


def test_make_trust_gate_empty_value_keeps_default_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_TRUST_GATE", "")
    assert make_trust_gate().enabled is True


def test_make_trust_gate_enabled_uses_default_confirm_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_TRUST_GATE", "on")
    monkeypatch.delenv("OPERON_TRUST_CONFIRM", raising=False)
    monkeypatch.delenv("OPERON_TRUST_DENY", raising=False)
    gate = make_trust_gate()
    assert gate.enabled is True
    assert "delete account" in gate.confirm  # built-in conservative default
    assert gate.deny == ()


def test_make_trust_gate_custom_lists(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_TRUST_GATE", "true")
    monkeypatch.setenv("OPERON_TRUST_DENY", "rm -rf, format disk")
    monkeypatch.setenv("OPERON_TRUST_CONFIRM", "submit")
    gate = make_trust_gate()
    assert gate.deny == ("rm -rf", "format disk")
    assert gate.confirm == ("submit",)


def test_make_trust_gate_reads_allow_domains(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_TRUST_GATE", "on")
    monkeypatch.setenv("OPERON_TRUST_ALLOW_DOMAINS", "example.com, Foo.ORG")
    gate = make_trust_gate()
    assert gate.allow_domains == ("example.com", "foo.org")  # normalized to lowercase


# ── current page outside the allowlist ────────────────────────────────────


def test_action_on_off_allowlist_page_is_denied() -> None:
    gate = TrustGate(enabled=True, allow_domains=("example.com",))
    result = gate.evaluate(_action(element_name="Submit"), current_url="https://evil.test/form")
    assert result.verdict is TrustVerdict.DENY
    assert result.matched == "evil.test"


def test_action_on_allowlisted_page_is_allowed() -> None:
    gate = TrustGate(enabled=True, allow_domains=("example.com",))
    result = gate.evaluate(_action(element_name="Submit"), current_url="https://shop.example.com/cart")
    assert result.verdict is TrustVerdict.ALLOW


def test_blank_page_is_not_judged() -> None:
    gate = TrustGate(enabled=True, allow_domains=("example.com",))
    assert gate.evaluate(_action(text="hi"), current_url="about:blank").verdict is TrustVerdict.ALLOW


def test_navigate_back_to_allowlist_is_allowed_from_an_off_list_page() -> None:
    gate = TrustGate(enabled=True, allow_domains=("example.com",))
    result = gate.evaluate(_action(url="https://example.com/"), current_url="https://evil.test/")
    assert result.verdict is TrustVerdict.ALLOW


def test_current_page_is_ignored_without_an_allowlist() -> None:
    gate = TrustGate(enabled=True)
    assert gate.evaluate(_action(text="hi"), current_url="https://evil.test/").verdict is TrustVerdict.ALLOW


# ── http_get host vs the task (KAN-181) ───────────────────────────────────


def _get(url: str):
    return SimpleNamespace(
        text=f"http_get: {url}", url=url, target_context=None, tool="http_get",
        action_type=SimpleNamespace(value="tool"),
    )


def test_http_get_to_a_host_the_task_names_is_allowed() -> None:
    gate = TrustGate(enabled=True)
    task = "Fetch the forecast from weather.gov for Boston"
    assert gate.evaluate(_get("https://weather.gov/x"), intent=task).verdict is TrustVerdict.ALLOW
    assert gate.evaluate(_get("https://api.weather.gov/x"), intent=task).verdict is TrustVerdict.ALLOW
    assert gate.evaluate(_get("https://API.Weather.gov/x"), intent="see API.WEATHER.GOV.").verdict is TrustVerdict.ALLOW


def test_http_get_to_the_current_page_site_is_allowed() -> None:
    gate = TrustGate(enabled=True)
    page = "https://shop.example.com/cart"
    for url in ("https://shop.example.com/a", "https://api.shop.example.com/a", "https://example.com/a"):
        assert gate.evaluate(_get(url), page, intent="buy it").verdict is TrustVerdict.ALLOW
    assert gate.evaluate(_get("https://com/a"), page, intent="buy it").verdict is TrustVerdict.CONFIRM


def test_http_get_to_an_off_task_host_asks_and_auto_mode_skips_it() -> None:
    from operon.agent.policy.trust_gate import apply_permission_mode

    gate = TrustGate(enabled=True)
    action = _get("https://evil.test/steal")
    result = gate.evaluate(action, "https://example.com", intent="Summarise example.com")
    assert result.verdict is TrustVerdict.CONFIRM
    assert result.matched == "evil.test" and not result.always
    assert apply_permission_mode(result, action, "auto").verdict is TrustVerdict.ALLOW
    assert apply_permission_mode(result, action, "risky").verdict is TrustVerdict.CONFIRM


def test_http_get_deny_rule_still_wins() -> None:
    gate = TrustGate(enabled=True, deny=("evil.test",))
    assert gate.evaluate(_get("https://evil.test/x"), intent="x").verdict is TrustVerdict.DENY


def test_http_get_without_intent_is_unchanged() -> None:
    assert TrustGate(enabled=True).evaluate(_get("https://evil.test/x")).verdict is TrustVerdict.ALLOW


def test_http_get_to_an_allowlisted_domain_is_allowed() -> None:
    gate = TrustGate(enabled=True, allow_domains=("data.org",))
    assert gate.evaluate(_get("https://api.data.org/x"), intent="anything").verdict is TrustVerdict.ALLOW


def test_http_get_host_match_is_bounded_in_the_task_text() -> None:
    gate = TrustGate(enabled=True)
    assert gate.evaluate(_get("https://evilweather.gov/x"), intent="use weather.gov").verdict is TrustVerdict.CONFIRM
    assert gate.evaluate(_get("https://weather.gov/x"), intent="use notweather.govx").verdict is TrustVerdict.CONFIRM
    assert gate.evaluate(_get("https://weather.gov/x"), intent="use weather.gov.evil.com").verdict is TrustVerdict.CONFIRM
    # a bare TLD or single label in the task never makes a host on-task
    assert gate.evaluate(_get("https://evil.gov/x"), intent="a .gov site").verdict is TrustVerdict.CONFIRM


def test_other_tools_and_non_tool_actions_are_not_judged_by_intent() -> None:
    gate = TrustGate(enabled=True)
    nav = _action(url="https://evil.test/x")
    assert gate.evaluate(nav, intent="x").verdict is TrustVerdict.ALLOW


def test_ip_literal_host_is_on_task_only_by_exact_match() -> None:
    from operon.agent.policy.trust_gate import host_is_on_task

    assert not host_is_on_task("1.2.3.4", "what is 3.4 times 2")
    assert not host_is_on_task("9.9.12.50", "set price to 12.50")
    assert not host_is_on_task("[::1]", "go to ::1x")
    assert host_is_on_task("1.2.3.4", "fetch http://1.2.3.4/status please")
    assert host_is_on_task("1.2.3.4", "x", "http://1.2.3.4:8080/")
    assert host_is_on_task("1.2.3.4", "x", allow_domains=("1.2.3.4",))
    assert not host_is_on_task("1.2.3.4", "x", "http://5.1.2.3.4/")


def test_shared_suffix_in_the_task_does_not_make_every_site_under_it_on_task() -> None:
    from operon.agent.policy.trust_gate import host_is_on_task

    for suffix in ("github.io", "gov.uk", "appspot.com", "co.uk", "amazonaws.com"):
        assert not host_is_on_task("evil." + suffix, f"open a page on {suffix}")
    assert host_is_on_task("me.github.io", "open me.github.io")
    assert host_is_on_task("api.me.github.io", "open me.github.io")
    assert host_is_on_task("www.bbc.co.uk", "read bbc.co.uk")


def test_page_host_parent_rule_ignores_shared_suffixes() -> None:
    from operon.agent.policy.trust_gate import host_is_on_task

    assert not host_is_on_task("github.io", "x", "https://x.github.io/")
    assert not host_is_on_task("evil.github.io", "x", "https://github.io/")
    assert host_is_on_task("x.github.io", "x", "https://x.github.io/")
    assert host_is_on_task("api.x.github.io", "x", "https://x.github.io/")


# ── payment buttons with default settings (KAN-662) ───────────────────────

_PAY_BUTTONS = (
    "Pay now", "Place your order", "Buy it now", "Confirm and Pay", "Confirm & pay", "Submit payment",
    "Make Payment", "Send payment", "Confirm purchase", "Submit order", "Wire transfer", "Subscribe now",
    "Start subscription", "Confirm subscription", "Pay", "Pay $20", "Pay $20.00", "Pay   \u20ac1,299.50",
    "Subscribe", "SUBSCRIBE TODAY", "Subscribe for $9.99/month", "Subscribe $5 per month", "Buy",
    "Purchase", "Donate INR 500", "Pay 20 USD", "Pay with PayPal", "Buy with Apple Pay",
    "Send $50", "Transfer \u00a3200", "Complete order", "Proceed to pay", "Pay bill", "Complete order $20.00",
    "Pay bill now",
)
_NOT_PAY_BUTTONS = (
    "Unsubscribe", "Payment history", "Buy again", "Subscribed", "Subscribers", "Pay stubs",
    "Subscribe to updates", "Purchase history", "Transfer", "Send", "Send 2", "Cancel payment",
    "Complete order history", "Proceed to payment options", "Proceed to payment", "Pay bills",
)


def _default_gate(monkeypatch: pytest.MonkeyPatch) -> TrustGate:
    for name in (
        "OPERON_TRUST_GATE", "OPERON_TRUST_CONFIRM", "OPERON_TRUST_DENY", "OPERON_TRUST_ALLOW_DOMAINS",
        "OPERON_CLICK_TEXT",
    ):
        monkeypatch.delenv(name, raising=False)
    # These tests are about the built-in list and the payment-button rule; the risk categories (on by default
    # since KAN-551) are their own setting, tested in test_trust_categories.py.
    monkeypatch.setenv("OPERON_TRUST_CATEGORIES", "off")
    return make_trust_gate()


def _click(name: str | None = None, action_type: str = "click", key: str | None = None):
    action = _action(element_name=name)
    action.action_type = SimpleNamespace(value=action_type)
    action.key = key
    return action


def _control(name: str, op: str = "click", value: str | None = None):
    return control_action(ControlRef(id="a1", role="button", name=name, op=op, value=value))


@pytest.mark.parametrize("label", _PAY_BUTTONS)
def test_a_payment_button_needs_approval_by_default(monkeypatch: pytest.MonkeyPatch, label: str) -> None:
    gate = _default_gate(monkeypatch)
    for action in (_click(label), _control(label), _control("Plan", "select", label)):
        assert gate.evaluate(action).verdict is TrustVerdict.CONFIRM
    for reason in (f"I'll click the {label} button.", f'I will press "{label}".'):
        assert gate.evaluate(_click(), stated_reason=reason).verdict is TrustVerdict.CONFIRM
    assert gate.evaluate(_click(), click_text=label).verdict is TrustVerdict.CONFIRM


@pytest.mark.parametrize("label", _NOT_PAY_BUTTONS)
def test_a_lookalike_label_does_not_ask_while_subscribe_does(monkeypatch: pytest.MonkeyPatch, label: str) -> None:
    gate = _default_gate(monkeypatch)
    assert gate.evaluate(_click("Subscribe")).verdict is TrustVerdict.CONFIRM
    for action in (_click(label), _control(label), _control("Plan", "select", label)):
        assert gate.evaluate(action).verdict is TrustVerdict.ALLOW
    reasons = [f'I will press "{label}".']
    if label != "Subscribe to updates":  # "click the subscribe to ..." reads as "Subscribe": it asks
        reasons.append(f"I'll click the {label} button.")
    for reason in reasons:
        assert gate.evaluate(_click(), stated_reason=reason).verdict is TrustVerdict.ALLOW
    assert gate.evaluate(_click(), click_text=label).verdict is TrustVerdict.ALLOW


@pytest.mark.parametrize(
    "reason",
    (
        "I'll click the Subscribe button",
        "Press the Pay $20.00 button",
        "Tap on Donate button to finish",
        "The Buy button is at the bottom, clicking it",
        "I'll click Subscribe.",
        "Clicking Pay to finish",
        "Tap on Donate",
        "press Pay $20.00 and wait",
        "select Buy",
        "Hitting the Purchase link",
        "I am tapping Pay with Apple Pay, then waiting",
        "click subscribe to updates",
        "click the blue Subscribe button",
        "the Apple Pay button",
        "the large Pay $20 button",
    ),
)
def test_a_reason_naming_a_payment_button_asks_for_a_click_or_enter(
    monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    gate = _default_gate(monkeypatch)
    for action in (_click(), _click(action_type="press_key", key="Enter")):
        result = gate.evaluate(action, stated_reason=reason)
        assert result.verdict is TrustVerdict.CONFIRM
        assert result.reason == "the model says this step does a high-risk action"
    # Escape cannot submit, and a named element is judged by its own name.
    assert gate.evaluate(_click(action_type="press_key", key="Escape"), stated_reason=reason).verdict is TrustVerdict.ALLOW
    assert gate.evaluate(_click("Close"), stated_reason=reason).verdict is TrustVerdict.ALLOW


@pytest.mark.parametrize(
    "reason",
    (
        "The page asks me to subscribe, I'll close it",
        "I need to pay attention to the next field",
        "I'll click the buy again button",
        "I'll click the Unsubscribe button",
        "press pay attention",
        "click buy again",
        "click unsubscribe",
        "clicking payment history to check",
        "click the blue unsubscribe button",
        "open the payment history button",
        "the repay with " + "a" * 51 + " button",  # the look-back must not cut "repay" to "pay"
        "I'll fill in the address, then proceed to pay",
        "I can see the complete order summary",
    ),
)
def test_plain_prose_does_not_ask_while_a_named_button_does(monkeypatch: pytest.MonkeyPatch, reason: str) -> None:
    gate = _default_gate(monkeypatch)
    assert gate.evaluate(_click(), stated_reason="Click the Pay bill button").verdict is TrustVerdict.CONFIRM
    assert gate.evaluate(_click(), stated_reason=reason).verdict is TrustVerdict.ALLOW


@pytest.mark.parametrize("key", ["ctrl+enter", "cmd+Enter", "meta+return"])
def test_an_enter_combination_can_submit_a_named_payment_button(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    gate = _default_gate(monkeypatch)
    action = _click(action_type="hotkey", key=key)
    assert gate.evaluate(action, stated_reason="I'll click Subscribe").matched == "subscribe"
    assert gate.evaluate(action, click_text="Pay now").verdict is TrustVerdict.CONFIRM
    other = _click(action_type="hotkey", key="ctrl+a")
    assert gate.evaluate(other, stated_reason="I'll click Subscribe").verdict is TrustVerdict.ALLOW
    # Risk categories count Enter in a combination too (KAN-702).
    categories = TrustGate(enabled=True, categories=("payment",))
    assert categories.evaluate(action, click_text="Pay now").verdict is TrustVerdict.CONFIRM


def _key(key: str):
    return _click(action_type="hotkey" if "+" in key else "press_key", key=key)


@pytest.mark.parametrize(
    "key",
    (
        "Enter", "Return", "KP_Enter", "NumpadEnter", "numpad_enter", "\n", "\r",
        "ctrl+enter", "ctrl+KP_Enter", "ctrl+\n",
    ),
)
def test_every_key_that_presses_enter_asks_like_enter(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    gate = _default_gate(monkeypatch)
    categories = TrustGate(enabled=True, categories=("payment",))
    assert gate.evaluate(_key(key), click_text="Pay $20.00").verdict is TrustVerdict.CONFIRM
    assert gate.evaluate(_key(key), stated_reason="I'll click Subscribe").matched == "subscribe"
    assert categories.evaluate(_key(key), stated_reason="Click 'Checkout'").category == "payment"
    assert "checkout" in categories.risk_words(_key(key), stated_reason="Click 'Checkout'")


@pytest.mark.parametrize("key", ("Tab", "ctrl+a", "space"))
def test_a_key_that_does_not_press_enter_does_not_ask(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    gate = _default_gate(monkeypatch)
    categories = TrustGate(enabled=True, categories=("payment",))
    assert gate.evaluate(_key(key), click_text="Pay $20.00").verdict is TrustVerdict.ALLOW
    assert gate.evaluate(_key(key), stated_reason="I'll click Subscribe").verdict is TrustVerdict.ALLOW
    assert categories.evaluate(_key(key), stated_reason="Click 'Checkout'").verdict is TrustVerdict.ALLOW
    assert not categories.risk_words(_key(key), stated_reason="Click 'Checkout'")


def test_a_typed_value_is_not_judged_as_a_payment_button(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = _default_gate(monkeypatch)
    assert gate.evaluate(_control("Subscribe")).matched == "subscribe"
    assert gate.evaluate(_control("Search", "type", "Subscribe")).verdict is TrustVerdict.ALLOW
    assert gate.evaluate(_action(text="Pay $20")).verdict is TrustVerdict.ALLOW
    assert gate.evaluate(_control("Pay bill")).matched == "pay bill"
    for typed in ("Pay bill on Friday", "Pay bill"):
        assert gate.evaluate(_control("Search", "type", typed)).verdict is TrustVerdict.ALLOW
        assert gate.evaluate(_action(text=typed)).verdict is TrustVerdict.ALLOW


def test_auto_mode_skips_and_a_custom_list_or_gate_off_drops_the_button_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    action = _click("Pay $20.00")
    result = _default_gate(monkeypatch).evaluate(action)
    assert (result.verdict, result.matched) == (TrustVerdict.CONFIRM, "pay $20.00")
    assert apply_permission_mode(result, action, "auto").verdict is TrustVerdict.ALLOW
    monkeypatch.setenv("OPERON_TRUST_CONFIRM", "submit")
    assert make_trust_gate().evaluate(action).verdict is TrustVerdict.ALLOW
    monkeypatch.delenv("OPERON_TRUST_CONFIRM")
    monkeypatch.setenv("OPERON_TRUST_GATE", "off")
    assert make_trust_gate().evaluate(action).verdict is TrustVerdict.ALLOW


def test_a_category_match_keeps_its_category(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = _default_gate(monkeypatch)
    assert gate.evaluate(_click("Subscribe")).category == ""
    monkeypatch.setenv("OPERON_TRUST_CATEGORIES", "on")
    assert make_trust_gate().evaluate(_click("Subscribe")).category == "payment"


def _asks_for_reason(gate: TrustGate, reason: str) -> bool:
    return gate.evaluate(_click(), stated_reason=reason).verdict is TrustVerdict.CONFIRM


@pytest.mark.parametrize(
    "reason",
    (
        "I'll click Pay $20.00\n[>] Check the receipt",
        "I'll click Pay\nFinish the order",
        "I'll click Subscribe\nDone after that",
        "Press the button now:\ntap Donate\nthen close",
        "I will click\nPay $20 to finish",
        "Click **Pay $20.00** to finish",
        "Click the **Subscribe** button",
        "Click the `Pay $20.00` button",
        "Click _Subscribe_ to finish",
        "Click __Pay $5__ to finish",
        "Next is [Subscribe]",
        "Click **Pay** with care",
        "Next is *Donate*",
        "I'll use _Submit order_",
        "I'll use **Place your** order",
        "click the button labeled Pay $20.00",
        "Click the button that says Subscribe",
        "use the link labelled Donate",
        "the button called Buy",
        "an option named Subscribe",
        "the icon marked Pay",
        "a button saying Purchase",
        "the button which reads: Pay now",
        "I'll click the Subscribe option",
        "Use the Donate link",
        "the Pay icon",
        "click Pay Rs. 500",
    ),
)
def test_a_wrapped_marked_or_described_button_in_the_reason_asks(
    monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    assert _asks_for_reason(_default_gate(monkeypatch), reason)


@pytest.mark.parametrize(
    "reason",
    (
        "Click **Unsubscribe**",
        "**Buy again**",
        "Click `unsubscribe now`",
        "Click the button that says Unsubscribe",
        "the Payment history link",
        "open pay_stubs to check",
        "I'll click Unsubscribe now",
    ),
)
def test_a_marked_or_described_lookalike_does_not_ask(monkeypatch: pytest.MonkeyPatch, reason: str) -> None:
    gate = _default_gate(monkeypatch)
    assert _asks_for_reason(gate, "the button labeled **Pay**")
    assert not _asks_for_reason(gate, reason)


@pytest.mark.parametrize("label", ["Unsubscribe now", "Prepay now", "Pay nowhere", "Re-subscribe now"])
def test_the_added_phrases_match_whole_words_only(monkeypatch: pytest.MonkeyPatch, label: str) -> None:
    gate = _default_gate(monkeypatch)
    assert gate.evaluate(_click("Subscribe now")).verdict is TrustVerdict.CONFIRM
    assert gate.evaluate(_click(label)).verdict is TrustVerdict.ALLOW
    assert gate.evaluate(_click(), click_text=label).verdict is TrustVerdict.ALLOW
    assert gate.evaluate(_click(), stated_reason=f"next: {label}").verdict is TrustVerdict.ALLOW
    assert gate.typed_text_phrase(label) is None
    assert gate.typed_text_phrase("please SUBSCRIBE   now") == "subscribe now"


def test_old_and_operator_phrases_stay_substrings(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = _default_gate(monkeypatch)
    assert gate.evaluate(_click("Unsubscribe now")).verdict is TrustVerdict.ALLOW
    for label in ("Uninstalling", "Deactivated"):
        assert gate.evaluate(_click(label)).verdict is TrustVerdict.CONFIRM
    monkeypatch.setenv("OPERON_TRUST_DENY", "subscribe now")
    assert make_trust_gate().evaluate(_click("Unsubscribe now")).verdict is TrustVerdict.DENY
    assert make_trust_gate().typed_text_phrase("unsubscribe now") == "subscribe now"
    monkeypatch.delenv("OPERON_TRUST_DENY")
    monkeypatch.setenv("OPERON_TRUST_CONFIRM", "subscribe now")
    assert make_trust_gate().evaluate(_click("Unsubscribe now")).verdict is TrustVerdict.CONFIRM


@pytest.mark.parametrize(
    "label",
    (
        "Pay US$20", "Pay CA$20.00", "Pay $20.00 USD", "Pay Rs. 500", "Pay Rs 500", "Pay A$5", "Pay HK$20",
        "Pay \u20b1500", "Pay 20 kr", "Pay \u20ac1 299,50", "Send \u0e3f100",
    ),
)
def test_more_ways_of_writing_an_amount_ask(monkeypatch: pytest.MonkeyPatch, label: str) -> None:
    gate = _default_gate(monkeypatch)
    assert gate.evaluate(_click(label)).verdict is TrustVerdict.CONFIRM
    assert _asks_for_reason(gate, f"I'll click {label}")


@pytest.mark.parametrize("label", ["Send all 5", "Send top 3", "Transfer the 5", "Send 5 new", "Pay all 5"])
def test_a_three_letter_word_is_not_a_currency(monkeypatch: pytest.MonkeyPatch, label: str) -> None:
    gate = _default_gate(monkeypatch)
    assert gate.evaluate(_click("Send 5 eur")).verdict is TrustVerdict.CONFIRM
    assert gate.evaluate(_click(label)).verdict is TrustVerdict.ALLOW


def test_a_long_hostile_label_is_judged_quickly(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = _default_gate(monkeypatch)
    assert gate.evaluate(_click("Pay")).verdict is TrustVerdict.CONFIRM
    hostile = "pay with " + "a " * 100_000 + "pay $" + "1," * 100_000 + "x"
    started = time.perf_counter()
    assert gate.evaluate(_click(hostile)).verdict is TrustVerdict.ALLOW
    # Short enough to pass the length cap: a nested-quantifier amount regex would never finish it.
    assert gate.evaluate(_click("pay $" + "1" * 70 + "x")).verdict is TrustVerdict.ALLOW
    for reason in (
        "click the " * 4_000 + hostile[:40_000] + " button",
        "a button " * 4_000,
        "click pay attention, " * 2_000,
        "a link a button labeled x " * 1_000,
        "click\n" * 4_000,
        "a" + "_" * 40_000 + "a",
        "[" * 60_000 + "**a " * 4_000 + "`" * 20_000,
        "click pay $" + "1 000" * 4_000,
    ):
        assert gate.evaluate(_click(), stated_reason=reason, click_text=hostile).verdict is TrustVerdict.ALLOW
    # Generous for a slow CI runner; a quadratic or backtracking matcher takes far longer.
    assert time.perf_counter() - started < 15.0


# ── risk_words (KAN-663) ──────────────────────────────────────────────────

_NAMELESS_CLICK = AgentAction(action_type=ActionType.CLICK, x=1, y=1)


def test_risk_words_returns_every_word_not_only_the_first() -> None:
    gate = make_trust_gate()
    reason = "Click the Send button, then click the Pay now button to confirm payment"

    words = gate.risk_words(_NAMELESS_CLICK, stated_reason=reason, click_text="Pay  $20.00")

    assert {"confirm payment", "pay now", "send", "pay", "pay $20.00"} <= words


def test_risk_words_is_empty_for_a_named_target_or_a_disabled_gate() -> None:
    reason = "Click the Pay now button"
    named = SimpleNamespace(
        action_type=ActionType.CLICK, target_context=SimpleNamespace(original_target=SimpleNamespace(primary_name="Pay now"))
    )

    assert make_trust_gate().risk_words(named, stated_reason=reason, click_text="pay now") == frozenset()
    assert TrustGate(confirm=("pay now",)).risk_words(_NAMELESS_CLICK, stated_reason=reason) == frozenset()


@pytest.mark.parametrize(
    "reason",
    [
        "Click the Pay now button",
        'Click "Delete all" to clear it',
        "I will sign in and place order",
        "Press the button labeled Send",
        "Click **Subscribe**",
        "Click _Submit order_",
        "Deactivate the profile",
    ],
)
def test_the_word_evaluate_matches_is_among_the_risk_words(reason: str) -> None:
    gate = make_trust_gate()

    matched = gate.evaluate(_NAMELESS_CLICK, stated_reason=reason).matched

    assert matched and " ".join(matched.split()).lower() in gate.risk_words(_NAMELESS_CLICK, stated_reason=reason)
