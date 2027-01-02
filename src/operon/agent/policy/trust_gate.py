"""Trust gate — RFC 0001, Move 5.

A deterministic allow / confirm / deny check that runs after policy selection and
*before* execution. It is the single chokepoint for least-privilege and
high-risk-action policy on an agent that drives a real machine.

On by default (KAN-15): ``OPERON_TRUST_GATE`` defaults to ``on`` with the
built-in confirm list below, an empty deny list and no domain allowlist. Set it
to ``off`` to allow every action (the benchmarks do, so their scores stay
comparable). When ``on``:

- **deny** rules block the action — it is never executed autonomously; the run
  pauses for a human (override or stop).
- **confirm** rules (high-risk) pause for explicit human approval before running.
- a ``run_shell`` tool call (RFC 0002) always needs approval, since no rule can
  judge what a command does.
- an ``http_get`` tool call to a host the task does not name needs approval (KAN-181): the
  host is on-task when the task text names it (or a parent domain of it), it matches the
  current page's site, or it is on ``OPERON_TRUST_ALLOW_DOMAINS``. Only judged when the
  caller passes the task's ``intent``.

Rules are case-insensitive substrings matched against a description built from
the action's ``text``, target ``url``, and resolved target-element name. Deny
takes precedence over confirm. One exception: the payment phrases KAN-662 added to the
built-in confirm list match whole words only ("Unsubscribe now" is not "subscribe now").

With the built-in confirm list (KAN-662), a bare payment button ("Pay", "Pay $20.00",
"Subscribe", "Complete order", "Buy with Apple Pay", "Send $50") also needs approval. These are too short
for substrings ("Unsubscribe", "Payment history"), so the WHOLE button label must match:
the clicked element's name, the label or option of a structure control, or, when the
action names no target, the text read under the click or a button the model's stated
reason names (quoted or marked up, "... button / link / option / icon", "button labeled
...", or straight after a click verb; each line is also judged on its own; for keys, any key
that presses Enter, alone or in a combination). Typed values are never judged by this rule. A
custom ``OPERON_TRUST_CONFIRM`` replaces the built-in phrases and this rule, not the risk
categories (their own setting). Under computer use a click has no name, so by default this
depends on the model's words (its stated reason and, for Gemini, each call's ``intent``)
unless ``OPERON_CLICK_TEXT`` is on. A GPT click carries no words of its own, and a Claude or
open-weight reply may have none, so such a click is caught only when the reply's text names
the button.

Config:
    OPERON_TRUST_CATEGORIES     on | off        named risk categories (payment, send, delete,
                                                 account, install, login, irreversible_submit) matched on word boundaries
                                                 against a clicked element's short label; with no
                                                 label, only a quoted target, a multi-word risk
                                                 phrase or an unquoted button name ("the Send
                                                 button", "click Delete all", "the button
                                                 labeled Send") or an indirect one (KAN-687: "the
                                                 trash icon", "Delete from the menu", "the blue
                                                 button to send the email") in the model's words;
                                                 default on, off on a benchmark run (KAN-103, KAN-551)
    OPERON_TRUST_CATEGORY_LIST  comma-separated  categories to enforce (default all seven)
    OPERON_TRUST_GATE          on | off        master switch (default on)
    OPERON_TRUST_DENY           comma-separated  phrases that block (default none)
    OPERON_TRUST_CONFIRM        comma-separated  phrases needing approval
                                                 (default: a conservative built-in set)
    OPERON_TRUST_ALLOW_DOMAINS  comma-separated  if set, navigation is restricted to
                                                 these domains (and subdomains); any
                                                 other URL is denied (fail-closed), and
                                                 so is any action taken while the page
                                                 itself is off the list (a followed link)
    OPERON_PERMISSION_MODE      ask | risky | auto  default permission mode for a run
                                                 that does not choose one (default risky)

Permission modes (KAN-89) adjust the gate's verdict per run, after the rules above:

- ``ask``: every action that does something needs approval, even with the gate off
  (an explicit choice by the person running the task). Deny rules still block.
- ``risky`` (default): the gate as configured: confirm-list actions need approval.
- ``auto``: confirm-list actions run without approval; deny rules and the domain
  allowlist still block. Vendor safety confirmations (Gemini ``require_confirmation``)
  are not affected by any mode.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum
from itertools import chain

from operon.core.key_names import presses_enter
from operon.core.settings import get_settings
from operon.core.urls import (
    canonical_site,
    parse_web_url,
    site_matches,
    site_of,
    unicode_site,
)
from operon.core.vault import action_uses_secret


class PermissionMode(str, Enum):
    ASK = "ask"
    RISKY = "risky"
    AUTO = "auto"


class TrustVerdict(str, Enum):
    ALLOW = "allow"
    CONFIRM = "confirm"
    DENY = "deny"


@dataclass(frozen=True)
class TrustResult:
    verdict: TrustVerdict
    reason: str = ""
    matched: str = ""
    # Named risk category (KAN-103) that made this a CONFIRM, else "".
    category: str = ""
    # A CONFIRM that ``auto`` mode may not skip (typing a secret, KAN-103).
    always: bool = False


# Named risk categories (KAN-103, ``OPERON_TRUST_CATEGORIES``, default on since KAN-551). Each phrase is
# matched case-insensitively on WORD BOUNDARIES, so "pay" hits "Pay now" but not "Payday",
# "Payments history" or "Resend code". Dict order is the match priority.
RISK_CATEGORIES: dict[str, tuple[str, ...]] = {
    "payment": ("pay", "buy", "purchase", "checkout", "place order", "subscribe", "transfer", "wire", "donate"),
    "send": ("send", "post", "publish", "submit", "reply all", "share"),
    "delete": ("delete", "remove", "erase", "wipe", "uninstall", "format disk", "format drive", "empty trash", "permanently"),
    "account": ("sign out of all", "change password", "close account", "revoke"),
    "install": ("install", "run as administrator", "allow", "grant access"),
    # KAN-391. Last, so a label the older categories already matched keeps its category.
    "login": ("sign in", "log in", "login", "log on", "sign on", "enter password", "enter credentials"),
    "irreversible_submit": (
        "confirm", "confirm booking", "confirm order", "confirm purchase", "book now", "complete order",
        "complete purchase", "finalize", "final submit", "submit application", "cannot be undone", "irreversible",
    ),
}


# A short list of shared / public suffixes, NOT the full Public Suffix List: a task that names
# one of these (or a page under one) must not make every site beneath it on-task.
_SHARED_SUFFIXES = frozenset({
    "co.uk", "org.uk", "gov.uk", "ac.uk", "com.au", "co.jp", "co.in", "com.br",
    "github.io", "gitlab.io", "appspot.com", "herokuapp.com", "vercel.app", "netlify.app",
    "pages.dev", "workers.dev", "web.app", "firebaseapp.com", "azurewebsites.net",
    "cloudfront.net", "blogspot.com", "s3.amazonaws.com", "onrender.com", "fly.dev",
})


def _is_shared_suffix(name: str) -> bool:
    """True for a listed shared suffix or anything shorter (``amazonaws.com`` of ``s3.amazonaws.com``)."""
    return any(site_matches(entry, name) for entry in _SHARED_SUFFIXES)


def _mentioned(needle: str, text: str) -> bool:
    """``needle`` appears in ``text`` on non-``[\\w.-]`` boundaries (a trailing sentence period is fine)."""
    return re.search(r"(?<![\w.-])" + re.escape(needle) + r"(?![\w-]|\.\w)", text) is not None


def _mentioned_site(name: str, text: str) -> bool:
    """``name`` or its Unicode spelling appears in ``text`` on the same boundaries."""
    if _mentioned(name, text):
        return True
    spelling = unicode_site(name)
    return spelling is not None and _mentioned(spelling, text)


def host_is_on_task(host: str, intent: str, current_url: str | None = None, allow_domains: tuple[str, ...] = ()) -> bool:
    """True when ``host`` is one the task plausibly means: any suffix of it with at least two
    labels (``api.weather.gov``, ``weather.gov``) appears in ``intent`` on non-``[\\w.-]``
    boundaries (so ``weather.gov`` never matches inside ``notweather.govx``); or it equals, is a
    subdomain of, or is the parent domain of the current page's host; or it is on ``allow_domains``.

    An IP literal is on-task only by exact match (the full address in the intent, the page host,
    or the allowlist): never by suffix or parent. A suffix that is a shared or public suffix
    (``github.io``, ``co.uk``) never counts, in the intent or as a page-host parent. The shared
    list is short, not the full Public Suffix List, so this errs toward asking."""
    canon = canonical_site(host)
    host = canon if canon is not None else host.lower().strip(".").strip("[]")
    if not host:
        return False
    for domain in allow_domains:
        allowed = canonical_site(domain)
        if allowed is not None and site_matches(host, allowed):
            return True
    lowered = intent.lower()
    page = site_of(current_url) or ""
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        return _mentioned_site(host, lowered) or host == page
    labels = host.split(".")
    for start in range(len(labels) - 1):
        suffix = ".".join(labels[start:])
        if not _is_shared_suffix(suffix) and _mentioned_site(suffix, lowered):
            return True
    if not page:
        return False
    if host == page:
        return True
    if site_matches(host, page):
        return not _is_shared_suffix(page)
    if site_matches(page, host):
        return "." in host and not _is_shared_suffix(host)
    return False


def _phrase_regex(phrase: str) -> str:
    return r"\s+".join(re.escape(word) for word in phrase.split())


_CATEGORY_PATTERNS: dict[str, re.Pattern[str]] = {
    name: re.compile(r"(?<!\w)(?:" + "|".join(_phrase_regex(p) for p in phrases) + r")(?!\w)")
    for name, phrases in RISK_CATEGORIES.items()
}
# A button label is a few words; a longer string is a heading or sentence ("Send us feedback
# about the new design") and is not judged by label.
_MAX_LABEL_WORDS = 5
# "Don't allow", "Do not allow", "Cancel payment" decline the action; they are not it.
_NEGATED_LABEL = re.compile(r"^(?:don['\u2019]?t|do\s+not|cancel)(?!\w)")
# Whole names that hold a risk word but risk nothing (KAN-680): this one only takes a shortcut
# out of a list. Compared with the whole name, so "Remove" and "Remove from cart" still ask.
_HARMLESS_LABELS = frozenset({"remove from favorites", "remove from favourites"})


def match_risk_category(text: str, categories: tuple[str, ...]) -> tuple[str, str]:
    """``(category, phrase)`` for the first enabled category whose phrase appears in the
    short button-like label ``text``, else ``("", "")``. Longer text, labels that start
    with a negation (don't / do not / cancel) and ``_HARMLESS_LABELS`` never match."""
    return next(_risk_category_matches(text, categories), ("", ""))


def _risk_category_matches(text: str, categories: tuple[str, ...]) -> Iterator[tuple[str, str]]:
    """Every ``(category, phrase)`` of ``match_risk_category``, its pick first."""
    lowered = text.lower().strip()
    if not lowered or len(lowered.split()) > _MAX_LABEL_WORDS or _NEGATED_LABEL.match(lowered):
        return
    if " ".join(lowered.split()) in _HARMLESS_LABELS:
        return
    for name, pattern in _CATEGORY_PATTERNS.items():
        if name in categories:
            for found in pattern.finditer(lowered):
                yield name, found.group(0)


# The model's prose (no element list under computer-use backends) is far noisier than a label
# ("remove the price filter", "pay attention", "submit the search"), so it is judged only by
# multi-word phrases that unambiguously name a risky action: bare words never fire on it.
_REASON_PHRASES: dict[str, tuple[str, ...]] = {
    "payment": ("place order", "buy now", "pay now", "confirm payment", "send money", "wire transfer", "transfer funds"),
    "send": ("reply all",),
    "delete": ("empty trash", "delete permanently", "permanently delete", "delete account"),
    "account": ("sign out of all", "change password", "close account"),
    "install": ("grant access", "run as administrator", "install now"),
    "login": ("sign in", "log in", "enter password", "enter credentials", "enter the password"),
    "irreversible_submit": ("confirm booking", "confirm order", "confirm purchase", "book now", "final submit", "cannot be undone"),
}
_REASON_PATTERNS: dict[str, re.Pattern[str]] = {
    name: re.compile(r"(?<!\w)(?:" + "|".join(_phrase_regex(p) for p in phrases) + r")(?!\w)")
    for name, phrases in _REASON_PHRASES.items()
}
# A quoted target in the reason: 'Pay now', "Pay now" or curly quotes. The opening quote must
# not follow a letter, so the apostrophe in "I'll" does not open one.
_QUOTED = re.compile(
    r"""(?<!\w)(?:'([^']{1,60})'|"([^"]{1,60})"|\u2018([^\u2019]{1,60})\u2019|\u201c([^\u201d]{1,60})\u201d)(?!\w)"""
)


def match_reason_category(reason: str, categories: tuple[str, ...]) -> tuple[str, str]:
    """``(category, phrase)`` for the model's stated reason when it names a risky target:
    first a quoted target phrase (judged like a label), else a multi-word risk phrase, else
    an unquoted button name (``_unquoted_category``, KAN-551)."""
    return next(_reason_category_matches(reason, categories), ("", ""))


def _reason_category_matches(reason: str, categories: tuple[str, ...]) -> Iterator[tuple[str, str]]:
    """Every ``(category, phrase)`` of ``match_reason_category``, its pick first."""
    lowered = reason.lower().strip()
    if not lowered:
        return
    for quoted in _QUOTED.finditer(lowered):
        yield from _risk_category_matches(next(g for g in quoted.groups() if g), categories)
    for name, pattern in _REASON_PATTERNS.items():
        if name in categories:
            for found in pattern.finditer(lowered):
                yield name, found.group(0)
    yield from _unquoted_category_matches(reason, categories)


def _starts_category(label: str, categories: tuple[str, ...]) -> tuple[str, str]:
    """``(category, phrase)`` when a category phrase STARTS ``label`` and it is short enough to
    be a button name, else ``("", "")``. A label that runs over the end of a sentence or holds
    "the" or "then" is prose ("post title, then the back" button), not a name. One of
    ``_HARMLESS_LABELS`` never matches."""
    return next(_starts_category_matches(label, categories), ("", ""))


def _starts_category_matches(label: str, categories: tuple[str, ...]) -> Iterator[tuple[str, str]]:
    """Every ``(category, phrase)`` of ``_starts_category``, its pick first."""
    words = label.split(" ")
    if label in _HARMLESS_LABELS or len(words) > _MAX_LABEL_WORDS or "the" in words or "then" in words:
        return
    if any(word.endswith(tuple(_TRAILING_PUNCTUATION)) for word in words[:-1]):
        return
    for name, pattern in _CATEGORY_PATTERNS.items():
        if name in categories and (found := pattern.match(label)):
            yield name, found.group(0)


def _opens_a_list(label: str) -> bool:
    """``label`` is a risk phrase and a list word, nothing between ("allow dropdown"): the name of
    a list. "delete from dropdown" and "delete all dropdown" may pick Delete, so they are not."""
    field = _LIST_WORD.search(label)
    return field is not None and any(p.fullmatch(label, 0, field.start()) for p in _CATEGORY_PATTERNS.values())


def _unquoted_labels(lowered: str) -> Iterator[tuple[int, str]]:
    """``(start, label)`` for each unquoted button name one squeezed line may hold: the words
    right before "button", "icon", "option", "menu item" or "menu entry" (not "link"), the words
    after "button labeled" / "button that says" (and the like; again not "link"), and the words
    straight after a click verb with no article between ("click Delete all"), unless it is the
    name of a link or of a list named by a risk phrase alone ("click Allow dropdown", KAN-680)."""
    for found in _CONTROL_WORD.finditer(lowered):
        for label in _labels_before(lowered, found.start()):
            yield found.start() - len(label), label
    for found in _BUTTON_CALLED.finditer(lowered):
        if not found.group(0).startswith("link"):
            for label in _labels_from(lowered, found.end()):
                yield found.end(), label
    for found in _BARE_CLICK_VERB.finditer(lowered):
        begin = found.end()
        for label in _labels_from(lowered, begin):
            if not label.endswith(" link") and not _opens_a_list(label) and not _LINK_NEXT.match(lowered, begin + len(label)):
                yield begin, label


def _unquoted_category(reason: str, categories: tuple[str, ...]) -> tuple[str, str]:
    """``(category, phrase)`` for a button the reason names without quotes (KAN-551: Gemini's
    ``intent`` is "Click the Send button"). Lines are read as in ``match_reason_payment_button``.
    A negated name ("the Don't allow button", "Do not send button") is not one."""
    return next(_unquoted_category_matches(reason, categories), ("", ""))


def _unquoted_category_matches(reason: str, categories: tuple[str, ...]) -> Iterator[tuple[str, str]]:
    """Every ``(category, phrase)`` of ``_unquoted_category``, its pick first."""
    for text in dict.fromkeys(" ".join(part.split()).lower() for part in (reason, *reason.splitlines())):
        line = _strip_marks(text)
        for start, label in _unquoted_labels(line):
            for category, phrase in _starts_category_matches(label, categories):
                if not _NEGATION_BEFORE.search(line, max(0, start - 12), start):
                    yield category, phrase
        yield from _indirect_category_matches(line, categories)


def _indirect_category_matches(line: str, categories: tuple[str, ...]) -> Iterator[tuple[str, str]]:
    """Every ``(category, phrase)`` of one squeezed line that names a risky button by something
    other than its label next to a control word (KAN-687): a trash can picture ("the trash
    icon"), a choice picked from a menu ("select Delete from the menu"), a name straight after
    the kind of control ("the menu item Delete"), or what a button without a name is for ("the
    blue button to send the email"). A button that has a name is judged by that name alone.
    Only what a click verb acts on counts, and not when the words say it is left alone."""

    def acted_on(pattern: re.Pattern[str]) -> Iterator[re.Match[str]]:
        return (found for found in pattern.finditer(line) if not _LEFT_ALONE.search(line, max(0, found.start() - 20), found.start()))

    if "delete" in categories:
        for found in acted_on(_TRASH_PICTURE):
            yield "delete", found.group(1) or found.group(2)
    named = [found.end() for found in acted_on(_CONTROL_THEN_NAME)]
    for begin in chain((found.end() for found in acted_on(_CHOICE_VERB)), named):
        if (picked := _FROM_MENU.match(line, begin)) and not _starts_harmless(line, begin):
            yield from _starts_category_matches(picked.group(1), categories)
    for begin in named:
        for label in _labels_from(line, begin):
            yield from _starts_category_matches(label, categories)
    for found in acted_on(_NAMELESS_CONTROL):
        purpose = _PURPOSE.match(line, found.end(), found.end() + _PURPOSE_REACH)
        if purpose is None:
            continue
        # "to place the order" is "place order".
        said = _ARTICLE.sub("", line[purpose.end():purpose.end() + _MAX_BUTTON_LABEL])
        if _starts_harmless(said, 0):
            continue
        for name, pattern in _CATEGORY_PATTERNS.items():
            if name in categories and (risk := pattern.match(said)):
                yield name, risk.group(0)


def _starts_harmless(line: str, begin: int) -> bool:
    """One of ``_HARMLESS_LABELS`` is at ``begin``."""
    return line.startswith(tuple(_HARMLESS_LABELS), begin)


# Conservative default high-risk phrases (used when the gate is enabled and no
# custom OPERON_TRUST_CONFIRM is given). Multi-word where possible to limit
# false positives on ordinary buttons.
_DEFAULT_CONFIRM: tuple[str, ...] = (
    "delete account",
    "permanently delete",
    "deactivate",
    "close account",
    "confirm payment",
    "place order",
    "buy now",
    "complete purchase",
    "send money",
    "transfer funds",
    "uninstall",
)
# Added by KAN-662. Unlike the phrases above ("uninstalling", "deactivated") these match
# whole words only: "Unsubscribe now", "Prepay now" and "Pay nowhere" must not ask.
_WORD_CONFIRM: tuple[str, ...] = (
    "pay now",
    "place your order",
    "buy it now",
    "confirm and pay",
    "confirm & pay",
    "submit payment",
    "make payment",
    "send payment",
    "confirm purchase",
    "submit order",
    "wire transfer",
    "subscribe now",
    "start subscription",
    "confirm subscription",
)
_WORD_CONFIRM_PATTERNS: dict[str, re.Pattern[str]] = {
    phrase: re.compile(r"(?<![\w-])" + _phrase_regex(phrase) + r"(?!\w)") for phrase in _WORD_CONFIRM
}


# Bare payment buttons (KAN-662), judged against a WHOLE label. An amount needs a currency
# symbol or a known currency code, so "Send 2" and "Send all 5" are not one. Codes that are
# everyday English words (ALL, TOP, CUP, TRY) are left out.
_CURRENCY_CODE = (
    r"(?:usd|eur|gbp|inr|jpy|cny|aud|cad|chf|hkd|sgd|nzd|sek|nok|dkk|zar|brl|mxn|rub|krw|twd"
    r"|thb|idr|myr|php|vnd|aed|sar|ils|pln|czk|huf|ron|bgn|clp|pkr|bdt|lkr|ngn|kes|egp|uah|qar"
    r"|kwd|kr|rs\.?)(?![a-z])"
)
# "$" may carry a country prefix ("US$", "A$"); the rest are the other currency signs.
_CURRENCY_SIGN = r"(?:(?:[a-z]{1,3})?\$|[\u00a3\u00a5\u0e3f\u20a0-\u20cf])"
# "1,299.50", "1.299,50" or "1 299,50".
_NUMBER = r"\d[\d,.]*(?: \d{3}[\d,.]*)*"
_AMOUNT = (
    rf"(?:{_CURRENCY_SIGN} ?{_NUMBER}(?: ?{_CURRENCY_CODE})?"
    rf"|{_CURRENCY_CODE} ?{_NUMBER}"
    rf"|{_NUMBER} ?(?:{_CURRENCY_SIGN}|{_CURRENCY_CODE}))"
    r"(?: ?/ ?(?:month|mo|year|yr|week|wk)| (?:per|a|an|each) (?:month|year|week))?"
)
# "complete order", "proceed to pay" and "pay bill" are here, not in _WORD_CONFIRM (KAN-664):
# those phrases match inside prose and typed text ("... then proceed to pay"), which must not ask.
_PAYMENT_BUTTON = re.compile(
    rf"(?:pay|buy|purchase|subscribe|donate|complete order|proceed to pay|pay bill)"
    rf"(?: (?:now|today)|(?: for)? {_AMOUNT}(?: (?:now|today))?| (?:with|by|using)(?: [^ ]+){{1,3}})?"
    rf"|(?:send|transfer) {_AMOUNT}(?: (?:now|today))?"
)
# Labels are page-controlled: a longer one is not a button, and is never handed to the regex.
_MAX_BUTTON_LABEL = 80
# An unquoted button the model names, in three forms: "... <label> button", "button labeled
# <label>", or a click verb straight before the label ("click Subscribe", "tap on Donate to
# finish").
_BUTTON_WORD = re.compile(r" (?:button|link|option|icon)(?!\w)")
# The risk categories' own two forms (KAN-551): no "link" ("click the Send us feedback link" is not sending).
_CONTROL_WORD = re.compile(r" (?:button|option|icon|menu item|menu entry)(?!\w)")
# The end of a list's name (KAN-680). "Delete dropdown button" is still judged: ``_CONTROL_WORD``
# finds the name before "button".
_LIST_WORD = re.compile(r" (?:dropdown|drop-down|combo box)$")
_LINK_NEXT = re.compile(r" link(?!\w)")
_NEGATION_BEFORE = re.compile(r"(?<!\w)(?:don['\u2019]?t|do not|cancel) $")
_BUTTON_CALLED = re.compile(
    r"(?<!\w)(?:button|link|option|icon) (?:(?:that|which) )?(?:is )?"
    r"(?:labell?ed|called|named|marked|saying|says|reading|reads):? "
)
_VERBS = r"(?<!\w)(?:click(?:s|ing)?|press(?:es|ing)?|tap(?:s|ping)?|hit(?:s|ting)?|select(?:s|ing)?)"
_CLICK_VERB = re.compile(_VERBS + r" (?:on )?(?:(?:the|a|an|this|that) )?")
# "Right-click the file and choose Delete" (KAN-687); only the risk categories read these two.
_CHOICE_VERBS = r"(?:" + _VERBS + r"|(?<!\w)(?:choos(?:e|es|ing)|pick(?:s|ing)?))"
_BARE_CLICK_VERB = re.compile(_CHOICE_VERBS + r" (?:on )?(?!(?:the|a|an|this|that) )")
# The four indirect ways to name a risky button (KAN-687), see ``_indirect_category_matches``.
_CHOICE_VERB = re.compile(_CHOICE_VERBS + r" (?:on )?(?:the )?")
_FROM_MENU = re.compile(
    r"([^ ]+(?: [^ ]+){0,3}?) from (?:[^ .,;:!?]+ ){0,4}?(?:(?:sub-?)?menu|dropdown|drop-down|combo box|options)(?!\w)"
)
_CONTROL_THEN_NAME = re.compile(
    _CHOICE_VERB.pattern + r"(?:context )?(?:menu item|menu entry|menu option|option|button) "
)
# Words that say what a button looks like or where it is. Any other word before "button" may be
# its name ("the Compose button to send an email"), and that name is judged instead.
_LOOKS = (
    r"(?:red|green|blue|yellow|orange|purple|pink|black|white|gr[ae]y|dark|light|bright|big|large|small|tiny|round"
    r"|circular|square|rectangular|main|primary|first|second|third|last|top|bottom|left|right|upper|lower|middle"
    r"|cent(?:er|re)|(?:right|left|top|bottom|upper|lower)most|floating|highlighted|colou?red|arrow|paper (?:air)?plane|checkmark|cross|x)"
)
_NAMELESS_CONTROL = re.compile(
    _CHOICE_VERB.pattern + rf"(?:(?:a|an|this|that) )?(?:{_LOOKS}[ -]){{0,4}}(?:button|icon)(?=[ ,])"
)
# What it is for, straight after it or after where it is ("button at the top to send", "button at
# (100, 200), to send").
_PURPOSE = re.compile(
    r"(?: (?:at|in|on|near|under|below|above|beside|next to|to the)(?: [^ .,;:!?]+){1,8}?)?"
    r"(?:(?: at)?(?: position| coordinates)? [(\[]?\d+ ?, ?\d+[)\]]?)?(?<! next)(?<! close),? to (?:[a-z]+ly )?"
)
# A trash can picture that is itself what is clicked. "The file's trash icon" is; a landmark ("the
# pencil icon next to the trash icon") is not, so no place word or second article may come between.
# With no "icon" after it, a trash can may be a product: only words for its looks may come before it
# and no other noun after it. The Recycle Bin is a desktop icon that opens a folder.
_NOT_A_LANDMARK = (
    r"(?!(?:the|an?|to|for|from|of|off|with|without|and|or|then|than|not|next|near|nearest|beside|besides|by|above|below"
    r"|under|over|behind|before|after|between|in|on|at|into|onto|inside|outside|like|recycle) )[^ .,;:!?()]+ "
)
_TRASH_PICTURE = re.compile(
    _CHOICE_VERB.pattern + r"(?:(?:an?|this|that|its|your) )?(?:"
    rf"(?:{_LOOKS}[ -]){{0,4}}['\"\u2018\u201c]?((?:trash|garbage)[ -]?can|waste ?basket)['\"\u2019\u201d]?"
    r"(?=$|[.,;:!?)]| (?:to|and|at|in|on|next|near|beside|for|icon|symbol|button)(?!\w))"
    rf"|(?:{_NOT_A_LANDMARK}){{0,4}}?['\"\u2018\u201c]?"
    r"((?:trash|garbage)(?:[ -]?(?:can|bin))?|waste ?(?:bin|basket)|dustbin|bin)['\"\u2019\u201d]? (?:icon|symbol|button)(?!\w))"
)
# "Do not click the trash icon": the model says what it leaves alone.
_LEFT_ALONE = re.compile(
    r"(?<!\w)(?:don['\u2019]?t|won['\u2019]?t|not|never|avoid|without|instead of|rather than) (?:to )?$"
)
_PURPOSE_REACH = 120
_ARTICLE = re.compile(r"(?<!\w)(?:the|a|an|this|that|your|my) ")
# What may follow a label that a verb introduces, besides punctuation and the end.
_AFTER_LABEL = frozenset({"to", "and", "at", "in", "on", "which", "that", "will", "button", "link", "icon", "option"})
_TRAILING_PUNCTUATION = ".,;:!?)"
# How far before " button" a label is looked for, and how many words one can have after a verb.
_BEFORE_BUTTON = 60
_MAX_VERB_LABEL_WORDS = 9
# A span the model marked up: **x**, *x*, `x`, [x], __x__ or _x_. Judged like a quoted target.
_MARKED = re.compile(
    r"\*\*([^*]{1,80})\*\*|\*([^*]{1,80})\*|`([^`]{1,80})`|\[([^\[\]]{1,80})\]"
    r"|(?<!\w)__([^_]{1,80})__(?!\w)|(?<!\w)_([^_]{1,80})_(?!\w)"
)
_MARKS = str.maketrans("", "", "*`[]")
_UNDERSCORES = re.compile(r"_+")


def _strip_marks(text: str) -> str:
    """``text`` without markdown marks; an underscore inside a word ("snake_case") stays."""

    def edge(run: re.Match[str]) -> str:
        start, end = run.span()
        inside = start > 0 and end < len(text) and text[start - 1].isalnum() and text[end].isalnum()
        return run.group(0) if inside else ""

    return _UNDERSCORES.sub(edge, text.translate(_MARKS))


def match_payment_button(label: str) -> str:
    """The label (lower-cased, whitespace collapsed) when all of it is a payment button, else ""."""
    squeezed = " ".join(label.split()).lower()
    if len(squeezed) > _MAX_BUTTON_LABEL or not _PAYMENT_BUTTON.fullmatch(squeezed):
        return ""
    return squeezed


def _labels_before_button(lowered: str) -> Iterator[str]:
    """Every run of whole words that ends right before a "button": "blue subscribe", "subscribe"."""
    for found in _BUTTON_WORD.finditer(lowered):
        yield from _labels_before(lowered, found.start())


def _labels_before(lowered: str, end: int) -> Iterator[str]:
    """Every run of whole words that ends at ``end``."""
    start = max(0, end - _BEFORE_BUTTON)
    words = lowered[start:end].split(" ")
    if start and lowered[start - 1] != " ":
        words = words[1:]  # a cut word ("unsubscribe" to "subscribe") is not a label
    for first in range(len(words)):
        yield " ".join(words[first:])


def _labels_from(lowered: str, begin: int) -> Iterator[str]:
    """The text at ``begin``, up to each point where a button label could end."""
    # One word past the longest label is kept whole, to see what follows it.
    words = lowered[begin:begin + 2 * _MAX_BUTTON_LABEL].split(" ", _MAX_VERB_LABEL_WORDS + 1)
    for count in range(1, min(len(words), _MAX_VERB_LABEL_WORDS) + 1):
        label = " ".join(words[:count])
        bare = label.rstrip(_TRAILING_PUNCTUATION)
        if bare != label and words[count - 1] != "rs.":  # "Rs. 500" goes on
            yield bare
            break  # punctuation ends the phrase
        following = words[count] if count < len(words) else ""
        if (
            not following
            or following.rstrip(_TRAILING_PUNCTUATION) in _AFTER_LABEL
            or following.startswith(("(", "-", "\u2013", "\u2014"))
        ):
            yield label


def _named_labels(lowered: str) -> Iterator[str]:
    """Every label one squeezed line of the reason may be naming."""
    for quoted in _QUOTED.finditer(lowered):
        yield next(g for g in quoted.groups() if g)
    yield from _labels_before_button(lowered)
    for anchor in (_CLICK_VERB, _BUTTON_CALLED):
        for found in anchor.finditer(lowered):
            yield from _labels_from(lowered, found.end())


def match_reason_payment_button(reason: str) -> str:
    """The payment button the model's stated reason names (quoted or marked up, "... button",
    "button labeled ...", or straight after a click verb), else "".

    Each line is judged on its own, so the next line (the plan's doing-now step) does not run
    on from a label, and the whole text too, so a wrapped sentence still counts."""
    return next(_reason_payment_buttons(reason), "")


def _reason_payment_buttons(reason: str) -> Iterator[str]:
    """Every label of ``match_reason_payment_button``, its pick first."""
    texts = dict.fromkeys(" ".join(part.split()).lower() for part in (reason, *reason.splitlines()))
    marked = (next(g for g in found.groups() if g) for text in texts for found in _MARKED.finditer(text))
    named = chain(marked, chain.from_iterable(_named_labels(_strip_marks(text)) for text in texts))
    return (label for name in named if (label := match_payment_button(name)))


@dataclass
class TrustGate:
    enabled: bool = False
    deny: tuple[str, ...] = ()
    confirm: tuple[str, ...] = ()
    allow_domains: tuple[str, ...] = ()
    # Enabled risk categories (KAN-103); empty = the feature is off.
    categories: tuple[str, ...] = ()
    # Ask before a bare payment button (KAN-662); goes with the built-in confirm list.
    payment_buttons: bool = False

    def describe(self, action: object) -> str:
        """Human-meaningful text for an action: its typed value, URL, and the
        resolved target element name (best-effort; tolerates missing fields)."""
        parts: list[str] = []
        text = getattr(action, "text", None)
        if text:
            parts.append(str(text))
        url = getattr(action, "url", None)
        if url:
            parts.append(str(url))
        key = getattr(action, "key", None)
        if key:
            parts.append(str(key))
        name = _target_name(action)
        if name:
            parts.append(name)
        return " ".join(parts).lower()

    def _mentions(self, keyword: str, text: str, needle: str | None = None) -> bool:
        """``text`` contains the rule ``keyword`` (``needle``: its normalised spelling). A plain
        substring, except for the built-in phrases that match whole words only; an operator's
        own phrase is always a substring."""
        if self.payment_buttons and keyword not in self.deny:  # payment_buttons: the built-in list
            pattern = _WORD_CONFIRM_PATTERNS.get(keyword)
            if pattern is not None:
                return pattern.search(text) is not None
        return (keyword if needle is None else needle) in text

    def _domain_blocked(self, action: object) -> str | None:
        """If a domain allowlist is configured, return the offending host for any
        action whose URL is outside the allowed domains. Fail-closed: an
        unparseable host is treated as not-allowed. Returns None when there is no
        allowlist, the action has no URL, or the host is allowed."""
        if not self.allow_domains:
            return None
        url = getattr(action, "url", None)
        if not url:
            return None
        return self._host_blocked(str(url))

    def _host_blocked(self, url: str) -> str | None:
        host = site_of(url)
        if not host:
            return "(unparseable url)"
        for entry in self.allow_domains:
            domain = canonical_site(entry)
            if domain is not None and site_matches(host, domain):
                return None
        return host

    def _page_allows_secrets(self, current_url: str | None) -> bool:
        """True when an allowlist is set and the page itself is on it (a desktop app has no page)."""
        if not self.allow_domains or not current_url:
            return False
        if parse_web_url(current_url).scheme not in ("http", "https"):
            return False
        return self._host_blocked(current_url) is None

    def typed_text_phrase(self, text: str) -> str | None:
        """The deny phrase (else the confirm phrase) that typed ``text`` contains, or None. Only the
        operator's keywords are judged, never risk categories (typing "send" is not sending), and
        only the phrase is returned, never the text (KAN-270)."""
        if not self.enabled:
            return None
        # Whitespace runs and case do not change what typed text says ("WIRE  all\nfunds").
        squeezed = " ".join(text.split()).casefold()
        for keyword in (*self.deny, *self.confirm):
            if keyword and self._mentions(keyword, squeezed, " ".join(keyword.split()).casefold()):
                return keyword
        return None

    def _page_blocked(self, current_url: str | None) -> str | None:
        """The page's host when the browser already sits outside the allowlist, e.g.
        after the model clicked a link; only web pages are judged (about:blank and
        the like are not a destination)."""
        if not self.allow_domains or not current_url:
            return None
        if parse_web_url(current_url).scheme not in ("http", "https"):
            return None
        return self._host_blocked(current_url)

    def evaluate(
        self,
        action: object,
        current_url: str | None = None,
        *,
        stated_reason: str | None = None,
        click_text: str | None = None,
        intent: str | None = None,
    ) -> TrustResult:
        """``stated_reason`` is the model's own words for the step (KAN-153). Under
        Computer Use a click has coordinates but no element name, so "I'll click
        Place order" is the only text naming what it hits. It can only ask for
        approval: the model's prose never blocks a step on its own.

        ``click_text`` is the text read off the screenshot around the click point
        (KAN-163, ``OPERON_CLICK_TEXT``). It too only asks for approval, never blocks:
        the crop can catch a neighbouring label.

        ``intent`` is the run's task text (KAN-181). When given, an ``http_get`` to a host it
        does not name needs approval; ``None`` (start URL, batch check, reset probe) skips that."""
        if not self.enabled:
            return TrustResult(TrustVerdict.ALLOW)
        description = self.describe(action)
        for keyword in self.deny:
            if keyword in description:
                return TrustResult(TrustVerdict.DENY, "matched deny rule", keyword)
        blocked_host = self._domain_blocked(action)
        if blocked_host is not None:
            return TrustResult(TrustVerdict.DENY, "domain not in allowlist", blocked_host)
        is_tool = getattr(getattr(action, "action_type", None), "value", None) == "tool"
        # A tool call (RFC 0002) doesn't act on the page, so the page's own host doesn't block it.
        # A structure control (KAN-270) does act on the page, like a click.
        acts_on_page = not is_tool or _is_structure_control(action)
        if getattr(action, "url", None) is None and acts_on_page:
            blocked_page = self._page_blocked(current_url)
            if blocked_page is not None:
                return TrustResult(TrustVerdict.DENY, "current page not in allowlist", blocked_page)
        if get_settings().secrets and action_uses_secret(action) and not self._page_allows_secrets(current_url):
            # KAN-103: typing a stored secret always needs a person, in every permission mode,
            # unless the page is on a domain the operator put on OPERON_TRUST_ALLOW_DOMAINS.
            host = site_of(current_url)
            reason = "typing a secret needs approval" + (f" (page: {host})" if host else "")
            return TrustResult(TrustVerdict.CONFIRM, reason, "secret", "account", always=True)
        for keyword in self.confirm:
            if self._mentions(keyword, description):
                return TrustResult(TrustVerdict.CONFIRM, "matched high-risk rule", keyword)
        if self.categories:
            found = self._category_result(action, stated_reason, click_text)
            if found is not None:
                return found
        if self.payment_buttons:
            found = self._payment_button_result(action, stated_reason, click_text)
            if found is not None:
                return found
        if is_tool and getattr(action, "tool", None) == "run_shell":
            # No path or domain rule can judge what a command does: a person approves
            # it (``auto`` mode skips this, deny rules above still block; with
            # ``OPERON_INTENT_CHECK`` on, ``auto`` mode sends it to the intent check).
            return TrustResult(TrustVerdict.CONFIRM, "shell commands need approval", "run_shell")
        if is_tool and intent is not None and getattr(action, "tool", None) == "http_get":
            host = site_of(getattr(action, "url", None)) or ""
            if not host_is_on_task(host, intent, current_url, self.allow_domains):
                return TrustResult(TrustVerdict.CONFIRM, "http_get to a host the task does not name", host or "(unparseable url)")
        if not names_no_target(action):
            return TrustResult(TrustVerdict.ALLOW)
        reason, seen = self._keyword_texts(stated_reason, click_text)
        for keyword in (*self.deny, *self.confirm):
            if seen and self._mentions(keyword, seen):
                return TrustResult(TrustVerdict.CONFIRM, "the screen under the click reads a high-risk action", keyword)
            if reason and self._mentions(keyword, reason):
                return TrustResult(TrustVerdict.CONFIRM, "the model says this step does a high-risk action", keyword)
        return TrustResult(TrustVerdict.ALLOW)

    def _keyword_texts(self, stated_reason: str | None, click_text: str | None) -> tuple[str, str]:
        """The reason and the screen text as the deny and confirm keywords read them."""
        reason = (stated_reason or "").lower()
        if self.payment_buttons and reason:
            reason = f"{reason}\n{_strip_marks(reason)}"  # "_Submit order_"
        return reason, (click_text or "").lower()

    def risk_words(
        self, action: object, *, stated_reason: str | None = None, click_text: str | None = None
    ) -> frozenset[str]:
        """Every risk word the stated reason and the screen text hold for an action that names no
        target, lower-cased with whitespace collapsed: all that ``evaluate`` could report as
        ``matched`` from either text, not only its first (KAN-663). Empty for a named target or
        a disabled gate."""
        if not self.enabled or not names_no_target(action):
            return frozenset()
        found: list[str] = []
        if self.categories and not _key_that_cannot_submit(action):
            found += [phrase for _, phrase in _risk_category_matches(click_text or "", self.categories)]
            found += [phrase for _, phrase in _reason_category_matches(stated_reason or "", self.categories)]
        if self.payment_buttons and not _key_that_cannot_submit(action):
            found.append(match_payment_button(click_text or ""))
            found += _reason_payment_buttons(stated_reason or "")
        texts = [text for text in self._keyword_texts(stated_reason, click_text) if text]
        found += [
            keyword for keyword in (*self.deny, *self.confirm) if any(self._mentions(keyword, text) for text in texts)
        ]
        return frozenset(word for raw in found if (word := " ".join(raw.split()).lower()))

    def _category_result(
        self, action: object, stated_reason: str | None, click_text: str | None = None
    ) -> TrustResult | None:
        """CONFIRM when the clicked element's short label (or, when the action names no
        target, the text read under the click point (KAN-163, KAN-235) and then the model's
        stated intent) names an enabled risk category. Typed text and
        URLs are never judged here: typing "send" into a field is not sending."""
        action_type = getattr(getattr(action, "action_type", None), "value", None)
        if action_type == "tool":
            return self._control_category_result(action)
        if action_type not in _POINTER_ACTIONS:
            return None
        name = _target_name(action)
        if name:
            category, phrase = match_risk_category(name, self.categories)
        else:
            if _key_that_cannot_submit(action):
                return None
            category, phrase = match_risk_category(click_text or "", self.categories) if click_text else ("", "")
            if not category:
                category, phrase = match_reason_category(stated_reason or "", self.categories)
        if not category:
            return None
        return TrustResult(TrustVerdict.CONFIRM, f"matched {category} risk category", phrase, category)

    def _control_category_result(self, action: object) -> TrustResult | None:
        """A structure control (KAN-270) is judged by its label like a pixel click. Only click
        and select ops are judged; typed text never is."""
        for label in _control_labels(action):
            category, phrase = match_risk_category(label, self.categories)
            if category:
                break
        else:
            return None
        return TrustResult(TrustVerdict.CONFIRM, f"matched {category} risk category", phrase, category)


    def _payment_button_result(
        self, action: object, stated_reason: str | None, click_text: str | None
    ) -> TrustResult | None:
        """CONFIRM when what the action presses is, as a whole label, a payment button."""
        action_type = getattr(getattr(action, "action_type", None), "value", None)
        reason = "matched high-risk rule"
        matched = ""
        if action_type == "tool":
            matched = next((found for label in _control_labels(action) if (found := match_payment_button(label))), "")
        elif action_type in _POINTER_ACTIONS:
            name = _target_name(action)
            if name:
                matched = match_payment_button(name)
            elif not _key_that_cannot_submit(action):
                reason = "the screen under the click reads a high-risk action"
                matched = match_payment_button(click_text or "")
                if not matched:
                    reason = "the model says this step does a high-risk action"
                    matched = match_reason_payment_button(stated_reason or "")
        return TrustResult(TrustVerdict.CONFIRM, reason, matched) if matched else None


def _control_labels(action: object) -> tuple[str, ...]:
    """What a structure control click or select presses: its label and, for a select, the
    option it picks. Empty for any other tool call or op, so typed values are never judged."""
    from operon.agent.structure.runner import is_control_action

    if not is_control_action(action):
        return ()
    args = getattr(action, "tool_args", None) or {}
    if args.get("op") not in ("click", "select"):
        return ()
    return str(args.get("name") or ""), str(args.get("option") or "")


def _is_structure_control(action: object) -> bool:
    from operon.agent.structure.runner import is_control_action

    return is_control_action(action)


# Actions that act on whatever is under the pointer or has focus: without a
# resolved target name the gate cannot tell what they press.
_KEY_ACTIONS = frozenset({"press_key", "hotkey"})
_POINTER_ACTIONS = frozenset({"click", "double_click", "triple_click", "right_click", "press_key", "hotkey", "drag"})


def names_no_target(action: object) -> bool:
    """A pointer or key action with no resolved target name: the gate cannot tell what it presses."""
    action_type = getattr(getattr(action, "action_type", None), "value", None)
    if action_type not in _POINTER_ACTIONS:
        return False
    return not _target_name(action)


def _target_name(action: object) -> str:
    """The resolved target element's name, else ""."""
    ctx = getattr(action, "target_context", None)
    original = getattr(ctx, "original_target", None) if ctx is not None else None
    return str(getattr(original, "primary_name", None) or "")


def _key_that_cannot_submit(action: object) -> bool:
    """A key press that does not press Enter, alone or in a combination: it never takes the
    screen's or the reason's word."""
    action_type = getattr(getattr(action, "action_type", None), "value", None)
    return action_type in _KEY_ACTIONS and not presses_enter(str(getattr(action, "key", "") or ""))


def make_trust_gate() -> TrustGate:
    """Build the gate from the environment. On by default; only an explicit
    ``off`` / ``false`` / ``0`` / ``no`` turns it into a pass-through."""
    settings = get_settings()
    return TrustGate(
        enabled=settings.trust_gate,
        deny=settings.trust_deny,
        confirm=settings.trust_confirm or (*_DEFAULT_CONFIRM, *_WORD_CONFIRM),
        allow_domains=settings.trust_allow_domains,
        categories=_enabled_categories(settings.trust_category_list) if settings.trust_categories else (),
        # An operator's own list replaces every built-in rule, this one included.
        payment_buttons=not settings.trust_confirm,
    )


def _enabled_categories(chosen: tuple[str, ...]) -> tuple[str, ...]:
    """The configured categories (unknown names ignored), or all of them when none are named."""
    picked = tuple(name for name in RISK_CATEGORIES if name in chosen)
    return picked or tuple(RISK_CATEGORIES)


# Actions that change nothing on screen or disk: "ask" mode does not pause on them.
_PASSIVE_ACTIONS = frozenset({"wait", "stop", "wait_for_user", "screenshot_region"})


def default_permission_mode() -> PermissionMode:
    """``OPERON_PERMISSION_MODE``, or ``risky`` when it is unset or not a known mode."""
    raw = get_settings().permission_mode
    return PermissionMode(raw) if raw else PermissionMode.RISKY


def resolve_permission_mode(mode: str | PermissionMode | None) -> PermissionMode:
    """A run's mode: its own when set, else the server default."""
    if mode is None or mode == "":
        return default_permission_mode()
    return PermissionMode(mode)


def apply_permission_mode(result: TrustResult, action: object, mode: str | PermissionMode | None) -> TrustResult:
    """Adjust a gate verdict for a run's permission mode. DENY is never relaxed."""
    resolved = resolve_permission_mode(mode)
    if result.verdict is TrustVerdict.DENY:
        return result
    if resolved is PermissionMode.AUTO and result.verdict is TrustVerdict.CONFIRM and not result.always:
        return TrustResult(TrustVerdict.ALLOW, "auto mode skips confirmations", result.matched)
    if resolved is PermissionMode.ASK and result.verdict is TrustVerdict.ALLOW:
        action_type = getattr(action, "action_type", None)
        value = getattr(action_type, "value", action_type)
        if value not in _PASSIVE_ACTIONS:
            return TrustResult(TrustVerdict.CONFIRM, "ask mode approves every action", str(value or "action"))
    return result
