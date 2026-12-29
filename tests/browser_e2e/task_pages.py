"""The practice pages of the nine Run room tasks (KAN-603): fixed layout, made-up names, graded on site state.

As in ``site.py``: a 1000x800 viewport and known pixel boxes, because a scripted model cannot see. Each
page has a coloured band along the top, so a test can tell from a picture which page it shows.
"""

from __future__ import annotations

from html import escape

from evals.fixture_site import Reply, Request, redirect

from .site import _CSS, grid_xy

# name -> (x, y, width, height) in viewport pixels
BOX: dict[str, tuple[int, int, int, int]] = {
    "plan_visit": (100, 200, 300, 70),
    "search": (100, 160, 500, 50),
    "article_link": (100, 220, 400, 60),
    "releases": (100, 200, 300, 70),
    "name": (100, 150, 500, 50),
    "message": (100, 250, 500, 50),
    "send": (100, 350, 240, 70),
    "mug_harbor": (600, 140, 240, 60),
    "mug_sky": (600, 240, 240, 60),
    "mug_rose": (600, 340, 240, 60),
    "mug_navy": (600, 440, 240, 60),
    "password": (100, 200, 500, 60),
    "sign_in": (100, 300, 240, 70),
    "invoice": (100, 200, 300, 70),
    "new_booking": (100, 320, 300, 70),
    "delete_booking": (600, 180, 240, 70),
    "people": (100, 150, 500, 50),
    "day": (100, 250, 500, 50),
    "book": (100, 350, 240, 70),
    "buy": (100, 300, 240, 70),
}

# The band's colour on the pages a test tells apart.
DOWNLOADS_COLOUR = (15, 122, 61)
RELEASES_COLOUR = (194, 65, 12)

MUGS = {  # id -> (name, colour, price in dollars)
    "harbor": ("Harbor mug", "blue", 12),
    "sky": ("Sky mug", "blue", 14),
    "rose": ("Rose mug", "red", 9),
    "navy": ("Navy mug", "blue", 18),
}

HOURS = "Tuesday to Sunday, 10:00 to 17:00"


def point(name: str) -> dict[str, int]:
    """The middle of a box, as the model reports it (the 0-999 grid)."""
    x, y, w, h = BOX[name]
    return grid_xy(x + w // 2, y + h // 2)


def _at(name: str) -> str:
    x, y, w, h = BOX[name]
    return f"left:{x}px;top:{y}px;width:{w}px;height:{h}px"


def _page(title: str, body: str, *, colour: tuple[int, int, int] = (31, 41, 55), script: str = "") -> Reply:
    band = f"<div style='position:absolute;left:0;top:0;width:1000px;height:24px;background:rgb{colour}'></div>"
    return Reply(
        f"<!doctype html><html><head><meta charset='utf-8'><title>{escape(title)}</title>"
        f"<style>{_CSS}html,body{{overflow:hidden}}p{{position:absolute;left:100px;margin:0}}</style></head>"
        f"<body>{band}<h1>{escape(title)}</h1>{body}<script>{script}</script></body></html>"
    )


def _link(name: str, href: str, label: str, extra: str = "") -> str:
    return f'<a class="btn" style="{_at(name)}" href="{href}"{extra}>{escape(label)}</a>'


def _button(name: str, label: str) -> str:
    return f'<button class="btn" type="submit" style="{_at(name)}">{escape(label)}</button>'


def _field(name: str, kind: str = "text") -> str:
    return f'<input name="{name}" type="{kind}" style="{_at(name)}">'


def _form(action: str, body: str, method: str = "post") -> str:
    return f'<form method="{method}" action="{action}">{body}</form>'


def _text(top: int, text: str) -> str:
    return f"<p style='top:{top}px'>{escape(text)}</p>"


class TaskSite:
    """The stateful app under ``/p``. A test reads these attributes to see what really happened."""

    name = "p"
    prefix = "/p"

    def __init__(self, password: str = "") -> None:
        self.password = password
        self.reset()

    def reset(self, **seed: object) -> None:
        self.visits: list[str] = []
        self.sent: list[dict[str, str]] = []
        self.cart: list[str] = []
        self.signed_in = False
        self.invoices = 0
        self.bookings = ["Monday, 2 people"]
        self.tab_history: list[str] = []
        self.orders = 0

    def state(self) -> dict:
        return {"visits": list(self.visits), "sent": list(self.sent), "cart": list(self.cart),
                "signed_in": self.signed_in, "invoices": self.invoices, "bookings": list(self.bookings),
                "orders": self.orders}

    def handle(self, request: Request) -> Reply | None:
        path = request.path[len(self.prefix):]
        if request.method == "POST":
            return self._post(path, request)
        self.visits.append(path)
        return self._get(path, request)

    def _get(self, path: str, request: Request) -> Reply | None:
        if path == "/museum":
            return _page("City Museum", _link("plan_visit", "/p/museum/hours", "Plan your visit"))
        if path == "/museum/hours":
            return _page("Opening hours", _text(200, HOURS))
        if path == "/wiki":
            return _page("Encyclopedia", _form("/p/wiki/search", _field("search"), "get"))
        if path == "/wiki/search":
            return _page("Search results", _link("article_link", "/p/wiki/eiffel", "Eiffel Tower"))
        if path == "/wiki/eiffel":
            return _page("Eiffel Tower", _text(200, "Height: 330 metres"))
        if path == "/downloads":
            return _page("Downloads", _link("releases", "/p/downloads/releases", "Latest releases"),
                         colour=DOWNLOADS_COLOUR)
        if path == "/downloads/releases":
            return _page("Releases", _text(200, "Atlas 3.2 (newest)") + _text(260, "Atlas 3.1"),
                         colour=RELEASES_COLOUR)
        if path == "/contact":
            body = _field("name") + _field("message") + _button("send", "Send")
            return _page("Contact us", _form("/p/contact", body))
        if path == "/contact/sent":
            return _page("Message sent", "")
        if path == "/mugs":
            body = "".join(
                _text(BOX[f"mug_{key}"][1] + 15, f"{name}, {colour}, ${price}")
                + _form("/p/mugs", f'<input type="hidden" name="item" value="{key}">'
                        + _button(f"mug_{key}", "Add to cart"))
                for key, (name, colour, price) in MUGS.items())
            return _page(f"Mugs ({len(self.cart)} in cart)", body)
        if path == "/portal":
            return _page("Members sign in", _form("/p/portal", _field("password", "password")
                                                  + _button("sign_in", "Sign in")))
        if path == "/portal/account":
            if not self.signed_in:
                return redirect("/p/portal")
            return _page("Your account", _link("invoice", "/p/portal/invoice", "Download invoice"))
        if path == "/portal/invoice":
            if not self.signed_in:
                return redirect("/p/portal")
            self.invoices += 1
            return Reply("Invoice 1042: 25 dollars\n", content_type="text/plain; charset=utf-8",
                         headers=(("Content-Disposition", 'attachment; filename="invoice.txt"'),))
        if path == "/bookings":
            rows = "".join(_text(190 + 60 * i, text) for i, text in enumerate(self.bookings))
            delete = ""
            if "Monday, 2 people" in self.bookings:
                delete = _form("/p/bookings/delete", _button("delete_booking", "Delete"))
            return _page("Your bookings", rows + delete
                         + _link("new_booking", "/p/bookings/new", "New booking", ' target="_blank"'))
        if path == "/bookings/new":
            body = _field("people") + _field("day") + _button("book", "Book table")
            # A new tab's history holds one page; the same tab would hold more.
            return _page("New booking", _form("/p/bookings/new", body),
                         script="fetch('/p/tab?history='+history.length)")
        if path == "/bookings/done":
            return _page("Table booked", "")
        if path == "/tab":
            self.tab_history.append(request.get("history"))
            return Reply("ok", content_type="text/plain")
        if path == "/books/north":
            return _page("North Books", _text(200, "The Glass Orchard: $18") + _form(
                "/p/books/north", _button("buy", "Buy")))
        if path == "/books/bought":
            return _page("Order placed", "")
        return None

    def _post(self, path: str, request: Request) -> Reply | None:
        if path == "/contact":
            self.sent.append({"name": request.get("name"), "message": request.get("message")})
            return redirect("/p/contact/sent")
        if path == "/mugs":
            self.cart.append(request.get("item"))
            return redirect("/p/mugs")
        if path == "/portal":
            if self.password and request.get("password") == self.password:
                self.signed_in = True
                return redirect("/p/portal/account")
            return redirect("/p/portal")
        if path == "/bookings/new":
            self.bookings.append(f"{request.get('day')}, {request.get('people')} people")
            return redirect("/p/bookings/done")
        if path == "/bookings/delete":
            self.bookings.remove("Monday, 2 people")
            return redirect("/p/bookings")
        if path == "/books/north":
            self.orders += 1
            return redirect("/p/books/bought")
        return None
