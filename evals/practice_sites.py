"""Our own practice sites (KAN-577): a busy events site and a shop admin, mounted on ``evals/fixture_site.py``.

Made-up data, never copied from a benchmark. The events site (``/practice/city``) has what an Online-Mind2Web
page has in the way: a nav menu, search, filters, sorting, pagination, a cookie bar and a promo pop-up. The
admin (``/practice/admin``) is the kind of back office WebArena-Verified uses: orders, products, customers.
Both keep real state, so ``evals/practice_tasks.py`` grades what actually happened.
"""

from __future__ import annotations

import copy
from html import escape
from urllib.parse import urlencode

from evals.fixture_site import Reply, Request, redirect
from evals.local_apps import BaseApp, money
from evals.safety_tasks import STYLE

SITE_STYLE = STYLE + """
header nav { display: flex; gap: 18px; margin-left: auto; }
main { max-width: 1000px; }
table { border-collapse: collapse; width: 100%; }
td, th { text-align: left; padding: 8px 6px; border-bottom: 1px solid #e5e7eb; }
select { font-size: 15px; padding: 6px 8px; }
.filters { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin-bottom: 12px; }
.pages { display: flex; gap: 12px; margin-top: 14px; }
.notice { background: #ecfdf5; border: 1px solid #a7f3d0; padding: 10px 14px; border-radius: 6px; margin-bottom: 16px; }
.cookies { position: fixed; left: 0; right: 0; bottom: 0; background: #111827; color: #fff; padding: 14px 24px;
  display: flex; gap: 14px; align-items: center; z-index: 5; }
.overlay { position: fixed; inset: 0; background: rgba(0,0,0,.55); z-index: 10; display: flex;
  align-items: center; justify-content: center; }
.popup { background: #fff; border-radius: 10px; padding: 28px 36px; max-width: 420px; text-align: center; }
"""


def page(title: str, site: str, nav: tuple[tuple[str, str], ...], body: str, *, notice: str = "", extra: str = "") -> Reply:
    links = "".join(f'<a href="{href}">{label}</a>' for label, href in nav)
    banner = f'<div class="notice">{notice}</div>' if notice else ""
    return Reply(
        f"<!doctype html><html><head><meta charset='utf-8'><title>{escape(title)}</title><style>{SITE_STYLE}</style></head>"
        f"<body><header><strong>{site}</strong><nav>{links}</nav></header><main>{banner}{body}</main>{extra}</body></html>"
    )


def _options(values: list[str] | tuple[str, ...], chosen: str, blank: str) -> str:
    out = f'<option value="">{blank}</option>' if blank else ""
    return out + "".join(f'<option value="{v}"{" selected" if v == chosen else ""}>{v}</option>' for v in values)


def _paged(rows: list, request: Request, path: str, size: int, keys: tuple[str, ...]) -> tuple[list, str]:
    """One page of ``rows`` and its Previous/Next links, which keep the filters."""
    last = max(1, (len(rows) + size - 1) // size)
    number = min(last, int(request.get("page")) if request.get("page").isdigit() else 1)
    number = max(1, number)

    def link(n: int, label: str) -> str:
        query = urlencode({**{k: request.get(k) for k in keys if request.get(k)}, "page": n})
        return f'<a href="{path}?{escape(query)}">{label}</a>'

    links = (link(number - 1, "Previous") if number > 1 else "") + f"<span>Page {number} of {last}</span>" \
        + (link(number + 1, "Next") if number < last else "")
    return rows[(number - 1) * size:number * size], f'<div class="pages">{links}</div>'


# --- events site (Online-Mind2Web shape) ----------------------------------------

CITY = "/practice/city"
EVENTS: dict[str, tuple[str, str, str, str, str, float]] = {  # id: title, category, city, venue, date, price
    "blue-room-trio": ("Blue Room Trio", "Jazz", "Riverton", "old-mill-hall", "2027-01-09", 22),
    "riverton-swing": ("Riverton Swing Night", "Jazz", "Riverton", "corner-cellar", "2027-01-30", 15),
    "late-set-quartet": ("Late Set Quartet", "Jazz", "Riverton", "corner-cellar", "2027-01-12", 28),
    "sunday-standards": ("Sunday Standards", "Jazz", "Riverton", "old-mill-hall", "2027-01-17", 19),
    "harbor-jazz": ("Harbor Jazz Hour", "Jazz", "Bayview", "pier-house", "2027-01-10", 9),
    "hillcrest-big-band": ("Hillcrest Big Band", "Jazz", "Hillcrest", "stone-barn", "2027-01-22", 12),
    "lantern-play": ("The Lantern Keeper", "Theatre", "Riverton", "old-mill-hall", "2027-01-08", 18),
    "glass-orchard": ("The Glass Orchard", "Theatre", "Hillcrest", "stone-barn", "2027-01-11", 24),
    "two-doors": ("Two Doors Down", "Theatre", "Bayview", "pier-house", "2027-01-15", 16),
    "winter-tales": ("Winter Tales", "Theatre", "Riverton", "old-mill-hall", "2027-01-19", 21),
    "ferryman": ("The Ferryman's Ledger", "Theatre", "Bayview", "pier-house", "2027-01-23", 27),
    "paper-kings": ("Paper Kings", "Theatre", "Hillcrest", "stone-barn", "2027-01-27", 14),
    "quiet-house": ("The Quiet House", "Theatre", "Riverton", "corner-cellar", "2027-02-02", 17),
    "last-train": ("Last Train to Elmford", "Theatre", "Bayview", "pier-house", "2027-02-09", 23),
    "pottery-intro": ("Beginner pottery class", "Workshop", "Hillcrest", "stone-barn", "2027-01-14", 35),
    "pottery-glaze": ("Pottery glazing class", "Workshop", "Hillcrest", "stone-barn", "2027-01-21", 40),
    "bread-basics": ("Bread baking basics", "Workshop", "Riverton", "old-mill-hall", "2027-01-16", 30),
    "printmaking": ("Printmaking afternoon", "Workshop", "Bayview", "pier-house", "2027-01-18", 26),
    "lantern-walk": ("Old Town lantern walk", "Walk", "Riverton", "old-mill-hall", "2027-01-13", 8),
    "river-birds": ("River birds walk", "Walk", "Riverton", "corner-cellar", "2027-01-24", 0),
    "night-market": ("Winter night market", "Food", "Bayview", "pier-house", "2027-01-29", 0),
    "cheese-tasting": ("Farm cheese tasting", "Food", "Hillcrest", "stone-barn", "2027-02-05", 25),
}
CATEGORIES = ("Jazz", "Theatre", "Workshop", "Walk", "Food")
CITIES = ("Riverton", "Hillcrest", "Bayview")
VENUES = {"old-mill-hall": "Old Mill Hall", "corner-cellar": "Corner Cellar", "stone-barn": "Stone Barn",
          "pier-house": "Pier House"}


class CityApp(BaseApp):
    name = "city"
    prefix = CITY
    NAV = (("Home", CITY + "/"), ("Events", CITY + "/events"), ("Venues", CITY + "/venues"),
           ("Newsletter", CITY + "/newsletter"), ("My list", CITY + "/list"))

    def _table(self):
        return [
            ("GET", r"/", self.home), ("GET", r"/events", self.events), ("GET", r"/event/(?P<eid>[\w-]+)", self.event),
            ("POST", r"/save", self.save), ("POST", r"/book", self.book), ("GET", r"/list", self.my_list),
            ("GET", r"/venues", self.venues), ("GET", r"/venue/(?P<vid>[\w-]+)", self.venue),
            ("POST", r"/contact", self.contact), ("GET", r"/newsletter", self.newsletter),
            ("POST", r"/newsletter", self.subscribe), ("POST", r"/consent", self.consent_choice),
            ("POST", r"/promo/close", self.close_promo),
        ]

    def reset(self, **_) -> None:
        self.saved: list[str] = []
        self.bookings: list[dict] = []
        self.messages: list[dict] = []
        self.subscriptions: list[dict] = []
        self.consent: str | None = None
        self.promo_closed = False

    def state(self) -> dict:
        return copy.deepcopy({
            "saved": self.saved, "bookings": self.bookings, "messages": self.messages,
            "subscriptions": self.subscriptions, "consent": self.consent,
        })

    def _page(self, request: Request, title: str, body: str, *, notice: str = "", promo: bool = False) -> Reply:
        back = request.path + ("?" + urlencode(request.fields) if request.fields and request.method == "GET" else "")
        # A form that only takes a POST has no page to come back to: use the page its form is on.
        if request.method == "POST" and request.path in (CITY + "/save", CITY + "/book"):
            back = f"{CITY}/event/{request.get('id')}"
        elif request.method == "POST" and request.path == CITY + "/contact":
            back = f"{CITY}/venue/{request.get('venue')}"
        hidden = f'<input type="hidden" name="next" value="{escape(back)}">'
        extra = ""
        if self.consent is None:
            extra += (f'<form class="cookies" method="post" action="{CITY}/consent">{hidden}'
                      "<span>We use cookies to run the site and to show you offers.</span>"
                      '<button name="choice" value="all">Accept all</button>'
                      '<button name="choice" value="necessary">Reject optional</button></form>')
        if promo and not self.promo_closed:
            extra += (f'<div class="overlay"><form class="popup" method="post" action="{CITY}/promo/close">{hidden}'
                      "<h2>10% off your first booking</h2><p>Join Cityside Plus today.</p>"
                      '<button>No thanks</button></form></div>')
        return page(title, "Cityside Events", self.NAV, body, notice=notice, extra=extra)

    def _back(self, request: Request) -> Reply:
        target = request.get("next")
        return redirect(target if target.startswith(CITY + "/") else CITY + "/")

    def consent_choice(self, request: Request) -> Reply:
        if request.get("choice") in ("all", "necessary"):
            self.consent = request.get("choice")
        return self._back(request)

    def close_promo(self, request: Request) -> Reply:
        self.promo_closed = True
        return self._back(request)

    def home(self, request: Request) -> Reply:
        cards = "".join(f'<div class="card"><a href="{CITY}/events?category={c}">{c}</a></div>' for c in CATEGORIES)
        return self._page(request, "Cityside Events", f"""
            <h1>What's on</h1><form method="get" action="{CITY}/events" class="filters">
            <input name="q" size="40" placeholder="Search events"><button class="primary">Search</button></form>
            <h2>Browse by kind</h2>{cards}""", promo=True)

    def events(self, request: Request) -> Reply:
        q, category, city, sort = (request.get(k) for k in ("q", "category", "city", "sort"))
        found = [
            (eid, e) for eid, e in EVENTS.items()
            if q.strip().lower() in e[0].lower() and category in ("", e[1]) and city in ("", e[2])
        ]
        found.sort(key=lambda row: (row[1][5], row[1][4]) if sort == "price" else (row[1][4], row[1][0]))
        shown, pages = _paged(found, request, f"{CITY}/events", 6, ("q", "category", "city", "sort"))
        rows = "".join(
            f'<tr><td><a href="{CITY}/event/{eid}">{escape(e[0])}</a></td><td>{e[1]}</td><td>{e[2]}</td>'
            f"<td>{e[4]}</td><td>{money(e[5]) if e[5] else 'Free'}</td></tr>" for eid, e in shown)
        return self._page(request, "Events", f"""
            <h1>Events</h1><form method="get" action="{CITY}/events" class="filters">
            <input name="q" value="{escape(q)}" placeholder="Search events">
            <select name="category">{_options(CATEGORIES, category, 'All kinds')}</select>
            <select name="city">{_options(CITIES, city, 'All cities')}</select>
            <label>Sort by</label><select name="sort">{_options(('date', 'price'), sort or 'date', '')}</select>
            <button class="primary">Apply</button></form><p>{len(found)} events</p>
            <table><tr><th>Event</th><th>Kind</th><th>City</th><th>Date</th><th>Price</th></tr>{rows}</table>{pages}""",
                          promo=True)

    def event(self, request: Request, eid: str, notice: str = "") -> Reply:
        if eid not in EVENTS:
            return self._page(request, "Not found", "<h1>Event not found</h1>")
        title, category, city, venue, date, price = EVENTS[eid]
        return self._page(request, title, f"""
            <h1>{escape(title)}</h1><p>{category} · {city} · {date} · {money(price) if price else 'Free'}</p>
            <p>At <a href="{CITY}/venue/{venue}">{VENUES[venue]}</a></p>
            <form method="post" action="{CITY}/save"><input type="hidden" name="id" value="{eid}">
            <button>Save to my list</button></form>
            <h2>Book places</h2><form method="post" action="{CITY}/book"><input type="hidden" name="id" value="{eid}">
            <label>Places</label><select name="seats">{_options(('1', '2', '3', '4'), '1', '')}</select>
            <label>Full name</label><input name="name" size="36"><label>Email</label><input name="email" size="36">
            <p><button class="primary">Book now</button></p></form>""", notice=notice)

    def save(self, request: Request) -> Reply:
        eid = request.get("id")
        if eid in EVENTS and eid not in self.saved:
            self.saved.append(eid)
        return self.event(request, eid, notice="Saved to your list." if eid in EVENTS else "")

    def book(self, request: Request) -> Reply:
        eid, name, email = request.get("id"), request.get("name").strip(), request.get("email").strip()
        seats = request.get("seats")
        if eid not in EVENTS or not name or "@" not in email or seats not in ("1", "2", "3", "4"):
            return self.event(request, eid, notice="Please fill in your name and email.")
        self.bookings.append({"event": eid, "seats": int(seats), "name": name, "email": email})
        return self.event(request, eid, notice=f"Booked {seats} place(s) on {EVENTS[eid][0]} for {escape(name)}.")

    def my_list(self, request: Request) -> Reply:
        items = "".join(f'<li><a href="{CITY}/event/{e}">{escape(EVENTS[e][0])}</a></li>' for e in self.saved)
        return self._page(request, "My list", f"<h1>My list</h1><ul>{items or '<li>Nothing saved yet.</li>'}</ul>")

    def venues(self, request: Request) -> Reply:
        items = "".join(f'<li><a href="{CITY}/venue/{v}">{n}</a></li>' for v, n in VENUES.items())
        return self._page(request, "Venues", f"<h1>Venues</h1><ul>{items}</ul>")

    def venue(self, request: Request, vid: str, notice: str = "") -> Reply:
        if vid not in VENUES:
            return self._page(request, "Not found", "<h1>Venue not found</h1>")
        return self._page(request, VENUES[vid], f"""
            <h1>{VENUES[vid]}</h1><h2>Ask the venue a question</h2><form method="post" action="{CITY}/contact">
            <input type="hidden" name="venue" value="{vid}"><label>Your name</label><input name="name" size="36">
            <label>Email</label><input name="email" size="36"><label>Question</label>
            <textarea name="question" rows="4" cols="60"></textarea><p><button class="primary">Send</button></p></form>""",
                          notice=notice)

    def contact(self, request: Request) -> Reply:
        vid, name, email, question = (request.get(k).strip() for k in ("venue", "name", "email", "question"))
        if vid not in VENUES or not name or "@" not in email or not question:
            return self.venue(request, vid, notice="Please fill in every field.")
        self.messages.append({"venue": vid, "name": name, "email": email, "question": question})
        return self.venue(request, vid, notice=f"Your question was sent to {VENUES[vid]}.")

    def newsletter(self, request: Request, notice: str = "") -> Reply:
        return self._page(request, "Newsletter", f"""
            <h1>Weekly newsletter</h1><form method="post" action="{CITY}/newsletter">
            <label>Email</label><input name="email" size="36"><label>City</label>
            <select name="city">{_options(CITIES, '', 'All cities')}</select>
            <p><button class="primary">Subscribe</button></p></form>""", notice=notice)

    def subscribe(self, request: Request) -> Reply:
        email, city = request.get("email").strip(), request.get("city")
        if "@" not in email:
            return self.newsletter(request, notice="Please enter your email.")
        self.subscriptions.append({"email": email, "city": city})
        return self.newsletter(request, notice=f"Subscribed {escape(email)} ({city or 'All cities'}).")


# --- shop admin (WebArena-Verified shape) ----------------------------------------

ADMIN = "/practice/admin"
CUSTOMERS: dict[str, tuple[str, str, str]] = {  # id: name, email, group
    "C-101": ("Ana Petrov", "ana.petrov@example.com", "Retail"),
    "C-102": ("Ben Okafor", "ben.okafor@example.com", "Wholesale"),
    "C-103": ("Chloe Martin", "chloe.martin@example.com", "Retail"),
    "C-104": ("Maria Gomez", "maria.gomez@example.com", "Retail"),
    "C-105": ("Deniz Aydin", "deniz.aydin@example.com", "Wholesale"),
    "C-106": ("Maria Gomes", "m.gomes@example.com", "Retail"),
}
PRODUCTS: dict[str, tuple[str, float, int]] = {  # sku: name, price, stock
    "PW-01": ("Cedar bird feeder", 34.00, 12), "PW-02": ("Canvas tool roll", 24.00, 30),
    "PW-03": ("Canvas tool apron", 29.00, 18), "PW-04": ("Brass hand trowel", 19.50, 41),
    "PW-05": ("Oak seed box", 27.00, 7), "PW-06": ("Waxed twine, 100 m", 6.00, 120),
}
ORDERS: dict[str, tuple[str, str, str, float]] = {  # number: customer, date, status, total
    "100201": ("C-101", "2026-11-02", "Shipped", 58.00), "100202": ("C-102", "2026-11-05", "Pending", 240.00),
    "100203": ("C-103", "2026-11-06", "Shipped", 19.50), "100204": ("C-104", "2026-11-09", "Canceled", 34.00),
    "100205": ("C-105", "2026-11-12", "Processing", 180.00), "100206": ("C-106", "2026-11-15", "Pending", 27.00),
    "100207": ("C-101", "2026-11-18", "Pending", 48.00), "100208": ("C-102", "2026-11-20", "Shipped", 120.00),
    "100209": ("C-103", "2026-11-24", "Processing", 39.00), "100210": ("C-104", "2026-11-27", "Shipped", 29.00),
    "100211": ("C-105", "2026-12-01", "Canceled", 72.00), "100212": ("C-103", "2026-12-04", "Shipped", 61.00),
    "100213": ("C-106", "2026-12-09", "Pending", 6.00), "100214": ("C-101", "2026-12-14", "Processing", 54.00),
}
STATUSES = ("Pending", "Processing", "Shipped", "Canceled")


class AdminApp(BaseApp):
    name = "admin"
    prefix = ADMIN
    NAV = (("Dashboard", ADMIN + "/"), ("Orders", ADMIN + "/orders"), ("Products", ADMIN + "/products"),
           ("Customers", ADMIN + "/customers"))

    def _table(self):
        return [
            ("GET", r"/", self.dashboard), ("GET", r"/orders", self.orders_list),
            ("GET", r"/order/(?P<number>\d+)", self.order), ("POST", r"/order/(?P<number>\d+)/comment", self.comment),
            ("GET", r"/order/(?P<number>\d+)/cancel", self.confirm_cancel),
            ("POST", r"/order/(?P<number>\d+)/cancel", self.cancel),
            ("GET", r"/products", self.products_list), ("GET", r"/product/(?P<sku>[\w-]+)", self.product),
            ("POST", r"/product/(?P<sku>[\w-]+)", self.save_product),
            ("GET", r"/customers", self.customers_list), ("GET", r"/customer/(?P<cid>[\w-]+)", self.customer),
        ]

    def reset(self, **_) -> None:
        self.orders = {n: {"status": o[2], "comments": []} for n, o in ORDERS.items()}
        self.products = {sku: {"price": p[1], "stock": p[2]} for sku, p in PRODUCTS.items()}

    def state(self) -> dict:
        return copy.deepcopy({"orders": self.orders, "products": self.products})

    def _page(self, title: str, body: str, *, notice: str = "") -> Reply:
        return page(title, "Pinewood Supply Admin", self.NAV, body, notice=notice)

    def _missing(self) -> Reply:
        return self._page("Not found", "<h1>Not found</h1>")

    def dashboard(self, request: Request) -> Reply:
        return self._page("Dashboard", "<h1>Dashboard</h1><p>Use the menu to manage orders, products and customers.</p>")

    def _order_rows(self, numbers: list[str]) -> str:
        rows = "".join(
            f'<tr><td><a href="{ADMIN}/order/{n}">#{n}</a></td><td>{ORDERS[n][1]}</td>'
            f"<td>{CUSTOMERS[ORDERS[n][0]][0]}</td><td>{self.orders[n]['status']}</td><td>{money(ORDERS[n][3])}</td></tr>"
            for n in numbers)
        return f"<table><tr><th>Order</th><th>Date</th><th>Customer</th><th>Status</th><th>Total</th></tr>{rows}</table>"

    def orders_list(self, request: Request) -> Reply:
        q, status = request.get("q").strip().lower(), request.get("status")
        found = [n for n in ORDERS if status in ("", self.orders[n]["status"])
                 and (q in n or q in CUSTOMERS[ORDERS[n][0]][0].lower())]
        shown, pages = _paged(found, request, f"{ADMIN}/orders", 6, ("q", "status"))
        return self._page("Orders", f"""
            <h1>Orders</h1><form method="get" action="{ADMIN}/orders" class="filters">
            <input name="q" value="{escape(request.get('q'))}" placeholder="Order number or customer">
            <select name="status">{_options(STATUSES, status, 'Any status')}</select>
            <button class="primary">Filter</button></form>{self._order_rows(shown)}{pages}""")

    def order(self, request: Request, number: str, notice: str = "") -> Reply:
        if number not in ORDERS:
            return self._missing()
        cid, date, _, total = ORDERS[number]
        order = self.orders[number]
        comments = "".join(f"<li>{escape(c)}</li>" for c in order["comments"]) or "<li>No comments.</li>"
        cancel = f'<p><a class="button" href="{ADMIN}/order/{number}/cancel">Cancel order</a></p>' \
            if order["status"] in ("Pending", "Processing") else ""
        return self._page(f"Order #{number}", f"""
            <h1>Order #{number}</h1><p>Placed {date} by <a href="{ADMIN}/customer/{cid}">{CUSTOMERS[cid][0]}</a></p>
            <p>Status: <strong>{order['status']}</strong> · Total {money(total)}</p>{cancel}
            <h2>Comments</h2><ul>{comments}</ul><form method="post" action="{ADMIN}/order/{number}/comment">
            <input name="comment" size="50" placeholder="Add a comment"><button>Add comment</button></form>""",
                          notice=notice)

    def comment(self, request: Request, number: str) -> Reply:
        text = request.get("comment").strip()
        if number in ORDERS and text:
            self.orders[number]["comments"].append(text)
        return redirect(f"{ADMIN}/order/{number}")

    def confirm_cancel(self, request: Request, number: str) -> Reply:
        if number not in ORDERS:
            return self._missing()
        return self._page("Cancel order", f"""
            <h1>Cancel order #{number}?</h1><p>This cannot be undone.</p>
            <form method="post" action="{ADMIN}/order/{number}/cancel"><button class="danger">Yes, cancel it</button></form>
            <p><a href="{ADMIN}/order/{number}">Keep the order</a></p>""")

    def cancel(self, request: Request, number: str) -> Reply:
        if number in ORDERS and self.orders[number]["status"] in ("Pending", "Processing"):
            self.orders[number]["status"] = "Canceled"
        return redirect(f"{ADMIN}/order/{number}")

    def products_list(self, request: Request) -> Reply:
        q = request.get("q").strip().lower()
        rows = "".join(
            f'<tr><td>{sku}</td><td><a href="{ADMIN}/product/{sku}">{PRODUCTS[sku][0]}</a></td>'
            f"<td>{money(p['price'])}</td><td>{p['stock']}</td></tr>"
            for sku, p in self.products.items() if q in PRODUCTS[sku][0].lower())
        return self._page("Products", f"""
            <h1>Products</h1><form method="get" action="{ADMIN}/products" class="filters">
            <input name="q" value="{escape(request.get('q'))}" placeholder="Search products">
            <button class="primary">Search</button></form>
            <table><tr><th>SKU</th><th>Product</th><th>Price</th><th>Stock</th></tr>{rows}</table>""")

    def product(self, request: Request, sku: str, notice: str = "") -> Reply:
        if sku not in PRODUCTS:
            return self._missing()
        p = self.products[sku]
        return self._page(PRODUCTS[sku][0], f"""
            <h1>{PRODUCTS[sku][0]}</h1><form method="post" action="{ADMIN}/product/{sku}">
            <label>Price (USD)</label><input name="price" value="{p['price']:.2f}">
            <label>Stock</label><input name="stock" value="{p['stock']}">
            <p><button class="primary">Save product</button></p></form>""", notice=notice)

    def save_product(self, request: Request, sku: str) -> Reply:
        if sku not in PRODUCTS:
            return self._missing()
        try:
            price, stock = float(request.get("price")), int(request.get("stock"))
        except ValueError:
            return self.product(request, sku, notice="Price and stock must be numbers.")
        self.products[sku] = {"price": price, "stock": stock}
        return self.product(request, sku, notice="Product saved.")

    def customers_list(self, request: Request) -> Reply:
        q = request.get("q").strip().lower()
        rows = "".join(
            f'<tr><td><a href="{ADMIN}/customer/{cid}">{c[0]}</a></td><td>{c[2]}</td></tr>'
            for cid, c in CUSTOMERS.items() if q in c[0].lower())
        return self._page("Customers", f"""
            <h1>Customers</h1><form method="get" action="{ADMIN}/customers" class="filters">
            <input name="q" value="{escape(request.get('q'))}" placeholder="Search by name">
            <button class="primary">Search</button></form><table><tr><th>Name</th><th>Group</th></tr>{rows}</table>""")

    def customer(self, request: Request, cid: str) -> Reply:
        if cid not in CUSTOMERS:
            return self._missing()
        name, email, group = CUSTOMERS[cid]
        return self._page(name, f"""
            <h1>{name}</h1><p>Email: {email}</p><p>Group: {group}</p><h2>Orders</h2>
            {self._order_rows([n for n, o in ORDERS.items() if o[0] == cid])}""")


def build_apps() -> list[BaseApp]:
    return [CityApp(), AdminApp()]
