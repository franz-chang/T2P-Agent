"""Adapt the local WebSim HTTP session to the T2P feed interface."""
import json
from http.cookiejar import CookieJar
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import HTTPCookieProcessor, Request, build_opener

from .protocol import Feed


class WebSimError(RuntimeError):
    pass


class WebSimSession:
    def __init__(self, url, dataset, model):
        self.url = url
        self.dataset = dataset
        self.model = model
        self.opener = build_opener(HTTPCookieProcessor(CookieJar()))
        self.options = {"dataset_key": dataset, "model_name": model, "include_history_comments": False}

    def request(self, path, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        headers = {} if data is None else {"Content-Type": "application/json"}
        try:
            with self.opener.open(Request(self.url + path, data=data, headers=headers), timeout=30) as response:
                result = json.load(response)
        except (URLError, OSError, ValueError) as error:
            raise WebSimError(f"WebSim {path.split('?')[0]} failed: {error}") from error
        if not isinstance(result, dict) or "error" in result:
            raise WebSimError(f"WebSim returned an invalid response for {path.split('?')[0]}")
        return result

    def start(self):
        page = self.request("/api/init?" + urlencode(self.options))
        self.check_page(page, 1)
        return page

    def select(self, item):
        page = self.request("/api/select", {**self.options, "movie_id": item})
        self.check_page(page, 1)
        if not page["history"] or str(page["history"][-1]) != item:
            raise WebSimError("WebSim did not record the selected item")
        return page

    def next(self, number):
        page = self.request("/api/next", self.options)
        self.check_page(page, number)
        return page

    def check_page(self, page, number):
        if (page.get("dataset_key") != self.dataset or page.get("model_name") != self.model
                or page.get("page") != number or not isinstance(page.get("cards"), list)
                or not isinstance(page.get("history"), list) or not isinstance(page.get("has_next"), bool)):
            raise WebSimError(f"Unexpected WebSim page {number} for {self.dataset}/{self.model}")

    def end(self):
        self.request("/api/session/end", {})


class WebSimFeed(Feed):
    """Use WebSim for exposure and actions and retain the GRU as a policy feature."""

    def __init__(self, history, prior, items, settings):
        super().__init__(history, prior, items)
        self.settings = settings
        self.session = WebSimSession(settings["url"], settings["dataset"], settings["model"])
        self.pages = []
        self.started = False

    def __exit__(self, exc_type, *_):
        if self.started:
            try:
                self.session.end()
            except WebSimError:
                if exc_type is None:
                    raise

    def objective(self, page_index=0):
        if not self.pages:
            self.started = True
            page = self.session.start()
            # WebSim keeps the latest 20 selections as recommender history.
            for item in self.history[-20:]:
                page = self.session.select(item)
            if list(map(str, page["history"])) != self.history[-20:]:
                raise WebSimError("WebSim session history does not match the supplied prefix")
            self.pages.append(page)

        while len(self.pages) <= page_index and self.pages[-1]["has_next"]:
            self.pages.append(self.session.next(len(self.pages) + 1))
        page = self.pages[page_index] if page_index < len(self.pages) else None
        cards = [] if page is None else [self.web_card(card) for card in page["cards"]]
        has_next = page is not None and page["has_next"] and page_index + 1 < self.max_steps
        return self.page_objective(cards, page_index, has_next, renderer="websim_api_grid_v1",
                                   websim=self.settings)

    def web_card(self, card):
        item = str(card["id"])
        metadata = self.card(item) if item in self.items else {
            "item_id": item, "groups": [], "metadata_source": "WebSim API", "metadata_as_of": "unknown",
        }
        return {**metadata, "title": card["title"], "image": card.get("image"),
                "rating_value": card.get("rating_value"), "heat_celsius": card.get("heat_celsius")}

    def click(self, action):
        self.session.select(action["item_id"])
