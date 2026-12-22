import sys

from lfx.custom.custom_component.component import Component
from lfx.io import IntInput, MessageTextInput, Output, StrInput
from lfx.schema.message import Message


class ArticleScraper(Component):
    display_name = "Article Scraper (Python)"
    description = "Fetches an article (live URL, or the offline cached copy) and extracts clean text with BeautifulSoup."
    icon = "globe"
    name = "ArticleScraper"

    inputs = [
        MessageTextInput(name="source", display_name="URL or saved article id",
                         info="e.g. autoencoder, large_language_model, or https://en.wikipedia.org/wiki/Autoencoder"),
        IntInput(name="max_words", display_name="Max words", value=1800),
        StrInput(name="project_dir", display_name="Project folder", value=r"D:\GEN AI FINAL TERM LAB PRACTICAL",
                 advanced=True),
    ]
    outputs = [Output(display_name="Article text", name="article", method="scrape")]

    def scrape(self) -> Message:
        app_dir = self.project_dir.rstrip("\/") + r"\app"
        if app_dir not in sys.path:
            sys.path.insert(0, app_dir)
        from common import scraper

        src = (self.source or "").strip().strip('"')
        html, where = scraper.fetch_html(src)
        art = scraper.parse(html)
        text = " ".join(art["text"].split()[: self.max_words])
        self.status = f"{art['title']} | {art['words']} words | {where}"
        return Message(text=f"TITLE: {art['title']}\nSOURCE: {where}\n\n{text}")
