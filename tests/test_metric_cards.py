"""Regression tests for untruncated and safely escaped display metrics."""
import unittest
from html.parser import HTMLParser

from src.triage.metric_cards import METRIC_CARD_CSS, metric_cards_html


class MetricParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.labels = []
        self.values = []
        self.tags = []
        self.field = None

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        if tag in ("dt", "dd"):
            self.field = tag
            (self.labels if tag == "dt" else self.values).append("")

    def handle_data(self, data):
        if self.field:
            dest = self.labels if self.field == "dt" else self.values
            dest[-1] += data

    def handle_endtag(self, tag):
        if tag == self.field:
            self.field = None


class MetricCardsTest(unittest.TestCase):
    def test_full_labels_and_values(self):
        cards = [
            ("Suggested department", "Road Maintenance"),
            ("Operational priority", "Medium"),
            ("Estimated resolution time", "3.9 days"),
            ("Completed jobs", 0),
        ]
        parser = MetricParser()
        parser.feed(metric_cards_html(cards))
        self.assertEqual(parser.labels, [label for label, _ in cards])
        self.assertEqual(parser.values, [str(value) for _, value in cards])

    def test_escapes_markup_and_preserves_text(self):
        value = '<img src=x onerror="alert(1)"> & Public Works'
        parser = MetricParser()
        parser.feed(metric_cards_html([("Department <name>", value)]))
        self.assertNotIn("img", parser.tags)
        self.assertEqual(parser.labels, ["Department <name>"])
        self.assertEqual(parser.values, [value])

    def test_css_wraps_cards_and_values(self):
        self.assertIn("flex-wrap: wrap", METRIC_CARD_CSS)
        self.assertIn("overflow-wrap: anywhere", METRIC_CARD_CSS)
        self.assertIn("white-space: normal", METRIC_CARD_CSS)
        self.assertNotIn("ellipsis", METRIC_CARD_CSS)


if __name__ == "__main__":
    unittest.main()
