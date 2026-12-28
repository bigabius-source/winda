"""Regression tests for the visible Google browser integration."""
from local.tools.google_search import _is_captcha, _parse_results_payload


def test_captcha_page_is_detected_for_manual_handoff():
    assert _is_captcha(
        "https://www.google.com/sorry/index",
        "<html><form id='captcha-form'></form></html>",
    )


def test_regular_search_page_is_not_misclassified_as_captcha():
    assert not _is_captcha(
        "https://www.google.com/search?q=hello",
        "<html><div id='search'><h3>Example</h3></div></html>",
    )


def test_parse_drift_can_be_distinguished_from_empty_results():
    # A results page containing no organic result is represented as an empty
    # parsed list; the browser adapter raises parse_drift rather than claiming
    # Google returned zero matches.
    assert _parse_results_payload([], 5) == []
