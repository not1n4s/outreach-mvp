from __future__ import annotations

from datetime import datetime, timezone
import socket
import urllib.request

from pydantic import ValidationError
import pytest

from outreach_mvp.research.contract import RetrievedPage
from outreach_mvp.research.extraction import (
    BasicContentExtractor,
    ContentExtractionError,
    ContentExtractor,
    EmptyExtractedContentError,
    ExtractedDocument,
    UnsupportedExtractionContentTypeError,
)


RETRIEVED_AT = datetime(2026, 8, 10, 10, 0, tzinfo=timezone.utc)
EXTRACTED_AT = datetime(2026, 8, 10, 10, 5, tzinfo=timezone.utc)


def page(
    body: str,
    *,
    content_type: str = "text/html",
    requested_url: str = "https://example.test/input",
    final_url: str = "https://example.test/final",
) -> RetrievedPage:
    return RetrievedPage(
        requested_url=requested_url,
        final_url=final_url,
        status_code=200,
        content_type=content_type,
        retrieved_at=RETRIEVED_AT,
        body=body,
        byte_count=len(body.encode("utf-8")),
    )


def unsupported_page(content_type: str) -> RetrievedPage:
    return RetrievedPage.model_construct(
        requested_url="https://example.test/input",
        final_url="https://example.test/final",
        status_code=200,
        content_type=content_type,
        retrieved_at=RETRIEVED_AT,
        body="{}",
        byte_count=2,
    )


def extractor(
    *,
    max_extracted_characters: int = 250_000,
) -> BasicContentExtractor:
    return BasicContentExtractor(
        clock=lambda: EXTRACTED_AT,
        max_extracted_characters=max_extracted_characters,
    )


def test_valid_extracted_document_passes() -> None:
    document = ExtractedDocument(
        source_url="https://example.test/source",
        title="Example",
        text="Useful text.",
        extracted_at=EXTRACTED_AT,
        source_content_type="text/html",
        character_count=12,
    )

    assert document.title == "Example"


def test_invalid_source_url_fails() -> None:
    with pytest.raises(ValidationError):
        ExtractedDocument(
            source_url="ftp://example.test/source",
            title=None,
            text="Useful text.",
            extracted_at=EXTRACTED_AT,
            source_content_type="text/html",
            character_count=12,
        )


def test_naive_extracted_at_fails() -> None:
    with pytest.raises(ValidationError):
        ExtractedDocument(
            source_url="https://example.test/source",
            title=None,
            text="Useful text.",
            extracted_at=datetime(2026, 8, 10, 10, 5),
            source_content_type="text/html",
            character_count=12,
        )


def test_character_count_mismatch_fails() -> None:
    with pytest.raises(ValidationError):
        ExtractedDocument(
            source_url="https://example.test/source",
            title=None,
            text="Useful text.",
            extracted_at=EXTRACTED_AT,
            source_content_type="text/html",
            character_count=11,
        )


def test_blank_text_fails() -> None:
    with pytest.raises(ValidationError):
        ExtractedDocument(
            source_url="https://example.test/source",
            title=None,
            text=" \n\t ",
            extracted_at=EXTRACTED_AT,
            source_content_type="text/html",
            character_count=0,
        )


def test_unknown_fields_fail() -> None:
    with pytest.raises(ValidationError):
        ExtractedDocument(
            source_url="https://example.test/source",
            title=None,
            text="Useful text.",
            extracted_at=EXTRACTED_AT,
            source_content_type="text/html",
            character_count=12,
            confidence="not allowed",
        )


def test_blank_title_normalizes_to_none() -> None:
    document = ExtractedDocument(
        source_url="https://example.test/source",
        title=" \n ",
        text="Useful text.",
        extracted_at=EXTRACTED_AT,
        source_content_type="text/html",
        character_count=12,
    )

    assert document.title is None


def test_content_extractor_protocol_shape() -> None:
    content_extractor: ContentExtractor = extractor()

    assert callable(content_extractor.extract)


def test_error_hierarchy_uses_base_error() -> None:
    assert issubclass(EmptyExtractedContentError, ContentExtractionError)
    assert issubclass(UnsupportedExtractionContentTypeError, ContentExtractionError)


def test_plain_text_extraction_works() -> None:
    document = extractor().extract(
        page("Alpha research text.", content_type="text/plain")
    )

    assert document.text == "Alpha research text."
    assert document.title is None
    assert document.source_content_type == "text/plain"


def test_plain_text_whitespace_normalization_works() -> None:
    document = extractor().extract(
        page("  Alpha\t\tBeta\r\n\r\n\r\nGamma  ", content_type="text/plain")
    )

    assert document.text == "Alpha Beta\n\nGamma"


def test_empty_plain_text_fails() -> None:
    with pytest.raises(EmptyExtractedContentError):
        extractor().extract(page(" \n\t ", content_type="text/plain"))


def test_plain_text_title_is_null() -> None:
    assert extractor().extract(page("Text", content_type="text/plain")).title is None


def test_no_redirect_source_url_uses_final_url_normally() -> None:
    document = extractor().extract(
        page(
            "No redirect",
            content_type="text/plain",
            requested_url="https://example.test/page",
            final_url="https://example.test/page",
        )
    )

    assert str(document.source_url) == "https://example.test/page"


def test_redirect_source_url_uses_final_url_not_requested_url() -> None:
    document = extractor().extract(
        page(
            "Redirected",
            content_type="text/plain",
            requested_url="http://example.test/start",
            final_url="https://example.test/final",
        )
    )

    assert str(document.source_url) == "https://example.test/final"


def test_extracted_source_url_remains_validated_http_url() -> None:
    with pytest.raises(ValidationError):
        ExtractedDocument(
            source_url="file:///tmp/page.html",
            title=None,
            text="Useful text.",
            extracted_at=EXTRACTED_AT,
            source_content_type="text/plain",
            character_count=12,
        )


def test_normal_html_text_extraction_works() -> None:
    document = extractor().extract(
        page("<html><body><main><p>Useful HTML text.</p></main></body></html>")
    )

    assert document.text == "Useful HTML text."


def test_title_extraction_works() -> None:
    document = extractor().extract(
        page("<html><head><title>ACME Research</title></head><body>Body</body></html>")
    )

    assert document.title == "ACME Research"


def test_html_entities_decode() -> None:
    document = extractor().extract(
        page("<html><head><title>ACME &amp; Sons</title></head><body>A &amp; B</body></html>")
    )

    assert document.title == "ACME & Sons"
    assert document.text == "A & B"


def test_first_meaningful_title_is_used() -> None:
    document = extractor().extract(
        page(
            "<html><head><title> </title><title> First </title>"
            "<title>Second</title></head><body>Body</body></html>"
        )
    )

    assert document.title == "First"


def test_missing_title_returns_null() -> None:
    document = extractor().extract(page("<html><body>Body</body></html>"))

    assert document.title is None


def test_empty_title_returns_null() -> None:
    document = extractor().extract(
        page("<html><head><title> \n </title></head><body>Body</body></html>")
    )

    assert document.title is None


def test_script_text_excluded() -> None:
    document = extractor().extract(page("<body>Visible<script>hidden()</script></body>"))

    assert document.text == "Visible"
    assert "hidden" not in document.text


def test_style_text_excluded() -> None:
    document = extractor().extract(page("<body>Visible<style>.x{}</style></body>"))

    assert document.text == "Visible"
    assert ".x" not in document.text


def test_noscript_text_excluded() -> None:
    document = extractor().extract(page("<body>Visible<noscript>No JS</noscript></body>"))

    assert document.text == "Visible"
    assert "No JS" not in document.text


def test_template_text_excluded() -> None:
    document = extractor().extract(
        page("<body>Visible<template>Hidden template</template></body>")
    )

    assert document.text == "Visible"
    assert "Hidden template" not in document.text


def test_svg_text_excluded() -> None:
    document = extractor().extract(page("<body>Visible<svg><text>Logo</text></svg></body>"))

    assert document.text == "Visible"
    assert "Logo" not in document.text


def test_comments_excluded() -> None:
    document = extractor().extract(page("<body>Visible<!-- secret comment --></body>"))

    assert document.text == "Visible"
    assert "secret comment" not in document.text


def test_paragraphs_remain_separated() -> None:
    document = extractor().extract(page("<body><p>First</p><p>Second</p></body>"))

    assert document.text == "First\n\nSecond"


def test_headings_remain_separated() -> None:
    document = extractor().extract(page("<body><h1>Heading</h1><p>Body</p></body>"))

    assert document.text == "Heading\n\nBody"


def test_list_items_remain_readable() -> None:
    document = extractor().extract(page("<body><ul><li>One</li><li>Two</li></ul></body>"))

    assert "One" in document.text
    assert "Two" in document.text
    assert "One\n\nTwo" in document.text


def test_br_creates_separation() -> None:
    document = extractor().extract(page("<body>Line one<br>Line two</body>"))

    assert document.text == "Line one\nLine two"


def test_table_text_remains_readable() -> None:
    document = extractor().extract(
        page("<body><table><tr><th>Name</th><th>City</th></tr><tr><td>ACME</td><td>Columbus</td></tr></table></body>")
    )

    assert "Name City" in document.text
    assert "ACME Columbus" in document.text


def test_nested_block_content_does_not_concatenate_badly() -> None:
    document = extractor().extract(
        page("<body><section><div>About</div><div>Services</div><p>Welcome</p></section></body>")
    )

    assert "AboutServices" not in document.text
    assert "ServicesWelcome" not in document.text


def test_body_content_is_preferred_when_body_exists() -> None:
    document = extractor().extract(
        page("<html><p>Outside body</p><body><p>Inside body</p></body></html>")
    )

    assert document.text == "Inside body"


def test_title_and_head_text_do_not_leak_into_visible_body_text() -> None:
    document = extractor().extract(
        page(
            "<html><head><title>Title</title><meta name='x' content='meta'>"
            "Head text</head><body>Body text</body></html>"
        )
    )

    assert document.title == "Title"
    assert document.text == "Body text"
    assert "Head text" not in document.text
    assert "Title" not in document.text


def test_title_does_not_leak_into_text() -> None:
    document = extractor().extract(
        page("<html><head><title>ACME HVAC</title></head><body>Visible company content</body></html>")
    )

    assert document.title == "ACME HVAC"
    assert document.text == "Visible company content"
    assert "ACME HVAC" not in document.text


def test_arbitrary_head_text_does_not_leak_into_text() -> None:
    document = extractor().extract(
        page("<html><head><title>ACME HVAC</title>INTERNAL HEAD TEXT</head><body>Visible company content</body></html>")
    )

    assert "Visible company content" in document.text
    assert "INTERNAL HEAD TEXT" not in document.text


def test_no_body_document_excludes_head_text_and_preserves_visible_content() -> None:
    document = extractor().extract(
        page(
            "<html><head><title>ACME HVAC</title>INTERNAL HEAD TEXT</head>"
            "<main><h1>Visible company content</h1></main></html>"
        )
    )

    assert document.title == "ACME HVAC"
    assert document.text == "Visible company content"
    assert "ACME HVAC" not in document.text
    assert "INTERNAL HEAD TEXT" not in document.text


def test_malformed_no_body_document_excludes_head_text_and_keeps_visible_content() -> None:
    document = extractor().extract(
        page(
            "<html><head><title>ACME HVAC</title>INTERNAL HEAD TEXT</head>"
            "<section><p>Visible company content"
        )
    )

    assert document.title == "ACME HVAC"
    assert "Visible company content" in document.text
    assert "ACME HVAC" not in document.text
    assert "INTERNAL HEAD TEXT" not in document.text


def test_imperfect_html_still_extracts_text() -> None:
    document = extractor().extract(page("<html><body><p>First<p>Second</body>"))

    assert "First" in document.text
    assert "Second" in document.text


def test_malformed_html_with_useful_content_passes() -> None:
    document = extractor().extract(page("<body><main><h1>Useful<title>Bad"))

    assert "Useful" in document.text


def test_effectively_empty_html_fails() -> None:
    with pytest.raises(EmptyExtractedContentError):
        extractor().extract(page("<html><head><title>Only title</title></head><body> </body></html>"))


def test_text_html_content_type_accepted() -> None:
    assert extractor().extract(page("<body>HTML</body>", content_type="text/html")).text == "HTML"


def test_text_plain_content_type_accepted() -> None:
    assert extractor().extract(page("Plain", content_type="text/plain")).text == "Plain"


def test_application_xhtml_xml_content_type_accepted() -> None:
    document = extractor().extract(
        page("<html><body>XHTML</body></html>", content_type="application/xhtml+xml")
    )

    assert document.text == "XHTML"
    assert document.source_content_type == "application/xhtml+xml"


def test_content_type_charset_parameter_is_handled() -> None:
    document = extractor().extract(
        page("<body>HTML</body>", content_type="text/html; charset=utf-8")
    )

    assert document.source_content_type == "text/html"


def test_unsupported_type_fails_explicitly() -> None:
    with pytest.raises(UnsupportedExtractionContentTypeError):
        extractor().extract(unsupported_page("application/json"))


def test_content_below_limit_unchanged() -> None:
    document = extractor(max_extracted_characters=10).extract(
        page("abcdefghi", content_type="text/plain")
    )

    assert document.text == "abcdefghi"
    assert document.character_count == 9


def test_content_exactly_at_limit_passes() -> None:
    document = extractor(max_extracted_characters=5).extract(
        page("abcde", content_type="text/plain")
    )

    assert document.text == "abcde"
    assert document.character_count == 5


def test_content_above_limit_truncates() -> None:
    document = extractor(max_extracted_characters=5).extract(
        page("abcdef", content_type="text/plain")
    )

    assert document.text == "abcde"


def test_character_count_reflects_truncated_text() -> None:
    document = extractor(max_extracted_characters=5).extract(
        page("abcdef", content_type="text/plain")
    )

    assert document.character_count == len(document.text) == 5


def test_truncation_never_returns_blank_text_as_valid() -> None:
    document = extractor(max_extracted_characters=1).extract(
        page(" a longer document", content_type="text/plain")
    )

    assert document.text == "a"
    assert document.character_count == 1


def test_title_is_not_counted_in_character_count() -> None:
    document = extractor(max_extracted_characters=4).extract(
        page("<html><head><title>Long Title</title></head><body>Body text</body></html>")
    )

    assert document.title == "Long Title"
    assert document.text == "Body"
    assert document.character_count == len("Body")


def test_injected_clock_honored() -> None:
    document = extractor().extract(page("Clock", content_type="text/plain"))

    assert document.extracted_at == EXTRACTED_AT


def test_identical_input_and_time_produce_identical_output() -> None:
    input_page = page(
        "<html><head><title>Same</title></head><body><p>Same text</p></body></html>"
    )

    first = extractor().extract(input_page)
    second = extractor().extract(input_page)

    assert first == second


def test_script_content_is_not_executed() -> None:
    document = extractor().extract(
        page("<body>Safe<script>window.__executed = true; throw new Error()</script></body>")
    )

    assert document.text == "Safe"


def test_extraction_performs_no_network_call(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def blocked_socket(*args: object, **kwargs: object) -> socket.socket:
        nonlocal calls
        calls += 1
        raise AssertionError("network call attempted")

    monkeypatch.setattr(socket, "create_connection", blocked_socket)
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_, **__: blocked_socket())

    document = extractor().extract(page("<body>No network</body>"))

    assert document.text == "No network"
    assert calls == 0


def test_link_href_values_are_not_fetched(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def blocked_urlopen(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        raise AssertionError("href fetched")

    monkeypatch.setattr(urllib.request, "urlopen", blocked_urlopen)

    document = extractor().extract(
        page("<body><a href='https://remote.example/path'>Visible link</a></body>")
    )

    assert document.text == "Visible link"
    assert "remote.example" not in document.text
    assert calls == 0


def test_image_sources_are_not_fetched(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def blocked_urlopen(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        raise AssertionError("image fetched")

    monkeypatch.setattr(urllib.request, "urlopen", blocked_urlopen)

    document = extractor().extract(
        page("<body>Logo<img src='https://remote.example/logo.png' alt='Logo'></body>")
    )

    assert document.text == "Logo"
    assert "remote.example" not in document.text
    assert calls == 0


def test_extractor_does_not_create_evidence_fields() -> None:
    document = extractor().extract(page("Research material", content_type="text/plain"))

    assert set(ExtractedDocument.model_fields) == {
        "source_url",
        "title",
        "text",
        "extracted_at",
        "source_content_type",
        "character_count",
    }
