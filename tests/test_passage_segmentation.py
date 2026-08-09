from __future__ import annotations

from datetime import datetime, timezone
import socket
import urllib.request

from pydantic import ValidationError
import pytest

from outreach_mvp.research.extraction import ExtractedDocument
from outreach_mvp.research.passages import (
    BasicPassageSegmenter,
    InvalidPassageConfigurationError,
    PassageSegmentationError,
    PassageSegmenter,
    ResearchPassage,
)


EXTRACTED_AT = datetime(2026, 8, 10, 10, 5, tzinfo=timezone.utc)


def document(
    text: str,
    *,
    source_url: str = "https://example.test/source",
    title: str | None = "Source Title",
    content_type: str = "text/html",
) -> ExtractedDocument:
    normalized_text = text.strip()
    return ExtractedDocument(
        source_url=source_url,
        title=title,
        text=normalized_text,
        extracted_at=EXTRACTED_AT,
        source_content_type=content_type,
        character_count=len(normalized_text),
    )


def segmenter(
    *,
    target_chars: int = 40,
    max_chars: int = 60,
    overlap_chars: int = 0,
) -> BasicPassageSegmenter:
    return BasicPassageSegmenter(
        target_chars=target_chars,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )


def assert_exact_spans(doc: ExtractedDocument, passages: list[ResearchPassage]) -> None:
    for passage in passages:
        assert doc.text[passage.start_char : passage.end_char] == passage.text


def assert_full_coverage_and_progress(
    doc: ExtractedDocument,
    passages: list[ResearchPassage],
    *,
    max_chars: int | None = None,
) -> None:
    assert passages
    assert passages[0].start_char == 0
    assert passages[-1].end_char == len(doc.text)
    assert [passage.ordinal for passage in passages] == list(range(1, len(passages) + 1))
    assert_exact_spans(doc, passages)
    for previous, current in zip(passages, passages[1:]):
        assert current.end_char > previous.end_char
        assert current.start_char <= previous.end_char
    if max_chars is not None:
        assert all(len(passage.text) <= max_chars for passage in passages)


def actual_overlaps(passages: list[ResearchPassage]) -> list[int]:
    return [
        max(0, previous.end_char - current.start_char)
        for previous, current in zip(passages, passages[1:])
    ]


def test_valid_research_passage_passes() -> None:
    passage = ResearchPassage(
        passage_id="passage_abc123",
        source_url="https://example.test/source",
        source_title="Example",
        text="Useful source text.",
        ordinal=1,
        start_char=0,
        end_char=19,
        source_content_type="text/html",
        source_character_count=19,
    )

    assert passage.ordinal == 1


def test_matching_text_length_and_offsets_pass() -> None:
    passage = ResearchPassage(
        passage_id="passage_abc123",
        source_url="https://example.test/source",
        source_title=None,
        text="abc",
        ordinal=1,
        start_char=10,
        end_char=13,
        source_content_type="text/html",
        source_character_count=20,
    )

    assert len(passage.text) == passage.end_char - passage.start_char


def test_text_shorter_than_offset_span_fails() -> None:
    with pytest.raises(ValidationError):
        ResearchPassage(
            passage_id="passage_abc123",
            source_url="https://example.test/source",
            source_title=None,
            text="abc",
            ordinal=1,
            start_char=10,
            end_char=20,
            source_content_type="text/html",
            source_character_count=30,
        )


def test_text_longer_than_offset_span_fails() -> None:
    with pytest.raises(ValidationError):
        ResearchPassage(
            passage_id="passage_abc123",
            source_url="https://example.test/source",
            source_title=None,
            text="abcdef",
            ordinal=1,
            start_char=10,
            end_char=13,
            source_content_type="text/html",
            source_character_count=30,
        )


def test_end_char_greater_than_source_character_count_fails() -> None:
    with pytest.raises(ValidationError):
        ResearchPassage(
            passage_id="passage_abc123",
            source_url="https://example.test/source",
            source_title=None,
            text="abcdefghij",
            ordinal=1,
            start_char=10,
            end_char=20,
            source_content_type="text/html",
            source_character_count=15,
        )


def test_end_char_equal_to_source_character_count_passes() -> None:
    passage = ResearchPassage(
        passage_id="passage_abc123",
        source_url="https://example.test/source",
        source_title=None,
        text="abcdefghij",
        ordinal=1,
        start_char=10,
        end_char=20,
        source_content_type="text/html",
        source_character_count=20,
    )

    assert passage.end_char == passage.source_character_count


def test_blank_passage_id_fails() -> None:
    with pytest.raises(ValidationError):
        ResearchPassage(
            passage_id=" ",
            source_url="https://example.test/source",
            source_title=None,
            text="Useful source text.",
            ordinal=1,
            start_char=0,
            end_char=19,
            source_content_type="text/html",
            source_character_count=19,
        )


def test_invalid_source_url_fails() -> None:
    with pytest.raises(ValidationError):
        ResearchPassage(
            passage_id="passage_abc123",
            source_url="ftp://example.test/source",
            source_title=None,
            text="Useful source text.",
            ordinal=1,
            start_char=0,
            end_char=19,
            source_content_type="text/html",
            source_character_count=19,
        )


def test_blank_text_fails() -> None:
    with pytest.raises(ValidationError):
        ResearchPassage(
            passage_id="passage_abc123",
            source_url="https://example.test/source",
            source_title=None,
            text=" \n ",
            ordinal=1,
            start_char=0,
            end_char=3,
            source_content_type="text/html",
            source_character_count=3,
        )


def test_ordinal_below_one_fails() -> None:
    with pytest.raises(ValidationError):
        ResearchPassage(
            passage_id="passage_abc123",
            source_url="https://example.test/source",
            source_title=None,
            text="Text",
            ordinal=0,
            start_char=0,
            end_char=4,
            source_content_type="text/html",
            source_character_count=4,
        )


def test_negative_start_char_fails() -> None:
    with pytest.raises(ValidationError):
        ResearchPassage(
            passage_id="passage_abc123",
            source_url="https://example.test/source",
            source_title=None,
            text="Text",
            ordinal=1,
            start_char=-1,
            end_char=4,
            source_content_type="text/html",
            source_character_count=4,
        )


def test_end_char_equal_to_start_char_fails() -> None:
    with pytest.raises(ValidationError):
        ResearchPassage(
            passage_id="passage_abc123",
            source_url="https://example.test/source",
            source_title=None,
            text="Text",
            ordinal=1,
            start_char=4,
            end_char=4,
            source_content_type="text/html",
            source_character_count=4,
        )


def test_end_char_below_start_char_fails() -> None:
    with pytest.raises(ValidationError):
        ResearchPassage(
            passage_id="passage_abc123",
            source_url="https://example.test/source",
            source_title=None,
            text="Text",
            ordinal=1,
            start_char=5,
            end_char=4,
            source_content_type="text/html",
            source_character_count=4,
        )


def test_negative_source_character_count_fails() -> None:
    with pytest.raises(ValidationError):
        ResearchPassage(
            passage_id="passage_abc123",
            source_url="https://example.test/source",
            source_title=None,
            text="Text",
            ordinal=1,
            start_char=0,
            end_char=4,
            source_content_type="text/html",
            source_character_count=-1,
        )


def test_unknown_fields_fail() -> None:
    with pytest.raises(ValidationError):
        ResearchPassage(
            passage_id="passage_abc123",
            source_url="https://example.test/source",
            source_title=None,
            text="Text",
            ordinal=1,
            start_char=0,
            end_char=4,
            source_content_type="text/html",
            source_character_count=4,
            confidence=1.0,
        )


def test_passage_model_does_not_strip_legitimate_source_text() -> None:
    source_text = " Leading source span\n\nwith preserved spacing  "
    passage = ResearchPassage(
        passage_id="passage_abc123",
        source_url="https://example.test/source",
        source_title=None,
        text=source_text,
        ordinal=1,
        start_char=5,
        end_char=5 + len(source_text),
        source_content_type="text/html",
        source_character_count=100,
    )

    assert passage.text == source_text


def test_passage_model_preserves_internal_repeated_newlines() -> None:
    source_text = "First line\n\n\nSecond line"
    passage = ResearchPassage(
        passage_id="passage_abc123",
        source_url="https://example.test/source",
        source_title=None,
        text=source_text,
        ordinal=1,
        start_char=0,
        end_char=len(source_text),
        source_content_type="text/html",
        source_character_count=len(source_text),
    )

    assert passage.text == source_text


def test_passage_segmenter_protocol_shape() -> None:
    passage_segmenter: PassageSegmenter = BasicPassageSegmenter()

    assert callable(passage_segmenter.segment)


def test_segmentation_error_hierarchy() -> None:
    assert issubclass(InvalidPassageConfigurationError, PassageSegmentationError)


def test_default_configuration_valid() -> None:
    default = BasicPassageSegmenter()

    assert default.target_chars == 2500
    assert default.max_chars == 3500
    assert default.overlap_chars == 250


def test_target_chars_below_or_equal_zero_fails() -> None:
    with pytest.raises(InvalidPassageConfigurationError):
        BasicPassageSegmenter(target_chars=0)


def test_max_chars_below_target_chars_fails() -> None:
    with pytest.raises(InvalidPassageConfigurationError):
        BasicPassageSegmenter(target_chars=100, max_chars=99)


def test_negative_overlap_fails() -> None:
    with pytest.raises(InvalidPassageConfigurationError):
        BasicPassageSegmenter(overlap_chars=-1)


def test_overlap_greater_than_or_equal_to_target_fails() -> None:
    with pytest.raises(InvalidPassageConfigurationError):
        BasicPassageSegmenter(target_chars=100, max_chars=100, overlap_chars=100)


def test_short_document_creates_one_passage() -> None:
    passages = segmenter().segment(document("Short document."))

    assert len(passages) == 1


def test_complete_short_document_text_preserved() -> None:
    doc = document("Short document.")
    passage = segmenter().segment(doc)[0]

    assert passage.text == doc.text


def test_short_document_offsets_span_exact_document_text() -> None:
    doc = document("Short document.")
    passage = segmenter().segment(doc)[0]

    assert passage.start_char == 0
    assert passage.end_char == len(doc.text)
    assert doc.text[passage.start_char : passage.end_char] == passage.text


def test_short_document_ordinal_is_one() -> None:
    assert segmenter().segment(document("Short document."))[0].ordinal == 1


def test_multi_paragraph_document_segments() -> None:
    doc = document("Alpha paragraph has detail.\n\nBeta paragraph has more detail.\n\nGamma paragraph closes.")
    passages = segmenter(target_chars=25, max_chars=45).segment(doc)

    assert len(passages) > 1
    assert_full_coverage_and_progress(doc, passages, max_chars=45)


def test_prefers_paragraph_boundaries() -> None:
    doc = document("Alpha paragraph has detail.\n\nBeta paragraph has more detail.\n\nGamma paragraph closes.")
    passage = segmenter(target_chars=25, max_chars=45).segment(doc)[0]

    assert passage.text == "Alpha paragraph has detail."


def test_passages_remain_below_or_equal_to_max_chars() -> None:
    doc = document(("Alpha beta gamma delta epsilon zeta eta theta iota kappa. " * 6).strip())
    passages = segmenter(target_chars=45, max_chars=70).segment(doc)

    assert all(len(passage.text) <= 70 for passage in passages)


def test_ordinals_are_contiguous() -> None:
    doc = document(("Sentence one. Sentence two. Sentence three. " * 5).strip())
    passages = segmenter(target_chars=35, max_chars=55).segment(doc)

    assert [passage.ordinal for passage in passages] == list(range(1, len(passages) + 1))


def test_source_metadata_copied() -> None:
    doc = document(
        "Source metadata survives segmentation. " * 3,
        source_url="https://example.test/research/page",
        title="Research Title",
        content_type="text/plain",
    )
    passage = segmenter(target_chars=40, max_chars=60).segment(doc)[0]

    assert passage.source_url == doc.source_url
    assert passage.source_title == "Research Title"
    assert passage.source_content_type == "text/plain"
    assert passage.source_character_count == doc.character_count


def test_no_trailing_text_lost() -> None:
    doc = document(("Common content. " * 8) + "TRAILING TAIL")
    passages = segmenter(target_chars=35, max_chars=50).segment(doc)

    assert "TRAILING TAIL" in passages[-1].text


def test_all_passages_are_exact_source_substrings() -> None:
    doc = document(("Exact source substring. " * 8).strip())
    passages = segmenter(target_chars=35, max_chars=55).segment(doc)

    assert_exact_spans(doc, passages)


def test_oversized_paragraph_splits() -> None:
    doc = document(("A long sentence with many words for deterministic splitting. " * 5).strip())
    passages = segmenter(target_chars=60, max_chars=90).segment(doc)

    assert len(passages) > 1


def test_sentence_boundary_preferred_for_long_paragraph() -> None:
    doc = document("First sentence has enough words to approach the target. Second sentence continues with more content.")
    passage = segmenter(target_chars=45, max_chars=80).segment(doc)[0]

    assert passage.text.endswith(".")


def test_whitespace_boundary_used_when_sentence_boundary_unavailable() -> None:
    doc = document("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu")
    passage = segmenter(target_chars=25, max_chars=35).segment(doc)[0]

    assert passage.text.endswith("epsilon")


def test_hard_boundary_works_for_pathological_unbroken_string() -> None:
    doc = document("x" * 95)
    passages = segmenter(target_chars=30, max_chars=40).segment(doc)

    assert [len(passage.text) for passage in passages] == [40, 40, 15]


def test_no_passage_exceeds_max_chars() -> None:
    doc = document(("No passage exceeds max chars even when text is long. " * 10).strip())
    passages = segmenter(target_chars=40, max_chars=60, overlap_chars=5).segment(doc)

    assert all(len(passage.text) <= 60 for passage in passages)


def test_consecutive_passages_overlap_when_configured() -> None:
    doc = document(("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu. " * 4).strip())
    passages = segmenter(target_chars=55, max_chars=80, overlap_chars=12).segment(doc)

    assert passages[1].start_char < passages[0].end_char
    assert max(actual_overlaps(passages)) <= 12


def test_overlap_remains_exact_source_text() -> None:
    doc = document(("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu. " * 4).strip())
    passages = segmenter(target_chars=55, max_chars=80, overlap_chars=12).segment(doc)

    assert_exact_spans(doc, passages)


def test_overlap_does_not_create_invalid_offsets() -> None:
    doc = document(("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu. " * 4).strip())
    passages = segmenter(target_chars=55, max_chars=80, overlap_chars=12).segment(doc)

    assert all(0 <= passage.start_char < passage.end_char <= len(doc.text) for passage in passages)


def test_overlap_does_not_start_inside_word_where_avoidable() -> None:
    doc = document(("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu. " * 4).strip())
    passages = segmenter(target_chars=55, max_chars=80, overlap_chars=12).segment(doc)
    second = passages[1]

    assert second.start_char == 0 or doc.text[second.start_char - 1].isspace()
    assert not doc.text[second.start_char].isspace()


def test_overlap_zero_works() -> None:
    doc = document(("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu. " * 4).strip())
    passages = segmenter(target_chars=55, max_chars=80, overlap_chars=0).segment(doc)

    assert passages[1].start_char >= passages[0].end_char
    assert actual_overlaps(passages) == [0] * (len(passages) - 1)


def test_full_source_coverage_preserved_despite_overlap() -> None:
    doc = document(("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu. " * 4).strip())
    passages = segmenter(target_chars=55, max_chars=80, overlap_chars=12).segment(doc)
    covered = [False] * len(doc.text)
    for passage in passages:
        for index in range(passage.start_char, passage.end_char):
            if not doc.text[index].isspace():
                covered[index] = True

    assert all(is_covered or char.isspace() for is_covered, char in zip(covered, doc.text))


def test_forward_progress_for_oversized_paragraph() -> None:
    doc = document(("Oversized paragraph with sentence boundaries. " * 10).strip())
    passages = segmenter(target_chars=45, max_chars=65, overlap_chars=8).segment(doc)

    assert_full_coverage_and_progress(doc, passages, max_chars=65)


def test_forward_progress_for_pathological_long_unbroken_string() -> None:
    doc = document("x" * 145)
    passages = segmenter(target_chars=25, max_chars=35, overlap_chars=0).segment(doc)

    assert_full_coverage_and_progress(doc, passages, max_chars=35)


def test_forward_progress_for_punctuation_heavy_document() -> None:
    doc = document(("Alpha! Beta? Gamma. Delta! Epsilon? " * 6).strip())
    passages = segmenter(target_chars=30, max_chars=45, overlap_chars=6).segment(doc)

    assert_full_coverage_and_progress(doc, passages, max_chars=45)


def test_forward_progress_with_zero_overlap() -> None:
    doc = document(("Zero overlap still covers everything. " * 8).strip())
    passages = segmenter(target_chars=35, max_chars=55, overlap_chars=0).segment(doc)

    assert_full_coverage_and_progress(doc, passages, max_chars=55)


def test_forward_progress_with_default_overlap() -> None:
    doc = document(("Default overlap configuration should still progress. " * 220).strip())
    passages = BasicPassageSegmenter().segment(doc)

    assert_full_coverage_and_progress(doc, passages, max_chars=3500)
    assert max(actual_overlaps(passages)) <= 250


def test_forward_progress_with_very_small_valid_configuration() -> None:
    doc = document("abcdefghijkl")
    passages = segmenter(target_chars=1, max_chars=1, overlap_chars=0).segment(doc)

    assert_full_coverage_and_progress(doc, passages, max_chars=1)


def test_actual_overlap_does_not_exceed_configured_overlap() -> None:
    doc = document(("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu. " * 6).strip())
    passages = segmenter(target_chars=45, max_chars=70, overlap_chars=9).segment(doc)

    assert max(actual_overlaps(passages)) <= 9


def test_overlap_may_be_smaller_to_preserve_boundary() -> None:
    doc = document(("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu. " * 5).strip())
    passages = segmenter(target_chars=45, max_chars=70, overlap_chars=11).segment(doc)
    overlaps = actual_overlaps(passages)

    assert any(0 < overlap < 11 for overlap in overlaps)


def test_zero_overlap_creates_no_overlapping_source_ranges() -> None:
    doc = document(("No overlap means adjacent or separated ranges. " * 8).strip())
    passages = segmenter(target_chars=35, max_chars=55, overlap_chars=0).segment(doc)

    assert all(current.start_char >= previous.end_char for previous, current in zip(passages, passages[1:]))


def test_overlap_enabled_never_exceeds_max_passage_size_for_unbroken_text() -> None:
    doc = document("x" * 220)
    passages = segmenter(target_chars=35, max_chars=50, overlap_chars=8).segment(doc)

    assert all(len(passage.text) <= 50 for passage in passages)


def test_overlap_enabled_never_exceeds_max_passage_size_for_enormous_paragraph() -> None:
    doc = document(("Enormous paragraph still respects maximum size. " * 20).strip())
    passages = segmenter(target_chars=45, max_chars=70, overlap_chars=9).segment(doc)

    assert all(len(passage.text) <= 70 for passage in passages)


def test_natural_boundary_near_max_chars_still_respects_max_chars() -> None:
    doc = document(("a" * 58) + "\n\nTail content that should remain covered.")
    passages = segmenter(target_chars=30, max_chars=60, overlap_chars=5).segment(doc)

    assert all(len(passage.text) <= 60 for passage in passages)
    assert_full_coverage_and_progress(doc, passages, max_chars=60)


def test_ids_deterministic_across_repeated_segmentation() -> None:
    doc = document(("Deterministic IDs are required. " * 8).strip())
    first = segmenter(target_chars=40, max_chars=60).segment(doc)
    second = segmenter(target_chars=40, max_chars=60).segment(doc)

    assert [passage.passage_id for passage in first] == [passage.passage_id for passage in second]


def test_changing_passage_boundaries_changes_id() -> None:
    doc = document(("Boundary changes should alter identifiers. " * 8).strip())
    first = segmenter(target_chars=35, max_chars=50).segment(doc)[0]
    second = segmenter(target_chars=70, max_chars=90).segment(doc)[0]

    assert first.passage_id != second.passage_id


def test_changing_source_url_changes_id() -> None:
    text = ("Same text with different source URL. " * 4).strip()
    first = segmenter(target_chars=40, max_chars=60).segment(document(text, source_url="https://example.test/a"))[0]
    second = segmenter(target_chars=40, max_chars=60).segment(document(text, source_url="https://example.test/b"))[0]

    assert first.passage_id != second.passage_id


def test_ids_use_stable_prefix_not_python_hash_output() -> None:
    passage = segmenter().segment(document("Stable passage ID text."))[0]

    assert passage.passage_id.startswith("passage_")
    assert len(passage.passage_id) == len("passage_") + 24


def test_ids_unique_within_normal_segmented_document() -> None:
    doc = document(("Unique IDs inside a document. " * 12).strip())
    passages = segmenter(target_chars=40, max_chars=60, overlap_chars=8).segment(doc)
    ids = [passage.passage_id for passage in passages]

    assert len(ids) == len(set(ids))


def test_source_url_copied_exactly() -> None:
    doc = document("URL provenance.", source_url="https://example.test/source/path")
    passage = segmenter().segment(doc)[0]

    assert str(passage.source_url) == "https://example.test/source/path"


def test_source_title_copied() -> None:
    passage = segmenter().segment(document("Title provenance.", title="Copied Title"))[0]

    assert passage.source_title == "Copied Title"


def test_null_source_title_preserved() -> None:
    passage = segmenter().segment(document("No title provenance.", title=None))[0]

    assert passage.source_title is None


def test_source_content_type_copied() -> None:
    passage = segmenter().segment(document("Plain text source.", content_type="text/plain"))[0]

    assert passage.source_content_type == "text/plain"


def test_source_character_count_copied() -> None:
    doc = document("Character count provenance.")
    passage = segmenter().segment(doc)[0]

    assert passage.source_character_count == doc.character_count


def test_document_slice_equals_passage_text() -> None:
    doc = document(("Slice invariant. " * 10).strip())
    passages = segmenter(target_chars=30, max_chars=45, overlap_chars=5).segment(doc)

    assert_exact_spans(doc, passages)


def test_repeated_segmentation_returns_identical_objects() -> None:
    doc = document(("Repeated segmentation should be identical. " * 8).strip())
    first = segmenter(target_chars=45, max_chars=65, overlap_chars=8).segment(doc)
    second = segmenter(target_chars=45, max_chars=65, overlap_chars=8).segment(doc)

    assert first == second


def test_segmentation_performs_no_network_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def blocked_socket(*args: object, **kwargs: object) -> socket.socket:
        nonlocal calls
        calls += 1
        raise AssertionError("network call attempted")

    monkeypatch.setattr(socket, "create_connection", blocked_socket)
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_, **__: blocked_socket())

    passages = segmenter().segment(document("No network required."))

    assert passages[0].text == "No network required."
    assert calls == 0


def test_segmentation_creates_no_timestamps_or_clock_fields() -> None:
    passage = segmenter().segment(document("No clock involved."))[0]

    assert "created_at" not in ResearchPassage.model_fields
    assert "segmented_at" not in ResearchPassage.model_fields
    assert not hasattr(passage, "created_at")


def test_unicode_multibyte_characters_preserve_character_offsets() -> None:
    doc = document(("Café 😊 serves homeowners. " * 5).strip())
    passages = segmenter(target_chars=25, max_chars=38, overlap_chars=5).segment(doc)

    assert_exact_spans(doc, passages)
    assert any("😊" in passage.text for passage in passages)


def test_punctuation_heavy_text_segments_sensibly() -> None:
    doc = document(("Alpha! Beta? Gamma. Delta! Epsilon? " * 4).strip())
    passages = segmenter(target_chars=30, max_chars=45).segment(doc)

    assert all(passage.text[-1] in ".!?" for passage in passages[:-1])


def test_newline_only_boundaries_handled() -> None:
    doc = document("Line one has content\nLine two has content\nLine three has content")
    passages = segmenter(target_chars=20, max_chars=35).segment(doc)

    assert len(passages) > 1
    assert passages[0].text == "Line one has content"


def test_final_small_trailing_section_is_retained() -> None:
    doc = document(("Large middle content. " * 6) + "tiny")
    passages = segmenter(target_chars=35, max_chars=55).segment(doc)

    assert passages[-1].text.endswith("tiny")


def test_overlap_near_document_end_remains_valid() -> None:
    doc = document(("End overlap remains valid. " * 4).strip())
    passages = segmenter(target_chars=30, max_chars=50, overlap_chars=10).segment(doc)

    assert all(passage.end_char <= len(doc.text) for passage in passages)
    assert passages[-1].end_char == len(doc.text)


def test_no_evidence_fields_are_created() -> None:
    assert set(ResearchPassage.model_fields) == {
        "passage_id",
        "source_url",
        "source_title",
        "text",
        "ordinal",
        "start_char",
        "end_char",
        "source_content_type",
        "source_character_count",
    }


def test_no_relevance_or_score_fields_are_created() -> None:
    assert "score" not in ResearchPassage.model_fields
    assert "relevance" not in ResearchPassage.model_fields
    assert "classification" not in ResearchPassage.model_fields
