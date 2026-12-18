import numpy as np

from bookrecon.spec.book_census import _analyze_single_page_profile, _prose_extent


def _prose(first, stop):
    ink = np.zeros((1000, 700), dtype=np.uint8)
    for y in range(first, stop, 24):
        for x in range(90, 600, 14):
            ink[y : y + 12, x : x + 8] = 1
    return ink


def test_headerless_prose_extends_beyond_archetype_window():
    ink = _prose(80, 921)
    profile = _analyze_single_page_profile(255 - 255 * ink, 1)
    assert not profile.has_header
    assert profile.opener_score < 0.85
    assert profile.top_body_y_frac == 0.08
    assert profile.bottom_margin_frac == 0.068
    assert profile.left_margin_frac is not None


def test_prose_extent_excludes_isolated_running_matter():
    ink = _prose(140, 861)
    ink[40:52, 90:600] = 1
    ink[940:952, 90:600] = 1
    assert _prose_extent(ink, 20, 12) == (140, 872)
    assert _prose_extent(ink[:180], 20, 12) is None


def test_dropped_opening_still_detected():
    profile = _analyze_single_page_profile(255 - 255 * _prose(260, 850), 2)
    assert profile.opener_score >= 0.85
