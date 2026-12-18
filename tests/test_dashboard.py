"""
Check the dashboard headless: every page renders, and comparisons never rely on colour alone.

The pages are drawn with Streamlit's AppTest, without a browser. No test
presses Start or Run, so no model is loaded and no GPU is needed.
"""

# Import standard libraries
from pathlib import Path

# Import libraries for testing
import pytest

# Skip the module when the dashboard extra is not installed
AppTest = pytest.importorskip('streamlit.testing.v1').AppTest

# Import custom assetiq modules
from assetiq.dashboard_theme import BETTER, LEVEL, NO_BENCHMARK, PALETTE, TRACKER_COLORS, WORSE, compare, kpi_card_html

APP = Path(__file__).resolve().parents[1] / 'app' / 'dashboard.py'
PAGES = [
    'views/live.py',
    'views/compare.py',
    'views/experiments.py',
    'views/guide.py',
]

# Loading torch to name the device can take a while on a cold start
TIMEOUT_S = 60


def test_higher_idf1_is_better():
    direction, delta = compare(0.62, 0.60, metric = 'idf1')

    assert direction == BETTER
    assert delta == pytest.approx(0.02)


def test_fewer_switches_is_better_with_a_down_arrow():
    direction, delta = compare(27, 61, metric = 'num_switches')
    card = kpi_card_html('ID switches', '27', direction = direction, delta = delta)

    assert direction == BETTER
    assert '▼ better' in card


def test_more_switches_is_worse():
    direction, _ = compare(61, 27, metric = 'num_switches')

    assert direction == WORSE


def test_difference_within_tolerance_is_level():
    direction, _ = compare(0.596, 0.598, metric = 'idf1', tolerance = 0.01)

    assert direction == LEVEL


def test_missing_benchmark_has_no_direction():
    assert compare(0.6, None)[0] == NO_BENCHMARK
    assert compare(0.6, float('nan'))[0] == NO_BENCHMARK


def test_every_direction_has_a_word_and_a_symbol():
    for direction in (BETTER, WORSE, LEVEL, NO_BENCHMARK):
        assert direction.word
        assert direction.arrow


def test_trackers_take_palette_colours():
    assert set(TRACKER_COLORS.values()) <= set(PALETTE.values())
    assert len(set(TRACKER_COLORS.values())) == len(TRACKER_COLORS)


@pytest.mark.parametrize('page', PAGES)
def test_page_renders_without_errors(page):
    app = AppTest.from_file(str(APP), default_timeout = TIMEOUT_S)
    app.run()
    app.switch_page(page).run()

    assert not app.exception, [error.value for error in app.exception]
    assert app.title[0].value
