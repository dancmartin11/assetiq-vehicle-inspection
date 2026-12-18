"""
Colours, benchmark comparisons and card markup for the dashboard.

One PALETTE feeds the Streamlit theme, the Altair charts and the KPI cards, so a
colour means the same thing everywhere. Direction colours (green for better,
red for worse) never travel alone: every comparison also carries an arrow and a
word, because colour by itself fails WCAG 2.2 success criterion 1.4.1.
"""

# Import standard libraries
import html
import math
from dataclasses import dataclass

# Inspection colours: graphite frame, teal accent, safety amber for review, red for damage, green for pass.
# Bright shades mark bars and dots; the darker *_text and primary_text shades carry text at AA contrast.
PALETTE = {
    'graphite': '#1F2937',
    'primary': '#0D9488',
    'primary_text': '#0F766E',
    'secondary': '#F59E0B',
    'tertiary': '#7C3AED',
    'positive': '#16A34A',
    'negative': '#DC2626',
    'review': '#F59E0B',
    'caption': '#4B5563',
    'benchmark': '#A8B0BC',
    'ink': '#111827',
    'background': '#F3F4F6',
    'card': '#FFFFFF',
    'grid': '#E5E7EB',
    'positive_text': '#15803D',
    'negative_text': '#B91C1C',
    'review_text': '#B45309',
    'neutral_text': '#4B5563',
    'positive_tint': '#F0FDF4',
    'negative_tint': '#FEF2F2',
    'review_tint': '#FFFBEB',
    'neutral_tint': '#F3F4F6',
}

# The recommended tracker takes the primary accent, the fallback amber, the baseline the benchmark grey (D013).
# Red and green stay reserved for damage and pass, so no tracker uses them.
TRACKER_COLORS = {
    'iou': PALETTE['benchmark'],
    'sort': PALETTE['tertiary'],
    'deepsort': PALETTE['primary'],
    'bytetrack': PALETTE['secondary'],
}

# Metrics where a smaller number is the better result
LOWER_IS_BETTER = {'num_switches', 'num_fragmentations', 'num_misses', 'num_false_positives', 'ids_created'}


@dataclass(frozen = True)
class Direction:
    """
    How a value compares with its benchmark, in every channel at once: word, arrow and colours.
    """
    word: str
    arrow: str
    color: str
    text_color: str
    tint: str


BETTER = Direction('better', '▲', PALETTE['positive'], PALETTE['positive_text'], PALETTE['positive_tint'])
WORSE = Direction('worse', '▼', PALETTE['negative'], PALETTE['negative_text'], PALETTE['negative_tint'])
LEVEL = Direction('level', '■', PALETTE['benchmark'], PALETTE['neutral_text'], PALETTE['neutral_tint'])
NO_BENCHMARK = Direction('no benchmark', '–', PALETTE['benchmark'], PALETTE['neutral_text'], PALETTE['neutral_tint'])


def compare(value: float | None, benchmark: float | None, *, metric: str = '', tolerance: float = 0.0) -> tuple[Direction, float | None]:
    """
    Judge a value against its benchmark.

    The arrow shown with the result follows the sign of the change, while the
    word and colour follow the judgement, so fewer ID switches reads as a down
    arrow that is still better.

    Args:
        value: The new value.
        benchmark: The reference it is compared with; None when there is none.
        metric: Metric name, used to know whether lower is better.
        tolerance: Absolute differences up to this size count as level.

    Returns:
        The direction and the signed difference value minus benchmark (None without a benchmark).
    """

    if value is None or benchmark is None or any(math.isnan(x) for x in (value, benchmark)):
        return NO_BENCHMARK, None
    delta = value - benchmark
    if abs(delta) <= tolerance:
        return LEVEL, delta
    improved = delta < 0 if metric in LOWER_IS_BETTER else delta > 0

    return (BETTER if improved else WORSE), delta


def delta_arrow(delta: float | None) -> str:
    """
    Up or down triangle for the sign of a change, a square for none.
    """
    if delta is None:
        return '–'
    if delta == 0:
        return '■'
    return '▲' if delta > 0 else '▼'


def kpi_card_html(label: str, value: str, *, direction: Direction, delta_text: str = '', reference: str = '',
                  delta: float | None = None) -> str:
    """
    Markup for one KPI card: label, value, and a chip with arrow, word and difference.

    Args:
        label: What is measured.
        value: Formatted value.
        direction: Result of compare().
        delta_text: Formatted difference, such as '+0.021'.
        reference: What the benchmark is, such as 'vs stored benchmark 0.598'.
        delta: Signed difference, used for the arrow.
    """

    arrow = delta_arrow(delta) if direction not in (NO_BENCHMARK,) else direction.arrow
    chip_text = f'{arrow} {direction.word}'
    if delta_text:
        chip_text += f' {delta_text}'
    chip = (
        f'<span class="aiq-chip" style="color:{direction.text_color};background:{direction.tint};'
        f'border-color:{direction.color}">{html.escape(chip_text)}</span>'
    )
    reference_html = f'<span class="aiq-ref">{html.escape(reference)}</span>' if reference else ''

    return (
        f'<div class="aiq-kpi"><div class="aiq-kpi-label">{html.escape(label)}</div>'
        f'<div class="aiq-kpi-value">{html.escape(value)}</div>'
        f'<div class="aiq-kpi-foot">{chip}{reference_html}</div></div>'
    )


def badge_html(direction: Direction, text: str) -> str:
    """
    Inline badge with arrow and word, for tables and captions.
    """
    return (
        f'<span class="aiq-chip" style="color:{direction.text_color};background:{direction.tint};'
        f'border-color:{direction.color}">{html.escape(direction.arrow + " " + text)}</span>'
    )


def altair_config() -> dict:
    """
    Chart defaults: no frame, a light horizontal grid, grey labels, the system font.
    """
    label_color = PALETTE['caption']

    return {
        'background': 'transparent',
        'font': 'Source Sans Pro, Inter, system-ui, sans-serif',
        'view': {'stroke': None},
        'axis': {
            'domain': False,
            'ticks': False,
            'grid': True,
            'gridColor': PALETTE['grid'],
            'gridWidth': 1,
            'labelColor': label_color,
            'titleColor': label_color,
            'labelFontSize': 12,
            'titleFontSize': 12,
            'titleFontWeight': 'normal',
            'labelPadding': 6,
        },
        'axisX': {'grid': False},
        'axisBand': {'grid': False},
        'legend': {'labelColor': PALETTE['ink'], 'titleColor': label_color, 'orient': 'top', 'symbolType': 'circle'},
        'title': {'color': PALETTE['ink'], 'anchor': 'start', 'fontSize': 14, 'fontWeight': 600},
        'bar': {'cornerRadiusEnd': 4},
        'text': {'color': PALETTE['ink'], 'fontSize': 12},
    }


CSS = f"""
<style>
.stApp {{ background: {PALETTE['background']}; }}
[data-testid="stMainBlockContainer"] {{ padding-top: 2.5rem; }}
[class*="st-key-card"] {{
    background: {PALETTE['card']};
    border-radius: 12px;
    padding: 1.1rem 1.25rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.06), 0 4px 16px rgba(15, 23, 42, 0.06);
}}
.aiq-kpi {{
    background: {PALETTE['card']};
    border-radius: 12px;
    padding: 0.9rem 1.1rem;
    min-height: 138px;
    height: 100%;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.06), 0 4px 16px rgba(15, 23, 42, 0.06);
}}
.aiq-kpi-label {{ color: {PALETTE['caption']}; font-size: 0.85rem; }}
.aiq-kpi-value {{ color: {PALETTE['ink']}; font-size: 1.9rem; font-weight: 600; line-height: 1.2; margin: 0.15rem 0 0.4rem; }}
.aiq-kpi-foot {{ display: flex; flex-wrap: wrap; gap: 0.4rem; align-items: center; }}
.aiq-chip {{
    display: inline-block;
    border: 1px solid;
    border-radius: 999px;
    padding: 0.05rem 0.55rem;
    font-size: 0.8rem;
    font-weight: 600;
    white-space: nowrap;
}}
.aiq-ref {{ color: {PALETTE['caption']}; font-size: 0.78rem; flex-basis: 100%; }}
.aiq-how {{ color: {PALETTE['caption']}; font-size: 0.85rem; margin: -0.4rem 0 0.6rem; }}
.aiq-status {{ font-size: 0.82rem; line-height: 1.55; }}
.aiq-note {{ font-size: 0.85rem; }}
.aiq-status b {{ font-weight: 600; }}
.aiq-swatch {{ display: inline-block; width: 0.75rem; height: 0.75rem; border-radius: 3px; margin-right: 0.35rem; vertical-align: -1px; }}
</style>
"""
