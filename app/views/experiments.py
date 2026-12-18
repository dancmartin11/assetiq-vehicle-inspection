"""
Experiment results: the stored benchmark runs, read from results/.

Nothing here runs a model; the page lays out what scripts/reproduce.ps1 wrote.
"""

# Import libraries for the interface, charts and data manipulation
import altair as alt
import pandas as pd
import streamlit as st

# Import custom assetiq modules and the shared page helpers
import ui
from assetiq.dashboard_data import DEFAULT_RESULTS_ROOT, METHOD_LABELS, held_out_means, setting_label, winners_by_sequence
from assetiq.dashboard_theme import LOWER_IS_BETTER, PALETTE, compare
from assetiq.engine import EngineConfig

FROZEN = EngineConfig()

METRIC_OPTIONS = {
    'idf1': 'IDF1',
    'mota': 'MOTA',
    'num_switches': 'ID switches',
    'realtime_factor': 'Real-time factor',
}
CAMERA_ORDER = ['static', 'moving', 'all held-out']


def metric_format(metric: str) -> str:
    return '.0f' if metric == 'num_switches' else '.2f' if metric == 'realtime_factor' else '.3f'


def held_out_kpis(df_means: pd.DataFrame) -> list[dict]:
    """
    Mean held-out IDF1 per tracker, judged against the IoU matcher.
    """
    df_overall = df_means[df_means['camera'] == 'all held-out'].set_index('method')
    baseline = float(df_overall.loc['iou', 'idf1']) if 'iou' in df_overall.index else None

    cards = []
    for method in [m for m in ui.METHODS if m in df_overall.index]:
        value = float(df_overall.loc[method, 'idf1'])
        label = f'{METHOD_LABELS[method]} · held-out IDF1'
        if method == 'iou' or baseline is None:
            cards.append({**ui.no_benchmark_kpi(label, f'{value:.3f}'), 'reference': 'the baseline'})
            continue
        direction, delta = compare(value, baseline, metric = 'idf1')
        cards.append({
            'label': label,
            'value': f'{value:.3f}',
            'direction': direction,
            'delta': delta,
            'delta_text': f'{delta:+.3f}',
            'reference': f'vs IoU matcher {baseline:.3f}',
        })

    return cards


def sweep_card(df_all: pd.DataFrame, metric: str) -> None:
    df_dev = df_all[df_all['split'] == 'dev'].copy()
    if df_dev.empty:
        return
    df_dev['setting'] = df_dev.apply(setting_label, axis = 1)
    df_dev['frozen'] = df_dev['config'] == FROZEN.run_name

    with ui.card('sweep', 'Which setting did we freeze, and why?',
                 'Development sweep on MOT17-09, one setting changed at a time. The rule, written first: best IDF1 among '
                 'settings right of the dashed line, which keep pace with the video. Ringed points are the frozen setting.'):
        color = alt.Color('tracker:N', title = None, sort = ui.TRACKER_ORDER, scale = ui.tracker_scale())
        points = (
            alt.Chart(df_dev)
            .mark_point(filled = True, size = 140, stroke = 'white', strokeWidth = 2, opacity = 1)
            .encode(
                x = alt.X('realtime_factor:Q', title = 'Real-time factor (1 = keeps pace with the video)'),
                y = alt.Y(f'{metric}:Q', title = METRIC_OPTIONS[metric], scale = alt.Scale(zero = False)),
                color = color,
                tooltip = ['tracker', 'setting', alt.Tooltip('idf1:Q', format = '.3f'), alt.Tooltip('mota:Q', format = '.3f'),
                           'num_switches', alt.Tooltip('realtime_factor:Q', format = '.2f')],
            )
        )
        rule = alt.Chart(pd.DataFrame({'x': [1.0]})).mark_rule(strokeDash = [4, 4], color = PALETTE['caption']).encode(
            x = 'x:Q')
        rule_text = alt.Chart(pd.DataFrame({'x': [1.0], 'label': ['real time']})).mark_text(
            align = 'left', dx = 4, dy = -6, color = PALETTE['caption']).encode(x = 'x:Q', y = alt.value(0), text = 'label')
        frozen = alt.Chart(df_dev[df_dev['frozen']]).mark_point(size = 380, shape = 'circle', filled = False,
                                                              color = PALETTE['ink'], strokeWidth = 1.5).encode(
            x = 'realtime_factor:Q', y = f'{metric}:Q')
        ui.show_chart((rule + rule_text + frozen + points).properties(height = 360))
        with st.expander('Table'):
            st.dataframe(
                df_dev[['setting', 'tracker', 'idf1', 'mota', 'num_switches', 'realtime_factor']]
                .sort_values(['setting', 'tracker']),
                hide_index = True,
                width = 'stretch',
                column_config = {
                    'idf1': st.column_config.NumberColumn('IDF1', format = '%.3f'),
                    'mota': st.column_config.NumberColumn('MOTA', format = '%.3f'),
                    'num_switches': st.column_config.NumberColumn('ID switches'),
                    'realtime_factor': st.column_config.NumberColumn('Real-time factor', format = '%.2fx'),
                },
            )


def held_out_card(df_means: pd.DataFrame, metric: str) -> None:
    lower = metric in LOWER_IS_BETTER
    with ui.card('held-out', 'Does it hold on sequences nothing was tuned on?',
                 f'Mean {METRIC_OPTIONS[metric]} per camera type, frozen setting, {"lower" if lower else "higher"} is better. '
                 'Static: MOT17-02 and 04. Moving: 05, 10, 11 and 13. One shared axis across groups.'):
        fmt = metric_format(metric)
        bars = (
            alt.Chart(df_means)
            .mark_bar()
            .encode(
                x = alt.X('camera:N', sort = CAMERA_ORDER, title = None, axis = alt.Axis(labelAngle = 0)),
                xOffset = alt.XOffset('tracker:N', sort = ui.TRACKER_ORDER),
                y = alt.Y(f'{metric}:Q', title = f'Mean {METRIC_OPTIONS[metric]}'),
                color = alt.Color('tracker:N', title = None, sort = ui.TRACKER_ORDER, scale = ui.tracker_scale()),
                tooltip = ['camera', 'tracker', alt.Tooltip(f'{metric}:Q', format = fmt)],
            )
        )
        labels = bars.mark_text(dy = -6, fontSize = 11).encode(text = alt.Text(f'{metric}:Q', format = fmt.replace('.3f', '.2f')),
                                                               color = alt.value(PALETTE['ink']))
        ui.show_chart((bars + labels).properties(height = 340))


def winners_card(df_held: pd.DataFrame, metric: str) -> None:
    lower = metric in LOWER_IS_BETTER
    df_table = winners_by_sequence(df_held, metric, lower_is_better = lower)
    trackers = [label for label in ui.TRACKER_ORDER if label in df_table.columns]
    df_table = df_table.rename(columns = {'sequence': 'Sequence', 'camera': 'Camera'})
    df_table['Best'] = '★ ' + df_table['Best']

    with ui.card('winners', 'Who wins on each sequence?',
                 'The Best column names the winner in words, so the table reads the same without colour.'):
        number_format = '%.0f' if metric == 'num_switches' else '%.3f'
        st.dataframe(
            df_table,
            hide_index = True,
            width = 'stretch',
            column_config = {name: st.column_config.NumberColumn(name, format = number_format) for name in trackers},
        )


def main() -> None:
    ui.page_header('Experiment results', 'The stored MOT17 runs: the development sweep that picked the setting, and the '
                                         'held-out test that checked it.')
    df_all = ui.get_metrics(str(DEFAULT_RESULTS_ROOT))
    if df_all.empty:
        st.info(f'No benchmark results under `{DEFAULT_RESULTS_ROOT}`. Run `scripts/reproduce.ps1` first.',
                icon = ':material/science:')
        return

    df_means = held_out_means(df_all, FROZEN.run_name)
    if not df_means.empty:
        ui.kpi_row(held_out_kpis(df_means))

    controls = st.columns([2, 3])
    metric = controls[0].segmented_control('Metric', list(METRIC_OPTIONS), default = 'idf1',
                                           format_func = METRIC_OPTIONS.get) or 'idf1'
    methods = controls[1].multiselect('Trackers', ui.METHODS, default = ui.METHODS, format_func = ui.method_label,
                                      key = 'exp_methods')
    df_all = df_all[df_all['method'].isin(methods)]

    sweep_card(df_all, metric)
    df_held = df_all[(df_all['split'] == 'held-out') & (df_all['config'] == FROZEN.run_name)]
    if df_held.empty:
        st.caption('No held-out runs with the frozen setting yet.')
        return
    held_out_card(df_means[df_means['method'].isin(methods)], metric)
    winners_card(df_held, metric)


main()
