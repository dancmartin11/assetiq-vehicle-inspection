"""
Compare trackers: detect once on a clip, replay every tracker on the same boxes.

Any difference between the rows comes from how sightings are linked, exactly
as in the benchmark (D004).
"""

# Import libraries for the interface, charts and data manipulation
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# Import custom assetiq modules and the shared page helpers
import ui
from assetiq.dashboard_data import METHOD_LABELS, annotate, score_run, to_rgb, tracks_to_corners
from assetiq.dashboard_theme import PALETTE, compare
from assetiq.engine import EngineConfig, FrameStream, detect_once, replay, summarize_replay

# Width of the frames shown side by side
DISPLAY_WIDTH = 960


def run_compare(source: dict, config: EngineConfig, methods: list[str], limit_s: int | None, key: tuple, state: dict | None) -> dict:
    """
    Detect once (reusing the cache when only the tracker list changed), then replay each tracker.
    """
    stream = FrameStream(source['location'])
    max_frames = int(limit_s * stream.frame_rate) if limit_s else None

    with st.status('Comparing trackers...', expanded = True) as status:
        if state is not None and state['key'] == key:
            cache = state['cache']
            st.write('Reusing the cached detections.')
        else:
            st.write('Step 1: detecting people once.')
            bar = st.progress(0.0)
            detector = ui.get_detector(config.model, config.device)

            def progress(frame: int, total: int | None) -> None:
                if total:
                    bar.progress(min(frame / total, 1.0), text = f'Frame {frame} of {total}')

            cache = detect_once(stream, detector, config, max_frames = max_frames, progress = progress)
            state = {'key': key, 'cache': cache, 'results': {}, 'source': source, 'sequence_dir': stream.sequence_dir,
                     'name': stream.name}

        results = {}
        for method in methods:
            st.write(f'Step 2: replaying {METHOD_LABELS[method]}.')
            embedder = ui.get_embedder(config.device) if method == 'deepsort' else None
            df_tracks, df_timing = replay(method, cache, max_age_s = config.max_age_s, embedder = embedder,
                                          load_image = stream.read)
            summary = summarize_replay(df_tracks, df_timing, cache)
            if stream.sequence_dir is not None:
                summary.update(score_run(stream.sequence_dir, df_tracks, cache.frames))
            results[method] = {'tracks': df_tracks, 'summary': summary}
        state['results'] = results
        status.update(label = f'Compared {len(methods)} trackers on {len(cache.frames)} frames.', state = 'complete',
                      expanded = False)
    stream.release()

    return state


def summary_frame(state: dict) -> pd.DataFrame:
    rows = [{'method': method, 'Tracker': METHOD_LABELS[method], **item['summary']} for method, item in state['results'].items()]
    return pd.DataFrame(rows)


def tracker_kpis(df_summary: pd.DataFrame, has_gt: bool) -> list[dict]:
    """
    One card per tracker, judged against the IoU matcher, the naive baseline.
    """
    metric = 'idf1' if has_gt else 'ids_created'
    fmt = '{:.3f}' if has_gt else '{:.0f}'
    df_indexed = df_summary.set_index('method')
    baseline = float(df_indexed.loc['iou', metric]) if 'iou' in df_indexed.index else None

    cards = []
    for method in [m for m in ui.METHODS if m in df_indexed.index]:
        value = float(df_indexed.loc[method, metric])
        if method == 'iou' or baseline is None:
            cards.append({
                **ui.no_benchmark_kpi(f'{METHOD_LABELS[method]} · {"IDF1" if has_gt else "IDs created"}', fmt.format(value)),
                'reference': 'the baseline' if method == 'iou' else 'add the IoU matcher to compare',
            })
            continue
        direction, delta = compare(value, baseline, metric = metric)
        cards.append({
            'label': f'{METHOD_LABELS[method]} · {"IDF1" if has_gt else "IDs created"}',
            'value': fmt.format(value),
            'direction': direction,
            'delta': delta,
            'delta_text': ('{:+.3f}' if has_gt else '{:+.0f}').format(delta),
            'reference': f'vs IoU matcher {fmt.format(baseline)}' + ('' if has_gt else ', a hint only'),
        })

    return cards


def identity_card(df_summary: pd.DataFrame, has_gt: bool) -> None:
    metric = 'idf1' if has_gt else 'ids_created'
    question = 'Which tracker keeps identities best?'
    how = ('IDF1 from 0 to 1: the share of sightings matched to the right person. Longer bar, better.' if has_gt else
           'No ground truth, so count the IDs: closer to the real number of people is better. A tracker that misses '
           'people also creates fewer IDs, so read it as a hint.')
    fmt = '.3f' if has_gt else 'd'

    with ui.card('identity', question, how):
        bars = (
            alt.Chart(df_summary)
            .mark_bar()
            .encode(
                x = alt.X(f'{metric}:Q', title = None),
                y = alt.Y('Tracker:N', sort = ui.TRACKER_ORDER, title = None),
                color = alt.Color('Tracker:N', scale = ui.tracker_scale(), legend = None),
                tooltip = ['Tracker', alt.Tooltip(f'{metric}:Q', format = fmt)],
            )
        )
        labels = bars.mark_text(align = 'left', dx = 4).encode(text = alt.Text(f'{metric}:Q', format = fmt),
                                                               color = alt.value(PALETTE['ink']))
        ui.show_chart((bars + labels).properties(height = 200))


def speed_card(df_summary: pd.DataFrame, config: EngineConfig, frames: int) -> None:
    with ui.card('speed', 'Can each one keep pace with the video?',
                 'Real-time factor: 1.00x keeps pace, the dashed line. Same tracker order as above, so rows line up. '
                 f'{frames} processed frames, {config.imgsz} px, stride {config.stride}.'):
        bars = (
            alt.Chart(df_summary)
            .mark_bar()
            .encode(
                x = alt.X('realtime_factor:Q', title = None),
                y = alt.Y('Tracker:N', sort = ui.TRACKER_ORDER, title = None),
                color = alt.Color('Tracker:N', scale = ui.tracker_scale(), legend = None),
                tooltip = ['Tracker', alt.Tooltip('realtime_factor:Q', format = '.2f'),
                           alt.Tooltip('processed_fps:Q', title = 'FPS', format = '.0f')],
            )
        )
        labels = bars.mark_text(align = 'left', dx = 4).encode(text = alt.Text('realtime_factor:Q', format = '.2f'),
                                                               color = alt.value(PALETTE['ink']))
        rule = alt.Chart(pd.DataFrame({'x': [1.0]})).mark_rule(strokeDash = [4, 4], color = PALETTE['caption']).encode(
            x = 'x:Q')
        ui.show_chart((bars + labels + rule).properties(height = 200))


def table_card(df_summary: pd.DataFrame, has_gt: bool) -> None:
    columns = {
        'Tracker': st.column_config.TextColumn('Tracker'),
        'ids_created': st.column_config.NumberColumn('IDs created', help = 'Distinct IDs handed out.'),
        'median_track_s': st.column_config.NumberColumn('Median track (s)', format = '%.1f',
                                                        help = 'How long a typical ID survives before it ends or breaks.'),
        'processed_fps': st.column_config.NumberColumn('FPS', format = '%.0f', help = 'Detection plus tracking, per processed frame.'),
        'realtime_factor': st.column_config.NumberColumn('Real-time factor', format = '%.2fx'),
        'track_ms': st.column_config.NumberColumn('Tracker ms', format = '%.1f'),
    }
    order = ['Tracker', 'ids_created', 'median_track_s', 'processed_fps', 'realtime_factor', 'track_ms']
    if has_gt:
        columns.update({
            'idf1': st.column_config.NumberColumn('IDF1', format = '%.3f'),
            'mota': st.column_config.NumberColumn('MOTA', format = '%.3f'),
            'num_switches': st.column_config.NumberColumn('ID switches', format = '%d'),
            'recall': st.column_config.NumberColumn('Recall', format = '%.3f'),
        })
        order = ['Tracker', 'idf1', 'mota', 'num_switches', 'recall'] + order[1:]

    with ui.card('table', 'What are the exact numbers?', 'Every metric for every tracker on this clip; hover a header for its meaning.'):
        st.dataframe(df_summary, column_config = columns, column_order = order, hide_index = True, width = 'stretch')


def viewer_card(state: dict) -> None:
    """
    Show the same frame through two trackers side by side.
    """
    cache = state['cache']
    methods = list(state['results'])
    if not cache.frames or not methods:
        return

    with ui.card('viewer', 'Where do they disagree?',
                 'Same frame, two trackers. Same ID colour means the same identity within one tracker; scrub to watch IDs survive or break.'):
        controls = st.columns([1, 1, 3])
        left_method = controls[0].selectbox('Left', methods, index = 0, format_func = ui.method_label)
        right_method = controls[1].selectbox('Right', methods, index = min(1, len(methods) - 1), format_func = ui.method_label)
        frame = controls[2].select_slider('Frame', options = cache.frames, value = cache.frames[len(cache.frames) // 2])

        stream = FrameStream(state['source']['location'])
        try:
            image = stream.read(frame)
        finally:
            stream.release()
        for column, method in zip(st.columns(2), [left_method, right_method]):
            df_tracks = state['results'][method]['tracks']
            df_frame = df_tracks[df_tracks['frame'] == frame]
            status = f'{METHOD_LABELS[method]}  frame {frame}  {len(df_frame)} people'
            canvas = annotate(image, tracks_to_corners(df_frame), df_frame['track_id'].to_numpy(), status, width = DISPLAY_WIDTH)
            column.image(to_rgb(canvas), width = 'stretch')


def main() -> None:
    choice = ui.track_controls()
    source, config = choice['source'], choice['config']
    ui.page_header('Compare trackers', 'The detector runs once; every tracker then replays exactly the same boxes, so any '
                                       'difference comes from how sightings are linked.')

    if source['kind'] == 'Webcam':
        st.info('Compare needs a recorded clip, so every tracker sees the same frames. In Live run, turn on '
                'Record raw clip, then pick it under Video file, My recordings.', icon = ':material/videocam:')
        return
    if source['location'] is None:
        st.info('Choose a video file or a MOT17 sequence in the sidebar.', icon = ':material/arrow_back:')
        return
    if st.session_state.live_running:
        st.info('Stop the live run first.', icon = ':material/pause_circle:')
        return

    # Read the clip length first, so long clips can be shortened before the slow step
    stream_probe = FrameStream(source['location'])
    total_frames = stream_probe.length or 0
    duration_s = total_frames / stream_probe.frame_rate if total_frames else 0
    stream_probe.release()

    state = st.session_state.compare
    kpi_slot = st.container()
    controls = st.columns([3, 2, 1], vertical_alignment = 'bottom')
    methods = controls[0].multiselect('Trackers', ui.METHODS, default = ui.METHODS, format_func = ui.method_label)
    limit_s = None
    if duration_s > 30:
        limit_s = controls[1].slider('Use the first (s)', 5, int(np.ceil(duration_s)), min(60, int(np.ceil(duration_s))),
                                     help = 'Long clips take a while; shorten them for a quick check.')
    run_clicked = controls[2].button('Run', type = 'primary', icon = ':material/compare_arrows:',
                                     disabled = not methods, width = 'stretch')

    key = (source['location'], config.imgsz, config.conf, config.stride, config.max_age_s, limit_s)
    if run_clicked:
        state = run_compare(source, config, methods, limit_s, key, state)
        st.session_state.compare = state

    with kpi_slot:
        if state is None or state['key'] != key:
            ui.kpi_row(ui.pending_kpis([f'{label} · IDF1' for label in ui.TRACKER_ORDER]))
            st.caption('Press Run to compare the selected trackers on this source.')
            return
        has_gt = state['sequence_dir'] is not None
        df_summary = summary_frame(state)
        ui.kpi_row(tracker_kpis(df_summary, has_gt))

    left, right = st.columns(2)
    with left:
        identity_card(df_summary, has_gt)
    with right:
        speed_card(df_summary, config, len(state['cache'].frames))
    viewer_card(state)
    table_card(df_summary, has_gt)


main()
