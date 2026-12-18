"""
Live run: one tracker on a webcam, a file or a MOT17 sequence, frame by frame.

The video card stays fixed at the top; frame-by-frame numbers scroll inside
their own card below it, so the picture never jumps while a run is active.
"""

# Import standard libraries
import time
from pathlib import Path

# Import libraries for the interface and data manipulation
import numpy as np
import pandas as pd
import streamlit as st

# Import custom assetiq modules and the shared page helpers
import ui
from assetiq.dashboard_data import (
    DEFAULT_RESULTS_ROOT,
    METHOD_LABELS,
    BrowserVideoWriter,
    annotate,
    benchmark_row,
    score_run,
    sequence_short_name,
    to_rgb,
)
from assetiq.dashboard_theme import LEVEL, NO_BENCHMARK, compare, kpi_card_html
from assetiq.engine import EngineConfig, FrameStream, TrackingEngine

# Width of frames shown in the page and written to saved videos
DISPLAY_WIDTH = 960

# Refresh the numbers every few frames; the picture refreshes every frame
METRIC_REFRESH_FRAMES = 5

# Rows kept in the frame log
LOG_ROWS = 300

# IDF1 within this distance of the stored benchmark counts as a match
VALIDATION_TOLERANCE = 0.01


def blank_frame(label: str) -> np.ndarray:
    """
    A light 16:9 placeholder that reserves the video's height before the first frame.
    """
    import cv2

    canvas = np.full((540, 960, 3), (250, 246, 244), dtype = np.uint8)
    cv2.putText(canvas, label, (40, 280), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (139, 116, 100), 2, cv2.LINE_AA)

    return canvas


def realtime_kpi(value: float | None) -> dict:
    direction, delta = compare(value, 1.0, tolerance = 0.0) if value else (NO_BENCHMARK, None)
    return {
        'label': 'Real-time factor',
        'value': f'{value:.2f}x' if value else '—',
        'direction': direction,
        'delta': delta,
        'delta_text': f'{delta:+.2f}x' if delta is not None else '',
        'reference': 'vs real time 1.00x',
    }


def telemetry_html(engine: TrackingEngine, people: int) -> str:
    """
    Four compact cards for the scroll area: speed against real time, and identity counts.
    """
    cards = [
        kpi_card_html('Frame rate', f'{engine.smoothed_fps:.0f} FPS', direction = NO_BENCHMARK),
        kpi_card_html(**realtime_kpi(engine.realtime_factor)),
        kpi_card_html('People in view', str(people), direction = NO_BENCHMARK),
        kpi_card_html('IDs created', str(len(engine.ids_seen)), direction = NO_BENCHMARK,
                      reference = 'far above the people you see means broken IDs'),
    ]
    cells = ''.join(f'<div style="flex:1;min-width:180px">{card}</div>' for card in cards)

    return f'<div style="display:flex;gap:0.75rem;flex-wrap:wrap">{cells}</div>'


def start_live(source: dict, config: EngineConfig, save_video: bool, record_raw: bool) -> None:
    """
    Open the source, build the engine and mark the run as active.
    """
    try:
        stream = FrameStream(source['location'], mirror = source['mirror'])
    except FileNotFoundError as error:
        hint = ' Close other apps using the camera, or try another index.' if source['kind'] == 'Webcam' else ''
        st.error(f'{error}.{hint}', icon = ':material/error:')
        return

    detector = ui.get_detector(config.model, config.device)
    embedder = ui.get_embedder(config.device) if config.method == 'deepsort' else None
    engine = TrackingEngine(config, stream.frame_rate, detector = detector, embedder = embedder)

    stamp = time.strftime('%Y%m%d_%H%M%S')
    slug = f'{stream.name.replace(" ", "_")}_{config.method}_{stamp}'
    writer = None
    if save_video:
        writer = BrowserVideoWriter(ui.OUTPUT_DIR / f'{slug}.mp4', stream.frame_rate / config.stride, DISPLAY_WIDTH)
    raw_writer = None
    if record_raw and stream.kind == 'webcam':
        raw_writer = BrowserVideoWriter(ui.RECORDING_DIR / f'webcam_{stamp}.mp4', stream.frame_rate, stream.width)

    st.session_state.live = {
        'stream': stream,
        'frames': iter(stream),
        'engine': engine,
        'writer': writer,
        'raw_writer': raw_writer,
        'label': source['label'],
        'started': time.perf_counter(),
        'log': [],
    }
    st.session_state.live_result = None
    st.session_state.live_running = True


def finish_live() -> None:
    """
    Close the run, score it when ground truth exists and keep a summary for the page.
    """
    live = st.session_state.live
    if live is None:
        st.session_state.live_running = False
        return

    stream, engine = live['stream'], live['engine']
    stream.release()
    video_path = live['writer'].close() if live['writer'] else None
    recording_path = live['raw_writer'].close() if live['raw_writer'] else None
    df_tracks = engine.tracks_frame()
    last_frame = live.get('last_frame', 0)

    result = {
        'label': live['label'],
        'config': engine.config,
        'name': stream.name,
        'processed': engine.processed,
        'ids_created': len(engine.ids_seen),
        'fps': engine.smoothed_fps or 0.0,
        'realtime_factor': engine.realtime_factor,
        'video_path': video_path,
        'recording_path': recording_path,
        'df_tracks': df_tracks,
        'df_log': pd.DataFrame(live['log']),
        'last_canvas': live.get('last_canvas'),
        'scores': None,
        'reference': None,
        'complete': False,
    }

    # Score over every processed frame, including frames where nothing was tracked
    if stream.sequence_dir is not None and engine.processed:
        frames = list(range(1, last_frame + 1, engine.config.stride))
        with st.spinner('Scoring against ground truth...'):
            result['scores'] = score_run(stream.sequence_dir, df_tracks, frames)
        result['complete'] = last_frame >= (stream.length or 0) - engine.config.stride + 1
        run = f'{engine.config.run_name}/{engine.config.method}'
        result['reference'] = benchmark_row(ui.get_metrics(str(DEFAULT_RESULTS_ROOT)), sequence_short_name(stream.name), run)

    st.session_state.live_result = result
    st.session_state.live = None
    st.session_state.live_running = False


def run_live_loop(frame_slot, telemetry_slot, progress_slot, log_slot) -> None:
    """
    Process frames until the source ends; a Stop click interrupts this through a rerun.
    """
    live = st.session_state.live
    engine, stream = live['engine'], live['stream']
    config = engine.config

    for frame, image in live['frames']:
        if image is None:
            continue
        if live['raw_writer'] is not None:
            live['raw_writer'].write(image)
        if not engine.should_process(frame):
            continue

        result = engine.step(frame, image)
        live['last_frame'] = frame
        status = (f'{live["label"]}  {METHOD_LABELS[config.method]}  {config.imgsz}px  stride {config.stride}  '
                  f'{engine.smoothed_fps:.0f} FPS  {engine.realtime_factor:.1f}x real time')
        canvas = annotate(image, result.tracks[:, :4], result.tracks[:, 4], status, width = DISPLAY_WIDTH)
        frame_slot.image(to_rgb(canvas), width = 'stretch')
        live['last_canvas'] = canvas
        if live['writer'] is not None:
            live['writer'].write(canvas)

        live['log'].append({
            'Frame': frame,
            'People': len(result.tracks),
            'IDs so far': len(engine.ids_seen),
            'Detect ms': round(result.det_ms, 1),
            'Track ms': round(result.track_ms, 1),
            'FPS': round(result.fps),
        })
        if engine.processed % METRIC_REFRESH_FRAMES == 1:
            telemetry_slot.html(telemetry_html(engine, len(result.tracks)))
            if stream.length:
                progress_slot.progress(min(frame / stream.length, 1.0), text = f'Frame {frame} of {stream.length}')
            else:
                progress_slot.caption(f'Frame {frame} · press Stop to end the run')
            df_log = pd.DataFrame(live['log'][-LOG_ROWS:][::-1])
            log_slot.dataframe(df_log, hide_index = True, width = 'stretch', height = 220)

    finish_live()
    st.rerun()


def result_kpis(result: dict | None) -> list[dict]:
    """
    KPI cards for the last run: scored against the stored benchmark when it exists, else speed against real time.
    """
    if result is None:
        return ui.pending_kpis(['IDF1', 'MOTA', 'ID switches', 'Real-time factor'])

    scores, reference = result['scores'], result['reference']
    if scores is not None:
        compared = reference is not None and result['complete']
        cards = []
        for key, label, fmt, tolerance in [
            ('idf1', 'IDF1', '{:.3f}', VALIDATION_TOLERANCE),
            ('mota', 'MOTA', '{:.3f}', 0.0),
            ('num_switches', 'ID switches', '{:.0f}', 0.0),
        ]:
            benchmark = float(reference[key]) if compared else None
            direction, delta = compare(float(scores[key]), benchmark, metric = key, tolerance = tolerance)
            cards.append({
                'label': label,
                'value': fmt.format(scores[key]),
                'direction': direction,
                'delta': delta,
                'delta_text': ('{:+.3f}' if key != 'num_switches' else '{:+.0f}').format(delta) if delta is not None else '',
                'reference': f'vs stored benchmark {fmt.format(benchmark)}' if compared else
                             ('run stopped early' if reference is not None else 'no stored run for this setting'),
            })
        return cards + [realtime_kpi(result['realtime_factor'])]

    return [
        ui.no_benchmark_kpi('Frames processed', str(result['processed'])),
        ui.no_benchmark_kpi('Frame rate', f'{result["fps"]:.0f} FPS'),
        realtime_kpi(result['realtime_factor']),
        {**ui.no_benchmark_kpi('IDs created', str(result['ids_created'])),
         'reference': 'no ground truth for this source'},
    ]


def validation_card(result: dict) -> None:
    scores, reference = result['scores'], result['reference']
    with ui.card('validation', 'Does the live pipeline match the benchmark?',
                 'A full MOT17 run at a stored setting should land within 0.01 IDF1 of the benchmark table.'):
        if scores is None:
            st.markdown('– **No ground truth** for this source, so there is nothing to validate. '
                        'Pick a MOT17 sequence to check the pipeline.')
        elif reference is None:
            st.markdown('– **No stored benchmark run** with this exact setting and tracker.')
        elif not result['complete']:
            st.markdown('– **Stopped early.** Run the sequence to its last frame to compare with the benchmark.')
        else:
            direction, delta = compare(float(scores['idf1']), float(reference['idf1']), tolerance = VALIDATION_TOLERANCE)
            if direction == LEVEL:
                st.success(f'Validated: IDF1 {scores["idf1"]:.3f} is within 0.01 of the stored {reference["idf1"]:.3f}.',
                           icon = ':material/check_circle:')
            else:
                st.warning(f'Not matched: IDF1 {scores["idf1"]:.3f} against the stored {reference["idf1"]:.3f} '
                           f'({delta:+.3f}). Rounded cached boxes explain a few thousandths; more means the setting or code differs.',
                           icon = ':material/warning:')


def outputs_card(result: dict) -> None:
    has_video = result['video_path'] is not None and Path(result['video_path']).is_file()
    has_tracks = not result['df_tracks'].empty
    if not (has_video or has_tracks or result['recording_path']):
        return
    with ui.card('outputs', 'What can I take away from this run?',
                 'Saved files stay under results/dashboard on this computer.'):
        if has_video:
            st.video(str(result['video_path']))
        columns = st.columns(3)
        if has_video:
            columns[0].download_button('Annotated video', Path(result['video_path']).read_bytes(),
                                       file_name = Path(result['video_path']).name, mime = 'video/mp4',
                                       icon = ':material/download:', width = 'stretch')
        if has_tracks:
            columns[1].download_button('Tracks (MOT format CSV)', result['df_tracks'].to_csv(index = False),
                                       file_name = f'{result["name"]}_{result["config"].method}_tracks.csv',
                                       mime = 'text/csv', icon = ':material/table:', width = 'stretch')
        if result['recording_path'] is not None:
            columns[2].markdown(f'● **Raw clip saved** as `{Path(result["recording_path"]).name}`. '
                                'Compare all four trackers on it under Video file, My recordings.')


def main() -> None:
    choice = ui.track_controls()
    source, config = choice['source'], choice['config']
    running = st.session_state.live_running
    result = st.session_state.live_result

    ui.page_header('Live run', 'One tracker, frame by frame, on a webcam, a clip or a MOT17 sequence.')
    ui.kpi_row(result_kpis(result))

    # Toolbar: one primary action, options next to it
    controls = st.columns([1, 1, 1.6, 1.6], vertical_alignment = 'center')
    if running:
        if controls[0].button('Stop', type = 'primary', icon = ':material/stop:', width = 'stretch'):
            finish_live()
            st.rerun()
    else:
        save_video = controls[2].toggle('Save annotated video', help = 'Writes an H.264 MP4 you can play and download.')
        record_raw = False
        if source['kind'] == 'Webcam':
            record_raw = controls[3].toggle('Record raw clip',
                                            help = 'Keeps an unannotated copy to replay every tracker on it in Compare.')
        if controls[0].button('Start', type = 'primary', icon = ':material/play_arrow:', width = 'stretch',
                              disabled = source['location'] is None):
            start_live(source, config, save_video, record_raw)
            st.rerun()

    # The video card sits above everything that changes during a run, so it never moves
    with ui.card('video', 'What does the tracker see?',
                 'Each box keeps its number for as long as the tracker believes it is the same person.'):
        frame_slot = st.empty()
        if running:
            frame_slot.image(to_rgb(blank_frame('Starting...')), width = 'stretch')
        elif result is not None and result['last_canvas'] is not None:
            frame_slot.image(to_rgb(result['last_canvas']), width = 'stretch',
                             caption = 'Last processed frame of the previous run.')
        elif source['location'] is None:
            frame_slot.image(to_rgb(blank_frame('Choose a source in the sidebar')), width = 'stretch')
        else:
            frame_slot.image(to_rgb(blank_frame(f'Ready: {source["label"]} with {METHOD_LABELS[config.method]}')),
                             width = 'stretch')

    with ui.card('telemetry', 'How is the run going?',
                 'Speed against real time and identity counts, refreshed every few frames; newest frames first.'):
        with st.container(height = 430, border = False):
            telemetry_slot = st.empty()
            progress_slot = st.empty()
            log_slot = st.empty()
            if not running:
                if result is not None and not result['df_log'].empty:
                    log_slot.dataframe(result['df_log'].iloc[::-1], hide_index = True, width = 'stretch', height = 380)
                else:
                    telemetry_slot.caption('Numbers appear here once a run starts.')

    if running:
        run_live_loop(frame_slot, telemetry_slot, progress_slot, log_slot)
    elif result is not None:
        validation_card(result)
        outputs_card(result)


main()
