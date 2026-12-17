"""
Draw tracks on sequence frames and write an annotated MP4.

Each frame shows the track boxes and IDs, the method, the frame time and the
frame rate the pipeline measured on that frame (detector plus tracker), so a
viewer can see both what was tracked and how fast.

Render one tracker run from the repository root:

    python -m assetiq.visualization --sequence data/raw/mot17/MOT17/train/MOT17-09-FRCNN --track-run results/mot17/MOT17-09/tracks/yolo11n_960_fp32_s2/sort
"""

# Import standard libraries
import argparse
import json
from pathlib import Path

# Import libraries for image processing and data manipulation
import cv2
import numpy as np
import pandas as pd

# Import custom assetiq modules
from assetiq.mot import SequenceInfo, load_sequence_info, track_color
from assetiq.tracking import load_tracks

# The frozen setting from D012
VIDEO_CODECS = ('mp4v',)


def open_video_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    """
    Open an MP4 writer, trying H.264 first.

    Args:
        path: Target .mp4 file.
        fps: Playback frame rate.
        size: Width and height in pixels.

    Returns:
        An opened cv2.VideoWriter.

    Raises:
        RuntimeError: If no codec could open the file.
    """

    path.parent.mkdir(parents = True, exist_ok = True)
    for codec in VIDEO_CODECS:
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f'Could not open a video writer for {path}')


def draw_tracks(image: np.ndarray, boxes: np.ndarray, track_ids: np.ndarray) -> np.ndarray:
    """
    Draw 0-based x1, y1, x2, y2 boxes with their track IDs, in place.
    """
    for (x1, y1, x2, y2), track_id in zip(boxes.round().astype(int), track_ids):
        color = track_color(int(track_id))
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, str(int(track_id)), (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    return image


def draw_header(image: np.ndarray, text: str) -> np.ndarray:
    """
    Write one line of status text on a dark band at the top, in place.
    """
    band_height = max(28, image.shape[0] // 30)
    cv2.rectangle(image, (0, 0), (image.shape[1], band_height), (0, 0, 0), -1)
    font_scale = band_height / 40
    cv2.putText(image, text, (10, int(band_height * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)

    return image


def frame_times_ms(run: dict, run_dir: Path) -> dict[int, float]:
    """
    Return detector plus tracker time for every processed frame of a run.
    """
    df_det = pd.read_csv(Path(run['detection_run']) / 'timing.csv').set_index('frame')
    df_track = pd.read_csv(Path(run_dir) / 'timing.csv').set_index('frame')
    total = df_det.loc[df_track.index, 'wall_ms'] + df_track['track_ms']

    return total.to_dict()


def render_tracks(info: SequenceInfo, df_tracks: pd.DataFrame, frames: list[int], output_path: Path, *,
                  title: str, output_fps: float, frame_ms: dict[int, float] | None = None,
                  scale: float = 0.5) -> Path:
    """
    Write an MP4 with track boxes, IDs and a status line on every frame.

    Args:
        info: Sequence metadata.
        df_tracks: Columns frame, track_id, x, y, w, h in MOT format.
        frames: Processed frames, in order. Skipped frames are not drawn,
            so a stride 2 video shows what the tracker actually saw.
        output_path: Target .mp4 file.
        title: Method name shown in the status line.
        output_fps: Playback rate; source FPS divided by the stride plays
            the video at its real speed.
        frame_ms: Measured pipeline time per frame, shown as FPS.
        scale: Resize factor, to keep files small enough for slides.

    Returns:
        The path of the written video.
    """

    width = int(info.width * scale)
    height = int(info.height * scale)
    writer = open_video_writer(Path(output_path), output_fps, (width, height))
    tracks_by_frame = dict(tuple(df_tracks.groupby('frame')))

    for frame in frames:
        image = cv2.imread(str(info.frame_path(frame)))
        if image is None:
            raise FileNotFoundError(f'Cannot read {info.frame_path(frame)}')
        image = cv2.resize(image, (width, height))

        # Tracks are in MOT format; convert to 0-based corners at video scale
        df_frame = tracks_by_frame.get(frame)
        if df_frame is not None:
            x1 = df_frame['x'].to_numpy() - 1.0
            y1 = df_frame['y'].to_numpy() - 1.0
            corners = np.column_stack([x1, y1, x1 + df_frame['w'].to_numpy(), y1 + df_frame['h'].to_numpy()])
            draw_tracks(image, corners * scale, df_frame['track_id'].to_numpy())

        status = f'{info.name}  {title}  frame {frame}/{info.length}  t={(frame - 1) / info.frame_rate:.2f}s'
        if frame_ms and frame in frame_ms:
            status += f'  {1000.0 / frame_ms[frame]:.0f} FPS'
        draw_header(image, status)
        writer.write(image)

    writer.release()

    return Path(output_path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """
    Parse the rendering command line; argv defaults to sys.argv.
    """
    parser = argparse.ArgumentParser(description = 'Write an annotated MP4 for one or more tracker runs.')
    parser.add_argument('--sequence', type = Path, required = True)
    parser.add_argument('--track-run', type = Path, nargs = '+', required = True)
    parser.add_argument('--scale', type = float, default = 0.5)

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """
    Render tracks.mp4 inside each tracker run folder.
    """
    args = parse_args(argv)
    info = load_sequence_info(args.sequence)

    for run_dir in args.track_run:
        run = json.loads((run_dir / 'run.json').read_text(encoding = 'utf-8'))
        output_path = render_tracks(
            info,
            load_tracks(run_dir),
            run['frames'],
            run_dir / 'tracks.mp4',
            title = run['method'],
            output_fps = info.frame_rate / run['stride'],
            frame_ms = frame_times_ms(run, run_dir),
            scale = args.scale,
        )
        print(f'Saved {output_path}')


if __name__ == '__main__':
    main()