"""
Detect and track frame by frame, as a camera would deliver them, and show the result.

Unlike the benchmark, which replays cached detections, this runs YOLO and a tracker together on each new frame
and measures the frame rate of the whole loop. It is the live demo of the pipeline.

Run on a MOT17 sequence or any video file from the repository root (press q to stop):

    python -m assetiq.live --source data/raw/mot17/MOT17/train/MOT17-11-FRCNN --method sort
    python -m assetiq.live --source walkaround.mp4 --method bytetrack --save results/live/walkaround.mp4
"""

# Import standard libraries
import argparse
import time
from collections.abc import Iterator
from pathlib import Path

# Import libraries for image processing and data manipulation
import cv2
import numpy as np
from ultralytics import YOLO

# Import custom assetiq modules
from assetiq.detection import COCO_PERSON_CLASS
from assetiq.mot import load_sequence_info
from assetiq.tracking import TRACKER_CLASSES, build_tracker
from assetiq.visualization import draw_header, draw_tracks, open_video_writer

# The frozen setting from D012
DEFAULT_IMGSZ = 960
DEFAULT_STRIDE = 2

# Weight of the newest frame in the smoothed frame rate shown on screen
FPS_SMOOTHING = 0.1


def read_frames(source: Path) -> tuple[Iterator[np.ndarray], float, str]:
    """
    Open a MOT sequence folder or a video file as a stream of BGR frames.

    Args:
        source: A folder with seqinfo.ini, or a video file.

    Returns:
        A frame iterator, the source frame rate and a display name.

    Raises:
        FileNotFoundError: If the video cannot be opened.
    """

    source = Path(source)
    if source.is_dir():
        info = load_sequence_info(source)
        frames = (cv2.imread(str(path)) for path in info.frame_paths())
        return frames, info.frame_rate, info.name

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise FileNotFoundError(f'Cannot open video {source}')
    frame_rate = capture.get(cv2.CAP_PROP_FPS) or 30.0

    def frames_from_capture() -> Iterator[np.ndarray]:
        while True:
            ok, image = capture.read()
            if not ok:
                capture.release()
                return
            yield image

    return frames_from_capture(), frame_rate, source.stem


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """
    Parse the live demo command line; argv defaults to sys.argv.
    """
    parser = argparse.ArgumentParser(description = 'Detect and track live, with a frame rate overlay.')
    parser.add_argument('--source', type = Path, required = True)
    parser.add_argument('--method', default = 'sort', choices = list(TRACKER_CLASSES))
    parser.add_argument('--model', default = 'yolo11n.pt')
    parser.add_argument('--imgsz', type = int, default = DEFAULT_IMGSZ)
    parser.add_argument('--conf', type = float, default = 0.1)
    parser.add_argument('--stride', type = int, default = DEFAULT_STRIDE)
    parser.add_argument('--max-age-s', type = float, default = 1.0)
    parser.add_argument('--device', default = '0')
    parser.add_argument('--save', type = Path, default = None)
    parser.add_argument('--no-window', action = 'store_true')

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """
    Run the detector and tracker on each processed frame and display it.
    """
    args = parse_args(argv)
    frames, frame_rate, name = read_frames(args.source)

    model = YOLO(args.model)
    predict_kwargs = {
        'imgsz': args.imgsz,
        'conf': args.conf,
        'classes': [COCO_PERSON_CLASS],
        'device': args.device,
        'verbose': False,
    }

    # Build the tracker with an embedder if needed
    embedder = None
    if args.method == 'deepsort':
        from assetiq.appearance import ResNetEmbedder

        embedder = ResNetEmbedder(device = args.device)
        
    # Build the tracker with the specified method and parameters
    tracker = build_tracker(
        args.method,
        frame_rate = frame_rate,
        stride = args.stride,
        max_age_s = args.max_age_s,
        embedder = embedder,
    )
    
    # Initialize variables for video writing and frame processing
    writer = None
    smoothed_fps = None
    processed = 0
    for index, image in enumerate(frames):
        if image is None or index % args.stride:
            continue

        # One warm-up pass keeps CUDA setup out of the first measurement
        if processed == 0:
            model.predict(image, **predict_kwargs)

        # Time the whole step a live system would repeat: detect, then track
        start = time.perf_counter()
        result = model.predict(image, **predict_kwargs)[0]
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()[:, None]
        tracks = tracker.update(np.hstack([boxes, scores]), image = image)
        step_fps = 1.0 / (time.perf_counter() - start)
        processed += 1

        # Smooth the frame rate for display, and compute the real-time factor
        if smoothed_fps is None:
            smoothed_fps = step_fps
        else:
            smoothed_fps = (1 - FPS_SMOOTHING) * smoothed_fps + FPS_SMOOTHING * step_fps
        realtime_factor = smoothed_fps * args.stride / frame_rate

        # Draw the tracks and overlay the status text on the image
        draw_tracks(image, tracks[:, :4], tracks[:, 4])
        status = (
            f'{name}  {args.method}  {args.imgsz}px  stride {args.stride}  '
            f'{smoothed_fps:.0f} FPS  {realtime_factor:.1f}x real time'
            )
        draw_header(image, status)

        # Save the image to a video file if requested, and display it in a window unless disabled
        if args.save is not None:
            if writer is None:
                height, width = image.shape[:2]
                writer = open_video_writer(args.save, frame_rate / args.stride, (width, height))
            writer.write(image)

        if not args.no_window:
            display = cv2.resize(image, None, fx = 0.6, fy = 0.6)
            cv2.imshow('AssetIQ live', display)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    # Clean up and report the final frame rate
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print(f'{processed} frames processed, last smoothed rate {smoothed_fps or 0:.1f} FPS')


if __name__ == '__main__':
    main()