"""
Detect and track frame by frame, as a camera would deliver them, and show the result.

Unlike the benchmark, which replays cached detections, this runs YOLO and a tracker together on each new frame
and measures the frame rate of the whole loop. It is the live demo of the pipeline. The loop itself lives in
assetiq.engine, which the Streamlit dashboard shares, so both report the same numbers.

Run on a MOT17 sequence, a video file or a webcam from the repository root (press q to stop):

    python -m assetiq.live --source data/raw/mot17/MOT17/train/MOT17-11-FRCNN --method sort
    python -m assetiq.live --source walkaround.mp4 --method bytetrack --save results/live/walkaround.mp4
    python -m assetiq.live --source 0 --method deepsort --mirror
"""

# Import standard libraries
import argparse
from pathlib import Path

# Import libraries for image processing
import cv2

# Import custom assetiq modules
from assetiq.engine import DEFAULT_CONF, DEFAULT_IMGSZ, DEFAULT_MAX_AGE_S, DEFAULT_MODEL, DEFAULT_STRIDE, EngineConfig, FrameStream, TrackingEngine
from assetiq.tracking import TRACKER_CLASSES
from assetiq.visualization import draw_header, draw_tracks, open_video_writer


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """
    Parse the live demo command line; argv defaults to sys.argv.
    """
    parser = argparse.ArgumentParser(description = 'Detect and track live, with a frame rate overlay.')
    parser.add_argument('--source', required = True, help = 'Sequence folder, video file, or camera index such as 0')
    parser.add_argument('--method', default = 'sort', choices = list(TRACKER_CLASSES))
    parser.add_argument('--model', default = DEFAULT_MODEL)
    parser.add_argument('--imgsz', type = int, default = DEFAULT_IMGSZ)
    parser.add_argument('--conf', type = float, default = DEFAULT_CONF)
    parser.add_argument('--stride', type = int, default = DEFAULT_STRIDE)
    parser.add_argument('--max-age-s', type = float, default = DEFAULT_MAX_AGE_S)
    parser.add_argument('--device', default = '0')
    parser.add_argument('--save', type = Path, default = None)
    parser.add_argument('--no-window', action = 'store_true')
    parser.add_argument('--mirror', action = 'store_true', help = 'Flip frames horizontally, like a selfie view')
    parser.add_argument('--max-frames', type = int, default = None, help = 'Stop after this many processed frames')

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """
    Run the detector and tracker on each processed frame and display it.
    """
    args = parse_args(argv)
    stream = FrameStream(args.source, mirror = args.mirror)

    # A webcam never ends on its own, so a hidden window needs a frame limit to stop
    if args.no_window and stream.kind == 'webcam' and args.max_frames is None:
        raise SystemExit('A webcam with --no-window needs --max-frames, or the run never stops')

    # Build the engine: YOLO, the tracker and, for DeepSORT, the appearance model
    config = EngineConfig(
        method = args.method,
        model = args.model,
        imgsz = args.imgsz,
        conf = args.conf,
        stride = args.stride,
        max_age_s = args.max_age_s,
        device = args.device,
    )
    engine = TrackingEngine(config, stream.frame_rate)

    # Initialize the video writer lazily, once the frame size is known
    writer = None
    for frame, image in stream:
        if image is None or not engine.should_process(frame):
            continue
        result = engine.step(frame, image)

        # Draw the tracks and overlay the status text on the image
        draw_tracks(image, result.tracks[:, :4], result.tracks[:, 4])
        status = (
            f'{stream.name}  {args.method}  {args.imgsz}px  stride {args.stride}  '
            f'{engine.smoothed_fps:.0f} FPS  {engine.realtime_factor:.1f}x real time'
            )
        draw_header(image, status)

        # Save the image to a video file if requested, and display it in a window unless disabled
        if args.save is not None:
            if writer is None:
                height, width = image.shape[:2]
                writer = open_video_writer(args.save, stream.frame_rate / args.stride, (width, height))
            writer.write(image)

        if args.max_frames is not None and engine.processed >= args.max_frames:
            break

        if not args.no_window:
            display = cv2.resize(image, None, fx = 0.6, fy = 0.6)
            cv2.imshow('AssetIQ live', display)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    # Clean up and report the final frame rate
    stream.release()
    if writer is not None:
        writer.release()
    if not args.no_window:
        cv2.destroyAllWindows()
    print(f'{engine.processed} frames processed, {len(engine.ids_seen)} IDs created, '
          f'last smoothed rate {engine.smoothed_fps or 0:.1f} FPS')


if __name__ == '__main__':
    main()
