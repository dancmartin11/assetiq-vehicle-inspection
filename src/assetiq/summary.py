"""
Collect one configuration's metrics across sequences and group them by camera type.

Each sequence has its own metrics.csv from assetiq.evaluation. This module stacks the rows for one run
configuration, labels each sequence as static or moving camera, and reports the mean per tracker for each group.
Means are taken over sequences, so every sequence counts once whatever its length.

    python -m assetiq.summary --config yolo11n_960_fp32_s2
"""

# Import standard libraries
import argparse
from pathlib import Path

# Import libraries for data manipulation
import pandas as pd

# Import custom assetiq modules
from assetiq.detection import DEFAULT_OUTPUT_ROOT

# Camera motion per sequence, from the MOT16 paper (Milan et al., 2016)
CAMERA = {
    'MOT17-02': 'static',
    'MOT17-04': 'static',
    'MOT17-09': 'static',
    'MOT17-05': 'moving',
    'MOT17-10': 'moving',
    'MOT17-11': 'moving',
    'MOT17-13': 'moving',
}

DEV_SEQUENCE = 'MOT17-09'
SUMMARY_COLUMNS = ['idf1', 'mota', 'num_switches', 'num_fragmentations', 'processed_fps', 'realtime_factor']


def collect_metrics(output_root: Path, config: str) -> pd.DataFrame:
    """
    Stack the metric rows of one configuration from every sequence.

    Args:
        output_root: Folder holding one subfolder per sequence.
        config: Detection run and stride, such as 'yolo11n_960_fp32_s2'.

    Returns:
        One row per sequence and method, with split and camera columns.

    Raises:
        FileNotFoundError: If no sequence has results for the configuration.
    """

    # Collect the metrics.csv from every sequence, filtering for the requested configuration
    frames = []
    for path in sorted(Path(output_root).glob('MOT17-*/metrics.csv')):
        df_metrics = pd.read_csv(path)
        df_metrics = df_metrics[df_metrics['run'].str.startswith(f'{config}/')]
        frames.append(df_metrics.assign(sequence = path.parent.name))
    if not frames or all(df.empty for df in frames):
        raise FileNotFoundError(f'No metrics for {config} under {output_root}')

    # Concatenate all the per-sequence metrics into one DataFrame, and add camera and split columns
    df_all = pd.concat(frames, ignore_index = True)
    df_all['camera'] = df_all['sequence'].map(CAMERA)
    df_all['split'] = df_all['sequence'].map(lambda name: 'dev' if name == DEV_SEQUENCE else 'held-out')

    return df_all


def summarize_by_camera(df_all: pd.DataFrame) -> pd.DataFrame:
    """
    Average held-out results per camera type and tracker.
    """
    df_held_out = df_all[df_all['split'] == 'held-out']
    df_by_camera = df_held_out.groupby(['camera', 'method'])[SUMMARY_COLUMNS].mean()
    df_overall = df_held_out.groupby('method')[SUMMARY_COLUMNS].mean()
    df_overall.index = pd.MultiIndex.from_product([['all held-out'], df_overall.index], names = ['camera', 'method'])

    return pd.concat([df_by_camera, df_overall]).round(3)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """
    Parse the summary command line; argv defaults to sys.argv.
    """
    parser = argparse.ArgumentParser(description = 'Summarize one configuration across sequences.')
    parser.add_argument('--config', required = True)
    parser.add_argument('--output-root', type = Path, default = DEFAULT_OUTPUT_ROOT)

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """
    Print and save the per-sequence and per-camera tables.
    """
    args = parse_args(argv)
    df_all = collect_metrics(args.output_root, args.config)
    df_summary = summarize_by_camera(df_all)

    per_sequence_path = args.output_root / f'summary_{args.config}_sequences.csv'
    summary_path = args.output_root / f'summary_{args.config}_camera.csv'
    df_all.to_csv(per_sequence_path, index = False)
    df_summary.to_csv(summary_path)

    columns = ['sequence', 'camera', 'split', 'method'] + SUMMARY_COLUMNS
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(df_all[columns].sort_values(['camera', 'sequence', 'method']).round(3).to_string(index = False))
        print()
        print(df_summary.to_string())
    print(f'Saved {per_sequence_path} and {summary_path}')


if __name__ == '__main__':
    main()