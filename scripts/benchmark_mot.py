"""Evaluate a local MOT image sequence using the production tracking pipeline."""

import argparse
import configparser
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from robotic_vision.annotation import FrameRenderer
from robotic_vision.config import PipelineConfig
from robotic_vision.outputs import JsonlWriter, VideoWriter
from robotic_vision.pipeline import VisionPipeline


def mot_row(result, obj):
    if obj.track_id is None:
        return None
    x1, y1, x2, y2 = obj.bbox_xyxy
    return (
        f"{result.frame_index + 1},{obj.track_id},{x1},{y1},{x2 - x1},{y2 - y1},"
        f"{obj.confidence},-1,-1,-1\n"
    )


def main():
    from tqdm import tqdm

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tracker", choices=["botsort.yaml", "bytetrack.yaml"], required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sequences", nargs="+", default=["MOT17-02-FRCNN", "MOT17-05-FRCNN"])
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summaries = []
    for name in args.sequences:
        sequence = args.data_root / name
        info = configparser.ConfigParser()
        info.read(sequence / "seqinfo.ini")
        fps = info.getfloat("Sequence", "frameRate")
        images = sorted((sequence / "img1").glob("*.jpg"))
        expected = info.getint("Sequence", "seqLength")
        if len(images) != expected:
            raise ValueError(f"{name}: expected {expected} images, found {len(images)}")
        pipeline = VisionPipeline(
            PipelineConfig(
                model_path=args.model, device=args.device, tracker=args.tracker, classes=(0,)
            )
        )
        renderer = FrameRenderer()
        folder = args.output_dir / name
        folder.mkdir()
        records = JsonlWriter(folder / "objects.jsonl")
        video = VideoWriter(folder / "annotated.mp4", fps)
        durations, missing_ids = [], 0
        started = perf_counter()
        try:
            with (folder / "tracks.txt").open("w") as output:
                for index, path in enumerate(tqdm(images, desc=f"{args.device} {name}")):
                    frame = cv2.imread(str(path))
                    if frame is None:
                        raise ValueError(f"Unreadable frame: {path}")
                    if args.device != "cpu":
                        torch.cuda.synchronize()
                    before = perf_counter()
                    result = pipeline.process(frame, index / fps)
                    if args.device != "cpu":
                        torch.cuda.synchronize()
                    durations.append((perf_counter() - before) * 1000)
                    records.write(result)
                    for obj in result.objects:
                        row = mot_row(result, obj)
                        if row is None:
                            missing_ids += 1
                        else:
                            output.write(row)
                    video.write(renderer.render(frame, result))
        finally:
            video.close()
            records.close()
        stable = durations[10:]
        summaries.append(
            dict(
                sequence=name,
                frames=len(images),
                device=args.device,
                tracker=args.tracker,
                total_fps=len(images) / (perf_counter() - started),
                inference_p50_ms=float(np.percentile(stable, 50)),
                inference_p95_ms=float(np.percentile(stable, 95)),
                unassigned_ids=missing_ids,
            )
        )
    (args.output_dir / "timings.json").write_text(json.dumps(summaries, indent=2))
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
