"""Command-line entrypoint for local video/webcam processing."""

import argparse
import logging
import os
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from urllib.error import URLError

from robotic_vision.config import PipelineConfig
from robotic_vision.download import OFFICIAL_MODELS, download_model

LOGGER = logging.getLogger("robotic_vision")
# ROS launch installs a logger class that disables propagation by default.
LOGGER.propagate = True


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="AI-Powered Robotic Object Detection and Tracking")
    commands = root.add_subparsers(dest="command", required=True)
    download = commands.add_parser(
        "download-model", help="Download official YOLO26 detection weights"
    )
    download.add_argument("--name", choices=OFFICIAL_MODELS, default="yolo26n.pt")
    download.add_argument("--directory", type=Path, default=Path("models"))
    run = commands.add_parser("run", help="Track objects in a local video or USB webcam")
    run.add_argument("--source", required=True, help="Local video path, or webcam index (e.g. 0)")
    run.add_argument("--config", type=Path)
    run.add_argument("--model", type=Path, dest="model_path")
    run.add_argument("--device")
    run.add_argument("--tracker", choices=["botsort.yaml", "bytetrack.yaml"])
    run.add_argument("--image-size", type=int)
    run.add_argument("--confidence", type=float)
    run.add_argument("--iou", type=float)
    run.add_argument(
        "--classes", nargs="+", type=int, help="Class IDs; omitted means all model classes"
    )
    run.add_argument("--show", action="store_true", help="Open a preview window; Q or Escape stops")
    run.add_argument("--output-video", type=Path)
    run.add_argument("--output-jsonl", type=Path)
    run.add_argument("--output-fps", type=float, help="Recording FPS; default: source FPS or 30")
    run.add_argument("--max-frames", type=int, help="Stop after this many processed frames")
    return root


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    base = PipelineConfig.from_yaml(args.config) if args.config else PipelineConfig()
    overrides = {
        name: getattr(args, name)
        for name in (
            "model_path",
            "device",
            "tracker",
            "image_size",
            "confidence",
            "iou",
            "classes",
        )
        if getattr(args, name) is not None
    }
    return replace(base, **overrides)


def run(args: argparse.Namespace) -> int:
    from robotic_vision.annotation import FrameRenderer
    from robotic_vision.outputs import JsonlWriter, VideoWriter
    from robotic_vision.pipeline import VisionPipeline
    from robotic_vision.sources import CaptureSource, parse_source

    config = config_from_args(args)
    source_path = parse_source(args.source)
    if args.max_frames is not None and args.max_frames <= 0:
        raise ValueError("--max-frames must be positive")
    paths = [path.resolve() for path in (args.output_video, args.output_jsonl) if path is not None]
    if len(set(paths)) != len(paths) or (isinstance(source_path, Path) and source_path in paths):
        raise ValueError("Input, video output and JSONL output must use different paths")
    for path in paths:
        if path.exists():
            raise FileExistsError(f"Output already exists: {path}; select a new output filename")
    cv2 = None
    if args.show:
        if os.name != "nt" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            raise RuntimeError(
                "No desktop display is available; omit --show for headless operation"
            )
        import cv2

    pipeline = VisionPipeline(config)
    renderer = FrameRenderer()
    count = 0
    inference_ms = 0.0
    interrupted = False
    started = perf_counter()
    try:
        with ExitStack() as resources:
            if cv2 is not None:
                resources.callback(cv2.destroyAllWindows)
            source = resources.enter_context(CaptureSource(source_path))
            jsonl = JsonlWriter(args.output_jsonl) if args.output_jsonl else None
            if jsonl:
                resources.callback(jsonl.close)
            video = (
                VideoWriter(
                    args.output_video,
                    args.output_fps if args.output_fps is not None else source.fps,
                )
                if args.output_video
                else None
            )
            if video:
                resources.callback(video.close)
            for captured in source:
                result = pipeline.process(captured.image, captured.timestamp_s)
                count += 1
                inference_ms += result.processing_ms
                if jsonl:
                    jsonl.write(result)
                if video or cv2 is not None:
                    annotated = renderer.render(captured.image, result)
                    if video:
                        video.write(annotated)
                    if cv2 is not None:
                        cv2.imshow("Robotic Vision", annotated)
                        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                            break
                if args.max_frames is not None and count >= args.max_frames:
                    break
    except KeyboardInterrupt:
        interrupted = True
        LOGGER.info("Stopped by user")
    elapsed = perf_counter() - started
    if count == 0:
        if interrupted:
            return 130
        raise RuntimeError("No frames were processed; check the input video or camera")
    LOGGER.info(
        "Processed %d frames | %.2f FPS | inference %.1f ms/frame | dropped %d live frames",
        count,
        count / max(elapsed, 1e-9),
        inference_ms / count,
        source.dropped,
    )
    return 130 if interrupted else 0


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        if args.command == "download-model":
            LOGGER.info("Weights: %s", download_model(args.name, args.directory))
            return 0
        return run(args)
    except KeyboardInterrupt:
        LOGGER.info("Stopped by user")
        return 130
    except ImportError as error:
        LOGGER.error("Missing dependency: %s. Install the project with .[inference]", error)
    except (OSError, ValueError, RuntimeError, URLError) as error:
        LOGGER.error("%s", error)
    return 1
