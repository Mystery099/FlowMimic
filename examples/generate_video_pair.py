"""Export aligned source-target motion clips as one side-by-side MP4.

Run from a checkout with the lightweight example requirements installed:
    python examples/generate_video_pair.py --motion-type pan_left --seed 42 --num-frames 49
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets/examples_data_paradiagm"
sys.path.insert(0, str(ROOT / "src"))

from data_paradigm.generators.motion_catalog import MOTION_TYPES, motion_help


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def positive_fps(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive frame rate")
    return number


def motion_params_overrides(value):
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(f"invalid JSON: {error}")
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("--motion-params must be a JSON object")
    return parsed


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, epilog=motion_help(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--source", type=Path, default=ASSETS / "source.png")
    parser.add_argument("--target", type=Path, default=ASSETS / "target.png")
    parser.add_argument("--motion-type", choices=MOTION_TYPES, default="pan_left",
                        metavar="TYPE", help="motion name; all choices are grouped below")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-frames", type=positive_int, default=49)
    parser.add_argument("--fps", type=positive_fps, default=12)
    parser.add_argument("--size", type=positive_int, default=512,
                        help="maximum edge of each image; both are resized identically")
    parser.add_argument("--output", type=Path, default=Path("outputs/data_paradigm.mp4"))
    parser.add_argument("--list-motions", action="store_true")
    parser.add_argument("--motion-params", type=motion_params_overrides, default=None,
                        metavar="JSON", help="parameter overrides: either keyed by motion "
                        "name, e.g. '{\"zoom_random\": {\"min_scale\": 0.4, \"max_scale\": 1.6}}', "
                        "or a flat object applied to the selected motion")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def load_pair(source, target, max_size):
    """Load equal-sized RGB images, orient and resize without cropping."""
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    images = []
    for path in (source, target):
        with Image.open(path) as image:
            images.append(ImageOps.exif_transpose(image).convert("RGB"))
    if images[0].size != images[1].size:
        raise ValueError(f"Image sizes must match: {images[0].size} vs {images[1].size}")
    width, height = images[0].size
    if min(width, height, max_size) < 2:
        raise ValueError("Image dimensions and --size must be at least 2")
    scale = min(1.0, max_size / max(width, height))
    # H.264 yuv420p needs even dimensions. Both images receive the same resize.
    size = (max(2, int(width * scale) // 2 * 2),
            max(2, int(height * scale) // 2 * 2))
    tensors = []
    for image in images:
        if image.size != size:
            image = image.resize(size, Image.Resampling.LANCZOS)
        pixels = np.array(image, dtype=np.float32) / 127.5 - 1.0
        tensors.append(torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(1))
    return tensors[0], tensors[1], (width, height), size


def find_ffmpeg():
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except (ImportError, RuntimeError) as error:
        raise RuntimeError("Install imageio-ffmpeg or put FFmpeg on PATH") from error


def write_mp4(source_video, target_video, output, fps, ffmpeg):
    """Stream RGB frames to H.264; source is left, target is right."""
    import torch

    _, frames, height, width = source_video.shape
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".mp4", dir=output.parent, delete=False) as f:
        temporary = Path(f.name)
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{2*width}x{height}",
        "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary),
    ]
    try:
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
            try:
                for index in range(frames):
                    frame = torch.cat((source_video[:, index], target_video[:, index]), dim=2)
                    frame = ((frame.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
                    process.stdin.write(frame.permute(1, 2, 0).contiguous().cpu().numpy().tobytes())
                process.stdin.close()
            except BrokenPipeError:
                pass
            except BaseException:
                process.kill()
                process.wait()
                raise
            finally:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass
            if process.wait() != 0:
                errors.seek(0)
                raise RuntimeError("FFmpeg encoding failed: " + errors.read().decode(errors="replace")[-3000:])
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def write_png(source_video, target_video, output):
    """Save the single frame as a side-by-side PNG; source is left, target is right."""
    import torch
    from PIL import Image

    frame = torch.cat((source_video[:, 0], target_video[:, 0]), dim=2)
    pixels = ((frame.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    image = Image.fromarray(pixels.permute(1, 2, 0).contiguous().cpu().numpy(), "RGB")
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


def input_description(path):
    path = path.resolve()
    try:
        label = str(path.relative_to(ROOT))
    except ValueError:
        label = str(path)
    return {"path": label, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**63:
        parser.error("--seed must be in [0, 2**63)")
    if args.list_motions:
        print(motion_help())
        return 0
    try:
        import torch
        from data_paradigm.generators import WarpFieldGenerator_ref_sin
    except ImportError as error:
        parser.exit(2, "Missing example dependency: " + str(error) + "\n"
                    "Run: python -m pip install -r examples/requirements-data-paradigm.txt\n")
    generator = WarpFieldGenerator_ref_sin()
    if args.motion_type not in generator.motion_params:
        parser.error("unknown --motion-type; use --list-motions to see supported values")
    if args.motion_params:
        overrides = args.motion_params.get(args.motion_type, args.motion_params)
        generator.motion_params[args.motion_type].update(overrides)
    single_frame = args.num_frames == 1
    output = args.output.with_suffix(".png") if single_frame else args.output
    if not single_frame and output.suffix.lower() != ".mp4":
        parser.error("--output must end in .mp4")
    metadata_path = output.with_suffix(".json")
    if not args.overwrite and (output.exists() or metadata_path.exists()):
        parser.error("output file or JSON already exists; choose another path or pass --overwrite")
    if {output.resolve(), metadata_path.resolve()} & {args.source.resolve(), args.target.resolve()}:
        parser.error("outputs must not overwrite an input image")
    try:
        ffmpeg = find_ffmpeg()
        source, target, original_size, size = load_pair(args.source, args.target, args.size)
        with torch.inference_mode():
            source_video, target_video = generator.generate_video_pair(
                source, target, motion_type=args.motion_type,
                seed=args.seed, num_frames=args.num_frames,
            )
            if single_frame:
                write_png(source_video, target_video, output)
            else:
                write_mp4(source_video, target_video, output, args.fps, ffmpeg)
        metadata = {
            "source": input_description(args.source), "target": input_description(args.target),
            "motion_type": args.motion_type, "motion_params": generator.motion_params[args.motion_type],
            "seed": args.seed, "num_frames": args.num_frames, "fps": args.fps,
            "original_image_size": original_size, "rendered_image_size": size,
            "video_size": [size[0] * 2, size[1]], "layout": "source_left_target_right",
            "torch_version": str(torch.__version__), "device": "cpu",
        }
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, str(error) + "\n")
    if single_frame:
        print(f"Saved {output}: single frame -> side-by-side PNG "
              f"({2*size[0]}x{size[1]}, source | target)")
    else:
        print(f"Saved {output}: {args.num_frames} frames, {args.fps:g} fps, "
              f"{2*size[0]}x{size[1]} (source | target)")
    print(f"Settings: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
