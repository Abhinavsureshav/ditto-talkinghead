"""Resumable ONNX -> TensorRT 8.6.1 engine builder for Kaggle Tesla T4 (SM 7.5).

Mirrors Ditto's scripts/cvt_onnx_to_trt.py flags (FP16/FP32 per model, GridSample
kept in FP32 for warp_network with libgrid_sample_3d_plugin.so, dynamic shapes
for hubert), while adding:
- Pre-flight check of CUDA device capability and TRT 8.6.x plugin loading
- Ordered conversion from fastest models to heaviest (hubert last)
- Per-model timing logs and skip-if-exists resumability
- Post-build deserialization check across all 12 engines
"""

from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

import torch


ORDERED_MODELS = [
    "blaze_face",
    "stitch_network",
    "appearance_extractor",
    "landmark106",
    "face_mesh",
    "insightface_det",
    "landmark203",
    "motion_extractor",
    "lmdm_v0.4_hubert",
    "warp_network",
    "decoder",
    "hubert",
]

FP32_MODELS = {"motion_extractor", "hubert", "wavlm"}


def ensure_trt_library_path() -> None:
    """Ensure tensorrt_libs is discoverable by ctypes and subprocesses."""
    try:
        import tensorrt_libs

        trt_dir = os.path.dirname(tensorrt_libs.__file__)
        cur = os.environ.get("LD_LIBRARY_PATH", "")
        if trt_dir not in cur.split(":"):
            os.environ["LD_LIBRARY_PATH"] = f"{trt_dir}:{cur}" if cur else trt_dir
    except ImportError:
        pass


def convert_with_polygraphy(
    onnx_file: Path,
    trt_file: Path,
    fp16: bool,
    opt_level: int,
    extra_args: list[str] | None = None,
) -> None:
    cap = torch.cuda.get_device_capability()
    polygraphy_bin = Path(sys.executable).parent / "polygraphy"
    polygraphy_cmd = str(polygraphy_bin) if polygraphy_bin.is_file() else "polygraphy"
    cmd = [
        polygraphy_cmd,
        "convert",
        str(onnx_file),
        "--convert-to",
        "trt",
        "-o",
        str(trt_file),
        f"--builder-optimization-level={opt_level}",
    ]
    if cap[0] >= 8:
        cmd.append("--hardware-compatibility-level=Ampere_Plus")
    if fp16:
        cmd.append("--fp16")
    if extra_args:
        cmd.extend(extra_args)

    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def convert_warp_network(
    onnx_file: Path,
    trt_file: Path,
    plugin_file: Path,
    fp16: bool,
    opt_level: int,
) -> None:
    import tensorrt as trt

    if not plugin_file.is_file():
        raise FileNotFoundError(f"Missing TensorRT plugin: {plugin_file}")

    ctypes.cdll.LoadLibrary(str(plugin_file))
    logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, "")

    builder = trt.Builder(logger)
    builder.get_plugin_registry().load_library(str(plugin_file))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    if not parser.parse_from_file(str(onnx_file)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        parser.clear_errors()
        raise RuntimeError(f"Failed parsing {onnx_file}:\n" + "\n".join(errors))

    config = builder.create_builder_config()
    config.builder_optimization_level = opt_level

    cap = torch.cuda.get_device_capability()
    if cap[0] >= 8:
        config.hardware_compatibility_level = trt.HardwareCompatibilityLevel.AMPERE_PLUS

    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
    config.set_preview_feature(trt.PreviewFeature.PROFILE_SHARING_0806, True)

    exclude_list = {
        "SHAPE",
        "ASSERTION",
        "SHUFFLE",
        "IDENTITY",
        "CONSTANT",
        "CONCATENATION",
        "GATHER",
        "SLICE",
        "CONDITION",
        "CONDITIONAL_INPUT",
        "CONDITIONAL_OUTPUT",
        "FILL",
        "NON_ZERO",
        "ONE_HOT",
    }
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if str(layer.type)[10:] in exclude_list:
            continue
        if "GridSample" in layer.name:
            print(f"  Setting {layer.name} precision -> float32")
            layer.precision = trt.float32

    config.plugins_to_serialize = [str(plugin_file)]
    engine_bytes = builder.build_serialized_network(network, config)
    if engine_bytes is None:
        raise RuntimeError(f"TensorRT failed to build serialized engine for {onnx_file}")

    tmp_file = trt_file.with_suffix(".engine.tmp")
    with open(tmp_file, "wb") as f:
        f.write(engine_bytes)
    tmp_file.replace(trt_file)


def verify_engines(trt_dir: Path, expected_files: list[Path], plugin_file: Path) -> None:
    import tensorrt as trt

    ctypes.cdll.LoadLibrary(str(plugin_file))
    logger = trt.Logger(trt.Logger.ERROR)
    trt.init_libnvinfer_plugins(logger, "")

    with trt.Runtime(logger) as runtime:
        for engine_path in expected_files:
            if not engine_path.is_file() or engine_path.stat().st_size == 0:
                raise FileNotFoundError(f"Missing or empty TensorRT engine: {engine_path}")
            with open(engine_path, "rb") as f:
                engine = runtime.deserialize_cuda_engine(f.read())
            if engine is None:
                raise RuntimeError(f"Failed to deserialize engine: {engine_path}")
            size_mb = engine_path.stat().st_size / (1024**2)
            print(f"[Verified Engine] {engine_path.name} ({size_mb:.1f} MB)")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx_dir", type=Path, default=Path("checkpoints/ditto_onnx"))
    parser.add_argument("--trt_dir", type=Path, default=Path("checkpoints/ditto_trt_t4"))
    parser.add_argument("--opt_level", type=int, default=3, choices=[0, 1, 2, 3, 4, 5])
    args = parser.parse_args()

    ensure_trt_library_path()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for TensorRT engine conversion.")

    cap = torch.cuda.get_device_capability()
    print(f"Target GPU: {torch.cuda.get_device_name(0)} (SM {cap[0]}.{cap[1]}), builder opt_level={args.opt_level}")

    onnx_dir = args.onnx_dir.resolve()
    trt_dir = args.trt_dir.resolve()
    trt_dir.mkdir(parents=True, exist_ok=True)
    plugin_file = onnx_dir / "libgrid_sample_3d_plugin.so"

    discovered = {p.stem for p in onnx_dir.glob("*.onnx") if p.stem != "warp_network_ori"}
    ordered = [m for m in ORDERED_MODELS if m in discovered] + sorted(discovered - set(ORDERED_MODELS))

    built_files: list[Path] = []
    total_t0 = time.perf_counter()

    for idx, name in enumerate(ordered, start=1):
        fp16 = not (name in FP32_MODELS or name.startswith("lmdm"))
        suffix = "fp16" if fp16 else "fp32"
        onnx_file = onnx_dir / f"{name}.onnx"
        trt_file = trt_dir / f"{name}_{suffix}.engine"
        built_files.append(trt_file)

        if trt_file.is_file() and trt_file.stat().st_size > 0:
            print(f"[{idx}/{len(ordered)}] SKIP {trt_file.name} (already exists)")
            continue

        print(f"[{idx}/{len(ordered)}] Building {trt_file.name} from {onnx_file.name}...", flush=True)
        t0 = time.perf_counter()

        extra_args = None
        if name == "hubert":
            extra_args = [
                "--trt-min-shapes",
                "input_values:[1,3240]",
                "--trt-max-shapes",
                "input_values:[1,12960]",
                "--trt-opt-shapes",
                "input_values:[1,6480]",
            ]
        elif name == "wavlm":
            extra_args = [
                "--trt-min-shapes",
                "audio:[1,1000]",
                "--trt-max-shapes",
                "audio:[1,320080]",
                "--trt-opt-shapes",
                "audio:[1,320080]",
            ]

        if name == "warp_network":
            convert_warp_network(onnx_file, trt_file, plugin_file, fp16, args.opt_level)
        else:
            tmp_file = trt_file.with_suffix(".engine.tmp")
            convert_with_polygraphy(onnx_file, tmp_file, fp16, args.opt_level, extra_args=extra_args)
            tmp_file.replace(trt_file)

        dt = time.perf_counter() - t0
        size_mb = trt_file.stat().st_size / (1024**2)
        print(f"[{idx}/{len(ordered)}] DONE {trt_file.name} ({size_mb:.1f} MB) in {dt:.1f}s", flush=True)

    print(f"All conversions finished in {time.perf_counter() - total_t0:.1f}s. Verifying engines...")
    verify_engines(trt_dir, built_files, plugin_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
