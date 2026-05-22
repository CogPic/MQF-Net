from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

from simulate_av_degradation import (
    DEFAULT_SEED,
    simulate_sample,
    validate_inputs,
)


DEFAULT_ROOT_DIR = Path(r"test_data\Test")
DEFAULT_OUTPUT_ROOT = Path(r"test_data\Test_degraded")
DEFAULT_MANIFEST_NAME = "manifest.jsonl"
LABEL_DIRS = ("AD", "MCI", "HC")


@dataclass(frozen=True)
class SampleRecord:
    label: str
    case_dir: Path
    sample_dir: Path


@dataclass(frozen=True)
class SchemeConfig:
    scheme_id: int
    scheme_name: str
    a_video_class: str
    a_video: float
    b_video: float
    a_audio_class: str
    a_audio: float
    b_audio: float
    a_text_class: str
    a_text: float
    b_text: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch-generate aligned cross-combination degradation schemes for every valid CogPic sample."
    )
    parser.add_argument("--root-dir", type=Path, default=DEFAULT_ROOT_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--base-seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--b-video",
        type=float,
        default=1.0,
        help="Fixed video severity b in [0, 1] for all generated schemes.",
    )
    parser.add_argument(
        "--b-audio",
        type=float,
        default=1.0,
        help="Fixed audio severity b in [0, 1] for all generated schemes.",
    )
    parser.add_argument(
        "--b-text",
        type=float,
        default=1.0,
        help="Fixed text severity b in [0, 1] for all generated schemes.",
    )
    parser.add_argument(
        "--manifest-name",
        type=str,
        default=DEFAULT_MANIFEST_NAME,
        help="Filename for the generated manifest under output-root.",
    )
    parser.add_argument(
        "--schemes-per-sample",
        type=int,
        default=5,
        help="Number of degradation schemes to sample from the 64 candidates for each valid sample.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite each existing degrade_xx output directory if it already exists.",
    )
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument(
        "--materialize-output",
        dest="materialize_output",
        action="store_true",
        help="Write degraded sample directories under output-root. Default is metadata-only.",
    )
    output_group.add_argument(
        "--metadata-only",
        dest="materialize_output",
        action="store_false",
        help="Only write the manifest/meta file and skip degraded sample directories. This is the default mode.",
    )
    parser.set_defaults(materialize_output=False)
    return parser.parse_args()


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def discover_samples(root_dir: Path) -> List[SampleRecord]:
    records: List[SampleRecord] = []
    for label in LABEL_DIRS:
        label_dir = root_dir / label
        if not label_dir.is_dir():
            continue

        case_dirs = sorted((path for path in label_dir.iterdir() if path.is_dir()), key=lambda p: p.name)
        for case_dir in case_dirs:
            sample_dirs = sorted((path for path in case_dir.iterdir() if path.is_dir()), key=lambda p: p.name)
            for sample_dir in sample_dirs:
                try:
                    validate_inputs(sample_dir)
                except (FileNotFoundError, RuntimeError):
                    continue
                records.append(SampleRecord(label=label, case_dir=case_dir, sample_dir=sample_dir))
    return records


def build_scheme_configs(
    fixed_b_video: float,
    fixed_b_audio: float,
    fixed_b_text: float,
) -> List[SchemeConfig]:
    # activation_a controls how many degradation types are active in each modality.
    # We enumerate 5 explicit activation classes corresponding to 0/1/2/3/4 active degradation types.
    activation_levels = [
        ("a0", 0.00),
        ("a1", 0.25),
        ("a2", 0.50),
        ("a3", 0.75),
        ("a4", 1.00),
    ]

    fixed_b_video = clamp(fixed_b_video)
    fixed_b_audio = clamp(fixed_b_audio)
    fixed_b_text = clamp(fixed_b_text)

    schemes: List[SchemeConfig] = []
    scheme_id = 1
    for video_class, a_video in activation_levels:
        for audio_class, a_audio in activation_levels:
            for text_class, a_text in activation_levels:
                schemes.append(
                    SchemeConfig(
                        scheme_id=scheme_id,
                        scheme_name=f"{video_class}_{audio_class}_{text_class}",
                        a_video_class=video_class,
                        a_video=a_video,
                        b_video=fixed_b_video,
                        a_audio_class=audio_class,
                        a_audio=a_audio,
                        b_audio=fixed_b_audio,
                        a_text_class=text_class,
                        a_text=a_text,
                        b_text=fixed_b_text,
                    )
                )
                scheme_id += 1
    return schemes


def stable_seed(sample_dir: Path, scheme_id: int, base_seed: int) -> int:
    digest = hashlib.sha256(f"{sample_dir}|{scheme_id}|{base_seed}".encode("utf-8")).hexdigest()
    seed_offset = int(digest[:8], 16)
    return int((base_seed + seed_offset) % 2_147_483_647)


def select_scheme_configs_for_sample(
    record: SampleRecord,
    scheme_configs: List[SchemeConfig],
    schemes_per_sample: int,
    base_seed: int,
) -> List[SchemeConfig]:
    if schemes_per_sample <= 0:
        raise ValueError("--schemes-per-sample must be a positive integer.")

    if not scheme_configs:
        return []

    sample_count = min(schemes_per_sample, len(scheme_configs))
    selector_seed = stable_seed(record.sample_dir, 0, base_seed)
    rng = random.Random(selector_seed)
    selected = rng.sample(scheme_configs, sample_count)
    return sorted(selected, key=lambda scheme: scheme.scheme_id)


def output_dir_for_sample(output_root: Path, record: SampleRecord, scheme_id: int) -> Path:
    return output_root / record.label / record.case_dir.name / record.sample_dir.name / f"degrade_{scheme_id:02d}"


def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    minutes, secs = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 0:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def render_progress(
    completed: int,
    total: int,
    start_time: float,
    record: SampleRecord | None = None,
    scheme: SchemeConfig | None = None,
    bar_width: int = 28,
) -> str:
    total = max(total, 1)
    completed = max(0, min(completed, total))
    ratio = completed / total
    filled = int(round(ratio * bar_width))
    bar = "#" * filled + "-" * max(0, bar_width - filled)
    elapsed = max(0.0, time.time() - start_time)
    eta_seconds = 0.0 if completed <= 0 else elapsed * (total - completed) / completed
    prefix = f"[{bar}] {completed}/{total} {ratio * 100:5.1f}%"
    timing = f" elapsed={format_duration(elapsed)} eta={format_duration(eta_seconds)}"
    if record is None or scheme is None:
        return prefix + timing
    current = f" current={record.label}/{record.case_dir.name}/{record.sample_dir.name}::{scheme.scheme_name}"
    return prefix + timing + current


def iter_manifest_records(
    records: Iterable[SampleRecord],
    scheme_configs: List[SchemeConfig],
    output_root: Path,
    base_seed: int,
    overwrite: bool,
    materialize_output: bool,
    schemes_per_sample: int,
) -> Iterable[tuple[SampleRecord, SchemeConfig, Dict[str, object]]]:
    for record in records:
        selected_scheme_configs = select_scheme_configs_for_sample(
            record=record,
            scheme_configs=scheme_configs,
            schemes_per_sample=schemes_per_sample,
            base_seed=base_seed,
        )
        for scheme in selected_scheme_configs:
            seed = stable_seed(record.sample_dir, scheme.scheme_id, base_seed)
            output_dir = output_dir_for_sample(output_root, record, scheme.scheme_id)

            result = simulate_sample(
                sample_dir=record.sample_dir,
                output_dir=output_dir,
                video_activation=scheme.a_video,
                video_severity=scheme.b_video,
                audio_activation=scheme.a_audio,
                audio_severity=scheme.b_audio,
                text_activation=scheme.a_text,
                text_severity=scheme.b_text,
                seed=seed,
                overwrite=overwrite,
                materialize_output=materialize_output,
            )

            yield (
                record,
                scheme,
                {
                    "label": record.label,
                    "case_id": record.case_dir.name,
                    "sample_id": record.sample_dir.name,
                    "source_sample_dir": str(record.sample_dir),
                    "active_video_degradation_types": result["active_video_degradation_types"],
                    "active_audio_degradation_types": result["active_audio_degradation_types"],
                    "active_text_degradation_types": result["active_text_degradation_types"],
                    "a_video_class": scheme.a_video_class,
                    "a_video": round(scheme.a_video, 4),
                    "b_video": round(scheme.b_video, 4),
                    "a_audio_class": scheme.a_audio_class,
                    "a_audio": round(scheme.a_audio, 4),
                    "b_audio": round(scheme.b_audio, 4),
                    "a_text_class": scheme.a_text_class,
                    "a_text": round(scheme.a_text, 4),
                    "b_text": round(scheme.b_text, 4),
                    "target_q_video": result["target_q_video"],
                    "target_q_audio": result["target_q_audio"],
                    "target_q_text": result["target_q_text"],
                    "final_q_video": result["final_q_video"],
                    "final_q_audio": result["final_q_audio"],
                    "final_q_text": result["final_q_text"],
                    "quality_annotation": result["quality_annotation"],
                },
            )


def write_manifest(output_root: Path, manifest_name: str, rows: Iterable[Dict[str, object]]) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / manifest_name
    with manifest_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return manifest_path


def main() -> None:
    args = parse_args()
    root_dir = args.root_dir
    output_root = args.output_root

    records = discover_samples(root_dir)
    if not records:
        raise RuntimeError(f"No valid samples found under: {root_dir}")

    scheme_configs = build_scheme_configs(
        fixed_b_video=args.b_video,
        fixed_b_audio=args.b_audio,
        fixed_b_text=args.b_text,
    )
    schemes_per_sample = min(args.schemes_per_sample, len(scheme_configs))
    if schemes_per_sample <= 0:
        raise ValueError("--schemes-per-sample must be a positive integer.")

    print(f"[Info] root_dir={root_dir}")
    print(f"[Info] valid_samples={len(records)}")
    print(f"[Info] candidate_scheme_levels={len(scheme_configs)}")
    print(f"[Info] schemes_per_sample={schemes_per_sample}")
    print(f"[Info] total_outputs={len(records) * schemes_per_sample}")
    print(f"[Info] materialize_output={args.materialize_output}")
    print(
        "[Info] fixed_b="
        f"(video={clamp(args.b_video):.2f}, audio={clamp(args.b_audio):.2f}, text={clamp(args.b_text):.2f})"
    )

    total_outputs = len(records) * schemes_per_sample
    start_time = time.time()
    rows: List[Dict[str, object]] = []
    row_iter = iter_manifest_records(
        records=records,
        scheme_configs=scheme_configs,
        output_root=output_root,
        base_seed=args.base_seed,
        overwrite=args.overwrite,
        materialize_output=args.materialize_output,
        schemes_per_sample=schemes_per_sample,
    )

    for output_index, (record, scheme, row) in enumerate(row_iter, start=1):
        rows.append(row)
        progress_line = render_progress(
            completed=output_index,
            total=total_outputs,
            start_time=start_time,
            record=record,
            scheme=scheme,
        )
        sys.stdout.write("\r" + progress_line)
        sys.stdout.flush()

    if total_outputs > 0:
        sys.stdout.write("\n")
        sys.stdout.flush()

    manifest_path = write_manifest(output_root, args.manifest_name, rows)

    summary = {
        "root_dir": str(root_dir),
        "output_root": str(output_root),
        "valid_samples": len(records),
        "candidate_scheme_levels": len(scheme_configs),
        "schemes_per_sample": schemes_per_sample,
        "total_outputs": len(rows),
        "materialize_output": args.materialize_output,
        "manifest_path": str(manifest_path),
        "fixed_b": {
            "video": round(clamp(args.b_video), 4),
            "audio": round(clamp(args.b_audio), 4),
            "text": round(clamp(args.b_text), 4),
        },
        "scheme_configs": [
            {
                "scheme_id": scheme.scheme_id,
                "scheme_name": scheme.scheme_name,
                "a_video_class": scheme.a_video_class,
                "a_video": round(scheme.a_video, 4),
                "b_video": round(scheme.b_video, 4),
                "a_audio_class": scheme.a_audio_class,
                "a_audio": round(scheme.a_audio, 4),
                "b_audio": round(scheme.b_audio, 4),
                "a_text_class": scheme.a_text_class,
                "a_text": round(scheme.a_text, 4),
                "b_text": round(scheme.b_text, 4),
            }
            for scheme in scheme_configs
        ],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
