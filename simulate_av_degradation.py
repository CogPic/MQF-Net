from __future__ import annotations

import argparse
import difflib
import json
import math
import random
import re
import shutil
import unicodedata
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

try:
    import soundfile as sf
except ImportError:  # pragma: no cover
    sf = None

try:
    from scipy import ndimage
except ImportError:  # pragma: no cover
    ndimage = None

try:
    from scipy import signal
except ImportError:  # pragma: no cover
    signal = None


IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")
DEGRADATION_TYPES = ("blur", "lighting", "shift", "occlusion")
AUDIO_DEGRADATION_TYPES = ("noise", "attenuation", "reverb", "dropout")
TEXT_DEGRADATION_TYPES = ("homophone", "deletion", "pause", "repetition")

DEFAULT_SAMPLE_DIR = Path(r"E:\Low-Quality_and_Missing-Modality\Test\MCI\MCI_subj_002_1_78_1_24_19\pic_1")
DEFAULT_OUTPUT_DIR = Path(r"E:\Low-Quality_and_Missing-Modality\degraded_sample")

DEFAULT_VIDEO_ACTIVATION_A= 1
DEFAULT_VIDEO_SEVERITY_B = 1
DEFAULT_AUDIO_ACTIVATION_A = 1
DEFAULT_AUDIO_SEVERITY_B = 1
DEFAULT_TEXT_ACTIVATION_A = 1
DEFAULT_TEXT_SEVERITY_B = 1

DEFAULT_SEED = 7
TARGET_PRIORS = {
    "left_eye": (0.35, 0.38),
    "right_eye": (0.65, 0.38),
    "nose": (0.50, 0.55),
    "mouth": (0.50, 0.74),
}
ROI_WEIGHTS = {
    "left_eye": 0.25,
    "right_eye": 0.25,
    "nose": 0.15,
    "mouth": 0.35,
}
ROI_SIZES = {
    "left_eye": (0.18, 0.12),
    "right_eye": (0.18, 0.12),
    "nose": (0.16, 0.16),
    "mouth": (0.28, 0.18),
}
VIDEO_TARGET_Q_LEVELS = [
    ("clean", 0.00),
    ("good", 0.08),
    ("medium", 0.45),
    ("poor", 0.92),
]
AUDIO_TARGET_Q_LEVELS = [
    ("clean", 0.00),
    ("good", 0.08),
    ("medium", 0.38),
    ("poor", 0.88),
]
TEXT_TARGET_Q_LEVELS = [
    ("clean", 0.00),
    ("good", 0.08),
    ("medium", 0.38),
    ("poor", 0.88),
]
QUALITY_LABEL_ZH_MAP = {
    "clean": "好",
    "good": "好",
    "medium": "中",
    "poor": "差",
}
VIDEO_REASON_MAP = {
    "blur": "画质模糊",
    "lighting": "光照不均衡",
    "shift": "人脸偏移",
    "occlusion": "存在遮挡",
}
AUDIO_REASON_MAP = {
    "noise": "背景噪声大",
    "attenuation": "语音音量低",
    "reverb": "存在混响",
    "dropout": "存在掉话/断续",
}

TEXT_FILLER_OPTIONS = ("嗯", "呃", "那个", "这个", "就是", "然后", "……")
TEXT_WORD_HOMOPHONES = {
    "盘子": ("牌子",),
    "厨房": ("厨方",),
    "橱柜": ("厨柜",),
    "饼干罐": ("饼干灌",),
    "梯子": ("提子",),
    "洗碗": ("西碗",),
    "水槽": ("水曹",),
    "水龙头": ("水笼头",),
    "窗帘": ("窗连",),
    "地板": ("地版",),
    "积水": ("鸡水",),
    "窗户": ("窗护",),
    "小孩": ("小还",),
    "男孩": ("南孩",),
    "女孩": ("女还",),
    "妈妈": ("麻麻",),
    "湖边": ("胡边",),
    "野餐": ("也餐",),
    "野餐垫": ("野餐店",),
    "帐篷": ("账篷",),
    "帆船": ("翻船",),
    "风筝": ("风争",),
    "旗杆": ("旗竿",),
    "小狗": ("小苟",),
    "树下": ("数下",),
    "房子": ("防子",),
    "汽车": ("气车",),
    "公交车": ("工交车",),
    "救护车": ("旧货车", "就护车"),
    "红绿灯": ("洪绿灯",),
    "斑马线": ("班马线",),
    "担架": ("单价",),
    "警察": ("景察",),
    "交警": ("焦警",),
    "伤员": ("商员",),
    "医生": ("一生",),
    "护士": ("护事",),
    "病人": ("并人",),
    "司机": ("四机",),
    "车祸": ("车货",),
    "马路": ("马录",),
    "路口": ("路扣",),
    "左边": ("佐边",),
    "右边": ("又边",),
}
TEXT_CHAR_HOMOPHONES = {
    "在": ("再", "载"),
    "再": ("在",),
    "做": ("坐", "作"),
    "坐": ("做", "座"),
    "是": ("事", "市", "式"),
    "事": ("是", "室"),
    "这": ("着", "浙"),
    "着": ("这", "者"),
    "那": ("哪", "纳"),
    "哪": ("那",),
    "洗": ("喜", "西"),
    "碗": ("晚", "婉"),
    "梯": ("提",),
    "罐": ("灌",),
    "槽": ("曹",),
    "龙": ("笼",),
    "窗": ("疮",),
    "帘": ("连",),
    "地": ("弟",),
    "积": ("鸡",),
    "湖": ("胡",),
    "野": ("也",),
    "帐": ("账",),
    "篷": ("蓬",),
    "船": ("传",),
    "风": ("封",),
    "筝": ("争",),
    "旗": ("其",),
    "狗": ("苟",),
    "警": ("景",),
    "灯": ("登",),
    "斑": ("班",),
    "担": ("单",),
    "架": ("价",),
    "伤": ("商",),
    "护": ("户",),
    "救": ("旧",),
    "祸": ("货",),
    "左": ("佐",),
    "右": ("又",),
    "车": ("扯",),
    "医": ("一",),
    "病": ("并",),
    "厨": ("橱",),
    "房": ("防",),
    "妈": ("麻",),
    "孩": ("还",),
    "路": ("录",),
    "口": ("扣",),
    "上": ("尚",),
    "下": ("夏",),
    "人": ("仁",),
}
TEXT_SEGMENT_LEXICON = set(TEXT_WORD_HOMOPHONES) | {
    "这个", "那个", "这里", "那里", "这边", "那边", "左边", "右边",
    "上面", "下面", "旁边", "前面", "后面", "中间", "外面",
    "厨房", "橱柜", "柜门", "饼干罐", "梯子", "洗碗", "盘子", "水槽", "水龙头",
    "窗户", "窗帘", "地板", "积水", "洗碗池", "男孩", "女孩", "小孩", "妈妈",
    "站着", "拿着", "扶着", "够东西", "流出来",
    "湖边", "野餐", "野餐垫", "帐篷", "帆船", "风筝", "旗杆", "小狗",
    "树下", "草地", "房子", "坐着", "聊天", "放风筝", "看风景",
    "汽车", "公交车", "救护车", "红绿灯", "斑马线", "担架", "警察", "交警",
    "医生", "护士", "病人", "伤员", "司机", "车祸", "马路", "路口", "行人",
    "躺着", "抬着", "围观", "人行道",
}
MAX_TEXT_PHRASE_LEN = max(len(item) for item in TEXT_SEGMENT_LEXICON)


@dataclass
class DegradationEvent:
    degradation_type: str
    start_frame: int
    end_frame: int
    peak_strength: float
    params: Dict[str, Any]


@dataclass
class QualitySummary:
    quality_q_video: float
    frame_quality: List[float]
    frame_blur: List[float]
    frame_lighting: List[float]
    frame_roi_visibility: Dict[str, List[float]]


@dataclass
class AudioDegradationEvent:
    degradation_type: str
    start_sample: int
    end_sample: int
    peak_strength: float
    params: Dict[str, Any]


@dataclass
class AudioQualitySummary:
    quality_q_audio: float
    audio_step_seconds: float
    chunk_quality: List[float]
    chunk_noise: List[float]
    chunk_attenuation: List[float]
    chunk_reverb: List[float]
    chunk_dropout: List[float]


@dataclass
class TextSurfaceUnit:
    text: str
    kind: str
    degradable: bool


@dataclass
class TextDegradationEvent:
    degradation_type: str
    start_unit: int
    end_unit: int
    peak_strength: float
    params: Dict[str, Any]


@dataclass
class TextQualitySummary:
    quality_q_text: float
    unit_quality: List[float]
    unit_homophone: List[float]
    unit_deletion: List[float]
    unit_pause: List[float]
    pause_insertions: List[str]
    unit_repetition: List[float]
    repetition_insertions: List[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate temporally continuous video degradation events for a CogPic sample."
    )
    parser.add_argument(
        "--sample-dir",
        type=Path,
        default=DEFAULT_SAMPLE_DIR,
        help="Sample directory containing frames_face, audio.wav, and audio.txt.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where the degraded sample will be written.",
    )
    parser.add_argument(
        "--a-video",
        "--a",
        dest="a_video",
        type=float,
        default=DEFAULT_VIDEO_ACTIVATION_A,
        help="Video activation parameter in [0, 1]. 0 means no degradation, 1 means all four video degradations are active.",
    )
    parser.add_argument(
        "--b-video",
        "--b",
        dest="b_video",
        type=float,
        default=DEFAULT_VIDEO_SEVERITY_B,
        help="Video severity parameter in [0, 1]. Controls duration, amplitude, and spatial extent.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for reproducible degradation plans.",
    )
    parser.add_argument(
        "--a-audio",
        type=float,
        default=DEFAULT_AUDIO_ACTIVATION_A,
        help="Audio activation parameter in [0, 1]. Controls how many audio degradations are active.",
    )
    parser.add_argument(
        "--b-audio",
        type=float,
        default=DEFAULT_AUDIO_SEVERITY_B,
        help="Audio severity parameter in [0, 1]. Controls audio duration, amplitude, and temporal extent.",
    )
    parser.add_argument(
        "--a-text",
        type=float,
        default=DEFAULT_TEXT_ACTIVATION_A,
        help="Text activation parameter in [0, 1]. Controls how many text degradations are active.",
    )
    parser.add_argument(
        "--b-text",
        type=float,
        default=DEFAULT_TEXT_SEVERITY_B,
        help="Text severity parameter in [0, 1]. Controls text corruption ratio and fluency damage.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output directory if it already exists.",
    )
    return parser.parse_args()


def _natural_key(path: Path) -> List[object]:
    parts = re.split(r"(\d+)", path.name)
    return [int(part) if part.isdigit() else part.lower() for part in parts]


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def lerp(start: float, end: float, alpha: float) -> float:
    return start + (end - start) * alpha


def smoothstep01(value: float) -> float:
    value = clamp(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def envelope_at(position: float) -> float:
    rise = 0.2
    hold_end = 0.8
    position = clamp(position, 0.0, 1.0)
    if position <= rise:
        return smoothstep01(position / rise)
    if position >= hold_end:
        return smoothstep01((1.0 - position) / (1.0 - hold_end))
    return 1.0


def classify_target_q(severity: float, modality: str) -> str:
    severity = clamp(severity, 0.0, 1.0)
    if modality == "video":
        levels = VIDEO_TARGET_Q_LEVELS
    elif modality == "audio":
        levels = AUDIO_TARGET_Q_LEVELS
    else:
        levels = TEXT_TARGET_Q_LEVELS

    boundaries = [
        (levels[idx][1] + levels[idx + 1][1]) / 2.0
        for idx in range(len(levels) - 1)
    ]
    if severity < boundaries[0]:
        return levels[0][0]
    if severity < boundaries[1]:
        return levels[1][0]
    if severity < boundaries[2]:
        return levels[2][0]
    return levels[3][0]


def classify_final_q(quality_score: float, modality: str) -> str:
    degradation_score = 1.0 - clamp(quality_score, 0.0, 1.0)
    return classify_target_q(degradation_score, modality)


def to_quality_label_zh(level: str) -> str:
    return QUALITY_LABEL_ZH_MAP.get(level, "中")


def mean_or_zero(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def flatten_mean(values: Iterable[Sequence[float]]) -> float:
    flattened: List[float] = []
    for chunk in values:
        flattened.extend(chunk)
    return mean_or_zero(flattened)


def robust_quality_pool(
    values: Sequence[float],
    mean_weight: float = 0.7,
    worst_ratio: float = 0.2,
) -> float:
    if not values:
        return 1.0
    clipped = [clamp(float(value), 0.0, 1.0) for value in values]
    overall_mean = float(sum(clipped) / len(clipped))
    sorted_values = sorted(clipped)
    worst_count = max(1, int(math.ceil(len(sorted_values) * clamp(worst_ratio, 0.05, 1.0))))
    worst_mean = float(sum(sorted_values[:worst_count]) / worst_count)
    mix = clamp(mean_weight, 0.0, 1.0)
    return clamp(mix * overall_mean + (1.0 - mix) * worst_mean, 0.0, 1.0)


def summarize_video_event_scores(
    events: Sequence[DegradationEvent],
    num_frames: int,
) -> Dict[str, float]:
    scores = {name: 0.0 for name in DEGRADATION_TYPES}
    total_frames = max(1, num_frames)
    for event in events:
        span = max(1, event.end_frame - event.start_frame + 1)
        contribution = clamp((span / total_frames) * float(event.peak_strength), 0.0, 1.0)
        scores[event.degradation_type] = clamp(scores.get(event.degradation_type, 0.0) + contribution, 0.0, 1.0)
    return scores


def summarize_audio_reason_scores(summary: AudioQualitySummary) -> Dict[str, float]:
    return {
        "noise": mean_or_zero(summary.chunk_noise),
        "attenuation": mean_or_zero(summary.chunk_attenuation),
        "reverb": mean_or_zero(summary.chunk_reverb),
        "dropout": mean_or_zero(summary.chunk_dropout),
    }


def summarize_text_reason_scores(summary: TextQualitySummary) -> Dict[str, float]:
    return {
        "homophone": mean_or_zero(summary.unit_homophone),
        "deletion": mean_or_zero(summary.unit_deletion),
        "pause": mean_or_zero(summary.unit_pause),
        "repetition": mean_or_zero(summary.unit_repetition),
    }


def pick_reason_from_scores(
    label_zh: str,
    quality_score: float,
    scores: Dict[str, float],
    reason_map: Dict[str, str],
    clean_threshold: float = 0.12,
    combo_threshold: float = 0.20,
    combo_ratio: float = 0.72,
) -> str:
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    top_name, top_score = ranked[0] if ranked else ("", 0.0)
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0

    if label_zh == "好" and quality_score >= 0.82 and top_score < clean_threshold:
        return "无明显异常"

    if top_score < clean_threshold:
        return "无明显异常" if label_zh == "好" else "多项组合"

    if (
        label_zh != "好"
        and top_score >= combo_threshold
        and second_score >= combo_threshold
        and second_score >= top_score * combo_ratio
    ):
        return "多项组合"

    return reason_map.get(top_name, "多项组合")


def build_video_annotation(
    quality_summary: QualitySummary,
    events: Sequence[DegradationEvent],
) -> Dict[str, Any]:
    internal_level = classify_final_q(quality_summary.quality_q_video, modality="video")
    label_zh = to_quality_label_zh(internal_level)
    event_scores = summarize_video_event_scores(events, num_frames=max(1, len(quality_summary.frame_quality)))
    visibility_penalty = 1.0 - flatten_mean(quality_summary.frame_roi_visibility.values())
    reason_scores = {
        "blur": 0.65 * mean_or_zero(quality_summary.frame_blur) + 0.35 * event_scores["blur"],
        "lighting": 0.65 * mean_or_zero(quality_summary.frame_lighting) + 0.35 * event_scores["lighting"],
        "shift": 0.70 * event_scores["shift"] + 0.30 * visibility_penalty,
        "occlusion": 0.70 * event_scores["occlusion"] + 0.30 * visibility_penalty,
    }
    reason = pick_reason_from_scores(
        label_zh=label_zh,
        quality_score=quality_summary.quality_q_video,
        scores=reason_scores,
        reason_map=VIDEO_REASON_MAP,
    )
    if reason == "画质模糊" and quality_summary.quality_q_video < 0.38:
        reason = "人脸清晰度差"
    return {
        "视频质量等级": label_zh,
        "视频质量理由": reason,
        "video_quality_score": quality_summary.quality_q_video,
        "video_reason_scores": {key: round(value, 4) for key, value in reason_scores.items()},
    }


def build_audio_annotation(summary: AudioQualitySummary) -> Dict[str, Any]:
    internal_level = classify_final_q(summary.quality_q_audio, modality="audio")
    label_zh = to_quality_label_zh(internal_level)
    reason_scores = summarize_audio_reason_scores(summary)
    reason = pick_reason_from_scores(
        label_zh=label_zh,
        quality_score=summary.quality_q_audio,
        scores=reason_scores,
        reason_map=AUDIO_REASON_MAP,
    )
    return {
        "音频质量等级": label_zh,
        "音频质量理由": reason,
        "audio_quality_score": summary.quality_q_audio,
        "audio_reason_scores": {key: round(value, 4) for key, value in reason_scores.items()},
    }


def build_text_annotation(summary: TextQualitySummary) -> Dict[str, Any]:
    internal_level = classify_final_q(summary.quality_q_text, modality="text")
    label_zh = to_quality_label_zh(internal_level)
    reason_scores = summarize_text_reason_scores(summary)
    ranked = sorted(reason_scores.items(), key=lambda item: item[1], reverse=True)
    top_name, top_score = ranked[0] if ranked else ("", 0.0)
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0

    if label_zh == "好" and summary.quality_q_text >= 0.86 and top_score < 0.10:
        reason = "无明显异常"
    elif top_score < 0.12:
        reason = "无明显异常" if label_zh == "好" else "语义不连贯"
    elif (
        label_zh != "好"
        and top_score >= 0.20
        and second_score >= 0.18
        and second_score >= top_score * 0.72
    ):
        reason = "多项组合"
    elif top_name == "homophone":
        reason = "存在同音词错误"
    elif top_name == "deletion":
        reason = "存在片段缺失" if top_score >= 0.35 else "存在词语缺失"
    else:
        reason = "语义不连贯"

    return {
        "文本质量等级": label_zh,
        "文本质量理由": reason,
        "text_quality_score": summary.quality_q_text,
        "text_reason_scores": {key: round(value, 4) for key, value in reason_scores.items()},
    }


def build_quality_annotation(
    quality_summary: QualitySummary,
    events: Sequence[DegradationEvent],
    audio_quality_summary: AudioQualitySummary,
    text_quality_summary: TextQualitySummary,
) -> Dict[str, Any]:
    video_annotation = build_video_annotation(quality_summary, events)
    audio_annotation = build_audio_annotation(audio_quality_summary)
    text_annotation = build_text_annotation(text_quality_summary)
    return {
        "视频质量等级": video_annotation["视频质量等级"],
        "视频质量理由": video_annotation["视频质量理由"],
        "音频质量等级": audio_annotation["音频质量等级"],
        "音频质量理由": audio_annotation["音频质量理由"],
        "文本质量等级": text_annotation["文本质量等级"],
        "文本质量理由": text_annotation["文本质量理由"],
        "_debug": {
            "video_quality_score": video_annotation["video_quality_score"],
            "video_reason_scores": video_annotation["video_reason_scores"],
            "audio_quality_score": audio_annotation["audio_quality_score"],
            "audio_reason_scores": audio_annotation["audio_reason_scores"],
            "text_quality_score": text_annotation["text_quality_score"],
            "text_reason_scores": text_annotation["text_reason_scores"],
        },
    }


def validate_inputs(sample_dir: Path) -> Tuple[Path, Path, Path]:
    frames_dir = sample_dir / "frames_face"
    audio_path = sample_dir / "audio.wav"
    text_path = sample_dir / "audio.txt"
    if not sample_dir.is_dir():
        raise FileNotFoundError(f"Sample directory not found: {sample_dir}")
    if not frames_dir.is_dir():
        raise FileNotFoundError(f"frames_face not found: {frames_dir}")
    if not audio_path.is_file():
        raise FileNotFoundError(f"audio.wav not found: {audio_path}")
    if not text_path.is_file():
        raise FileNotFoundError(f"audio.txt not found: {text_path}")
    return frames_dir, audio_path, text_path


def collect_frame_paths(frames_dir: Path) -> List[Path]:
    frame_paths = sorted(
        (path for path in frames_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES),
        key=_natural_key,
    )
    if not frame_paths:
        raise RuntimeError(f"No image frames found in: {frames_dir}")
    return frame_paths


def load_frames(frame_paths: Sequence[Path]) -> List[np.ndarray]:
    frames: List[np.ndarray] = []
    for path in frame_paths:
        with Image.open(path) as image:
            frames.append(np.array(image.convert("RGB"), dtype=np.uint8))
    return frames


def load_audio_waveform(audio_path: Path) -> Tuple[np.ndarray, int]:
    if sf is not None:
        waveform, sample_rate = sf.read(str(audio_path), always_2d=False)
        if waveform.ndim == 2:
            waveform = waveform.mean(axis=1)
        waveform = waveform.astype(np.float32)
        peak = float(np.max(np.abs(waveform))) if waveform.size > 0 else 0.0
        if peak > 1.0:
            waveform = waveform / peak
        return waveform, int(sample_rate)

    with wave.open(str(audio_path), "rb") as wav_file:
        num_channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        num_frames = wav_file.getnframes()
        audio_bytes = wav_file.readframes(num_frames)

    dtype_map = {1: np.int8, 2: np.int16, 4: np.int32}
    if sample_width not in dtype_map:
        raise ValueError(f"Unsupported WAV sample width: {sample_width}")

    waveform = np.frombuffer(audio_bytes, dtype=dtype_map[sample_width]).astype(np.float32)
    if num_channels > 1:
        waveform = waveform.reshape(-1, num_channels).mean(axis=1)

    scale = float(np.iinfo(dtype_map[sample_width]).max)
    waveform = waveform / max(scale, 1.0)
    return waveform.astype(np.float32), int(sample_rate)


def save_audio_waveform(audio_path: Path, waveform: np.ndarray, sample_rate: int) -> None:
    clipped = np.clip(waveform, -1.0, 1.0).astype(np.float32)
    if sf is not None:
        sf.write(str(audio_path), clipped, sample_rate)
        return

    pcm = (clipped * np.iinfo(np.int16).max).astype(np.int16)
    with wave.open(str(audio_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())


def choose_active_types(activation: float, rng: random.Random) -> List[str]:
    activation = clamp(activation, 0.0, 1.0)
    if activation <= 0.0:
        return []
    num_active = min(len(DEGRADATION_TYPES), max(1, math.ceil(activation * len(DEGRADATION_TYPES))))
    return sorted(rng.sample(list(DEGRADATION_TYPES), num_active))


def sample_event_window(num_frames: int, severity: float, rng: random.Random) -> Tuple[int, int]:
    duration_ratio = lerp(0.12, 0.55, severity) * rng.uniform(0.9, 1.1)
    duration_ratio = clamp(duration_ratio, 0.08, 0.8)
    duration = max(6, min(num_frames, int(round(num_frames * duration_ratio))))
    if duration >= num_frames:
        return 0, num_frames - 1
    start = rng.randint(0, num_frames - duration)
    end = start + duration - 1
    return start, end


def build_event(
    degradation_type: str,
    num_frames: int,
    frame_size: Tuple[int, int],
    severity: float,
    rng: random.Random,
) -> DegradationEvent:
    width, height = frame_size
    start_frame, end_frame = sample_event_window(num_frames, severity, rng)
    peak_strength = clamp(lerp(0.35, 1.0, severity) * rng.uniform(0.9, 1.05), 0.0, 1.0)

    if degradation_type == "blur":
        blur_mode = rng.choice(["motion", "gaussian"])
        params = {
            "blur_mode": blur_mode,
            "kernel_size": int(round(lerp(5, 25, severity))),
            "sigma": round(lerp(0.6, 4.0, severity), 3),
            "angle_deg": round(rng.uniform(-70.0, 70.0), 3),
        }
    elif degradation_type == "lighting":
        lighting_mode = rng.choice(["darken", "brighten"])
        params = {
            "lighting_mode": lighting_mode,
            "brightness_delta": round(lerp(0.18, 0.7, severity), 3),
            "contrast_delta": round(lerp(0.05, 0.35, severity), 3),
        }
    elif degradation_type == "shift":
        direction = rng.choice(
            [
                (-1.0, 0.0),
                (1.0, 0.0),
                (0.0, -1.0),
                (0.0, 1.0),
                (-0.75, 0.55),
                (0.75, 0.55),
                (-0.75, -0.55),
                (0.75, -0.55),
            ]
        )
        params = {
            "direction": direction,
            "max_dx": int(round(lerp(0.03, 0.22, severity) * width)),
            "max_dy": int(round(lerp(0.02, 0.18, severity) * height)),
        }
    elif degradation_type == "occlusion":
        target = rng.choice(list(TARGET_PRIORS.keys()))
        entry_side = choose_entry_side(target, rng)
        params = {
            "target": target,
            "entry_side": entry_side,
            "shape": rng.choice(["rectangle", "ellipse"]),
            "width_ratio": round(lerp(0.12, 0.34, severity), 3),
            "height_ratio": round(lerp(0.10, 0.26, severity), 3),
            "color": random_occluder_color(rng),
        }
    else:  # pragma: no cover
        raise ValueError(f"Unsupported degradation type: {degradation_type}")

    return DegradationEvent(
        degradation_type=degradation_type,
        start_frame=start_frame,
        end_frame=end_frame,
        peak_strength=peak_strength,
        params=params,
    )


def choose_entry_side(target: str, rng: random.Random) -> str:
    if target == "mouth":
        return rng.choice(["bottom", "left", "right"])
    if target == "left_eye":
        return rng.choice(["left", "top"])
    if target == "right_eye":
        return rng.choice(["right", "top"])
    return rng.choice(["top", "left", "right"])


def random_occluder_color(rng: random.Random) -> List[int]:
    palette = [
        [25, 25, 25],
        [52, 52, 52],
        [92, 78, 70],
        [70, 88, 112],
        [108, 86, 60],
    ]
    return list(rng.choice(palette))


def build_degradation_plan(
    num_frames: int,
    frame_size: Tuple[int, int],
    activation: float,
    severity: float,
    rng: random.Random,
) -> List[DegradationEvent]:
    active_types = choose_active_types(activation, rng)
    return [build_event(kind, num_frames, frame_size, severity, rng) for kind in active_types]


def choose_active_audio_types(activation: float, rng: random.Random) -> List[str]:
    activation = clamp(activation, 0.0, 1.0)
    if activation <= 0.0:
        return []
    num_active = min(len(AUDIO_DEGRADATION_TYPES), max(1, math.ceil(activation * len(AUDIO_DEGRADATION_TYPES))))
    return sorted(rng.sample(list(AUDIO_DEGRADATION_TYPES), num_active))


def sample_audio_event_window(
    num_samples: int,
    sample_rate: int,
    severity: float,
    degradation_type: str,
    rng: random.Random,
) -> Tuple[int, int]:
    if degradation_type == "dropout":
        min_ratio, max_ratio = 0.04, 0.22
    elif degradation_type == "attenuation":
        min_ratio, max_ratio = 0.12, 0.45
    else:
        min_ratio, max_ratio = 0.14, 0.55

    duration_ratio = lerp(min_ratio, max_ratio, severity) * rng.uniform(0.9, 1.1)
    duration_ratio = clamp(duration_ratio, min_ratio * 0.8, min(0.9, max_ratio * 1.1))
    duration = int(round(num_samples * duration_ratio))
    duration = max(int(0.25 * sample_rate), min(num_samples, duration))

    if duration >= num_samples:
        return 0, num_samples - 1

    start = rng.randint(0, num_samples - duration)
    end = start + duration - 1
    return start, end


def build_audio_event(
    degradation_type: str,
    num_samples: int,
    sample_rate: int,
    severity: float,
    rng: random.Random,
) -> AudioDegradationEvent:
    start_sample, end_sample = sample_audio_event_window(
        num_samples=num_samples,
        sample_rate=sample_rate,
        severity=severity,
        degradation_type=degradation_type,
        rng=rng,
    )
    peak_strength = clamp(lerp(0.35, 1.0, severity) * rng.uniform(0.9, 1.05), 0.0, 1.0)

    if degradation_type == "noise":
        params = {
            "noise_color": rng.choice(["white", "lowpass"]),
            "snr_db": round(lerp(22.0, 4.0, severity), 3),
        }
    elif degradation_type == "attenuation":
        params = {
            "min_gain": round(lerp(0.72, 0.18, severity), 3),
            "muffle_strength": round(lerp(0.1, 0.5, severity), 3),
        }
    elif degradation_type == "reverb":
        params = {
            "decay_seconds": round(lerp(0.08, 0.35, severity), 3),
            "wet_ratio": round(lerp(0.18, 0.68, severity), 3),
        }
    elif degradation_type == "dropout":
        params = {
            "residual_gain": round(lerp(0.25, 0.0, severity), 3),
        }
    else:  # pragma: no cover
        raise ValueError(f"Unsupported audio degradation type: {degradation_type}")

    return AudioDegradationEvent(
        degradation_type=degradation_type,
        start_sample=start_sample,
        end_sample=end_sample,
        peak_strength=peak_strength,
        params=params,
    )


def build_audio_degradation_plan(
    num_samples: int,
    sample_rate: int,
    activation: float,
    severity: float,
    rng: random.Random,
) -> List[AudioDegradationEvent]:
    active_types = choose_active_audio_types(activation, rng)
    return [
        build_audio_event(kind, num_samples, sample_rate, severity, rng)
        for kind in active_types
    ]


def choose_active_text_types(activation: float, rng: random.Random) -> List[str]:
    activation = clamp(activation, 0.0, 1.0)
    if activation <= 0.0:
        return []
    num_active = min(len(TEXT_DEGRADATION_TYPES), max(1, math.ceil(activation * len(TEXT_DEGRADATION_TYPES))))
    return sorted(rng.sample(list(TEXT_DEGRADATION_TYPES), num_active))


def sample_text_event_window(num_units: int, severity: float, rng: random.Random) -> Tuple[int, int]:
    if num_units <= 0:
        return 0, -1
    duration_ratio = lerp(0.12, 0.58, severity) * rng.uniform(0.9, 1.1)
    duration_ratio = clamp(duration_ratio, 0.08, 0.9)
    duration = max(1, min(num_units, int(round(num_units * duration_ratio))))
    if duration >= num_units:
        return 0, num_units - 1
    start = rng.randint(0, num_units - duration)
    end = start + duration - 1
    return start, end


def build_text_event(
    degradation_type: str,
    num_units: int,
    severity: float,
    rng: random.Random,
) -> TextDegradationEvent:
    start_unit, end_unit = sample_text_event_window(num_units, severity, rng)
    peak_strength = clamp(lerp(0.35, 1.0, severity) * rng.uniform(0.9, 1.05), 0.0, 1.0)

    if degradation_type == "homophone":
        params = {
            "word_probability": round(lerp(0.35, 0.95, severity), 3),
            "char_probability": round(lerp(0.25, 0.85, severity), 3),
        }
    elif degradation_type == "deletion":
        params = {
            "deletion_probability": round(lerp(0.12, 0.82, severity), 3),
        }
    elif degradation_type == "pause":
        params = {
            "pause_probability": round(lerp(0.18, 0.72, severity), 3),
            "filler": rng.choice(TEXT_FILLER_OPTIONS),
            "repeat": int(round(lerp(1.0, 2.6, severity))),
        }
    elif degradation_type == "repetition":
        params = {
            "repeat_probability": round(lerp(0.10, 0.42, severity), 3),
            "extra_repeats": int(round(lerp(1.0, 2.0, severity))),
        }
    else:  # pragma: no cover
        raise ValueError(f"Unsupported text degradation type: {degradation_type}")

    return TextDegradationEvent(
        degradation_type=degradation_type,
        start_unit=start_unit,
        end_unit=end_unit,
        peak_strength=peak_strength,
        params=params,
    )


def build_text_degradation_plan(
    num_units: int,
    activation: float,
    severity: float,
    rng: random.Random,
) -> List[TextDegradationEvent]:
    active_types = choose_active_text_types(activation, rng)
    return [build_text_event(kind, num_units, severity, rng) for kind in active_types]


def text_event_progress(unit_idx: int, event: TextDegradationEvent) -> float | None:
    if unit_idx < event.start_unit or unit_idx > event.end_unit:
        return None
    duration = max(1, event.end_unit - event.start_unit)
    return (unit_idx - event.start_unit) / duration


def _is_text_punctuation(char: str) -> bool:
    category = unicodedata.category(char)
    return category.startswith("P") or category.startswith("S")


def segment_text_units(text: str) -> List[TextSurfaceUnit]:
    units: List[TextSurfaceUnit] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char.isspace():
            start = index
            while index < len(text) and text[index].isspace():
                index += 1
            units.append(TextSurfaceUnit(text=text[start:index], kind="whitespace", degradable=False))
            continue

        if _is_text_punctuation(char):
            units.append(TextSurfaceUnit(text=char, kind="punctuation", degradable=False))
            index += 1
            continue

        if char.isascii() and char.isalnum():
            start = index
            while (
                index < len(text)
                and text[index].isascii()
                and (text[index].isalnum() or text[index] in {"'", "-", "_"})
            ):
                index += 1
            units.append(TextSurfaceUnit(text=text[start:index], kind="word", degradable=True))
            continue

        matched_phrase = ""
        max_len = min(MAX_TEXT_PHRASE_LEN, len(text) - index)
        for phrase_len in range(max_len, 1, -1):
            candidate = text[index : index + phrase_len]
            if candidate in TEXT_SEGMENT_LEXICON:
                matched_phrase = candidate
                break

        if matched_phrase:
            units.append(TextSurfaceUnit(text=matched_phrase, kind="word", degradable=True))
            index += len(matched_phrase)
            continue

        units.append(TextSurfaceUnit(text=char, kind="char", degradable=True))
        index += 1

    return units


def compute_text_effect_tracks(
    units: Sequence[TextSurfaceUnit],
    events: Sequence[TextDegradationEvent],
) -> Dict[str, List[float]]:
    tracks = {
        "homophone": [0.0] * len(units),
        "deletion": [0.0] * len(units),
        "pause": [0.0] * len(units),
        "repetition": [0.0] * len(units),
    }
    for unit_idx in range(len(units)):
        for event in events:
            progress = text_event_progress(unit_idx, event)
            if progress is None:
                continue
            alpha = float(event.peak_strength) * envelope_at(progress)
            tracks[event.degradation_type][unit_idx] = max(tracks[event.degradation_type][unit_idx], alpha)
    return tracks


def maybe_apply_homophone(
    source_text: str,
    alpha: float,
    params: Dict[str, Any],
    rng: random.Random,
) -> str:
    if not source_text or alpha <= 0:
        return source_text

    word_probability = clamp(float(params["word_probability"]) * (0.35 + 0.65 * alpha), 0.0, 0.98)
    if source_text in TEXT_WORD_HOMOPHONES and rng.random() < word_probability:
        return str(rng.choice(TEXT_WORD_HOMOPHONES[source_text]))

    char_probability = clamp(float(params["char_probability"]) * (0.35 + 0.65 * alpha), 0.0, 0.98)
    mutated_chars = list(source_text)
    candidate_positions = [
        idx for idx, char in enumerate(mutated_chars)
        if char in TEXT_CHAR_HOMOPHONES
    ]
    rng.shuffle(candidate_positions)
    changed = False
    for idx in candidate_positions:
        if rng.random() >= char_probability:
            continue
        mutated_chars[idx] = str(rng.choice(TEXT_CHAR_HOMOPHONES[mutated_chars[idx]]))
        changed = True

    if changed:
        return "".join(mutated_chars)
    return source_text


def collapse_ellipsis_runs(text: str) -> str:
    # Normalize any long ellipsis burst back to a single Chinese pause marker.
    return re.sub(r"…{3,}", "……", text)


def apply_text_events(
    source_text: str,
    events: Sequence[TextDegradationEvent],
    seed: int,
) -> Tuple[str, List[TextSurfaceUnit], List[str], List[str], List[str]]:
    units = segment_text_units(source_text)
    if not units:
        return source_text, units, [], [], []

    tracks = compute_text_effect_tracks(units, events)
    event_lookup = {event.degradation_type: event for event in events}
    rng = random.Random(seed + 1009)
    rendered_units: List[str] = []
    pause_insertions = [""] * len(units)
    repetition_insertions = [""] * len(units)
    mutated_units = [unit.text for unit in units]

    for unit_idx, unit in enumerate(units):
        insertion = ""
        pause_event = event_lookup.get("pause")
        pause_alpha = tracks["pause"][unit_idx]
        if pause_event is not None and unit.degradable and pause_alpha > 0:
            insert_probability = clamp(
                float(pause_event.params["pause_probability"]) * (0.35 + 0.65 * pause_alpha),
                0.0,
                0.95,
            )
            if rng.random() < insert_probability:
                filler = str(pause_event.params["filler"])
                repeat = max(1, int(round(float(pause_event.params["repeat"]) * (0.5 + 0.5 * pause_alpha))))
                if filler == "……":
                    repeat = 1
                insertion = filler * repeat
                if filler == "……":
                    previous_text = rendered_units[-1] if rendered_units else ""
                    if previous_text.endswith("…") or unit.text.startswith("…"):
                        insertion = ""
                if insertion:
                    pause_insertions[unit_idx] = insertion
                    rendered_units.append(insertion)

        current_text = unit.text
        if unit.degradable:
            homophone_event = event_lookup.get("homophone")
            homophone_alpha = tracks["homophone"][unit_idx]
            if homophone_event is not None and homophone_alpha > 0:
                current_text = maybe_apply_homophone(current_text, homophone_alpha, homophone_event.params, rng)

            deletion_event = event_lookup.get("deletion")
            deletion_alpha = tracks["deletion"][unit_idx]
            if deletion_event is not None and deletion_alpha > 0:
                delete_probability = clamp(
                    float(deletion_event.params["deletion_probability"]) * (0.35 + 0.65 * deletion_alpha),
                    0.0,
                    0.98,
                )
                if rng.random() < delete_probability:
                    current_text = ""

            mutated_units[unit_idx] = current_text

            repetition_event = event_lookup.get("repetition")
            repetition_alpha = tracks["repetition"][unit_idx]
            if repetition_event is not None and repetition_alpha > 0 and current_text:
                repeat_probability = clamp(
                    float(repetition_event.params["repeat_probability"]) * (0.35 + 0.65 * repetition_alpha),
                    0.0,
                    0.95,
                )
                if unit.kind == "char":
                    repeat_probability *= 0.65
                if rng.random() < repeat_probability:
                    max_extra_repeats = 1 if unit.kind == "char" else 2
                    extra_repeats = max(
                        1,
                        min(
                            max_extra_repeats,
                            int(
                                round(
                                    float(repetition_event.params["extra_repeats"])
                                    * (0.35 + 0.45 * repetition_alpha)
                                )
                            ),
                        ),
                    )
                    separator = " " if unit.text.isascii() and unit.text.isalnum() else ""
                    repeated_tail = separator.join([current_text] * extra_repeats)
                    repetition_insertions[unit_idx] = repeated_tail
                    current_text = f"{current_text}{separator}{repeated_tail}" if repeated_tail else current_text

        rendered_units.append(current_text)

    degraded_text = collapse_ellipsis_runs("".join(rendered_units))
    return degraded_text, units, pause_insertions, repetition_insertions, mutated_units


def compute_text_quality_summary(
    source_units: Sequence[TextSurfaceUnit],
    mutated_units: Sequence[str],
    pause_insertions: Sequence[str],
    repetition_insertions: Sequence[str],
) -> TextQualitySummary:
    if not source_units:
        return TextQualitySummary(
            quality_q_text=1.0,
            unit_quality=[],
            unit_homophone=[],
            unit_deletion=[],
            unit_pause=[],
            pause_insertions=[],
            unit_repetition=[],
            repetition_insertions=[],
        )

    degradable_positions = [idx for idx, unit in enumerate(source_units) if unit.degradable]

    unit_quality: List[float] = []
    unit_homophone = [0.0 for _ in source_units]
    unit_deletion = [0.0 for _ in source_units]
    unit_pause = [0.0 for _ in source_units]
    unit_repetition = [0.0 for _ in source_units]

    for idx, insertion in enumerate(pause_insertions):
        if idx < len(source_units) and insertion.strip():
            unit_pause[idx] = 1.0

    for idx, insertion in enumerate(repetition_insertions):
        if idx >= len(source_units) or not insertion.strip():
            continue
        if insertion.isascii():
            repeat_count = len([token for token in insertion.split() if token])
        else:
            source_len = max(1, len(source_units[idx].text))
            repeat_count = max(1, len(insertion) // source_len)
        unit_repetition[idx] = clamp(0.45 + 0.20 * repeat_count, 0.0, 1.0)

    for unit_idx in degradable_positions:
        source_text = source_units[unit_idx].text
        mutated_text = mutated_units[unit_idx] if unit_idx < len(mutated_units) else source_text
        if not mutated_text:
            unit_deletion[unit_idx] = 1.0
            continue
        if mutated_text != source_text:
            similarity = difflib.SequenceMatcher(
                a=source_text,
                b=mutated_text,
                autojunk=False,
            ).ratio()
            unit_homophone[unit_idx] = clamp(1.0 - similarity, 0.0, 1.0)

    degradable_quality_values: List[float] = []
    for unit_idx, unit in enumerate(source_units):
        if unit.degradable:
            quality = (
                (1.0 - 0.60 * unit_homophone[unit_idx])
                * (1.0 - 0.90 * unit_deletion[unit_idx])
                * (1.0 - 0.18 * unit_pause[unit_idx])
                * (1.0 - 0.32 * unit_repetition[unit_idx])
            )
            quality = clamp(quality, 0.0, 1.0)
            degradable_quality_values.append(quality)
        else:
            quality = 1.0
        unit_quality.append(round(quality, 6))

    quality_q_text = robust_quality_pool(
        degradable_quality_values,
        mean_weight=0.72,
        worst_ratio=0.25,
    )

    return TextQualitySummary(
        quality_q_text=round(quality_q_text, 2),
        unit_quality=unit_quality,
        unit_homophone=[round(value, 6) for value in unit_homophone],
        unit_deletion=[round(value, 6) for value in unit_deletion],
        unit_pause=[round(value, 6) for value in unit_pause],
        pause_insertions=list(pause_insertions),
        unit_repetition=[round(value, 6) for value in unit_repetition],
        repetition_insertions=list(repetition_insertions),
    )


def audio_event_progress(sample_idx: int, event: AudioDegradationEvent) -> float | None:
    if sample_idx < event.start_sample or sample_idx > event.end_sample:
        return None
    duration = max(1, event.end_sample - event.start_sample)
    return (sample_idx - event.start_sample) / duration


def event_progress(frame_idx: int, event: DegradationEvent) -> float | None:
    if frame_idx < event.start_frame or frame_idx > event.end_frame:
        return None
    duration = max(1, event.end_frame - event.start_frame)
    return (frame_idx - event.start_frame) / duration


def motion_blur_kernel(size: int, angle_deg: float) -> np.ndarray:
    size = max(3, size)
    if size % 2 == 0:
        size += 1
    kernel = np.zeros((size, size), dtype=np.float32)
    center = size // 2
    radians = math.radians(angle_deg)
    cos_a = math.cos(radians)
    sin_a = math.sin(radians)
    for step in np.linspace(-center, center, num=size * 2 + 1):
        x = int(round(center + step * cos_a))
        y = int(round(center + step * sin_a))
        if 0 <= x < size and 0 <= y < size:
            kernel[y, x] = 1.0
    kernel_sum = float(kernel.sum())
    if kernel_sum <= 0:
        kernel[center, :] = 1.0
        kernel_sum = float(kernel.sum())
    return kernel / kernel_sum


def apply_motion_blur(frame: np.ndarray, kernel_size: int, angle_deg: float) -> np.ndarray:
    if ndimage is None:
        pil_image = Image.fromarray(frame)
        return np.array(pil_image.filter(ImageFilter.GaussianBlur(radius=max(1, kernel_size // 6))), dtype=np.uint8)

    kernel = motion_blur_kernel(kernel_size, angle_deg)
    blurred = np.empty_like(frame, dtype=np.float32)
    for channel in range(frame.shape[2]):
        blurred[..., channel] = ndimage.convolve(
            frame[..., channel].astype(np.float32),
            kernel,
            mode="nearest",
        )
    return np.clip(blurred, 0, 255).astype(np.uint8)


def apply_gaussian_blur(frame: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return frame
    if ndimage is None:
        pil_image = Image.fromarray(frame)
        return np.array(pil_image.filter(ImageFilter.GaussianBlur(radius=sigma)), dtype=np.uint8)

    blurred = np.empty_like(frame, dtype=np.float32)
    for channel in range(frame.shape[2]):
        blurred[..., channel] = ndimage.gaussian_filter(
            frame[..., channel].astype(np.float32),
            sigma=sigma,
            mode="nearest",
        )
    return np.clip(blurred, 0, 255).astype(np.uint8)


def apply_blur(frame: np.ndarray, event: DegradationEvent, alpha: float) -> np.ndarray:
    if alpha <= 0:
        return frame
    if event.params["blur_mode"] == "motion":
        kernel_size = max(3, int(round(event.params["kernel_size"] * alpha)))
        if kernel_size % 2 == 0:
            kernel_size += 1
        return apply_motion_blur(frame, kernel_size, float(event.params["angle_deg"]))
    sigma = max(0.1, float(event.params["sigma"]) * alpha)
    return apply_gaussian_blur(frame, sigma)


def apply_lighting(frame: np.ndarray, event: DegradationEvent, alpha: float) -> np.ndarray:
    if alpha <= 0:
        return frame
    array = frame.astype(np.float32) / 255.0
    brightness_delta = float(event.params["brightness_delta"]) * alpha
    contrast_delta = float(event.params["contrast_delta"]) * alpha

    if event.params["lighting_mode"] == "darken":
        brightness_factor = 1.0 - brightness_delta
    else:
        brightness_factor = 1.0 + brightness_delta

    contrast_factor = 1.0 - contrast_delta if event.params["lighting_mode"] == "darken" else 1.0 + contrast_delta * 0.3
    array = ((array - 0.5) * contrast_factor + 0.5) * brightness_factor
    return np.clip(array * 255.0, 0, 255).astype(np.uint8)


def translate_frame(frame: np.ndarray, dx: int, dy: int) -> np.ndarray:
    height, width = frame.shape[:2]
    translated = np.zeros_like(frame)

    src_x0 = max(0, -dx)
    src_x1 = min(width, width - dx) if dx >= 0 else width
    dst_x0 = max(0, dx)
    dst_x1 = min(width, width + dx) if dx < 0 else width

    src_y0 = max(0, -dy)
    src_y1 = min(height, height - dy) if dy >= 0 else height
    dst_y0 = max(0, dy)
    dst_y1 = min(height, height + dy) if dy < 0 else height

    if src_x0 >= src_x1 or src_y0 >= src_y1:
        return translated

    translated[dst_y0:dst_y1, dst_x0:dst_x1] = frame[src_y0:src_y1, src_x0:src_x1]
    return translated


def apply_shift(frame: np.ndarray, event: DegradationEvent, alpha: float) -> np.ndarray:
    if alpha <= 0:
        return frame
    dir_x, dir_y = event.params["direction"]
    dx = int(round(float(event.params["max_dx"]) * dir_x * alpha))
    dy = int(round(float(event.params["max_dy"]) * dir_y * alpha))
    return translate_frame(frame, dx, dy)


def shift_offset(event: DegradationEvent, alpha: float) -> Tuple[float, float]:
    dir_x, dir_y = event.params["direction"]
    dx = float(event.params["max_dx"]) * float(dir_x) * alpha
    dy = float(event.params["max_dy"]) * float(dir_y) * alpha
    return dx, dy


def target_center(frame_size: Tuple[int, int], target: str) -> Tuple[float, float]:
    width, height = frame_size
    ratio_x, ratio_y = TARGET_PRIORS[target]
    return width * ratio_x, height * ratio_y


def roi_rect(frame_size: Tuple[int, int], target: str) -> Tuple[float, float, float, float]:
    width, height = frame_size
    center_x, center_y = target_center(frame_size, target)
    roi_w_ratio, roi_h_ratio = ROI_SIZES[target]
    roi_w = width * roi_w_ratio
    roi_h = height * roi_h_ratio
    left = center_x - roi_w / 2.0
    top = center_y - roi_h / 2.0
    return left, top, left + roi_w, top + roi_h


def rect_area(rect: Tuple[float, float, float, float]) -> float:
    left, top, right, bottom = rect
    return max(0.0, right - left) * max(0.0, bottom - top)


def intersect_rect(
    rect_a: Tuple[float, float, float, float],
    rect_b: Tuple[float, float, float, float],
) -> Tuple[float, float, float, float]:
    left = max(rect_a[0], rect_b[0])
    top = max(rect_a[1], rect_b[1])
    right = min(rect_a[2], rect_b[2])
    bottom = min(rect_a[3], rect_b[3])
    if right <= left or bottom <= top:
        return 0.0, 0.0, 0.0, 0.0
    return left, top, right, bottom


def shifted_rect(
    rect: Tuple[float, float, float, float],
    dx: float,
    dy: float,
) -> Tuple[float, float, float, float]:
    left, top, right, bottom = rect
    return left + dx, top + dy, right + dx, bottom + dy


def entry_center(frame_size: Tuple[int, int], target: str, entry_side: str) -> Tuple[float, float]:
    width, height = frame_size
    target_x, target_y = target_center(frame_size, target)
    margin = 0.1
    if entry_side == "bottom":
        return target_x, height + height * margin
    if entry_side == "top":
        return target_x, -height * margin
    if entry_side == "left":
        return -width * margin, target_y
    if entry_side == "right":
        return width + width * margin, target_y
    return target_x, height + height * margin


def occlusion_center(progress: float, frame_size: Tuple[int, int], event: DegradationEvent) -> Tuple[float, float]:
    target = str(event.params["target"])
    entry_side = str(event.params["entry_side"])
    start_x, start_y = entry_center(frame_size, target, entry_side)
    target_x, target_y = target_center(frame_size, target)

    if progress <= 0.35:
        local = smoothstep01(progress / 0.35)
        return lerp(start_x, target_x, local), lerp(start_y, target_y, local)
    if progress <= 0.65:
        return target_x, target_y
    local = smoothstep01((progress - 0.65) / 0.35)
    return lerp(target_x, start_x, local), lerp(target_y, start_y, local)


def occlusion_rect(
    event: DegradationEvent,
    frame_size: Tuple[int, int],
    progress: float,
) -> Tuple[float, float, float, float]:
    width, height = frame_size
    occ_w = max(4.0, width * float(event.params["width_ratio"]))
    occ_h = max(4.0, height * float(event.params["height_ratio"]))
    center_x, center_y = occlusion_center(progress, frame_size, event)
    left = center_x - occ_w / 2.0
    top = center_y - occ_h / 2.0
    return left, top, left + occ_w, top + occ_h


def apply_occlusion(
    frame: np.ndarray,
    event: DegradationEvent,
    frame_size: Tuple[int, int],
    progress: float,
    alpha: float,
) -> np.ndarray:
    if alpha <= 0:
        return frame

    occ_rect = occlusion_rect(event, frame_size, progress)
    left = int(round(occ_rect[0]))
    top = int(round(occ_rect[1]))
    right = int(round(occ_rect[2]))
    bottom = int(round(occ_rect[3]))
    occ_h = max(1, bottom - top)

    base = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    color = tuple(int(channel) for channel in event.params["color"]) + (255,)
    shape = str(event.params["shape"])

    if shape == "ellipse":
        draw.ellipse([left, top, right, bottom], fill=color)
    else:
        draw.rounded_rectangle([left, top, right, bottom], radius=max(2, occ_h // 5), fill=color)

    composited = Image.alpha_composite(base, overlay).convert("RGB")
    return np.array(composited, dtype=np.uint8)


def compute_quality_summary(
    source_frames: Sequence[np.ndarray],
    degraded_frames: Sequence[np.ndarray],
    frame_size: Tuple[int, int],
) -> QualitySummary:
    frame_quality: List[float] = []
    frame_blur: List[float] = []
    frame_lighting: List[float] = []
    frame_roi_visibility: Dict[str, List[float]] = {target: [] for target in TARGET_PRIORS}
    roi_rects = {target: roi_rect(frame_size, target) for target in TARGET_PRIORS}

    def to_gray(frame: np.ndarray) -> np.ndarray:
        return (
            0.299 * frame[..., 0].astype(np.float32)
            + 0.587 * frame[..., 1].astype(np.float32)
            + 0.114 * frame[..., 2].astype(np.float32)
        )

    def laplacian_variance(gray: np.ndarray) -> float:
        if gray.shape[0] < 3 or gray.shape[1] < 3:
            return 0.0
        lap = (
            -4.0 * gray
            + np.roll(gray, 1, axis=0)
            + np.roll(gray, -1, axis=0)
            + np.roll(gray, 1, axis=1)
            + np.roll(gray, -1, axis=1)
        )
        return float(np.var(lap[1:-1, 1:-1]))

    def crop_rect(gray: np.ndarray, rect: Tuple[float, float, float, float]) -> np.ndarray:
        height, width = gray.shape
        left = max(0, min(width - 1, int(round(rect[0]))))
        top = max(0, min(height - 1, int(round(rect[1]))))
        right = max(left + 1, min(width, int(round(rect[2]))))
        bottom = max(top + 1, min(height, int(round(rect[3]))))
        return gray[top:bottom, left:right]

    def roi_feature_score(gray: np.ndarray, rect: Tuple[float, float, float, float]) -> float:
        patch = crop_rect(gray, rect)
        if patch.size == 0:
            return 0.0
        texture_score = clamp(float(np.std(patch)) / 42.0, 0.0, 1.0)
        edge_score = clamp(
            (math.log1p(laplacian_variance(patch)) - math.log1p(2.0))
            / (math.log1p(220.0) - math.log1p(2.0)),
            0.0,
            1.0,
        )
        exposure_score = clamp(1.0 - abs(float(np.mean(patch)) / 255.0 - 0.5) / 0.45, 0.0, 1.0)
        return clamp(0.45 * texture_score + 0.35 * edge_score + 0.20 * exposure_score, 0.0, 1.0)

    for source_frame, degraded_frame in zip(source_frames, degraded_frames):
        source_gray = to_gray(source_frame)
        degraded_gray = to_gray(degraded_frame)

        source_sharpness = laplacian_variance(source_gray)
        degraded_sharpness = laplacian_variance(degraded_gray)
        blur_quality = clamp(degraded_sharpness / max(source_sharpness, 1e-4), 0.0, 1.0)

        source_mean = float(np.mean(source_gray)) / 255.0
        degraded_mean = float(np.mean(degraded_gray)) / 255.0
        source_std = float(np.std(source_gray)) / 255.0
        degraded_std = float(np.std(degraded_gray)) / 255.0
        clipping_penalty = float(np.mean(degraded_gray < 10.0) + np.mean(degraded_gray > 245.0))
        lighting_quality = clamp(
            1.0
            - 1.25 * abs(degraded_mean - source_mean)
            - 0.75 * abs(degraded_std - source_std)
            - 1.10 * clipping_penalty,
            0.0,
            1.0,
        )

        visibility_score = 0.0
        for target, weight in ROI_WEIGHTS.items():
            source_feature = roi_feature_score(source_gray, roi_rects[target])
            degraded_feature = roi_feature_score(degraded_gray, roi_rects[target])
            visibility = clamp(degraded_feature / max(source_feature, 0.08), 0.0, 1.0)
            frame_roi_visibility[target].append(round(visibility, 6))
            visibility_score += weight * visibility

        visibility_score = clamp(visibility_score, 0.0, 1.0)
        blur_penalty = 1.0 - blur_quality
        lighting_penalty = 1.0 - lighting_quality
        visibility_penalty = 1.0 - visibility_score
        residual_visibility_penalty = clamp(
            visibility_penalty - 0.45 * blur_penalty - 0.20 * lighting_penalty,
            0.0,
            1.0,
        )
        fidelity = (
            (1.0 - 0.52 * blur_penalty)
            * (1.0 - 0.28 * lighting_penalty)
            * (1.0 - 0.55 * residual_visibility_penalty)
        )
        fidelity = clamp(fidelity, 0.0, 1.0)

        frame_quality.append(round(fidelity, 6))
        frame_blur.append(round(1.0 - blur_quality, 6))
        frame_lighting.append(round(1.0 - lighting_quality, 6))

    quality_q = robust_quality_pool(
        frame_quality,
        mean_weight=0.68,
        worst_ratio=0.2,
    )

    return QualitySummary(
        quality_q_video=round(quality_q, 2),
        frame_quality=frame_quality,
        frame_blur=frame_blur,
        frame_lighting=frame_lighting,
        frame_roi_visibility=frame_roi_visibility,
    )


def _fft_convolve(signal_a: np.ndarray, signal_b: np.ndarray) -> np.ndarray:
    if signal is not None:
        return signal.fftconvolve(signal_a, signal_b, mode="full")
    return np.convolve(signal_a, signal_b, mode="full")


def build_reverb_ir(sample_rate: int, decay_seconds: float) -> np.ndarray:
    ir_length = max(8, int(round(sample_rate * decay_seconds)))
    times = np.arange(ir_length, dtype=np.float32) / max(sample_rate, 1)
    decay = np.exp(-times / max(decay_seconds / 3.0, 1e-4)).astype(np.float32)
    taps = decay.copy()
    taps[0] = 1.0
    if ir_length > 4:
        taps[ir_length // 4] += 0.35
        taps[min(ir_length - 1, ir_length // 2)] += 0.18
    taps = taps / max(float(np.sum(np.abs(taps))), 1e-6)
    return taps.astype(np.float32)


def lowpass_smooth(samples: np.ndarray, kernel_size: int) -> np.ndarray:
    kernel_size = max(3, kernel_size)
    kernel = np.ones(kernel_size, dtype=np.float32) / float(kernel_size)
    return np.convolve(samples.astype(np.float32), kernel, mode="same")


def audio_segment_envelope(
    num_samples: int,
    event: AudioDegradationEvent,
) -> np.ndarray:
    start = int(event.start_sample)
    end = int(event.end_sample)
    if end < start:
        return np.zeros(num_samples, dtype=np.float32)

    segment_length = end - start + 1
    positions = np.linspace(0.0, 1.0, num=segment_length, dtype=np.float32)
    envelope = np.array([envelope_at(float(position)) for position in positions], dtype=np.float32)
    envelope *= float(event.peak_strength)

    full = np.zeros(num_samples, dtype=np.float32)
    full[start : end + 1] = envelope
    return full


def apply_audio_noise(
    waveform: np.ndarray,
    envelope: np.ndarray,
    event: AudioDegradationEvent,
    rng: np.random.Generator,
) -> np.ndarray:
    snr_db = float(event.params["snr_db"])
    rms = float(np.sqrt(np.mean(np.square(waveform))) + 1e-8)
    noise_rms = rms / max(10 ** (snr_db / 20.0), 1e-6)
    noise = rng.normal(0.0, noise_rms, size=waveform.shape).astype(np.float32)
    if event.params["noise_color"] == "lowpass":
        noise = lowpass_smooth(noise, kernel_size=41)
    return waveform + noise * envelope


def apply_audio_attenuation(
    waveform: np.ndarray,
    envelope: np.ndarray,
    event: AudioDegradationEvent,
) -> np.ndarray:
    min_gain = float(event.params["min_gain"])
    gain = 1.0 - envelope * (1.0 - min_gain)
    attenuated = waveform * gain

    muffle_strength = float(event.params["muffle_strength"])
    if muffle_strength <= 0:
        return attenuated

    smoothed = lowpass_smooth(attenuated, kernel_size=31)
    blend = clamp(muffle_strength, 0.0, 1.0) * envelope
    return attenuated * (1.0 - blend) + smoothed * blend


def apply_audio_reverb(
    waveform: np.ndarray,
    envelope: np.ndarray,
    event: AudioDegradationEvent,
    sample_rate: int,
) -> np.ndarray:
    wet_ratio = float(event.params["wet_ratio"])
    decay_seconds = float(event.params["decay_seconds"])
    ir = build_reverb_ir(sample_rate, decay_seconds)
    reverbed = _fft_convolve(waveform.astype(np.float32), ir)[: waveform.shape[0]]
    blend = envelope * wet_ratio
    return waveform * (1.0 - blend) + reverbed * blend


def apply_audio_dropout(
    waveform: np.ndarray,
    envelope: np.ndarray,
    event: AudioDegradationEvent,
) -> np.ndarray:
    residual_gain = clamp(float(event.params.get("residual_gain", 0.0)), 0.0, 1.0)
    gain = 1.0 - envelope * (1.0 - residual_gain)
    return waveform.astype(np.float32) * gain.astype(np.float32)


def apply_audio_events(
    waveform: np.ndarray,
    sample_rate: int,
    events: Sequence[AudioDegradationEvent],
    seed: int,
) -> np.ndarray:
    result = waveform.astype(np.float32).copy()
    rng = np.random.default_rng(seed)
    for event_idx, event in enumerate(events):
        envelope = audio_segment_envelope(result.shape[0], event)
        if event.degradation_type == "noise":
            result = apply_audio_noise(result, envelope, event, rng=np.random.default_rng(seed + event_idx + 101))
        elif event.degradation_type == "attenuation":
            result = apply_audio_attenuation(result, envelope, event)
        elif event.degradation_type == "reverb":
            result = apply_audio_reverb(result, envelope, event, sample_rate)
        elif event.degradation_type == "dropout":
            result = apply_audio_dropout(result, envelope, event)
    peak = float(np.max(np.abs(result))) if result.size > 0 else 0.0
    if peak > 1.0:
        result = result / peak
    return result.astype(np.float32)


def compute_audio_quality_summary(
    source_waveform: np.ndarray,
    degraded_waveform: np.ndarray,
    sample_rate: int,
    step_seconds: float = 0.1,
) -> AudioQualitySummary:
    step_seconds = max(0.02, step_seconds)
    chunk_size = max(1, int(round(sample_rate * step_seconds)))
    num_samples = min(source_waveform.shape[0], degraded_waveform.shape[0])
    source_waveform = source_waveform[:num_samples].astype(np.float32, copy=False)
    degraded_waveform = degraded_waveform[:num_samples].astype(np.float32, copy=False)
    num_chunks = max(1, math.ceil(num_samples / chunk_size))

    chunk_quality: List[float] = []
    chunk_noise: List[float] = []
    chunk_attenuation: List[float] = []
    chunk_reverb: List[float] = []
    chunk_dropout: List[float] = []

    if num_samples <= 0:
        return AudioQualitySummary(
            quality_q_audio=1.0,
            audio_step_seconds=round(step_seconds, 4),
            chunk_quality=[],
            chunk_noise=[],
            chunk_attenuation=[],
            chunk_reverb=[],
            chunk_dropout=[],
        )

    global_source_rms = float(np.sqrt(np.mean(np.square(source_waveform))) + 1e-8)
    speech_threshold = max(global_source_rms * 0.05, 1e-5)

    def rms(samples: np.ndarray) -> float:
        if samples.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(samples))) + 1e-8)

    def autocorr_tail_ratio(samples: np.ndarray) -> float:
        if samples.size < 8:
            return 0.0
        values: List[float] = []
        energy = float(np.dot(samples, samples)) + 1e-8
        lag_max = min(32, max(4, samples.size // 6))
        for lag in range(2, lag_max):
            values.append(float(np.dot(samples[:-lag], samples[lag:])) / energy)
        return float(np.mean(np.abs(values))) if values else 0.0

    speech_chunk_quality: List[float] = []

    for chunk_idx in range(num_chunks):
        start = chunk_idx * chunk_size
        end = min(num_samples, start + chunk_size)
        source_chunk = source_waveform[start:end]
        degraded_chunk = degraded_waveform[start:end]
        residual_chunk = degraded_chunk - source_chunk

        source_rms = rms(source_chunk)
        degraded_rms = rms(degraded_chunk)
        residual_rms = rms(residual_chunk)

        if source_rms <= 1e-5 and degraded_rms <= 1e-5:
            noise_alpha = 0.0
            attenuation_alpha = 0.0
            reverb_alpha = 0.0
            dropout_alpha = 0.0
            quality = 1.0
        else:
            reference_rms = max(source_rms, global_source_rms * 0.2, 1e-5)
            attenuation_alpha = clamp((reference_rms - degraded_rms) / reference_rms, 0.0, 1.0)

            near_zero_threshold = max(0.004, source_rms * 0.12)
            near_zero_ratio = float(np.mean(np.abs(degraded_chunk) < near_zero_threshold))
            dropout_alpha = max(
                clamp((near_zero_ratio - 0.20) / 0.70, 0.0, 1.0),
                clamp((source_rms - degraded_rms) / max(source_rms, 1e-5), 0.0, 1.0)
                if source_rms > global_source_rms * 0.15
                else 0.0,
            )

            source_tail = autocorr_tail_ratio(source_chunk)
            degraded_tail = autocorr_tail_ratio(degraded_chunk)
            reverb_alpha = clamp((degraded_tail - source_tail) / 0.22, 0.0, 1.0)

            aligned_gain = clamp(
                float(np.dot(degraded_chunk, source_chunk)) / (float(np.dot(source_chunk, source_chunk)) + 1e-8),
                0.0,
                1.25,
            )
            aligned_source = source_chunk * aligned_gain
            aligned_residual = degraded_chunk - aligned_source
            kernel_size = max(5, min(31, (aligned_residual.shape[0] // 12) * 2 + 1))
            structured_residual = lowpass_smooth(aligned_residual, kernel_size=kernel_size)
            stochastic_residual = aligned_residual - structured_residual
            stochastic_rms = rms(stochastic_residual)
            aligned_rms = rms(aligned_source)
            snr_db = 20.0 * math.log10(max(aligned_rms, 1e-6) / max(stochastic_rms, 1e-6))
            noise_alpha = clamp((20.0 - snr_db) / 30.0, 0.0, 1.0)
            noise_alpha *= (1.0 - 0.70 * dropout_alpha) * (1.0 - 0.35 * reverb_alpha)
            noise_alpha = clamp(noise_alpha, 0.0, 1.0)

            quality = (
                (1.0 - 0.38 * noise_alpha)
                * (1.0 - 0.30 * attenuation_alpha)
                * (1.0 - 0.18 * reverb_alpha)
                * (1.0 - 0.88 * dropout_alpha)
            )
            quality = clamp(quality, 0.0, 1.0)

        chunk_quality.append(round(quality, 6))
        chunk_noise.append(round(noise_alpha, 6))
        chunk_attenuation.append(round(attenuation_alpha, 6))
        chunk_reverb.append(round(reverb_alpha, 6))
        chunk_dropout.append(round(dropout_alpha, 6))
        if source_rms > speech_threshold:
            speech_chunk_quality.append(quality)

    quality_pool_values = speech_chunk_quality if speech_chunk_quality else chunk_quality
    quality_q_audio = robust_quality_pool(
        quality_pool_values,
        mean_weight=0.62,
        worst_ratio=0.2,
    )

    return AudioQualitySummary(
        quality_q_audio=round(quality_q_audio, 2),
        audio_step_seconds=round(step_seconds, 4),
        chunk_quality=chunk_quality,
        chunk_noise=chunk_noise,
        chunk_attenuation=chunk_attenuation,
        chunk_reverb=chunk_reverb,
        chunk_dropout=chunk_dropout,
    )


def apply_events_to_frame(
    frame: np.ndarray,
    frame_idx: int,
    frame_size: Tuple[int, int],
    events: Sequence[DegradationEvent],
) -> np.ndarray:
    result = frame
    for event in events:
        progress = event_progress(frame_idx, event)
        if progress is None:
            continue
        alpha = event.peak_strength * envelope_at(progress)
        if event.degradation_type == "blur":
            result = apply_blur(result, event, alpha)
        elif event.degradation_type == "lighting":
            result = apply_lighting(result, event, alpha)
        elif event.degradation_type == "shift":
            result = apply_shift(result, event, alpha)
        elif event.degradation_type == "occlusion":
            result = apply_occlusion(result, event, frame_size, progress, alpha)
    return result


def save_frames(frames: Iterable[np.ndarray], frame_paths: Sequence[Path], output_frames_dir: Path) -> None:
    output_frames_dir.mkdir(parents=True, exist_ok=True)
    for frame, source_path in zip(frames, frame_paths):
        Image.fromarray(frame).save(output_frames_dir / source_path.name, quality=95)


def write_plan(
    output_dir: Path,
    sample_dir: Path,
    frame_paths: Sequence[Path],
    video_activation: float,
    video_severity: float,
    audio_activation: float,
    audio_severity: float,
    text_activation: float,
    text_severity: float,
    seed: int,
    events: Sequence[DegradationEvent],
    quality_summary: QualitySummary,
    audio_events: Sequence[AudioDegradationEvent],
    audio_quality_summary: AudioQualitySummary,
    text_events: Sequence[TextDegradationEvent],
    text_quality_summary: TextQualitySummary,
    degraded_text: str,
) -> None:
    target_q_video = classify_target_q(video_severity, modality="video")
    target_q_audio = classify_target_q(audio_severity, modality="audio")
    target_q_text = classify_target_q(text_severity, modality="text")
    final_q_video = classify_final_q(quality_summary.quality_q_video, modality="video")
    final_q_audio = classify_final_q(audio_quality_summary.quality_q_audio, modality="audio")
    final_q_text = classify_final_q(text_quality_summary.quality_q_text, modality="text")
    quality_annotation = build_quality_annotation(
        quality_summary=quality_summary,
        events=events,
        audio_quality_summary=audio_quality_summary,
        text_quality_summary=text_quality_summary,
    )
    plan = {
        "source_sample_dir": str(sample_dir),
        "num_frames": len(frame_paths),
        "activation_a_video": video_activation,
        "severity_b_video": video_severity,
        "activation_a_audio": audio_activation,
        "severity_b_audio": audio_severity,
        "activation_a_text": text_activation,
        "severity_b_text": text_severity,
        "target_q_video": target_q_video,
        "target_q_audio": target_q_audio,
        "target_q_text": target_q_text,
        "final_q_video": final_q_video,
        "final_q_audio": final_q_audio,
        "final_q_text": final_q_text,
        "seed": seed,
        "quality_q_video": quality_summary.quality_q_video,
        "quality_q_audio": audio_quality_summary.quality_q_audio,
        "quality_q_text": text_quality_summary.quality_q_text,
        "active_video_degradation_types": [event.degradation_type for event in events],
        "active_audio_degradation_types": [event.degradation_type for event in audio_events],
        "active_text_degradation_types": [event.degradation_type for event in text_events],
        "video_events": [asdict(event) for event in events],
        "audio_events": [asdict(event) for event in audio_events],
        "text_events": [asdict(event) for event in text_events],
        "quality_annotation": quality_annotation,
        "frame_quality": quality_summary.frame_quality,
        "frame_blur": quality_summary.frame_blur,
        "frame_lighting": quality_summary.frame_lighting,
        "frame_roi_visibility": quality_summary.frame_roi_visibility,
        "audio_step_seconds": audio_quality_summary.audio_step_seconds,
        "audio_chunk_quality": audio_quality_summary.chunk_quality,
        "audio_chunk_noise": audio_quality_summary.chunk_noise,
        "audio_chunk_attenuation": audio_quality_summary.chunk_attenuation,
        "audio_chunk_reverb": audio_quality_summary.chunk_reverb,
        "audio_chunk_dropout": audio_quality_summary.chunk_dropout,
        "text_unit_quality": text_quality_summary.unit_quality,
        "text_unit_homophone": text_quality_summary.unit_homophone,
        "text_unit_deletion": text_quality_summary.unit_deletion,
        "text_unit_pause": text_quality_summary.unit_pause,
        "text_pause_insertions": text_quality_summary.pause_insertions,
        "text_unit_repetition": text_quality_summary.unit_repetition,
        "text_repetition_insertions": text_quality_summary.repetition_insertions,
        "degraded_text": degraded_text,
    }
    (output_dir / "degradation_plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def prepare_output_dir(output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output directory already exists: {output_dir}. Pass --overwrite to replace it."
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


def load_text_file(text_path: Path) -> str:
    for encoding in ("utf-8", "utf-8-sig", "gb18030"):
        try:
            return text_path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return text_path.read_text(encoding="utf-8", errors="replace")


def save_text_file(text_path: Path, text_content: str, output_dir: Path) -> None:
    (output_dir / text_path.name).write_text(text_content, encoding="utf-8")


def simulate_sample(
    sample_dir: Path,
    output_dir: Path,
    video_activation: float,
    video_severity: float,
    audio_activation: float,
    audio_severity: float,
    text_activation: float,
    text_severity: float,
    seed: int,
    overwrite: bool,
    materialize_output: bool = True,
) -> Dict[str, Any]:
    video_activation = clamp(video_activation, 0.0, 1.0)
    video_severity = clamp(video_severity, 0.0, 1.0)
    audio_activation = clamp(audio_activation, 0.0, 1.0)
    audio_severity = clamp(audio_severity, 0.0, 1.0)
    text_activation = clamp(text_activation, 0.0, 1.0)
    text_severity = clamp(text_severity, 0.0, 1.0)
    rng = random.Random(seed)

    frames_dir, audio_path, text_path = validate_inputs(sample_dir)
    frame_paths = collect_frame_paths(frames_dir)
    frames = load_frames(frame_paths)
    waveform, sample_rate = load_audio_waveform(audio_path)
    source_text = load_text_file(text_path)
    frame_height, frame_width = frames[0].shape[:2]
    frame_size = (frame_width, frame_height)

    output_frames_dir = output_dir / "frames_face"

    events = build_degradation_plan(
        num_frames=len(frames),
        frame_size=frame_size,
        activation=video_activation,
        severity=video_severity,
        rng=rng,
    )
    audio_events = build_audio_degradation_plan(
        num_samples=waveform.shape[0],
        sample_rate=sample_rate,
        activation=audio_activation,
        severity=audio_severity,
        rng=rng,
    )
    text_events = build_text_degradation_plan(
        num_units=len(segment_text_units(source_text)),
        activation=text_activation,
        severity=text_severity,
        rng=rng,
    )

    degraded_frames = [
        apply_events_to_frame(frame, idx, frame_size, events)
        for idx, frame in enumerate(frames)
    ]
    degraded_audio = apply_audio_events(
        waveform=waveform,
        sample_rate=sample_rate,
        events=audio_events,
        seed=seed,
    )
    degraded_text, text_units, pause_insertions, repetition_insertions, mutated_units = apply_text_events(
        source_text=source_text,
        events=text_events,
        seed=seed,
    )
    quality_summary = compute_quality_summary(
        source_frames=frames,
        degraded_frames=degraded_frames,
        frame_size=frame_size,
    )
    audio_quality_summary = compute_audio_quality_summary(
        source_waveform=waveform,
        degraded_waveform=degraded_audio,
        sample_rate=sample_rate,
    )
    text_quality_summary = compute_text_quality_summary(
        source_units=text_units,
        mutated_units=mutated_units,
        pause_insertions=pause_insertions,
        repetition_insertions=repetition_insertions,
    )
    target_q_video = classify_target_q(video_severity, modality="video")
    target_q_audio = classify_target_q(audio_severity, modality="audio")
    target_q_text = classify_target_q(text_severity, modality="text")
    final_q_video = classify_final_q(quality_summary.quality_q_video, modality="video")
    final_q_audio = classify_final_q(audio_quality_summary.quality_q_audio, modality="audio")
    final_q_text = classify_final_q(text_quality_summary.quality_q_text, modality="text")
    quality_annotation = build_quality_annotation(
        quality_summary=quality_summary,
        events=events,
        audio_quality_summary=audio_quality_summary,
        text_quality_summary=text_quality_summary,
    )

    if materialize_output:
        prepare_output_dir(output_dir, overwrite)
        save_frames(degraded_frames, frame_paths, output_frames_dir)
        save_audio_waveform(output_dir / audio_path.name, degraded_audio, sample_rate)
        save_text_file(text_path, degraded_text, output_dir)
        write_plan(
            output_dir,
            sample_dir,
            frame_paths,
            video_activation,
            video_severity,
            audio_activation,
            audio_severity,
            text_activation,
            text_severity,
            seed,
            events,
            quality_summary,
            audio_events,
            audio_quality_summary,
            text_events,
            text_quality_summary,
            degraded_text,
        )

    return {
        "output_dir": str(output_dir),
        "materialize_output": materialize_output,
        "activation_a_video": round(video_activation, 4),
        "severity_b_video": round(video_severity, 4),
        "activation_a_audio": round(audio_activation, 4),
        "severity_b_audio": round(audio_severity, 4),
        "activation_a_text": round(text_activation, 4),
        "severity_b_text": round(text_severity, 4),
        "target_q_video": target_q_video,
        "target_q_audio": target_q_audio,
        "target_q_text": target_q_text,
        "final_q_video": final_q_video,
        "final_q_audio": final_q_audio,
        "final_q_text": final_q_text,
        "quality_annotation": quality_annotation,
        "seed": seed,
        "num_frames": len(frame_paths),
        "quality_q_video": quality_summary.quality_q_video,
        "quality_q_audio": audio_quality_summary.quality_q_audio,
        "quality_q_text": text_quality_summary.quality_q_text,
        "active_video_degradation_types": [event.degradation_type for event in events],
        "active_audio_degradation_types": [event.degradation_type for event in audio_events],
        "active_text_degradation_types": [event.degradation_type for event in text_events],
        "video_events": [asdict(event) for event in events],
        "audio_events": [asdict(event) for event in audio_events],
        "text_events": [asdict(event) for event in text_events],
        "frame_quality": quality_summary.frame_quality,
        "frame_blur": quality_summary.frame_blur,
        "frame_lighting": quality_summary.frame_lighting,
        "frame_roi_visibility": quality_summary.frame_roi_visibility,
        "audio_step_seconds": audio_quality_summary.audio_step_seconds,
        "audio_chunk_quality": audio_quality_summary.chunk_quality,
        "audio_chunk_noise": audio_quality_summary.chunk_noise,
        "audio_chunk_attenuation": audio_quality_summary.chunk_attenuation,
        "audio_chunk_reverb": audio_quality_summary.chunk_reverb,
        "audio_chunk_dropout": audio_quality_summary.chunk_dropout,
        "text_unit_quality": text_quality_summary.unit_quality,
        "text_unit_homophone": text_quality_summary.unit_homophone,
        "text_unit_deletion": text_quality_summary.unit_deletion,
        "text_unit_pause": text_quality_summary.unit_pause,
        "text_pause_insertions": text_quality_summary.pause_insertions,
        "text_unit_repetition": text_quality_summary.unit_repetition,
        "text_repetition_insertions": text_quality_summary.repetition_insertions,
        "degraded_text": degraded_text,
    }


def main() -> None:
    args = parse_args()
    result = simulate_sample(
        sample_dir=args.sample_dir,
        output_dir=args.output_dir,
        video_activation=args.a_video,
        video_severity=args.b_video,
        audio_activation=args.a_audio,
        audio_severity=args.b_audio,
        text_activation=args.a_text,
        text_severity=args.b_text,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
