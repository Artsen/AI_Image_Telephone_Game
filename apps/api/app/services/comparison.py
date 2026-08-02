from __future__ import annotations

import math
import threading
import uuid
from pathlib import Path

from PIL import Image, ImageChops, ImageFilter, ImageOps, ImageStat

from app.domain.models import ComparisonAnalysis, DriftMetrics, now_iso
from app.repositories.analysis import AnalysisRepository
from app.repositories.runs import RunRepository

from .errors import public_error
from .storage import StorageService

METRIC_VERSION = "drift-v1"
NORMALIZATION_VERSION = "contain-512-srgb-gray-v1"
CANVAS_SIZE = 512


class ComparisonService:
    def __init__(
        self, runs: RunRepository, analyses: AnalysisRepository, storage: StorageService
    ) -> None:
        self.runs = runs
        self.analyses = analyses
        self.storage = storage
        self._lock = threading.Lock()

    def compare(self, artifact_a_id: str, artifact_b_id: str) -> ComparisonAnalysis:
        a, b = sorted((artifact_a_id, artifact_b_id))
        if a == b:
            raise public_error("validation_error", "Choose two different frames to compare.")
        cached = self.analyses.comparison(a, b, METRIC_VERSION, NORMALIZATION_VERSION)
        if cached:
            return cached
        with self._lock:
            cached = self.analyses.comparison(a, b, METRIC_VERSION, NORMALIZATION_VERSION)
            if cached:
                return cached
            image_a = self._load(a)
            image_b = self._load(b)
            metrics = calculate_metrics(image_a, image_b)
            return self.analyses.add_comparison(
                {
                    "id": uuid.uuid4().hex,
                    "artifact_a_id": a,
                    "artifact_b_id": b,
                    "metric_version": METRIC_VERSION,
                    "normalization_version": NORMALIZATION_VERSION,
                    "normalized_width": CANVAS_SIZE,
                    "normalized_height": CANVAS_SIZE,
                    "ssim": metrics.ssim,
                    "phash_distance": metrics.pHashDistance,
                    "phash_normalized": metrics.pHashNormalized,
                    "color_distance": metrics.colorDistance,
                    "edge_similarity": metrics.edgeSimilarity,
                    "mean_absolute_difference": metrics.meanAbsoluteDifference,
                    "drift_index": metrics.driftIndex,
                    "created_at": now_iso(),
                }
            )

    def _load(self, artifact_id: str) -> Image.Image:
        row = self.runs.artifact_row(artifact_id)
        if row is None:
            raise public_error("not_found", "A comparison frame was not found.")
        path: Path = self.storage.resolve(row["storage_path"])
        try:
            with Image.open(path) as image:
                return normalize_image(image)
        except OSError as error:
            raise public_error(
                "storage_failure", "A comparison frame could not be read."
            ) from error


def normalize_image(image: Image.Image) -> Image.Image:
    rgb = image.convert("RGB")
    return ImageOps.pad(
        rgb,
        (CANVAS_SIZE, CANVAS_SIZE),
        method=Image.Resampling.LANCZOS,
        color=(127, 127, 127),
        centering=(0.5, 0.5),
    )


def calculate_metrics(a: Image.Image, b: Image.Image) -> DriftMetrics:
    luminance_a = a.convert("L")
    luminance_b = b.convert("L")
    ssim = _global_ssim(luminance_a, luminance_b)
    phash_distance = (_phash(luminance_a) ^ _phash(luminance_b)).bit_count()
    phash_normalized = phash_distance / 64
    color_distance = _histogram_distance(a, b)
    edge_similarity = 1 - _normalized_mad(
        luminance_a.filter(ImageFilter.FIND_EDGES),
        luminance_b.filter(ImageFilter.FIND_EDGES),
    )
    mean_absolute_difference = _normalized_mad(a, b)
    drift = 100 * (
        0.40 * (1 - ssim)
        + 0.25 * phash_normalized
        + 0.20 * color_distance
        + 0.15 * (1 - edge_similarity)
    )
    return DriftMetrics(
        ssim=round(_clamp(ssim), 6),
        pHashDistance=phash_distance,
        pHashNormalized=round(_clamp(phash_normalized), 6),
        colorDistance=round(_clamp(color_distance), 6),
        edgeSimilarity=round(_clamp(edge_similarity), 6),
        meanAbsoluteDifference=round(_clamp(mean_absolute_difference), 6),
        driftIndex=round(max(0.0, min(100.0, drift)), 4),
    )


def _global_ssim(a: Image.Image, b: Image.Image) -> float:
    pixels_a = list(a.get_flattened_data())
    pixels_b = list(b.get_flattened_data())
    count = len(pixels_a)
    mean_a = sum(pixels_a) / count
    mean_b = sum(pixels_b) / count
    variance_a = sum((value - mean_a) ** 2 for value in pixels_a) / max(1, count - 1)
    variance_b = sum((value - mean_b) ** 2 for value in pixels_b) / max(1, count - 1)
    covariance = sum(
        (left - mean_a) * (right - mean_b) for left, right in zip(pixels_a, pixels_b, strict=True)
    ) / max(1, count - 1)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    denominator = (mean_a**2 + mean_b**2 + c1) * (variance_a + variance_b + c2)
    return ((2 * mean_a * mean_b + c1) * (2 * covariance + c2)) / denominator


def _phash(image: Image.Image) -> int:
    pixels = list(image.resize((32, 32), Image.Resampling.LANCZOS).get_flattened_data())
    coefficients: list[float] = []
    factor = math.pi / 64
    for vertical in range(8):
        for horizontal in range(8):
            total = 0.0
            for y in range(32):
                cy = math.cos((2 * y + 1) * vertical * factor)
                offset = y * 32
                for x in range(32):
                    total += pixels[offset + x] * cy * math.cos((2 * x + 1) * horizontal * factor)
            coefficients.append(total)
    median = sorted(coefficients[1:])[len(coefficients[1:]) // 2]
    result = 0
    for index, value in enumerate(coefficients):
        if value > median:
            result |= 1 << index
    return result


def _histogram_distance(a: Image.Image, b: Image.Image) -> float:
    histogram_a = a.histogram()
    histogram_b = b.histogram()
    denominator = 2 * a.width * a.height * 3
    return (
        sum(abs(left - right) for left, right in zip(histogram_a, histogram_b, strict=True))
        / denominator
    )


def _normalized_mad(a: Image.Image, b: Image.Image) -> float:
    return sum(ImageStat.Stat(ImageChops.difference(a, b)).mean) / (255 * len(a.getbands()))


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))
