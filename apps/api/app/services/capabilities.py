from __future__ import annotations

from app.domain.models import (
    GenerationOperation,
    ImageGenerationSettings,
    ModelCapabilities,
    SizeMode,
)

from .errors import public_error

GPT_IMAGE_2 = ModelCapabilities(
    id="gpt-image-2",
    label="GPT Image 2",
    deprecated=False,
    supportsEditing=True,
    supportsMask=True,
    supportsPartialImages=False,
    supportedSizes=[
        "auto",
        "1024x1024",
        "1536x1024",
        "1024x1536",
        "2048x2048",
        "2048x1152",
        "3840x2160",
        "2160x3840",
    ],
    supportedQualities=["auto", "low", "medium", "high"],
    supportedFormats=["png", "jpeg", "webp"],
    operations=[GenerationOperation.GENERATE, GenerationOperation.EDIT],
    qualities=["auto", "low", "medium", "high"],
    sizeModes=[SizeMode.AUTO, SizeMode.PRESET, SizeMode.CUSTOM],
    sizePresets=[
        "1024x1024",
        "1536x1024",
        "1024x1536",
        "2048x2048",
        "2048x1152",
        "3840x2160",
        "2160x3840",
    ],
    customSize={
        "minimumPixels": 655_360,
        "maximumPixels": 8_294_400,
        "maximumEdge": 3840,
        "dimensionMultiple": 16,
        "maximumAspectRatio": 3,
        "experimentalPixelsAbove": 3_686_400,
    },
    outputFormats=["png", "jpeg", "webp"],
    compressionFormats=["jpeg", "webp"],
    backgrounds=["auto", "opaque"],
    moderationLevels=["auto", "low"],
    moderationOperations=[GenerationOperation.GENERATE],
    supportsTransparency=False,
    supportsInputFidelity=False,
    maxOutputs=1,
    verifiedAt="2026-08-02",
)

MODELS = [GPT_IMAGE_2]
MODEL_BY_ID = {model.id: model for model in MODELS}


def normalize_settings(settings: ImageGenerationSettings) -> ImageGenerationSettings:
    capability = MODEL_BY_ID.get(settings.model)
    if capability is None or capability.deprecated:
        raise public_error("validation_error", "The selected image model is not supported.")
    if settings.quality not in capability.qualities:
        raise public_error("validation_error", "The selected quality is not supported.")
    if settings.outputFormat not in capability.outputFormats:
        raise public_error("validation_error", "The selected output format is not supported.")
    if settings.background not in capability.backgrounds:
        raise public_error("validation_error", "The selected background is not supported.")
    if settings.moderation not in capability.moderationLevels:
        raise public_error("validation_error", "The selected moderation level is not supported.")
    if (
        settings.outputCompression is not None
        and settings.outputFormat not in capability.compressionFormats
    ):
        raise public_error(
            "validation_error", "Compression is available only for JPEG and WebP output."
        )

    width = settings.width
    height = settings.height
    size = settings.size
    if settings.sizeMode is SizeMode.AUTO:
        size, width, height = "auto", None, None
    elif settings.sizeMode is SizeMode.PRESET:
        if size not in capability.sizePresets:
            raise public_error("validation_error", "The selected size preset is not supported.")
        width, height = (int(value) for value in size.split("x"))
    else:
        if width is None or height is None:
            raise public_error("validation_error", "Custom width and height are required.")
        limits = capability.customSize
        pixels = width * height
        if width % limits["dimensionMultiple"] or height % limits["dimensionMultiple"]:
            raise public_error("validation_error", "Custom dimensions must be multiples of 16.")
        if max(width, height) > limits["maximumEdge"]:
            raise public_error("validation_error", "A custom image edge cannot exceed 3840 px.")
        if pixels < limits["minimumPixels"] or pixels > limits["maximumPixels"]:
            raise public_error(
                "validation_error",
                "Custom image area must be between 655,360 and 8,294,400 pixels.",
            )
        if max(width, height) / min(width, height) > limits["maximumAspectRatio"]:
            raise public_error("validation_error", "Custom image aspect ratio cannot exceed 3:1.")
        size = f"{width}x{height}"

    return settings.model_copy(update={"size": size, "width": width, "height": height})


def legacy_settings(
    model: str,
    size: str,
    quality: str,
    output_format: str,
    *,
    output_compression: int | None = None,
    background: str = "auto",
    moderation: str = "auto",
    width: int | None = None,
    height: int | None = None,
) -> ImageGenerationSettings:
    if width is not None or height is not None:
        mode = SizeMode.CUSTOM
    elif size == "auto":
        mode = SizeMode.AUTO
    else:
        mode = SizeMode.PRESET
    return normalize_settings(
        ImageGenerationSettings(
            model=model,
            quality=quality,
            sizeMode=mode,
            size=size,
            width=width,
            height=height,
            outputFormat=output_format,
            outputCompression=output_compression,
            background=background,
            moderation=moderation,
        )
    )
