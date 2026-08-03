from __future__ import annotations

import io
import json
import threading
import time
import zipfile
from subprocess import CompletedProcess

import pytest
from conftest import InlineRunner, image_bytes
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.domain.models import FitMode
from app.main import create_app
from app.services import ffmpeg as ffmpeg_service
from app.services.ffmpeg import detect_animated_webp, detect_ffmpeg
from app.services.frame_renderer import FrameRenderer, RenderOptions
from app.services.openai_adapter import MockImageAdapter


def create_completed_run(client: TestClient, iterations: int = 2) -> dict:
    draft = client.post(
        "/api/runs/from-image",
        files={"image": ("source.png", image_bytes(), "image/png")},
        data={
            "name": "Export source",
            "prompt": "Preserve the image",
            "model": "gpt-image-2",
            "iterations": str(iterations),
        },
    ).json()
    client.post(f"/api/runs/{draft['id']}/start")
    return client.get(f"/api/runs/{draft['id']}").json()


def settings(export_format: str, **overrides) -> dict:
    common = {
        "format": export_format,
        "sequenceScope": "run",
        "startFrameIndex": 0,
        "endFrameIndex": 2,
        "resolutionMode": "custom",
        "width": 320,
        "height": 240,
        "fitMode": "contain",
        "backgroundColor": "#111111",
        "frameDurationMs": 120,
        "firstFrameHoldMs": 100,
        "lastFrameHoldMs": 200,
        "includeFrameLabels": True,
        "includeBranchLabels": True,
        "includePromptCaptions": True,
        "promptCaptionMaxCharacters": 80,
        "outputName": "test-export",
    }
    specific = {
        "gif": {"loopCount": 0, "dithering": True, "optimizeColors": True},
        "animatedWebp": {
            "loopCount": 0,
            "quality": 80,
            "lossless": False,
            "effort": "fast",
        },
        "mp4": {"qualityPreset": "balanced"},
        "contactSheet": {
            "outputFormat": "png",
            "columns": 2,
            "cellWidth": 160,
            "padding": 8,
            "header": True,
            "includePromptExcerpts": True,
        },
        "sequenceZip": {
            "frameMode": "original",
            "includeJsonManifest": True,
            "includeCsvManifest": True,
            "includeTelemetrySummary": True,
            "includeContactSheet": False,
        },
    }[export_format]
    return {**common, **specific, **overrides}


def wait_export(client: TestClient, export_id: str) -> dict:
    for _ in range(300):
        item = client.get(f"/api/exports/{export_id}").json()
        if item["status"] not in {"queued", "running"}:
            return item
        time.sleep(0.02)
    raise AssertionError("Export did not complete in time.")


def test_export_capabilities_are_local_and_do_not_expose_paths(client: TestClient) -> None:
    payload = client.get("/api/export-capabilities").json()
    assert payload["gifAvailable"] is True
    assert payload["contactSheetAvailable"] is True
    assert payload["sequenceZipAvailable"] is True
    assert payload["documentationVerifiedAt"] == "2026-08-03"
    assert "\\" not in json.dumps(payload)
    assert {"sequence.export", "export.download"} <= set(
        client.get("/api/tool-manifest").json()["capabilities"]
    )


def test_gif_export_uses_snapshot_timing_and_survives_source_deletion(
    client: TestClient,
) -> None:
    run = create_completed_run(client)
    created = client.post(f"/api/runs/{run['id']}/exports", json=settings("gif"))
    assert created.status_code == 202
    export_id = created.json()["id"]
    completed = wait_export(client, export_id)
    assert completed["status"] == "completed", completed
    assert completed["frameCount"] == 3
    assert completed["durationMs"] == 660
    download = client.get(completed["artifact"]["downloadUrl"])
    with Image.open(io.BytesIO(download.content)) as animation:
        assert animation.is_animated
        assert animation.n_frames == 3
        assert animation.size == (320, 240)
    assert client.delete(f"/api/runs/{run['id']}").status_code == 200
    preserved = client.get(f"/api/exports/{export_id}").json()
    assert preserved["sourceRunId"] is None
    assert preserved["sourceRunNameSnapshot"] == "Export source"
    assert client.get(preserved["artifact"]["downloadUrl"]).content == download.content


def test_contact_sheet_jpeg_and_export_deletion(client: TestClient) -> None:
    run = create_completed_run(client)
    payload = settings("contactSheet", outputFormat="jpeg")
    completed = wait_export(
        client, client.post(f"/api/runs/{run['id']}/exports", json=payload).json()["id"]
    )
    assert completed["artifact"]["mediaType"] == "image/jpeg"
    with Image.open(io.BytesIO(client.get(completed["artifact"]["downloadUrl"]).content)) as sheet:
        assert sheet.format == "JPEG"
        assert sheet.width > 320
        assert sheet.height > 120
    deleted = client.delete(f"/api/exports/{completed['id']}")
    assert deleted.status_code == 200
    assert deleted.json()["deletedFiles"] == 1
    assert client.get(f"/api/exports/{completed['id']}").status_code == 404


def test_sequence_zip_has_safe_ordered_versioned_manifests(client: TestClient) -> None:
    run = create_completed_run(client)
    completed = wait_export(
        client,
        client.post(f"/api/runs/{run['id']}/exports", json=settings("sequenceZip")).json()["id"],
    )
    archive_bytes = client.get(completed["artifact"]["downloadUrl"]).content
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        names = archive.namelist()
        assert names[:3] == ["000-source.png", "001-step-1.png", "002-step-2.png"]
        assert {"manifest.json", "manifest.csv", "telemetry-summary.json"} <= set(names)
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["schemaVersion"] == "image-telephone-sequence-v1"
        assert [frame["label"] for frame in manifest["frames"]] == [
            "Source",
            "Step 1",
            "Step 2",
        ]
        assert all(not name.startswith(("/", "\\")) and ".." not in name for name in names)
        assert "absolute" not in archive.read("manifest.json").decode().lower()


def test_rendered_zip_contains_normalized_png_frames(client: TestClient) -> None:
    run = create_completed_run(client)
    payload = settings("sequenceZip", frameMode="rendered", includeContactSheet=True)
    completed = wait_export(
        client, client.post(f"/api/runs/{run['id']}/exports", json=payload).json()["id"]
    )
    with zipfile.ZipFile(
        io.BytesIO(client.get(completed["artifact"]["downloadUrl"]).content)
    ) as archive:
        assert archive.namelist()[:3] == [
            "000-source.png",
            "001-step-1.png",
            "002-step-2.png",
        ]
        assert "contact-sheet.png" in archive.namelist()
        with Image.open(io.BytesIO(archive.read("001-step-1.png"))) as frame:
            assert frame.size == (320, 240)


def test_prompt_and_branch_snapshots_consume_sequence_projection(client: TestClient) -> None:
    prompt = client.post(
        "/api/runs/from-prompt",
        json={
            "name": "Prompt export",
            "initialPrompt": "A blue cube",
            "iterationPrompt": "Recreate the image",
            "iterations": 2,
            "settings": {
                "model": "gpt-image-2",
                "quality": "auto",
                "sizeMode": "auto",
                "size": "auto",
                "width": None,
                "height": None,
                "outputFormat": "png",
                "outputCompression": None,
                "background": "auto",
                "moderation": "auto",
            },
        },
    ).json()
    client.post(f"/api/runs/{prompt['id']}/start")
    prompt_export = client.post(
        f"/api/runs/{prompt['id']}/exports",
        json=settings("contactSheet", endFrameIndex=1),
    ).json()
    assert [frame["label"] for frame in prompt_export["frames"]] == ["Step 1", "Step 2"]
    assert all(frame["kind"] == "generated" for frame in prompt_export["frames"])

    root = create_completed_run(client, 1)
    child = client.post(
        f"/api/runs/{root['id']}/branches",
        json={"artifactId": root["steps"][0]["outputArtifactId"], "iterations": 1},
    ).json()
    client.post(f"/api/runs/{child['id']}/start")
    branch_export = client.post(
        f"/api/runs/{child['id']}/exports",
        json=settings(
            "sequenceZip",
            sequenceScope="lineagePath",
            endFrameIndex=2,
            includeBranchLabels=True,
        ),
    ).json()
    artifact_ids = [frame["artifactIdSnapshot"] for frame in branch_export["frames"]]
    assert len(artifact_ids) == len(set(artifact_ids)) == 3
    assert branch_export["frames"][2]["branchBoundaryBefore"] is True


def test_export_snapshot_is_immutable_when_run_continues(client: TestClient) -> None:
    run = create_completed_run(client, 1)
    created = client.post(
        f"/api/runs/{run['id']}/exports",
        json=settings("contactSheet", endFrameIndex=1),
    ).json()
    client.post(f"/api/runs/{run['id']}/continue", json={"additionalIterations": 1})
    saved = client.get(f"/api/exports/{created['id']}").json()
    assert saved["frameCount"] == 2
    assert [frame["ordinal"] for frame in saved["frames"]] == [0, 1]


def test_preview_uses_renderer_and_validates_frame_range(client: TestClient) -> None:
    run = create_completed_run(client, 1)
    payload = {
        "runId": run["id"],
        "sequenceScope": "run",
        "frameOrdinal": 0,
        "resolutionMode": "custom",
        "width": 300,
        "height": 200,
        "fitMode": "cover",
        "backgroundColor": "#223344",
        "includeFrameLabels": True,
        "includeBranchLabels": True,
        "includePromptCaptions": False,
        "promptCaptionMaxCharacters": 80,
    }
    response = client.post("/api/exports/preview", json=payload)
    assert response.status_code == 200
    with Image.open(io.BytesIO(response.content)) as preview:
        assert preview.size == (300, 200)
    assert (
        client.post("/api/exports/preview", json={**payload, "frameOrdinal": 50}).status_code == 422
    )


def test_renderer_contain_cover_stretch_and_background(app, data_dir) -> None:
    run = create_completed_run(TestClient(app), 1)
    frame = app.state.lineage_service.sequence(run["id"], "run").frames[0]
    path = app.state.repository.artifact_row(frame.artifactId)["storage_path"]
    renderer = FrameRenderer(app.state.storage)
    for mode in FitMode:
        target = data_dir / f"{mode.value}.png"
        result = renderer.render(
            frame,
            path,
            target,
            RenderOptions(200, 200, mode, "#102030", False, False, False, 80),
        )
        assert result.width == result.height == 200
        with Image.open(target) as image:
            assert image.mode == "RGB"
            if mode is FitMode.CONTAIN:
                assert image.getpixel((0, 0)) == (16, 32, 48)


def test_ffmpeg_and_animated_webp_detection_are_runtime_probes(tmp_path) -> None:
    missing = detect_ffmpeg(tmp_path / "missing-ffmpeg")
    assert missing.mp4_available is False
    assert missing.executable is None
    assert isinstance(detect_animated_webp(), bool)


def test_ffmpeg_configured_path_and_missing_encoder_are_detected(tmp_path, monkeypatch) -> None:
    executable = tmp_path / "ffmpeg.exe"
    executable.touch()

    def fake_run(_executable, *arguments, **_kwargs):
        output = ""
        if arguments == ("-version",):
            output = "ffmpeg version test-build\n"
        elif "-muxers" in arguments:
            output = " E  mp4             MP4 (MPEG-4 Part 14)\n"
        elif "-encoders" in arguments:
            output = " V..... libx264             H.264\n"
        return CompletedProcess([], 0, output, "")

    monkeypatch.setattr(ffmpeg_service, "_run", fake_run)
    monkeypatch.setattr(ffmpeg_service.shutil, "which", lambda _name: None)
    detected = ffmpeg_service.detect_ffmpeg(executable)
    assert detected.mp4_available is True
    assert detected.h264_encoder == "libx264"
    assert detected.version_summary == "ffmpeg version test-build"

    def without_encoder(_executable, *arguments, **_kwargs):
        result = fake_run(_executable, *arguments, **_kwargs)
        if "-encoders" in arguments:
            return CompletedProcess([], 0, " V..... h264_mf H.264\n", "")
        return result

    monkeypatch.setattr(ffmpeg_service, "_run", without_encoder)
    missing_encoder = ffmpeg_service.detect_ffmpeg(executable)
    assert missing_encoder.mp4_available is False
    assert "libx264" in (missing_encoder.warning or "")


def test_ffmpeg_path_lookup_is_used_when_no_path_is_configured(tmp_path, monkeypatch) -> None:
    executable = tmp_path / "ffmpeg.exe"
    executable.touch()
    monkeypatch.setattr(
        ffmpeg_service.shutil,
        "which",
        lambda name: str(executable) if name == "ffmpeg" else None,
    )
    monkeypatch.setattr(
        ffmpeg_service,
        "_run",
        lambda _path, *arguments, **_kwargs: CompletedProcess(
            [],
            0,
            (
                "ffmpeg version path-build\n"
                if arguments == ("-version",)
                else " E  mp4             MP4 (MPEG-4 Part 14)\n"
                if "-muxers" in arguments
                else " V..... libx264 H.264\n"
            ),
            "",
        ),
    )
    assert ffmpeg_service.detect_ffmpeg().mp4_available is True


@pytest.mark.skipif(not detect_animated_webp(), reason="Animated WebP unavailable")
def test_real_animated_webp_is_multiframe(client: TestClient) -> None:
    run = create_completed_run(client)
    completed = wait_export(
        client,
        client.post(f"/api/runs/{run['id']}/exports", json=settings("animatedWebp")).json()["id"],
    )
    assert completed["status"] == "completed", completed
    with Image.open(
        io.BytesIO(client.get(completed["artifact"]["downloadUrl"]).content)
    ) as animation:
        assert animation.is_animated
        assert animation.n_frames == 3


def test_active_export_blocks_run_deletion_then_cancel_and_retry_reuses_snapshot(
    client: TestClient, app, monkeypatch
) -> None:
    run = create_completed_run(client)
    original = app.state.export_service.renderer.render
    entered = threading.Event()

    def delayed_render(*args, **kwargs):
        entered.set()
        time.sleep(0.15)
        return original(*args, **kwargs)

    monkeypatch.setattr(app.state.export_service.renderer, "render", delayed_render)
    created = client.post(f"/api/runs/{run['id']}/exports", json=settings("gif")).json()
    assert entered.wait(timeout=2)
    blocked = client.delete(f"/api/runs/{run['id']}")
    assert blocked.status_code == 409
    assert "Active exports" in blocked.json()["error"]["message"]
    client.post(f"/api/exports/{created['id']}/cancel")
    canceled = wait_export(client, created["id"])
    assert canceled["status"] == "canceled"
    snapshot = [frame["artifactIdSnapshot"] for frame in canceled["frames"]]
    monkeypatch.setattr(app.state.export_service.renderer, "render", original)
    retried = client.post(f"/api/exports/{created['id']}/retry")
    assert retried.status_code == 202
    completed = wait_export(client, created["id"])
    assert completed["status"] == "completed", completed
    assert [frame["artifactIdSnapshot"] for frame in completed["frames"]] == snapshot


def test_startup_recovery_fails_export_and_cleans_partial_directory(data_dir) -> None:
    settings_value = Settings(
        image_telephone_data_dir=data_dir, image_telephone_mock_generation=True
    )
    first = create_app(settings_value, MockImageAdapter(), runner_factory=InlineRunner)
    with TestClient(first) as first_client:
        run = create_completed_run(first_client)
        completed = wait_export(
            first_client,
            first_client.post(
                f"/api/runs/{run['id']}/exports", json=settings("contactSheet")
            ).json()["id"],
        )
        export_id = completed["id"]
        job_id = completed["job"]["id"]
        first.state.repository.db.execute(
            "UPDATE exports SET status = 'running', completed_at = NULL WHERE id = ?",
            (export_id,),
        )
        first.state.repository.db.execute(
            """UPDATE local_jobs SET status = 'running', stage = 'encoding',
            completed_at = NULL WHERE id = ?""",
            (job_id,),
        )
        temporary = first.state.storage.prepare_export(export_id)
        (temporary / "partial.mp4").write_bytes(b"partial")
    recovered = create_app(settings_value, MockImageAdapter(), runner_factory=InlineRunner)
    with TestClient(recovered) as recovered_client:
        item = recovered_client.get(f"/api/exports/{export_id}").json()
        assert item["status"] == "failed"
        assert item["errorCode"] == "interrupted"
        assert not recovered.state.storage.resolve(f"temporary/exports/{export_id}").exists()


@pytest.mark.skipif(not detect_ffmpeg().mp4_available, reason="FFmpeg with libx264 unavailable")
def test_real_mp4_export_has_video_without_audio(client: TestClient) -> None:
    run = create_completed_run(client)
    completed = wait_export(
        client, client.post(f"/api/runs/{run['id']}/exports", json=settings("mp4")).json()["id"]
    )
    assert completed["status"] == "completed", completed
    assert completed["artifact"]["mediaType"] == "video/mp4"
    assert completed["artifact"]["codec"] == "h264"
    assert completed["artifact"]["width"] == 320
    assert completed["artifact"]["height"] == 240
    assert abs(completed["artifact"]["durationMs"] - 660) <= 80
