from __future__ import annotations

import importlib.util
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, Header, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import TypeAdapter, ValidationError

from app.config import Settings
from app.domain.models import (
    AcceptPromptImprovementRequest,
    AppendRunPhaseRequest,
    BranchRunRequest,
    CandidateBatch,
    CandidateBranchRequest,
    CandidateEstimate,
    CandidateEstimateRequest,
    CandidateSetCapabilities,
    ComparisonAnalysis,
    ComparisonRequest,
    ContinueRunRequest,
    CostEstimate,
    CostEstimateRequest,
    CreateCandidateBatchRequest,
    CreatePromptImprovementRequest,
    CreatePromptRunRequest,
    CreateRunPhaseRequest,
    DeleteRunPhaseResponse,
    DeleteRunResponse,
    DriftSeries,
    ErrorDetail,
    ErrorResponse,
    ExportCapabilities,
    ExportDeleteResponse,
    ExportPreviewRequest,
    ExportSettings,
    FrameReference,
    Health,
    ImageGenerationSettings,
    Lineage,
    LocalAnalysisJob,
    LocalJob,
    LocalJobKind,
    MediaExport,
    PromptImprovement,
    PromptImprovementList,
    PromptPurpose,
    Readiness,
    ReadinessCheck,
    Run,
    RunPhase,
    RunStatus,
    RunStatusResponse,
    RunTelemetry,
    RuntimeConfiguration,
    SelectCandidateRequest,
    SelectCandidateResponse,
    SequenceProjection,
    Step,
    StopRunResponse,
    TelemetryExport,
    ToolManifest,
    UpdateRunPhaseRequest,
)
from app.repositories.analysis import AnalysisRepository
from app.repositories.candidates import CandidateRepository
from app.repositories.database import Database, DatabaseError
from app.repositories.exports import ExportRepository
from app.repositories.prompts import PromptImprovementRepository
from app.repositories.runs import RunRepository
from app.services.analysis_jobs import AnalysisJobService
from app.services.candidates import (
    DOCUMENTATION_VERIFIED_AT,
    MAX_CANDIDATES_PER_BATCH,
    CandidateBatchRunner,
    CandidateBatchService,
)
from app.services.capabilities import MODELS
from app.services.comparison import ComparisonService
from app.services.errors import AppError, public_error
from app.services.exports import ExportService
from app.services.ffmpeg import ExportCapabilityService
from app.services.frame_renderer import FrameRenderer
from app.services.generation import GenerationService
from app.services.jobs import RunJobRunner
from app.services.lineage import LineageService
from app.services.openai_adapter import MockImageAdapter, OpenAIImageAdapter
from app.services.phases import PhaseService
from app.services.pricing import PricingService
from app.services.prompt_assistant import PromptAssistantService
from app.services.storage import MEDIA_TYPES, StorageService
from app.services.telemetry import TelemetryService

VERSION = "2.5.0-alpha.1"


def create_app(
    settings: Settings | None = None,
    adapter: object | None = None,
    runner_factory: Callable[[Callable[[str, str], None]], object] | None = None,
) -> FastAPI:
    runtime = settings or Settings()
    data_root = Path(runtime.image_telephone_data_dir).resolve()
    storage = StorageService(data_root, runtime.max_upload_bytes)
    database = Database(data_root / "image-telephone.sqlite3")
    repository = RunRepository(database)
    analysis_repository = AnalysisRepository(database)
    export_repository = ExportRepository(database)
    candidate_repository = CandidateRepository(database)
    prompt_repository = PromptImprovementRepository(database)
    provider = adapter or (
        MockImageAdapter(
            runtime.image_telephone_mock_delay_ms,
            runtime.image_telephone_mock_transient_failures,
            runtime.image_telephone_mock_permanent_failure,
        )
        if runtime.image_telephone_mock_generation
        else OpenAIImageAdapter()
    )
    pricing = PricingService()
    telemetry = TelemetryService(prompt_repository)
    service = GenerationService(  # type: ignore[arg-type]
        repository, storage, provider, runtime.openai_api_key, pricing
    )
    repository.recover_interrupted()
    repository.recover_local_jobs()
    candidate_repository.recover_interrupted()
    interrupted_exports = export_repository.recover_interrupted()
    job_runner = (
        runner_factory(service.execute) if runner_factory else RunJobRunner(service.execute)
    )
    mock_failure_slots = {
        int(value)
        for value in runtime.image_telephone_mock_candidate_failure_slots.split(",")
        if value.strip().isdigit()
    }
    candidate_service = CandidateBatchService(
        repository,
        candidate_repository,
        prompt_repository,
        storage,
        provider,
        pricing,
        runtime.openai_api_key,
        mock_failure_slots,
    )
    candidate_runner = CandidateBatchRunner(
        candidate_service.execute, runtime.image_telephone_candidate_workers
    )
    lineage = LineageService(repository, storage, pricing, candidate_repository)
    phases = PhaseService(repository, prompt_repository)
    prompt_assistant = PromptAssistantService(
        prompt_repository,
        repository,
        storage,
        runtime.openai_api_key,
        runtime.image_telephone_prompt_model,
        runtime.image_telephone_prompt_reasoning_effort,
        runtime.image_telephone_prompt_max_output_tokens,
        runtime.image_telephone_prompt_context_max_edge,
        runtime.image_telephone_prompt_max_retries,
        runtime.image_telephone_mock_generation,
    )
    comparisons = ComparisonService(repository, analysis_repository, storage)
    analysis_jobs = AnalysisJobService(analysis_repository, lineage, comparisons)
    export_capabilities = ExportCapabilityService(runtime.image_telephone_ffmpeg_path)
    export_service = ExportService(
        export_repository,
        repository,
        lineage,
        storage,
        export_capabilities,
        FrameRenderer(storage, runtime.image_telephone_export_font_path),
        runtime.image_telephone_export_workers,
        runtime.image_telephone_max_export_bytes,
        runtime.image_telephone_max_export_duration_seconds,
    )
    for export_id in interrupted_exports:
        storage.cleanup_export_temporary(export_id)
    storage.cleanup_abandoned_exports()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        job_runner.shutdown()  # type: ignore[attr-defined]
        candidate_runner.shutdown()
        analysis_jobs.shutdown()
        export_service.shutdown()

    app = FastAPI(title="Image Telephone API", version=VERSION, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            f"http://{runtime.image_telephone_web_host}:{runtime.image_telephone_web_port}",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.repository, app.state.storage, app.state.generation_service, app.state.job_runner = (
        repository,
        storage,
        service,
        job_runner,
    )
    app.state.pricing_service, app.state.telemetry_service = pricing, telemetry
    app.state.candidate_repository = candidate_repository
    app.state.candidate_service = candidate_service
    app.state.candidate_runner = candidate_runner
    app.state.lineage_service = lineage
    app.state.comparison_service = comparisons
    app.state.analysis_job_service = analysis_jobs
    app.state.export_service = export_service
    app.state.export_capabilities = export_capabilities
    app.state.phase_service = phases
    app.state.prompt_assistant_service = prompt_assistant

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, error: AppError) -> JSONResponse:
        payload = ErrorResponse(
            error=ErrorDetail(
                code=error.code,
                message=error.safe_message,
                requestId=request.headers.get("x-request-id", uuid.uuid4().hex),
            )
        )
        return JSONResponse(status_code=error.status_code, content=payload.model_dump())

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, error: RequestValidationError) -> JSONResponse:
        payload = ErrorResponse(
            error=ErrorDetail(
                code="validation_error",
                message="The request could not be validated.",
                requestId=request.headers.get("x-request-id", uuid.uuid4().hex),
                details=[
                    {"location": list(item["loc"]), "message": item["msg"], "type": item["type"]}
                    for item in error.errors()
                ],
            )
        )
        return JSONResponse(status_code=422, content=payload.model_dump())

    @app.exception_handler(DatabaseError)
    async def database_error_handler(request: Request, error: DatabaseError) -> JSONResponse:
        payload = ErrorResponse(
            error=ErrorDetail(
                code="database_failure",
                message="The local run database is unavailable.",
                requestId=request.headers.get("x-request-id", uuid.uuid4().hex),
            )
        )
        return JSONResponse(status_code=500, content=payload.model_dump())

    @app.exception_handler(Exception)
    async def unknown_error_handler(request: Request, error: Exception) -> JSONResponse:
        payload = ErrorResponse(
            error=ErrorDetail(
                code="unknown_failure",
                message="The request failed unexpectedly.",
                requestId=request.headers.get("x-request-id", uuid.uuid4().hex),
            )
        )
        return JSONResponse(status_code=500, content=payload.model_dump())

    @app.get("/health", response_model=Health)
    def health() -> Health:
        return Health(status="ok", version=VERSION)

    @app.get("/ready", response_model=Readiness)
    def ready() -> Readiness:
        checks = {
            "database": ReadinessCheck(
                status="ok" if database.ready() else "error",
                detail="SQLite is accessible." if database.ready() else "SQLite is unavailable.",
            ),
            "storage": ReadinessCheck(
                status="ok" if storage.writable() else "error",
                detail="Managed storage is writable."
                if storage.writable()
                else "Managed storage is unavailable.",
            ),
            "configuration": ReadinessCheck(
                status="ok"
                if runtime.openai_api_key or runtime.image_telephone_mock_generation
                else "warning",
                detail="Provider credentials are configured."
                if runtime.openai_api_key
                else "A temporary browser key is required for real generation.",
            ),
            "openaiSdk": ReadinessCheck(
                status="ok" if importlib.util.find_spec("openai") else "error",
                detail="OpenAI SDK is available.",
            ),
        }
        status = (
            "ready" if all(check.status != "error" for check in checks.values()) else "not_ready"
        )
        return Readiness(status=status, checks=checks)

    @app.get("/api/tool-manifest", response_model=ToolManifest)
    def manifest() -> ToolManifest:
        return ToolManifest(
            schemaVersion="1.0",
            id="image-telephone",
            name="Image Telephone",
            description="Local-first image replication workspace",
            version=VERSION,
            category="image",
            capabilities=[
                "image.upload",
                "image.generate",
                "image.generate.fromPrompt",
                "image.edit.sequential",
                "image.candidates.generate",
                "image.candidates.select",
                "image.candidates.retryMissing",
                "lineage.branch.candidate",
                "image.output.png",
                "image.output.jpeg",
                "image.output.webp",
                "job.progress",
                "job.cancel",
                "job.retry",
                "history",
                "telemetry.usage",
                "telemetry.cost",
                "telemetry.export",
                "budget.estimate",
                "artifact.download",
                "lineage.branch",
                "lineage.sequence",
                "comparison.local",
                "drift.analysis",
                "sequence.export",
                "media.export.mp4",
                "media.export.gif",
                "media.export.webp",
                "media.export.contactSheet",
                "media.export.zip",
                "export.progress",
                "export.cancel",
                "export.download",
                "run.phases",
                "prompt.assistance",
                "prompt.assistance.imageContext",
            ],
            apiVersion="v1",
            healthEndpoint="/health",
            readinessEndpoint="/ready",
        )

    @app.get("/api/config", response_model=RuntimeConfiguration)
    def config() -> RuntimeConfiguration:
        return RuntimeConfiguration(
            apiVersion="v1",
            defaultModel=MODELS[0].id,
            models=MODELS,
            apiKeyConfigured=bool(runtime.openai_api_key),
            mockGeneration=runtime.image_telephone_mock_generation,
            maxUploadBytes=runtime.max_upload_bytes,
            supportedMediaTypes=list(MEDIA_TYPES),
            promptAssistant=prompt_assistant.capabilities(),
            candidateSets=CandidateSetCapabilities(
                available=True,
                maximumCandidateCount=MAX_CANDIDATES_PER_BATCH,
                workerCount=runtime.image_telephone_candidate_workers,
                mockVariation=runtime.image_telephone_mock_generation,
                documentationVerifiedAt=DOCUMENTATION_VERIFIED_AT,
            ),
        )

    @app.get("/api/export-capabilities", response_model=ExportCapabilities)
    def get_export_capabilities() -> ExportCapabilities:
        return export_capabilities.public()

    @app.get("/api/runs", response_model=list[Run])
    def list_runs() -> list[Run]:
        return repository.list()

    @app.post("/api/cost-estimates", response_model=CostEstimate)
    def cost_estimate(request: CostEstimateRequest) -> CostEstimate:
        return pricing.estimate(
            request.model_copy(update={"mock": runtime.image_telephone_mock_generation})
        )

    @app.post("/api/candidate-estimates", response_model=CandidateEstimate)
    def candidate_estimate(request: CandidateEstimateRequest) -> CandidateEstimate:
        return candidate_service.estimate(request)

    @app.get("/api/runs/{run_id}", response_model=Run)
    def get_run(run_id: str) -> Run:
        run = repository.get(run_id)
        if run is None:
            raise public_error("not_found", "The requested run was not found.")
        return run

    @app.get("/api/runs/{run_id}/steps", response_model=list[Step])
    def get_steps(run_id: str) -> list[Step]:
        run = get_run(run_id)
        return run.steps

    @app.get("/api/runs/{run_id}/status", response_model=RunStatusResponse)
    def get_run_status(run_id: str) -> RunStatusResponse:
        run = get_run(run_id)
        active_step = next(
            (
                step.index
                for step in reversed(run.steps)
                if step.status.value in {"queued", "running"}
            ),
            None,
        )
        current_step = active_step
        if current_step is None and run.status in {RunStatus.QUEUED, RunStatus.RUNNING}:
            current_step = run.completedIterations + 1
        elapsed_ms = run.totalLatencyMs or 0
        if run.startedAt and not run.completedAt:
            started = datetime.fromisoformat(run.startedAt.replace("Z", "+00:00"))
            elapsed_ms = round((datetime.now(UTC) - started).total_seconds() * 1000)
        return RunStatusResponse(
            runId=run.id,
            status=run.status,
            currentStep=current_step,
            requestedIterations=run.requestedIterations,
            completedIterations=run.completedIterations,
            progressPercent=(
                round((run.completedIterations / run.requestedIterations) * 100)
                if run.requestedIterations
                else 0
            ),
            elapsedMs=max(0, elapsed_ms),
        )

    def create_image_run(
        image: Annotated[UploadFile, File()],
        name: Annotated[str, Form()],
        prompt: Annotated[str, Form()],
        model: Annotated[str, Form()],
        iterations: Annotated[int, Form(ge=1, le=50)],
        size: Annotated[str, Form()] = "auto",
        quality: Annotated[str, Form()] = "medium",
        output_format: Annotated[str, Form(alias="outputFormat")] = "png",
        size_mode: Annotated[str, Form(alias="sizeMode")] = "auto",
        width: Annotated[int | None, Form()] = None,
        height: Annotated[int | None, Form()] = None,
        output_compression: Annotated[
            int | None, Form(alias="outputCompression", ge=0, le=100)
        ] = None,
        background: Annotated[str, Form()] = "auto",
        moderation: Annotated[str, Form()] = "auto",
        estimated_budget_micro_usd: Annotated[
            int | None, Form(alias="estimatedBudgetMicroUsd", ge=0)
        ] = None,
        phases_json: Annotated[str | None, Form(alias="phases")] = None,
    ) -> Run:
        settings = ImageGenerationSettings(
            model=model,
            quality=quality,
            sizeMode=size_mode,
            size=size,
            width=width,
            height=height,
            outputFormat=output_format,
            outputCompression=output_compression,
            background=background,
            moderation=moderation,
        )
        phase_plan = None
        if phases_json is not None:
            try:
                phase_plan = TypeAdapter(list[CreateRunPhaseRequest]).validate_json(phases_json)
            except ValidationError as error:
                raise public_error(
                    "validation_error", "The phase plan could not be validated."
                ) from error
        validate_prompt_improvements(phase_plan or [])
        return service.create_draft(
            image.file,
            image.filename or "source",
            image.content_type or "",
            name,
            prompt,
            model,
            iterations,
            size,
            quality,
            output_format,
            estimated_budget_micro_usd,
            settings,
            phase_plan,
        )

    app.post("/api/runs/from-image", response_model=Run, status_code=201)(create_image_run)
    app.post("/api/runs", response_model=Run, status_code=201, deprecated=True)(create_image_run)

    @app.post("/api/runs/from-prompt", response_model=Run, status_code=201)
    def create_prompt_run(request: CreatePromptRunRequest) -> Run:
        validate_prompt_improvements(request.phases or [])
        if request.initialPromptImprovementId:
            improvement = prompt_repository.get(request.initialPromptImprovementId)
            if (
                improvement is None
                or improvement.purpose is not PromptPurpose.INITIAL_GENERATION
                or improvement.acceptedPrompt != request.initialPrompt.strip()
            ):
                raise public_error(
                    "prompt_improvement_invalid",
                    "The accepted prompt improvement does not match the initial prompt.",
                )
        return service.create_prompt_draft(
            request.name,
            request.initialPrompt,
            request.iterationPrompt,
            request.iterations,
            request.settings,
            request.estimatedBudgetMicroUsd,
            request.phases,
            request.initialPromptImprovementId,
        )

    def validate_prompt_improvements(plan: list[CreateRunPhaseRequest]) -> None:
        for phase in plan:
            if not phase.promptImprovementId:
                continue
            improvement = prompt_repository.get(phase.promptImprovementId)
            if (
                improvement is None
                or improvement.purpose is not PromptPurpose.ITERATION_EDIT
                or improvement.acceptedPrompt != phase.prompt.strip()
            ):
                raise public_error(
                    "prompt_improvement_invalid",
                    "An accepted prompt improvement does not match its phase prompt.",
                )

    @app.get("/api/runs/{run_id}/phases", response_model=list[RunPhase])
    def list_phases(run_id: str) -> list[RunPhase]:
        return phases.list(run_id)

    @app.post("/api/runs/{run_id}/phases", response_model=RunPhase, status_code=201)
    def append_phase(
        run_id: str,
        request: AppendRunPhaseRequest,
        x_openai_api_key: Annotated[str | None, Header()] = None,
    ) -> RunPhase:
        phase = phases.append(run_id, request)
        if request.startImmediately:
            queued, api_key = service.queue_start(run_id, x_openai_api_key)
            if not job_runner.submit(run_id, api_key):  # type: ignore[attr-defined]
                raise public_error("run_active", "This run already has an active worker.")
            refreshed = repository.phase(queued.id, phase.id)
            assert refreshed is not None
            return refreshed
        return phase

    @app.patch("/api/runs/{run_id}/phases/{phase_id}", response_model=RunPhase)
    def update_phase(run_id: str, phase_id: str, request: UpdateRunPhaseRequest) -> RunPhase:
        return phases.update(run_id, phase_id, request)

    @app.delete("/api/runs/{run_id}/phases/{phase_id}", response_model=DeleteRunPhaseResponse)
    def delete_phase(run_id: str, phase_id: str) -> DeleteRunPhaseResponse:
        return phases.delete(run_id, phase_id)

    @app.post("/api/prompt-improvements", response_model=PromptImprovement, status_code=201)
    def improve_prompt(
        request: CreatePromptImprovementRequest,
        x_openai_api_key: Annotated[str | None, Header()] = None,
    ) -> PromptImprovement:
        return prompt_assistant.improve(request, x_openai_api_key)

    @app.get("/api/runs/{run_id}/prompt-improvements", response_model=PromptImprovementList)
    def list_prompt_improvements(run_id: str) -> PromptImprovementList:
        get_run(run_id)
        return PromptImprovementList(items=prompt_repository.list_for_run(run_id))

    @app.post(
        "/api/prompt-improvements/{improvement_id}/accept",
        response_model=PromptImprovement,
    )
    def accept_prompt_improvement(
        improvement_id: str, request: AcceptPromptImprovementRequest
    ) -> PromptImprovement:
        return prompt_assistant.accept(improvement_id, request)

    @app.post(
        "/api/prompt-improvements/{improvement_id}/reject",
        response_model=PromptImprovement,
    )
    def reject_prompt_improvement(improvement_id: str) -> PromptImprovement:
        return prompt_assistant.reject(improvement_id)

    @app.delete("/api/prompt-improvements/{improvement_id}")
    def delete_prompt_improvement(improvement_id: str) -> dict[str, object]:
        return {"id": improvement_id, "deleted": prompt_assistant.delete(improvement_id)}

    @app.post("/api/runs/{run_id}/start", response_model=Run, status_code=202)
    def start_run(
        run_id: str,
        x_openai_api_key: Annotated[str | None, Header()] = None,
    ) -> Run:
        queued, api_key = service.queue_start(run_id, x_openai_api_key)
        if not job_runner.submit(run_id, api_key):  # type: ignore[attr-defined]
            raise public_error("run_active", "This run already has an active worker.")
        return queued

    @app.post("/api/runs/{run_id}/continue", response_model=Run, status_code=202)
    def continue_run(
        run_id: str,
        request: ContinueRunRequest,
        x_openai_api_key: Annotated[str | None, Header()] = None,
    ) -> Run:
        queued, api_key = service.queue_continuation(
            run_id,
            request.additionalIterations,
            x_openai_api_key,
            request.estimatedBudgetMicroUsd,
            request.removeBudget,
        )
        if not job_runner.submit(run_id, api_key):  # type: ignore[attr-defined]
            raise public_error("run_active", "This run already has an active worker.")
        return queued

    @app.post("/api/runs/{run_id}/branches", response_model=Run, status_code=201)
    def create_branch(run_id: str, request: BranchRunRequest) -> Run:
        return lineage.create_branch(run_id, request)

    @app.get("/api/runs/{run_id}/candidate-batches", response_model=list[CandidateBatch])
    def list_candidate_batches(run_id: str) -> list[CandidateBatch]:
        get_run(run_id)
        return candidate_repository.list_for_run(run_id)

    @app.post(
        "/api/runs/{run_id}/candidate-batches",
        response_model=CandidateBatch,
        status_code=202,
    )
    def create_candidate_batch(
        run_id: str,
        request: CreateCandidateBatchRequest,
        x_openai_api_key: Annotated[str | None, Header()] = None,
    ) -> CandidateBatch:
        batch, api_key = candidate_service.create(run_id, request, x_openai_api_key)
        if request.startImmediately and not candidate_runner.submit(batch.id, api_key):
            raise public_error("candidate_batch_active", "This candidate set is already active.")
        return batch

    @app.get("/api/candidate-batches/{batch_id}", response_model=CandidateBatch)
    def get_candidate_batch(batch_id: str) -> CandidateBatch:
        batch = candidate_repository.batch(batch_id)
        if batch is None:
            raise public_error("not_found", "The requested candidate set was not found.")
        return batch

    @app.get("/api/candidate-batches/{batch_id}/frames", response_model=list[FrameReference])
    def get_candidate_frames(batch_id: str) -> list[FrameReference]:
        return candidate_service.frames(batch_id)

    @app.post("/api/candidate-batches/{batch_id}/cancel", response_model=CandidateBatch)
    def cancel_candidate_batch(batch_id: str) -> CandidateBatch:
        return candidate_service.cancel(batch_id)

    @app.post(
        "/api/candidate-batches/{batch_id}/retry",
        response_model=CandidateBatch,
        status_code=202,
    )
    def retry_candidate_batch(
        batch_id: str,
        x_openai_api_key: Annotated[str | None, Header()] = None,
    ) -> CandidateBatch:
        batch, api_key = candidate_service.retry(batch_id, x_openai_api_key)
        if not candidate_runner.submit(batch.id, api_key):
            raise public_error("candidate_batch_active", "This candidate set is already active.")
        return batch

    @app.post(
        "/api/candidate-batches/{batch_id}/select",
        response_model=SelectCandidateResponse,
    )
    def select_candidate(
        batch_id: str,
        request: SelectCandidateRequest,
        x_openai_api_key: Annotated[str | None, Header()] = None,
    ) -> SelectCandidateResponse:
        response, api_key = candidate_service.select(
            batch_id, request.candidateId, x_openai_api_key
        )
        if response.generationQueued:
            assert api_key is not None
            if not job_runner.submit(response.run.id, api_key):  # type: ignore[attr-defined]
                raise public_error("run_active", "This run already has an active worker.")
        return response

    @app.post("/api/candidates/{candidate_id}/branches", response_model=Run, status_code=201)
    def create_candidate_branch(candidate_id: str, request: CandidateBranchRequest) -> Run:
        return lineage.create_candidate_branch(candidate_id, request)

    @app.get("/api/runs/{run_id}/lineage", response_model=Lineage)
    def get_run_lineage(run_id: str) -> Lineage:
        return lineage.lineage(get_run(run_id).lineageId)

    @app.get("/api/lineages/{lineage_id}", response_model=Lineage)
    def get_lineage(lineage_id: str) -> Lineage:
        return lineage.lineage(lineage_id)

    @app.get("/api/runs/{run_id}/sequence", response_model=SequenceProjection)
    def get_sequence(run_id: str, scope: str = "run") -> SequenceProjection:
        return lineage.sequence(run_id, scope)

    @app.post("/api/comparisons", response_model=ComparisonAnalysis)
    def compare(request: ComparisonRequest) -> ComparisonAnalysis:
        return comparisons.compare(request.artifactAId, request.artifactBId)

    @app.post("/api/runs/{run_id}/drift-analysis", response_model=LocalAnalysisJob, status_code=202)
    def start_drift_analysis(run_id: str) -> LocalAnalysisJob:
        get_run(run_id)
        return analysis_jobs.start(run_id)

    @app.get("/api/runs/{run_id}/drift-series", response_model=DriftSeries)
    def get_drift_series(run_id: str) -> DriftSeries:
        get_run(run_id)
        return analysis_jobs.series(run_id)

    @app.get("/api/local-jobs/{job_id}", response_model=LocalJob)
    def get_local_job(job_id: str) -> LocalJob:
        return analysis_jobs.get(job_id)

    @app.post("/api/local-jobs/{job_id}/cancel", response_model=LocalJob)
    def cancel_local_job(job_id: str) -> LocalJob:
        job = analysis_jobs.get(job_id)
        if job.kind is LocalJobKind.MEDIA_EXPORT and job.exportId:
            canceled = export_service.cancel(job.exportId)
            assert canceled.job is not None
            return canceled.job
        return analysis_jobs.cancel(job_id)

    @app.post("/api/runs/{run_id}/stop", response_model=StopRunResponse)
    def stop_run(run_id: str) -> StopRunResponse:
        return service.stop(run_id)

    @app.post("/api/runs/{run_id}/steps/{step_index}/retry", status_code=202)
    def retry_step(
        run_id: str,
        step_index: int,
        x_openai_api_key: Annotated[str | None, Header()] = None,
    ):
        if job_runner.is_active(run_id):  # type: ignore[attr-defined]
            raise public_error("run_active", "This run still has an active worker.")
        response, api_key = service.queue_retry(run_id, step_index, x_openai_api_key)
        if not job_runner.submit(run_id, api_key):  # type: ignore[attr-defined]
            raise public_error("run_active", "This run already has an active worker.")
        return response

    @app.get("/api/runs/{run_id}/telemetry", response_model=RunTelemetry)
    def get_telemetry(run_id: str) -> RunTelemetry:
        return telemetry.build(get_run(run_id))

    @app.get("/api/runs/{run_id}/telemetry.json", response_model=TelemetryExport)
    def export_telemetry_json(run_id: str) -> Response:
        payload = telemetry.export(get_run(run_id))
        return Response(
            payload.model_dump_json(indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{run_id}-telemetry.json"'},
        )

    @app.get("/api/runs/{run_id}/telemetry.csv")
    def export_telemetry_csv(run_id: str) -> Response:
        return Response(
            telemetry.csv(get_run(run_id)),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{run_id}-telemetry.csv"'},
        )

    @app.delete("/api/runs/{run_id}", response_model=DeleteRunResponse)
    def delete_run(run_id: str) -> DeleteRunResponse:
        return service.delete(run_id)

    def artifact_response(artifact_id: str, download: bool) -> FileResponse:
        result = repository.artifact_path(artifact_id)
        if result is None:
            raise public_error("not_found", "The requested artifact was not found.")
        artifact, relative_path = result
        return FileResponse(
            storage.resolve(relative_path),
            media_type=artifact.mediaType,
            filename=artifact.displayName if download else None,
            content_disposition_type="attachment" if download else "inline",
        )

    @app.get("/api/artifacts/{artifact_id}/content")
    def artifact_content(artifact_id: str) -> FileResponse:
        return artifact_response(artifact_id, False)

    @app.get("/api/artifacts/{artifact_id}/download")
    def artifact_download(artifact_id: str) -> FileResponse:
        return artifact_response(artifact_id, True)

    @app.post("/api/runs/{run_id}/exports", response_model=MediaExport, status_code=202)
    def create_export(run_id: str, settings: ExportSettings) -> MediaExport:
        return export_service.create(run_id, settings)

    @app.get("/api/exports", response_model=list[MediaExport])
    def list_exports() -> list[MediaExport]:
        return export_service.list()

    @app.get("/api/runs/{run_id}/exports", response_model=list[MediaExport])
    def list_run_exports(run_id: str) -> list[MediaExport]:
        get_run(run_id)
        return export_service.list(run_id)

    @app.get("/api/exports/{export_id}", response_model=MediaExport)
    def get_export(export_id: str) -> MediaExport:
        return export_service.get(export_id)

    def export_file(export_id: str, download: bool) -> FileResponse:
        item = export_service.get(export_id)
        if item.status.value != "completed" or not item.artifact:
            raise public_error("export_incomplete", "The export is not ready for download.")
        relative = export_repository.output_storage_path(export_id)
        if not relative:
            raise public_error("not_found", "The completed export file was not found.")
        return FileResponse(
            storage.resolve(relative),
            media_type=item.artifact.mediaType,
            filename=item.artifact.fileName if download else None,
            content_disposition_type="attachment" if download else "inline",
        )

    @app.get("/api/exports/{export_id}/content")
    def export_content(export_id: str) -> FileResponse:
        return export_file(export_id, False)

    @app.get("/api/exports/{export_id}/download")
    def export_download(export_id: str) -> FileResponse:
        return export_file(export_id, True)

    @app.post("/api/exports/{export_id}/cancel", response_model=MediaExport)
    def cancel_export(export_id: str) -> MediaExport:
        return export_service.cancel(export_id)

    @app.post("/api/exports/{export_id}/retry", response_model=MediaExport, status_code=202)
    def retry_export(export_id: str) -> MediaExport:
        return export_service.retry(export_id)

    @app.delete("/api/exports/{export_id}", response_model=ExportDeleteResponse)
    def delete_export(export_id: str) -> ExportDeleteResponse:
        return export_service.delete(export_id)

    @app.post("/api/exports/preview")
    def preview_export(request: ExportPreviewRequest) -> Response:
        return Response(export_service.preview(request), media_type="image/png")

    return app


app = create_app()
