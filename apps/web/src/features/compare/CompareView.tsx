import type {
  Comparison,
  CostEstimate,
  DriftSeries,
  FrameReference,
  Lineage,
  Run,
  SequenceProjection,
} from "@image-telephone/contracts";
import {
  GitBranch,
  LoaderCircle,
  Play,
  RefreshCw,
  Scale,
  Shuffle,
  X,
  Film,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api } from "../../api/client";
import {
  Button,
  EmptyState,
  Field,
  Metric,
  Notice,
  Panel,
  SectionHeader,
  StatusBadge,
} from "../../components/ui";

type Mode = "side" | "wipe" | "overlay" | "difference";

export function CompareView({
  run,
  runs,
  onSelectRun,
  onBranch,
  onExport,
}: {
  run: Run | null;
  runs: Run[];
  onSelectRun: (run: Run) => void;
  onBranch: (run: Run) => void;
  onExport: () => void;
}) {
  const [sequence, setSequence] = useState<SequenceProjection | null>(null);
  const [lineage, setLineage] = useState<Lineage | null>(null);
  const [analysis, setAnalysis] = useState<Comparison | null>(null);
  const [analysisBusy, setAnalysisBusy] = useState(false);
  const [drift, setDrift] = useState<DriftSeries | null>(null);
  const [a, setA] = useState(0);
  const [b, setB] = useState(1);
  const [mode, setMode] = useState<Mode>("side");
  const [wipe, setWipe] = useState(50);
  const [opacity, setOpacity] = useState(50);
  const [zoom, setZoom] = useState(100);
  const [panX, setPanX] = useState(0);
  const [panY, setPanY] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [branchFrame, setBranchFrame] = useState<FrameReference | null>(null);

  useEffect(() => {
    if (!run) return;
    setBusy(true);
    setError(null);
    void Promise.all([
      api.sequence(run.id),
      api.lineage(run.id),
      api.driftSeries(run.id),
    ])
      .then(([nextSequence, nextLineage, nextDrift]) => {
        setSequence(nextSequence);
        setLineage(nextLineage);
        setDrift(nextDrift);
        setA(0);
        setB(Math.max(0, nextSequence.frames.length - 1));
      })
      .catch((caught: Error) => setError(caught.message))
      .finally(() => setBusy(false));
  }, [run]);

  const frameA = sequence?.frames[a];
  const frameB = sequence?.frames[b];
  useEffect(() => {
    if (!frameA || !frameB || frameA.artifactId === frameB.artifactId) {
      setAnalysis(null);
      setAnalysisBusy(false);
      return;
    }
    let current = true;
    setAnalysisBusy(true);
    void api
      .compare(frameA.artifactId, frameB.artifactId)
      .then((value) => current && setAnalysis(value))
      .catch((caught: Error) => current && setError(caught.message))
      .finally(() => current && setAnalysisBusy(false));
    return () => {
      current = false;
    };
  }, [frameA, frameB]);

  const startDrift = async () => {
    if (!run) return;
    setBusy(true);
    setError(null);
    try {
      let job = await api.startDrift(run.id);
      while (job.status === "queued" || job.status === "running") {
        await new Promise((resolve) => window.setTimeout(resolve, 250));
        job = await api.localJob(job.id);
      }
      setDrift(await api.driftSeries(run.id));
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Analysis failed.");
    } finally {
      setBusy(false);
    }
  };

  if (!run) {
    return (
      <div className="page">
        <EmptyState
          icon={<Scale />}
          title="Choose a run to compare"
          body="Open a saved sequence, then inspect any two frames."
        />
      </div>
    );
  }

  return (
    <div className="page compare-page">
      <header className="page-header compare-header">
        <div>
          <p>Visual inspection</p>
          <h1>Compare frames</h1>
          <span>{run.name}</span>
        </div>
        <div className="compare-header-actions">
          <Field label="Active run">
            <select
              value={run.id}
              onChange={(event) => {
                const next = runs.find(
                  (item) => item.id === event.target.value,
                );
                if (next) onSelectRun(next);
              }}
            >
              {runs.map((item) => (
                <option value={item.id} key={item.id}>
                  {item.name}
                </option>
              ))}
            </select>
          </Field>
          <Button
            variant="secondary"
            icon={<Film size={17} />}
            onClick={onExport}
          >
            Export sequence
          </Button>
        </div>
      </header>
      {error && <Notice tone="error">{error}</Notice>}
      {sequence?.warnings.map((warning) => (
        <Notice tone="warning" key={warning}>
          {warning}
        </Notice>
      ))}

      <div className="compare-controls">
        <FrameSelect
          label="Frame A"
          frames={sequence?.frames ?? []}
          value={a}
          onChange={setA}
        />
        <Button
          variant="quiet"
          icon={<Shuffle size={16} />}
          onClick={() => {
            setA(b);
            setB(a);
          }}
        >
          Swap
        </Button>
        <FrameSelect
          label="Frame B"
          frames={sequence?.frames ?? []}
          value={b}
          onChange={setB}
        />
        <div className="preset-buttons">
          <Button
            variant="secondary"
            onClick={() => {
              setA(0);
              setB(Math.max(0, (sequence?.frames.length ?? 1) - 1));
            }}
          >
            {sequence?.driftBaseline === "firstGeneratedFrame"
              ? "First generated / latest"
              : "Source / latest"}
          </Button>
          <Button
            variant="secondary"
            onClick={() => {
              const last = Math.max(0, (sequence?.frames.length ?? 1) - 1);
              setA(Math.max(0, last - 1));
              setB(last);
            }}
          >
            Previous / latest
          </Button>
          {(sequence?.phaseBoundaries.length ?? 0) > 0 && (
            <select
              aria-label="Compare a phase range"
              defaultValue=""
              onChange={(event) => {
                const boundaryIndex = Number(event.target.value);
                if (!Number.isInteger(boundaryIndex)) return;
                const start =
                  sequence?.phaseBoundaries[boundaryIndex]?.beforeFrameIndex ??
                  0;
                const next =
                  sequence?.phaseBoundaries[boundaryIndex + 1]
                    ?.beforeFrameIndex;
                setA(start);
                setB(
                  Math.max(start, (next ?? sequence?.frames.length ?? 1) - 1),
                );
              }}
            >
              <option value="" disabled>
                Phase start / end
              </option>
              {sequence?.phaseBoundaries.map((boundary, index) => (
                <option value={index} key={boundary.phaseId}>
                  {boundary.phaseName}
                </option>
              ))}
            </select>
          )}
        </div>
      </div>

      <div className="mode-tabs" role="tablist" aria-label="Comparison mode">
        {(["side", "wipe", "overlay", "difference"] as const).map((item) => (
          <button
            role="tab"
            aria-selected={mode === item}
            onClick={() => setMode(item)}
            key={item}
          >
            {item === "side" ? "Side by side" : item}
          </button>
        ))}
      </div>

      {frameA && frameB && (
        <ComparisonStage
          a={frameA}
          b={frameB}
          mode={mode}
          wipe={wipe}
          opacity={opacity}
          zoom={zoom}
          panX={panX}
          panY={panY}
        />
      )}
      <div className="viewport-controls">
        <Field label={`Zoom ${zoom}%`}>
          <input
            type="range"
            min="100"
            max="300"
            value={zoom}
            onChange={(e) => setZoom(Number(e.target.value))}
          />
        </Field>
        <Field label="Horizontal pan">
          <input
            type="range"
            min="-100"
            max="100"
            value={panX}
            onChange={(e) => setPanX(Number(e.target.value))}
          />
        </Field>
        <Field label="Vertical pan">
          <input
            type="range"
            min="-100"
            max="100"
            value={panY}
            onChange={(e) => setPanY(Number(e.target.value))}
          />
        </Field>
        {mode === "wipe" && (
          <Field label={`Wipe ${wipe}%`}>
            <input
              type="range"
              min="0"
              max="100"
              value={wipe}
              onChange={(e) => setWipe(Number(e.target.value))}
            />
          </Field>
        )}
        {mode === "overlay" && (
          <Field label={`B opacity ${opacity}%`}>
            <input
              type="range"
              min="0"
              max="100"
              value={opacity}
              onChange={(e) => setOpacity(Number(e.target.value))}
            />
          </Field>
        )}
      </div>

      <section className="comparison-metrics" aria-label="Comparison metrics">
        <Metric
          label="Drift Index"
          value={analysis ? analysis.metrics.driftIndex.toFixed(1) : "-"}
        />
        <Metric
          label="SSIM"
          value={analysis ? analysis.metrics.ssim.toFixed(3) : "-"}
        />
        <Metric
          label="pHash distance"
          value={analysis ? `${analysis.metrics.pHashDistance} / 64` : "-"}
        />
        <Metric
          label="Color distance"
          value={analysis ? analysis.metrics.colorDistance.toFixed(3) : "-"}
        />
        <Metric
          label="Edge similarity"
          value={analysis ? analysis.metrics.edgeSimilarity.toFixed(3) : "-"}
        />
        <Metric
          label="Mean abs. difference"
          value={
            analysis ? analysis.metrics.meanAbsoluteDifference.toFixed(3) : "-"
          }
        />
      </section>
      {analysisBusy && (
        <p className="analysis-busy" role="status">
          <LoaderCircle className="spinner" size={14} /> Computing local metrics
        </p>
      )}
      <p className="metric-disclaimer">
        Drift metrics estimate visual change between normalized images. They do
        not determine whether an image is better, semantically correct, or
        faithful to the prompt.
      </p>

      <div className="compare-actions">
        {frameA && (
          <Button
            variant="secondary"
            icon={<GitBranch size={16} />}
            onClick={() => setBranchFrame(frameA)}
          >
            Branch from A
          </Button>
        )}
        {frameB && (
          <Button
            variant="secondary"
            icon={<GitBranch size={16} />}
            onClick={() => setBranchFrame(frameB)}
          >
            Branch from B
          </Button>
        )}
      </div>

      <Panel className="drift-panel">
        <SectionHeader
          eyebrow="Local analysis"
          title="Drift across the lineage path"
          action={
            <Button
              disabled={busy}
              icon={
                busy ? (
                  <LoaderCircle className="spinner" size={16} />
                ) : (
                  <Play size={16} />
                )
              }
              onClick={() => void startDrift()}
            >
              {drift?.job?.status === "completed"
                ? "Recheck cache"
                : "Analyze sequence"}
            </Button>
          }
        />
        <DriftChart series={drift} />
      </Panel>

      {lineage && (
        <LineageTree
          lineage={lineage}
          current={run.id}
          onOpen={(id) => {
            const selected = runs.find((item) => item.id === id);
            if (selected) onSelectRun(selected);
          }}
        />
      )}
      {branchFrame && (
        <BranchDialog
          run={run}
          frame={branchFrame}
          onClose={() => setBranchFrame(null)}
          onCreated={(created) => {
            setBranchFrame(null);
            onBranch(created);
          }}
        />
      )}
    </div>
  );
}

function FrameSelect({
  label,
  frames,
  value,
  onChange,
}: {
  label: string;
  frames: FrameReference[];
  value: number;
  onChange: (value: number) => void;
}) {
  return (
    <Field label={label}>
      <select
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
      >
        {frames.map((frame, index) => (
          <option value={index} key={frame.artifactId}>
            {frame.runName} / {frame.label}
            {frame.phaseName ? ` / ${frame.phaseName}` : ""}
          </option>
        ))}
      </select>
    </Field>
  );
}

function ComparisonStage({
  a,
  b,
  mode,
  wipe,
  opacity,
  zoom,
  panX,
  panY,
}: {
  a: FrameReference;
  b: FrameReference;
  mode: Mode;
  wipe: number;
  opacity: number;
  zoom: number;
  panX: number;
  panY: number;
}) {
  const transform = `translate(${panX}px, ${panY}px) scale(${zoom / 100})`;
  if (mode === "side")
    return (
      <div className="comparison-stage side">
        <figure>
          <div>
            <img style={{ transform }} src={a.url} alt="Frame A" />
          </div>
          <figcaption>
            A / {a.runName} / {a.label}
          </figcaption>
        </figure>
        <figure>
          <div>
            <img style={{ transform }} src={b.url} alt="Frame B" />
          </div>
          <figcaption>
            B / {b.runName} / {b.label}
          </figcaption>
        </figure>
      </div>
    );
  if (mode === "difference")
    return (
      <div className="comparison-stage single">
        <DifferenceCanvas a={a.url} b={b.url} />
      </div>
    );
  return (
    <div className="comparison-stage single">
      <div className="layered-images">
        <img style={{ transform }} src={a.url} alt="Frame A" />
        <div
          style={
            mode === "wipe"
              ? { clipPath: `inset(0 ${100 - wipe}% 0 0)` }
              : { opacity: opacity / 100 }
          }
        >
          <img style={{ transform }} src={b.url} alt="Frame B" />
        </div>
        {mode === "wipe" && <i style={{ left: `${wipe}%` }} />}
      </div>
    </div>
  );
}

function DifferenceCanvas({ a, b }: { a: string; b: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const left = new Image();
    const right = new Image();
    let loaded = 0;
    const draw = () => {
      if (++loaded < 2 || !ref.current) return;
      const canvas = ref.current;
      const context = canvas.getContext("2d", { willReadFrequently: true });
      if (!context) return;
      canvas.width = 512;
      canvas.height = 512;
      context.fillStyle = "#7f7f7f";
      context.fillRect(0, 0, 512, 512);
      drawContained(context, left);
      const first = context.getImageData(0, 0, 512, 512);
      context.fillStyle = "#7f7f7f";
      context.fillRect(0, 0, 512, 512);
      drawContained(context, right);
      const second = context.getImageData(0, 0, 512, 512);
      for (let i = 0; i < first.data.length; i += 4) {
        first.data[i] = Math.abs(first.data[i] - second.data[i]);
        first.data[i + 1] = Math.abs(first.data[i + 1] - second.data[i + 1]);
        first.data[i + 2] = Math.abs(first.data[i + 2] - second.data[i + 2]);
      }
      context.putImageData(first, 0, 0);
    };
    left.onload = draw;
    right.onload = draw;
    left.src = a;
    right.src = b;
  }, [a, b]);
  return (
    <canvas
      ref={ref}
      aria-label="Absolute pixel difference between frames A and B"
    />
  );
}

function drawContained(
  context: CanvasRenderingContext2D,
  image: HTMLImageElement,
) {
  const ratio = Math.min(512 / image.naturalWidth, 512 / image.naturalHeight);
  const width = image.naturalWidth * ratio;
  const height = image.naturalHeight * ratio;
  context.drawImage(
    image,
    (512 - width) / 2,
    (512 - height) / 2,
    width,
    height,
  );
}

function DriftChart({ series }: { series: DriftSeries | null }) {
  if (!series || series.points.length < 2)
    return (
      <p className="empty-inline">
        Run local analysis to calculate previous-frame and baseline drift.
      </p>
    );
  const values = series.points.map(
    (point) => (point.baseline ?? point.source)?.metrics.driftIndex ?? 0,
  );
  return (
    <>
      <div
        className="drift-chart"
        role="img"
        aria-label="Drift Index from baseline by frame"
      >
        {values.map((value, index) => (
          <div
            className={
              series.points[index].frame.phaseBoundaryBefore
                ? "phase-start"
                : ""
            }
            title={
              series.points[index].frame.phaseBoundaryBefore
                ? `Phase: ${series.points[index].frame.phaseName}`
                : undefined
            }
            key={series.points[index].frame.artifactId}
          >
            <i style={{ height: `${Math.max(2, value)}%` }} />
            <span>{index}</span>
          </div>
        ))}
      </div>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Frame</th>
              <th>Previous drift</th>
              <th>
                {series.sequence.driftBaseline === "firstGeneratedFrame"
                  ? "First-frame drift"
                  : "Source drift"}
              </th>
              <th>SSIM from baseline</th>
            </tr>
          </thead>
          <tbody>
            {series.points.map((point) => (
              <tr key={point.frame.artifactId}>
                <th>
                  {point.frame.runName} / {point.frame.label}
                  {point.frame.phaseName ? ` / ${point.frame.phaseName}` : ""}
                </th>
                <td>{point.previous?.metrics.driftIndex.toFixed(1) ?? "-"}</td>
                <td>
                  {(point.baseline ?? point.source)?.metrics.driftIndex.toFixed(
                    1,
                  ) ?? "-"}
                </td>
                <td>
                  {(point.baseline ?? point.source)?.metrics.ssim.toFixed(3) ??
                    "-"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

function LineageTree({
  lineage,
  current,
  onOpen,
}: {
  lineage: Lineage;
  current: string;
  onOpen: (id: string) => void;
}) {
  const byId = new Map(lineage.runs.map((item) => [item.id, item]));
  const depth = (id: string) => {
    let value = 0;
    let next = byId.get(id)?.parentRunId;
    const visited = new Set<string>();
    while (next && byId.has(next) && !visited.has(next)) {
      visited.add(next);
      value += 1;
      next = byId.get(next)?.parentRunId ?? null;
    }
    return value;
  };
  return (
    <Panel className="lineage-panel">
      <SectionHeader eyebrow={`${lineage.runs.length} runs`} title="Lineage" />
      <div className="lineage-tree" role="tree" aria-label="Run lineage">
        {lineage.runs.map((item) => (
          <button
            key={item.id}
            role="treeitem"
            aria-level={depth(item.id) + 1}
            aria-current={item.id === current ? "true" : undefined}
            style={{ marginLeft: depth(item.id) * 28 }}
            onClick={() => onOpen(item.id)}
          >
            <GitBranch size={16} />
            <span>
              <strong>{item.name}</strong>
              <span>
                {item.originType === "textPrompt"
                  ? "Prompt root"
                  : item.originType === "branch"
                    ? "Branch"
                    : "Uploaded root"}
              </span>
              <small>
                {item.branchSourceFrameLabel
                  ? `from ${item.branchSourceRunNameSnapshot} / ${item.branchSourceFrameLabel}`
                  : "Lineage root"}
              </small>
            </span>
            <StatusBadge status={item.status} />
          </button>
        ))}
      </div>
    </Panel>
  );
}

function BranchDialog({
  run,
  frame,
  onClose,
  onCreated,
}: {
  run: Run;
  frame: FrameReference;
  onClose: () => void;
  onCreated: (run: Run) => void;
}) {
  const [name, setName] = useState(`${run.name} branch`);
  const [prompt, setPrompt] = useState(run.prompt);
  const [iterations, setIterations] = useState(5);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [estimate, setEstimate] = useState<CostEstimate | null>(null);
  useEffect(() => {
    void api
      .costEstimate({
        model: run.model,
        size: run.size,
        quality: run.quality,
        iterations,
      })
      .then(setEstimate)
      .catch(() => setEstimate(null));
  }, [iterations, run.model, run.quality, run.size]);
  const create = async () => {
    setBusy(true);
    setError(null);
    try {
      onCreated(
        await api.branch(run.id, {
          artifactId: frame.artifactId,
          name,
          prompt,
          model: run.model,
          size: run.size,
          quality: run.quality,
          outputFormat: run.outputFormat,
          iterations,
        }),
      );
    } catch (caught) {
      setError(
        caught instanceof Error ? caught.message : "Branch creation failed.",
      );
      setBusy(false);
    }
  };
  return (
    <div className="dialog-backdrop" role="presentation">
      <section
        className="dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="branch-title"
      >
        <header>
          <div>
            <span>New independent run</span>
            <h2 id="branch-title">Branch from {frame.label}</h2>
          </div>
          <button className="icon-button" aria-label="Close" onClick={onClose}>
            <X size={18} />
          </button>
        </header>
        {error && <Notice tone="error">{error}</Notice>}
        <div className="branch-source">
          <img src={frame.url} alt="" />
          <span>
            {frame.runName}
            <strong>{frame.label}</strong>
          </span>
        </div>
        <Field label="Run name">
          <input value={name} onChange={(e) => setName(e.target.value)} />
        </Field>
        <Field label="Added instructions">
          <textarea
            rows={4}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
          />
        </Field>
        <Field label="Iterations">
          <input
            type="number"
            min="1"
            max="50"
            value={iterations}
            onChange={(e) =>
              setIterations(Math.max(1, Math.min(50, Number(e.target.value))))
            }
          />
        </Field>
        <div className="branch-estimate">
          <Metric
            label="Estimated branch cost"
            value={
              estimate?.totalEstimateUsd
                ? new Intl.NumberFormat("en-US", {
                    style: "currency",
                    currency: "USD",
                    maximumFractionDigits: 3,
                  }).format(Number(estimate.totalEstimateUsd))
                : "Unavailable"
            }
          />
          <Metric label="Steps" value={String(iterations)} />
        </div>
        <Notice>
          The source is copied into a new run. Creating the branch queues its
          generation through the normal provider workflow.
        </Notice>
        <footer>
          <Button variant="quiet" onClick={onClose}>
            Cancel
          </Button>
          <Button
            disabled={busy || !prompt.trim()}
            icon={
              busy ? (
                <RefreshCw className="spinner" size={16} />
              ) : (
                <GitBranch size={16} />
              )
            }
            onClick={() => void create()}
          >
            Create branch
          </Button>
        </footer>
      </section>
    </div>
  );
}
