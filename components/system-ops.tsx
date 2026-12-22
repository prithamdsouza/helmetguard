"use client"

import { useState } from "react"
import { ArrowRight, Check, Copy, RefreshCw, Terminal } from "lucide-react"
import type { HealthResponse, ModelInfoResponse, TelemetryResponse } from "@/lib/types"

interface SystemOpsProps {
  backendUrl: string
  onBackendUrlChange: (url: string) => void
  onTestConnection: () => void
  health: HealthResponse | null
  telemetry: TelemetryResponse | null
  modelInfo: ModelInfoResponse | null
}

const CLI_COMMANDS = [
  { label: "Start API Service", cmd: "uvicorn backend.main:app --host 0.0.0.0 --port 8000" },
  { label: "Regenerate Baseline Audit", cmd: "python -m ml.analyze_baseline" },
  { label: "Export ONNX + INT8", cmd: "python -m ml.export --int8" },
  { label: "Run Latency Benchmark", cmd: "python -m ml.benchmark --device cpu" },
]

export default function SystemOps({
  backendUrl,
  onBackendUrlChange,
  onTestConnection,
  health,
  telemetry,
  modelInfo,
}: SystemOpsProps) {
  const [copiedCmd, setCopiedCmd] = useState<string | null>(null)
  const [rawMetrics, setRawMetrics] = useState<string | null>(null)
  const [loadingMetrics, setLoadingMetrics] = useState(false)

  const copyCommand = async (cmd: string) => {
    await navigator.clipboard.writeText(cmd).catch(() => {})
    setCopiedCmd(cmd)
    setTimeout(() => setCopiedCmd(null), 1500)
  }

  const fetchRawMetrics = async () => {
    setLoadingMetrics(true)
    try {
      const res = await fetch(`${backendUrl.replace(/\/+$/, "")}/metrics`)
      setRawMetrics(await res.text())
    } catch {
      setRawMetrics("Unable to reach /metrics endpoint.")
    } finally {
      setLoadingMetrics(false)
    }
  }

  const pipelineStages = [
    {
      step: "01",
      title: "Ingest & Guard",
      detail: "Pillow decode, byte & dimension caps, scale-safe threshold parsing",
      color: "#64748B",
    },
    {
      step: "02",
      title: "Detector Engine",
      detail: `Backend: ${health?.backend ?? "auto"} · Input: ${modelInfo?.input_size ?? 640}px`,
      color: "#E84C1E",
    },
    {
      step: "03",
      title: "Kalman Tracker",
      detail: "Two-stage ByteTrack-style IoU recovery maintaining stable IDs",
      color: "#1B56DB",
    },
    {
      step: "04",
      title: "ROI & Hysteresis",
      detail: `${modelInfo?.violation_confirm_frames ?? 4}-frame confirm · ${modelInfo?.violation_clear_frames ?? 3}-frame clear`,
      color: "#0E7C55",
    },
  ]

  return (
    <div className="space-y-6 animate-enter">
      <div>
        <p className="text-[11px] tabular-mono uppercase tracking-widest text-[#0E7C55]">
          Runtime Architecture &amp; Observability
        </p>
        <h2 className="font-editorial text-4xl sm:text-5xl tracking-tight mt-1">
          Pipeline <span className="italic">telemetry &amp; controls</span>
        </h2>
      </div>

      {/* Visual Pipeline Flow */}
      <div className="porcelain-card rounded-2xl p-6">
        <div className="grid grid-cols-1 md:grid-cols-[1fr_auto_1fr_auto_1fr_auto_1fr] gap-3 items-center">
          {pipelineStages.map((stage, idx) => (
            <div key={stage.step} className="contents">
              <div className="rounded-xl bg-input border border-border p-4 h-full">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-[10px] tabular-mono font-semibold text-muted-foreground">
                    STAGE {stage.step}
                  </span>
                  <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: stage.color }} />
                </div>
                <p className="text-sm font-semibold text-foreground">{stage.title}</p>
                <p className="text-xs text-muted-foreground mt-1 leading-relaxed">{stage.detail}</p>
              </div>
              {idx < pipelineStages.length - 1 && (
                <ArrowRight className="w-4 h-4 text-muted-foreground hidden md:block mx-auto" />
              )}
            </div>
          ))}
        </div>
      </div>

      {/* Connection + Live Percentiles */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="porcelain-card rounded-2xl p-5 space-y-4">
          <h3 className="text-sm font-semibold">Inference Service Endpoint</h3>
          <div className="flex gap-2">
            <input
              type="text"
              value={backendUrl}
              onChange={(e) => onBackendUrlChange(e.target.value)}
              className="flex-1 px-3 py-2 text-xs tabular-mono bg-input border border-border rounded-lg outline-none focus:border-[#E84C1E]"
            />
            <button
              type="button"
              onClick={onTestConnection}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[#111315] text-white text-xs font-medium hover:bg-[#E84C1E] transition"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              Ping
            </button>
          </div>

          <div className="grid grid-cols-2 gap-2.5 text-xs">
            {[
              { k: "API Status", v: health ? health.status.toUpperCase() : "OFFLINE" },
              { k: "Model Ready", v: health?.ready ? "YES" : "NO (ML deps pending)" },
              { k: "Compliance Mode", v: health?.model_mode ?? "helmet_only" },
              { k: "Uptime", v: health ? `${health.uptime_seconds.toFixed(0)}s` : "—" },
            ].map((row) => (
              <div key={row.k} className="rounded-lg bg-input border border-border px-3 py-2.5">
                <p className="text-[10px] tabular-mono uppercase text-muted-foreground">{row.k}</p>
                <p className="tabular-mono font-medium mt-0.5 truncate">{row.v}</p>
              </div>
            ))}
          </div>

          {health?.notes && (
            <div className="text-xs bg-[#FFF6F3] border border-[#E84C1E]/25 text-[#9A2D0C] rounded-lg px-3 py-2.5 leading-relaxed">
              {health.notes}
            </div>
          )}
        </div>

        <div className="porcelain-card rounded-2xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold">Live Latency &amp; Throughput</h3>
            <button
              type="button"
              onClick={fetchRawMetrics}
              className="text-xs font-medium text-[#1B56DB] hover:underline"
            >
              {loadingMetrics ? "Loading…" : "Inspect /metrics"}
            </button>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
            {[
              { k: "FPS", v: telemetry ? telemetry.current_fps.toFixed(1) : "0.0" },
              { k: "P50 MS", v: telemetry ? telemetry.latency_p50_ms.toFixed(1) : "—" },
              { k: "P95 MS", v: telemetry ? telemetry.latency_p95_ms.toFixed(1) : "—" },
              { k: "P99 MS", v: telemetry ? telemetry.latency_p99_ms.toFixed(1) : "—" },
            ].map((m) => (
              <div key={m.k} className="rounded-xl bg-input border border-border p-3 text-center">
                <p className="text-[10px] tabular-mono text-muted-foreground">{m.k}</p>
                <p className="font-editorial text-3xl text-foreground mt-1">{m.v}</p>
              </div>
            ))}
          </div>

          <div className="grid grid-cols-3 gap-2.5 text-xs">
            {[
              { k: "Frames", v: telemetry?.total_frames ?? 0 },
              { k: "Dropped (BP)", v: telemetry?.dropped_frames ?? 0 },
              { k: "Incidents", v: telemetry?.recent_incidents_count ?? 0 },
            ].map((m) => (
              <div key={m.k} className="rounded-lg bg-input border border-border px-3 py-2">
                <p className="text-[10px] tabular-mono uppercase text-muted-foreground">{m.k}</p>
                <p className="tabular-mono font-semibold text-base mt-0.5">{m.v}</p>
              </div>
            ))}
          </div>

          {rawMetrics && (
            <pre className="max-h-40 overflow-auto rounded-lg bg-[#111315] text-[#d8dee9] p-3 text-[10px] tabular-mono leading-relaxed">
              {rawMetrics}
            </pre>
          )}
        </div>
      </div>

      {/* MLOps CLI Reference */}
      <div className="porcelain-card rounded-2xl p-5">
        <div className="flex items-center gap-2 mb-3">
          <Terminal className="w-4 h-4 text-[#E84C1E]" />
          <h3 className="text-sm font-semibold">MLOps Command Palette</h3>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {CLI_COMMANDS.map((item) => (
            <div
              key={item.cmd}
              className="flex items-center justify-between gap-3 rounded-xl bg-input border border-border px-4 py-3"
            >
              <div className="min-w-0">
                <p className="text-[10px] tabular-mono uppercase text-muted-foreground">{item.label}</p>
                <code className="text-xs tabular-mono text-foreground block truncate mt-0.5">
                  {item.cmd}
                </code>
              </div>
              <button
                type="button"
                onClick={() => copyCommand(item.cmd)}
                className="p-2 rounded-lg bg-white border border-border hover:border-foreground/40 transition shrink-0"
                title="Copy command"
              >
                {copiedCmd === item.cmd ? (
                  <Check className="w-3.5 h-3.5 text-[#0E7C55]" />
                ) : (
                  <Copy className="w-3.5 h-3.5 text-muted-foreground" />
                )}
              </button>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
