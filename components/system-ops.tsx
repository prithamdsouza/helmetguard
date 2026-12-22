"use client"

import { Cpu, Gauge, Server, Terminal } from "lucide-react"
import type { HealthResponse, ModelInfoResponse, TelemetryResponse } from "@/lib/types"

interface SystemOpsProps {
  backendUrl: string
  onBackendUrlChange: (url: string) => void
  health: HealthResponse | null
  telemetry: TelemetryResponse | null
  modelInfo: ModelInfoResponse | null
}

export default function SystemOps({
  backendUrl,
  onBackendUrlChange,
  health,
  telemetry,
  modelInfo,
}: SystemOpsProps) {
  return (
    <div className="space-y-4 animate-rise">
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="panel-surface rounded-lg p-5 space-y-4">
          <div className="flex items-center gap-2">
            <Server className="w-4 h-4 text-amber-400" />
            <h2 className="font-display text-xl tracking-wider uppercase">Service Endpoint &amp; Runtime</h2>
          </div>

          <div>
            <label className="text-[11px] font-mono-tabular text-muted-foreground uppercase">
              Backend Base URL
            </label>
            <input
              type="text"
              value={backendUrl}
              onChange={(e) => onBackendUrlChange(e.target.value)}
              className="w-full mt-1.5 px-3 py-2 text-xs font-mono-tabular bg-input border border-border rounded focus:border-amber-500 outline-none"
            />
          </div>

          <div className="grid grid-cols-2 gap-2.5 text-xs">
            {[
              { k: "Status", v: health ? health.status.toUpperCase() : "OFFLINE" },
              { k: "Backend", v: health?.backend ?? "—" },
              { k: "Compliance Mode", v: health?.model_mode ?? "—" },
              { k: "Uptime", v: health ? `${health.uptime_seconds.toFixed(0)}s` : "—" },
              { k: "Input Size", v: modelInfo ? `${modelInfo.input_size}px` : "—" },
              {
                k: "Debounce",
                v: modelInfo
                  ? `${modelInfo.violation_confirm_frames} confirm / ${modelInfo.violation_clear_frames} clear`
                  : "—",
              },
            ].map((row) => (
              <div key={row.k} className="bg-background/70 border border-border rounded px-3 py-2">
                <p className="text-[10px] font-mono-tabular text-muted-foreground uppercase">{row.k}</p>
                <p className="font-mono-tabular text-foreground mt-0.5 truncate">{row.v}</p>
              </div>
            ))}
          </div>

          {health?.notes && (
            <p className="text-xs text-amber-300 bg-amber-500/10 border border-amber-500/30 rounded px-3 py-2">
              {health.notes}
            </p>
          )}
        </div>

        <div className="panel-surface rounded-lg p-5 space-y-4">
          <div className="flex items-center gap-2">
            <Gauge className="w-4 h-4 text-amber-400" />
            <h2 className="font-display text-xl tracking-wider uppercase">Live Latency Telemetry</h2>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
            {[
              { k: "FPS", v: telemetry ? telemetry.current_fps.toFixed(1) : "0.0" },
              { k: "P50 MS", v: telemetry ? telemetry.latency_p50_ms.toFixed(1) : "—" },
              { k: "P95 MS", v: telemetry ? telemetry.latency_p95_ms.toFixed(1) : "—" },
              { k: "P99 MS", v: telemetry ? telemetry.latency_p99_ms.toFixed(1) : "—" },
            ].map((stat) => (
              <div key={stat.k} className="bg-background/70 border border-border rounded p-3 text-center">
                <p className="text-[10px] font-mono-tabular text-muted-foreground">{stat.k}</p>
                <p className="text-xl font-mono-tabular font-semibold text-amber-400 mt-1">{stat.v}</p>
              </div>
            ))}
          </div>

          <div className="grid grid-cols-3 gap-2.5 text-xs">
            {[
              { k: "Total Frames", v: telemetry?.total_frames ?? 0 },
              { k: "Dropped (BP)", v: telemetry?.dropped_frames ?? 0 },
              { k: "Violations", v: telemetry?.total_violations_confirmed ?? 0 },
            ].map((stat) => (
              <div key={stat.k} className="bg-background/70 border border-border rounded px-3 py-2">
                <p className="text-[10px] font-mono-tabular text-muted-foreground uppercase">{stat.k}</p>
                <p className="font-mono-tabular text-base text-foreground mt-0.5">{stat.v}</p>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* MLOps CLI quick reference */}
      <div className="panel-surface rounded-lg p-5">
        <div className="flex items-center gap-2 mb-3">
          <Terminal className="w-4 h-4 text-amber-400" />
          <h3 className="font-display text-lg tracking-wider uppercase">MLOps Pipeline Commands</h3>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs font-mono-tabular">
          {[
            { label: "Run Inference API", cmd: "uvicorn backend.main:app --host 0.0.0.0 --port 8000" },
            { label: "Refresh Baseline Audit", cmd: "python -m ml.analyze_baseline" },
            { label: "Export ONNX + INT8", cmd: "python -m ml.export --int8" },
            { label: "Benchmark Latency", cmd: "python -m ml.benchmark --device cpu" },
          ].map((item) => (
            <div key={item.label} className="bg-background/80 border border-border rounded p-3">
              <p className="text-[10px] text-amber-400 uppercase mb-1">{item.label}</p>
              <code className="text-zinc-200 break-all">{item.cmd}</code>
            </div>
          ))}
        </div>
      </div>

      {modelInfo?.benchmark_report && (
        <div className="panel-surface rounded-lg p-5">
          <div className="flex items-center gap-2 mb-3">
            <Cpu className="w-4 h-4 text-amber-400" />
            <h3 className="font-display text-lg tracking-wider uppercase">Runtime Benchmark Comparison</h3>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left font-mono-tabular">
              <thead>
                <tr className="border-b border-border text-muted-foreground text-[10px] uppercase">
                  <th className="py-2 pr-4">Backend</th>
                  <th className="py-2 pr-4">Size (MB)</th>
                  <th className="py-2 pr-4">P50 (ms)</th>
                  <th className="py-2 pr-4">P95 (ms)</th>
                  <th className="py-2 pr-4">FPS</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border/70">
                {modelInfo.benchmark_report.benchmarks.map((b) => (
                  <tr key={`${b.backend}-${b.model_path}`}>
                    <td className="py-2 pr-4 text-foreground">{b.backend}</td>
                    <td className="py-2 pr-4">{b.model_size_mb ?? "—"}</td>
                    <td className="py-2 pr-4">{b.latency_p50_ms}</td>
                    <td className="py-2 pr-4">{b.latency_p95_ms}</td>
                    <td className="py-2 pr-4 text-emerald-400">{b.throughput_fps}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}
