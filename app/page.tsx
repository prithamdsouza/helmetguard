"use client"

import { useCallback, useEffect, useState } from "react"
import {
  Activity,
  BarChart3,
  Cpu,
  HardHat,
  ShieldAlert,
} from "lucide-react"
import baselineFallback from "@/data/baseline_report.json"
import { api, DEFAULT_BACKEND_URL } from "@/lib/api"
import type {
  BaselineReport,
  HealthResponse,
  IncidentRecord,
  ModelInfoResponse,
  TelemetryResponse,
  ZoneRecord,
} from "@/lib/types"
import LiveMonitor from "@/components/live-monitor"
import IncidentsView from "@/components/incidents-view"
import ModelLab from "@/components/model-lab"
import SystemOps from "@/components/system-ops"

type ViewKey = "monitor" | "incidents" | "lab" | "ops"

export default function Home() {
  const [activeView, setActiveView] = useState<ViewKey>("monitor")
  const [backendUrl, setBackendUrl] = useState(DEFAULT_BACKEND_URL)
  const [confidence, setConfidence] = useState(0.55)
  const [iouThreshold, setIouThreshold] = useState(0.45)

  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [telemetry, setTelemetry] = useState<TelemetryResponse | null>(null)
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null)
  const [incidents, setIncidents] = useState<IncidentRecord[]>([])
  const [zones, setZones] = useState<ZoneRecord[]>([])

  const refreshSystem = useCallback(async () => {
    try {
      const [h, t] = await Promise.all([
        api.health(backendUrl),
        api.telemetry(backendUrl),
      ])
      setHealth(h)
      setTelemetry(t)
    } catch {
      setHealth(null)
      setTelemetry(null)
    }
  }, [backendUrl])

  const refreshMetadata = useCallback(async () => {
    try {
      const [info, z, inc] = await Promise.all([
        api.modelInfo(backendUrl),
        api.listZones(backendUrl),
        api.listIncidents(backendUrl, { limit: 150 }),
      ])
      setModelInfo(info)
      setZones(z)
      setIncidents(inc)
    } catch {
      // Backend offline — keep fallback baseline metrics visible
    }
  }, [backendUrl])

  const refreshIncidents = useCallback(async () => {
    try {
      const list = await api.listIncidents(backendUrl, { limit: 150 })
      setIncidents(list)
    } catch {
      // ignore offline
    }
  }, [backendUrl])

  const refreshZones = useCallback(async () => {
    try {
      const list = await api.listZones(backendUrl)
      setZones(list)
    } catch {
      // ignore offline
    }
  }, [backendUrl])

  useEffect(() => {
    refreshSystem()
    refreshMetadata()
    const timer = setInterval(refreshSystem, 4000)
    return () => clearInterval(timer)
  }, [refreshSystem, refreshMetadata])

  const backendReady = Boolean(health?.ready)
  const openIncidents = incidents.filter((i) => !i.acknowledged).length
  const report: BaselineReport =
    modelInfo?.baseline_report ?? (baselineFallback as BaselineReport)

  const navItems: Array<{ key: ViewKey; label: string; icon: typeof Activity; badge?: number }> = [
    { key: "monitor", label: "Live Monitor", icon: Activity },
    { key: "incidents", label: "Incidents", icon: ShieldAlert, badge: openIncidents || undefined },
    { key: "lab", label: "Model Lab", icon: BarChart3 },
    { key: "ops", label: "System Ops", icon: Cpu },
  ]

  return (
    <div className="min-h-screen flex flex-col lg:flex-row">
      {/* Compact industrial navigation rail */}
      <aside className="lg:w-60 shrink-0 border-b lg:border-b-0 lg:border-r border-border bg-[#0d1014]/95 backdrop-blur-sm flex flex-col">
        <div className="px-5 py-4 border-b border-border flex items-center gap-3">
          <div className="w-9 h-9 rounded bg-amber-500 flex items-center justify-center text-black shrink-0">
            <HardHat className="w-5 h-5" />
          </div>
          <div>
            <p className="font-display text-xl font-bold tracking-wider uppercase leading-none">
              HelmetGuard
            </p>
            <p className="text-[10px] font-mono-tabular text-amber-400 tracking-widest uppercase mt-0.5">
              Safety Telemetry
            </p>
          </div>
        </div>

        <nav className="p-2.5 flex lg:flex-col gap-1 overflow-x-auto">
          {navItems.map((item) => {
            const Icon = item.icon
            const active = activeView === item.key
            return (
              <button
                key={item.key}
                type="button"
                onClick={() => setActiveView(item.key)}
                className={`flex items-center justify-between gap-2 px-3 py-2.5 rounded text-xs font-medium whitespace-nowrap transition ${
                  active
                    ? "bg-amber-500/15 text-amber-300 border border-amber-500/35"
                    : "text-muted-foreground hover:text-foreground hover:bg-secondary/70 border border-transparent"
                }`}
              >
                <span className="inline-flex items-center gap-2.5">
                  <Icon className="w-4 h-4" />
                  {item.label}
                </span>
                {item.badge !== undefined && (
                  <span className="px-1.5 py-0.5 rounded bg-red-500/20 text-red-400 text-[10px] font-mono-tabular">
                    {item.badge}
                  </span>
                )}
              </button>
            )
          })}
        </nav>

        <div className="hidden lg:block mt-auto p-4 border-t border-border space-y-2">
          <div className="flex items-center justify-between text-[11px] font-mono-tabular">
            <span className="text-muted-foreground">INFERENCE API</span>
            <span className="inline-flex items-center gap-1.5">
              <span
                className={`w-2 h-2 rounded-full ${
                  backendReady
                    ? "bg-emerald-400"
                    : health
                      ? "bg-amber-400"
                      : "bg-zinc-600"
                }`}
              />
              {backendReady ? "READY" : health ? "DEGRADED" : "OFFLINE"}
            </span>
          </div>
          <p className="text-[10px] font-mono-tabular text-muted-foreground truncate">
            {backendUrl}
          </p>
        </div>
      </aside>

      {/* Main console stage */}
      <main className="flex-1 min-w-0 flex flex-col">
        {/* Top telemetry ribbon */}
        <header className="px-5 py-3 border-b border-border bg-[#0d1014]/80 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="font-display text-2xl tracking-wider uppercase leading-none">
              {activeView === "monitor" && "Real-Time PPE Compliance Monitor"}
              {activeView === "incidents" && "Confirmed Violation Ledger"}
              {activeView === "lab" && "Model Evaluation & Baseline Audit"}
              {activeView === "ops" && "Inference Engine & Telemetry"}
            </h1>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-[11px] font-mono-tabular">
            <div>
              <span className="text-muted-foreground mr-1.5">FPS</span>
              <span className="text-foreground font-semibold">
                {telemetry ? telemetry.current_fps.toFixed(1) : "—"}
              </span>
            </div>
            <div>
              <span className="text-muted-foreground mr-1.5">P95</span>
              <span className="text-amber-400 font-semibold">
                {telemetry ? `${telemetry.latency_p95_ms.toFixed(1)}ms` : "—"}
              </span>
            </div>
            <div>
              <span className="text-muted-foreground mr-1.5">MODE</span>
              <span className="text-foreground font-semibold uppercase">
                {health?.model_mode ?? "helmet_only"}
              </span>
            </div>
            <div>
              <span className="text-muted-foreground mr-1.5">OPEN</span>
              <span className={openIncidents > 0 ? "text-red-400 font-semibold" : "text-emerald-400 font-semibold"}>
                {openIncidents}
              </span>
            </div>
          </div>
        </header>

        <div className="flex-1 p-4 lg:p-5 max-w-[1600px] w-full mx-auto">
          {activeView === "monitor" && (
            <LiveMonitor
              backendUrl={backendUrl}
              backendReady={backendReady}
              backendMode={health?.model_mode ?? "helmet_only"}
              confidence={confidence}
              iouThreshold={iouThreshold}
              zones={zones}
              onZonesChange={refreshZones}
              onIncidentCreated={refreshIncidents}
              onConfidenceChange={setConfidence}
              onIouChange={setIouThreshold}
            />
          )}
          {activeView === "incidents" && (
            <IncidentsView
              backendUrl={backendUrl}
              backendReady={backendReady}
              incidents={incidents}
              onRefresh={refreshIncidents}
            />
          )}
          {activeView === "lab" && <ModelLab report={report} />}
          {activeView === "ops" && (
            <SystemOps
              backendUrl={backendUrl}
              onBackendUrlChange={setBackendUrl}
              health={health}
              telemetry={telemetry}
              modelInfo={modelInfo}
            />
          )}
        </div>
      </main>
    </div>
  )
}
