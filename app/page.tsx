"use client"

import { useCallback, useEffect, useState } from "react"
import { HardHat, Activity, ShieldAlert, BarChart3, Cpu } from "lucide-react"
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
      const [h, t] = await Promise.all([api.health(backendUrl), api.telemetry(backendUrl)])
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
      // Keep bundled verified baseline report visible offline
    }
  }, [backendUrl])

  const refreshIncidents = useCallback(async () => {
    try {
      setIncidents(await api.listIncidents(backendUrl, { limit: 150 }))
    } catch {
      // ignore
    }
  }, [backendUrl])

  const refreshZones = useCallback(async () => {
    try {
      setZones(await api.listZones(backendUrl))
    } catch {
      // ignore
    }
  }, [backendUrl])

  useEffect(() => {
    refreshSystem()
    refreshMetadata()
    const id = setInterval(refreshSystem, 4000)
    return () => clearInterval(id)
  }, [refreshSystem, refreshMetadata])

  const backendConnected = health !== null
  const backendReady = Boolean(health?.ready)
  const openCount = incidents.filter((i) => !i.acknowledged).length
  const report: BaselineReport =
    modelInfo?.baseline_report ?? (baselineFallback as BaselineReport)

  const navItems: Array<{ key: ViewKey; label: string; icon: typeof Activity; badge?: number }> = [
    { key: "monitor", label: "Monitor", icon: Activity },
    { key: "incidents", label: "Incidents", icon: ShieldAlert, badge: openCount || undefined },
    { key: "lab", label: "Model Lab", icon: BarChart3 },
    { key: "ops", label: "Pipeline & Ops", icon: Cpu },
  ]

  return (
    <div className="min-h-screen flex flex-col">
      {/* Clean Single-Row Architectural Top Bar */}
      <header className="sticky top-0 z-40 bg-[#F4F2ED]/88 backdrop-blur-md border-b border-border">
        <div className="max-w-[1440px] mx-auto px-5 h-16 flex items-center justify-between gap-4">
          {/* Brand */}
          <div className="flex items-center gap-3 shrink-0">
            <div className="w-9 h-9 rounded-xl bg-[#E84C1E] text-white flex items-center justify-center shadow-sm">
              <HardHat className="w-5 h-5" />
            </div>
            <div className="leading-none">
              <p className="font-bold tracking-tight text-base">HelmetGuard</p>
              <p className="text-[10px] tabular-mono uppercase tracking-widest text-muted-foreground mt-0.5">
                Optical Safety Console
              </p>
            </div>
          </div>

          {/* Segmented Pill Nav */}
          <nav className="hidden md:flex items-center p-1 rounded-full bg-[#EAE6DE] border border-border">
            {navItems.map((item) => {
              const Icon = item.icon
              const active = activeView === item.key
              return (
                <button
                  key={item.key}
                  type="button"
                  onClick={() => setActiveView(item.key)}
                  className={`inline-flex items-center gap-1.5 px-4 py-1.5 rounded-full text-xs font-medium transition ${
                    active
                      ? "bg-white text-foreground shadow-sm"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  {item.label}
                  {item.badge !== undefined && (
                    <span className="ml-0.5 px-1.5 py-0.5 rounded-full bg-[#E84C1E] text-white text-[10px] tabular-mono leading-none">
                      {item.badge}
                    </span>
                  )}
                </button>
              )
            })}
          </nav>

          {/* Status Pill */}
          <div className="flex items-center gap-2.5 shrink-0">
            <button
              type="button"
              onClick={() => setActiveView("ops")}
              className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-white border border-border text-xs tabular-mono hover:border-foreground/30 transition"
            >
              <span
                className={`w-2 h-2 rounded-full ${
                  backendReady
                    ? "bg-[#0E7C55]"
                    : backendConnected
                      ? "bg-[#B45309]"
                      : "bg-zinc-400"
                }`}
              />
              <span>
                {backendReady ? "API READY" : backendConnected ? "API ONLINE" : "API OFFLINE"}
              </span>
            </button>
          </div>
        </div>

        {/* Mobile Nav Row */}
        <div className="flex md:hidden gap-1.5 px-4 pb-3 overflow-x-auto">
          {navItems.map((item) => (
            <button
              key={item.key}
              type="button"
              onClick={() => setActiveView(item.key)}
              className={`px-3.5 py-1.5 rounded-full text-xs font-medium whitespace-nowrap transition ${
                activeView === item.key
                  ? "bg-[#111315] text-white"
                  : "bg-white border border-border text-muted-foreground"
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>
      </header>

      {/* Main Content Stage */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-5 py-7">
        {activeView === "monitor" && (
          <div className="space-y-6">
            <div className="flex flex-wrap items-end justify-between gap-4">
              <div>
                <p className="text-[11px] tabular-mono uppercase tracking-widest text-[#E84C1E]">
                  Real-Time PPE Compliance
                </p>
                <h1 className="font-editorial text-4xl sm:text-5xl tracking-tight mt-1 leading-[1.05]">
                  Precision helmet detection with <span className="italic">zero false alarms</span>.
                </h1>
              </div>
              <div className="flex items-center gap-5 text-xs tabular-mono">
                <div>
                  <p className="text-[10px] uppercase text-muted-foreground">Peak mAP@50</p>
                  <p className="text-base font-semibold text-foreground">
                    {(report.summary_metrics.best_map50.value * 100).toFixed(1)}%
                  </p>
                </div>
                <div className="h-7 w-px bg-border" />
                <div>
                  <p className="text-[10px] uppercase text-muted-foreground">Mode</p>
                  <p className="text-base font-semibold uppercase text-foreground">
                    {health?.model_mode ?? "helmet_only"}
                  </p>
                </div>
                <div className="h-7 w-px bg-border" />
                <div>
                  <p className="text-[10px] uppercase text-muted-foreground">FPS</p>
                  <p className="text-base font-semibold text-foreground">
                    {telemetry ? telemetry.current_fps.toFixed(1) : "—"}
                  </p>
                </div>
              </div>
            </div>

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
              onNavigateLab={() => setActiveView("lab")}
            />
          </div>
        )}

        {activeView === "incidents" && (
          <IncidentsView
            backendUrl={backendUrl}
            backendConnected={backendConnected}
            incidents={incidents}
            onRefresh={refreshIncidents}
          />
        )}

        {activeView === "lab" && <ModelLab report={report} />}

        {activeView === "ops" && (
          <SystemOps
            backendUrl={backendUrl}
            onBackendUrlChange={setBackendUrl}
            onTestConnection={() => {
              refreshSystem()
              refreshMetadata()
            }}
            health={health}
            telemetry={telemetry}
            modelInfo={modelInfo}
          />
        )}
      </main>

      {/* Quiet Footer */}
      <footer className="border-t border-border py-4 px-5 mt-8">
        <div className="max-w-[1440px] mx-auto flex flex-wrap items-center justify-between gap-2 text-[11px] tabular-mono text-muted-foreground">
          <span>HelmetGuard · Optical Safety Telemetry Platform</span>
          <span>Verified baseline artifacts loaded from runs/detect/train</span>
        </div>
      </footer>
    </div>
  )
}
