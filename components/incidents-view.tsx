"use client"

import { useState } from "react"
import { CheckCircle2, Download, RefreshCw, ShieldAlert } from "lucide-react"
import { api } from "@/lib/api"
import type { IncidentRecord } from "@/lib/types"

interface IncidentsViewProps {
  backendUrl: string
  backendReady: boolean
  incidents: IncidentRecord[]
  onRefresh: () => void
}

export default function IncidentsView({
  backendUrl,
  backendReady,
  incidents,
  onRefresh,
}: IncidentsViewProps) {
  const [severityFilter, setSeverityFilter] = useState("all")
  const [statusFilter, setStatusFilter] = useState("all")
  const [busyId, setBusyId] = useState<number | null>(null)

  const filtered = incidents.filter((item) => {
    if (severityFilter !== "all" && item.severity !== severityFilter) return false
    if (statusFilter === "open" && item.acknowledged) return false
    if (statusFilter === "ack" && !item.acknowledged) return false
    return true
  })

  const toggleAck = async (record: IncidentRecord) => {
    setBusyId(record.id)
    try {
      await api.acknowledgeIncident(
        backendUrl,
        record.id,
        !record.acknowledged,
        !record.acknowledged ? "Reviewed by operator" : undefined,
      )
      onRefresh()
    } finally {
      setBusyId(null)
    }
  }

  return (
    <div className="panel-surface rounded-lg overflow-hidden animate-rise">
      <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-4 border-b border-border">
        <div>
          <h2 className="font-display text-2xl tracking-wider uppercase">Violation Incident Log</h2>
          <p className="text-xs text-muted-foreground mt-0.5">
            SQLite-persisted events confirmed by temporal hysteresis debouncing (cooldown-deduplicated).
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={severityFilter}
            onChange={(e) => setSeverityFilter(e.target.value)}
            className="px-2.5 py-1.5 text-xs bg-input border border-border rounded"
          >
            <option value="all">All Severities</option>
            <option value="high">High</option>
            <option value="medium">Medium</option>
            <option value="low">Low</option>
          </select>
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="px-2.5 py-1.5 text-xs bg-input border border-border rounded"
          >
            <option value="all">All States</option>
            <option value="open">Unacknowledged</option>
            <option value="ack">Acknowledged</option>
          </select>
          <button
            type="button"
            onClick={onRefresh}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs rounded bg-secondary hover:bg-zinc-700/70 transition"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            Refresh
          </button>
          <a
            href={api.exportIncidentsUrl(backendUrl, "csv")}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded bg-amber-500 text-black hover:bg-amber-400 transition"
          >
            <Download className="w-3.5 h-3.5" />
            Export CSV
          </a>
        </div>
      </div>

      {!backendReady ? (
        <div className="p-10 text-center text-sm text-muted-foreground">
          Connect the inference backend to query and acknowledge persisted safety incidents.
        </div>
      ) : filtered.length === 0 ? (
        <div className="p-12 text-center">
          <ShieldAlert className="w-9 h-9 text-zinc-600 mx-auto mb-3" />
          <p className="text-sm font-medium text-foreground">No matching violations recorded</p>
          <p className="text-xs text-muted-foreground mt-1">
            Confirmed violations appear here automatically once a track breaches hysteresis thresholds.
          </p>
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-border bg-[#0e1115] font-mono-tabular text-[10px] tracking-wider uppercase text-muted-foreground">
                <th className="py-2.5 px-4">ID</th>
                <th className="py-2.5 px-4">Timestamp</th>
                <th className="py-2.5 px-4">Track</th>
                <th className="py-2.5 px-4">Zone</th>
                <th className="py-2.5 px-4">Severity</th>
                <th className="py-2.5 px-4">Conf</th>
                <th className="py-2.5 px-4">Frames</th>
                <th className="py-2.5 px-4">Status</th>
                <th className="py-2.5 px-4 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border/70">
              {filtered.map((inc) => (
                <tr key={inc.id} className="hover:bg-white/[0.02] transition">
                  <td className="py-2.5 px-4 font-mono-tabular text-muted-foreground">#{inc.id}</td>
                  <td className="py-2.5 px-4 font-mono-tabular">
                    {new Date(inc.created_at).toLocaleString()}
                  </td>
                  <td className="py-2.5 px-4 font-mono-tabular">
                    {inc.track_id !== null ? `TRK-${inc.track_id}` : "—"}
                  </td>
                  <td className="py-2.5 px-4">{inc.zone_name}</td>
                  <td className="py-2.5 px-4">
                    <span
                      className={`px-2 py-0.5 rounded text-[10px] font-mono-tabular uppercase border ${
                        inc.severity === "high"
                          ? "bg-red-500/10 text-red-400 border-red-500/30"
                          : inc.severity === "medium"
                            ? "bg-amber-500/10 text-amber-300 border-amber-500/30"
                            : "bg-sky-500/10 text-sky-300 border-sky-500/30"
                      }`}
                    >
                      {inc.severity}
                    </span>
                  </td>
                  <td className="py-2.5 px-4 font-mono-tabular">
                    {(inc.confidence * 100).toFixed(1)}%
                  </td>
                  <td className="py-2.5 px-4 font-mono-tabular">{inc.consecutive_frames}</td>
                  <td className="py-2.5 px-4">
                    {inc.acknowledged ? (
                      <span className="inline-flex items-center gap-1 text-emerald-400">
                        <CheckCircle2 className="w-3.5 h-3.5" />
                        Ack
                      </span>
                    ) : (
                      <span className="text-red-400">Open</span>
                    )}
                  </td>
                  <td className="py-2.5 px-4 text-right">
                    <button
                      type="button"
                      disabled={busyId === inc.id}
                      onClick={() => toggleAck(inc)}
                      className="px-2.5 py-1 rounded bg-secondary hover:bg-zinc-700/70 text-foreground transition disabled:opacity-40"
                    >
                      {inc.acknowledged ? "Reopen" : "Acknowledge"}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
