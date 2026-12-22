"use client"

import { useState } from "react"
import { CheckCircle2, Download, RefreshCw, Search, ShieldCheck, X } from "lucide-react"
import { api } from "@/lib/api"
import type { IncidentRecord } from "@/lib/types"

interface IncidentsViewProps {
  backendUrl: string
  backendConnected: boolean
  incidents: IncidentRecord[]
  onRefresh: () => void
}

export default function IncidentsView({
  backendUrl,
  backendConnected,
  incidents,
  onRefresh,
}: IncidentsViewProps) {
  const [query, setQuery] = useState("")
  const [severity, setSeverity] = useState("all")
  const [state, setState] = useState<"all" | "open" | "ack">("all")
  const [selected, setSelected] = useState<IncidentRecord | null>(null)
  const [noteDraft, setNoteDraft] = useState("")
  const [busy, setBusy] = useState(false)

  const filtered = incidents.filter((inc) => {
    if (severity !== "all" && inc.severity !== severity) return false
    if (state === "open" && inc.acknowledged) return false
    if (state === "ack" && !inc.acknowledged) return false
    if (query.trim()) {
      const q = query.toLowerCase()
      return (
        inc.zone_name.toLowerCase().includes(q) ||
        inc.camera_id.toLowerCase().includes(q) ||
        String(inc.id).includes(q) ||
        (inc.notes?.toLowerCase().includes(q) ?? false)
      )
    }
    return true
  })

  const handleToggleAck = async (record: IncidentRecord, note?: string) => {
    setBusy(true)
    try {
      const updated = await api.acknowledgeIncident(
        backendUrl,
        record.id,
        !record.acknowledged,
        note || (!record.acknowledged ? "Verified in console" : undefined),
      )
      setSelected(updated)
      setNoteDraft("")
      onRefresh()
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="space-y-5 animate-enter">
      {/* Header row */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="text-[11px] tabular-mono uppercase tracking-widest text-[#E84C1E]">
            SQLite Incident Ledger
          </p>
          <h2 className="font-editorial text-4xl sm:text-5xl tracking-tight mt-1">
            Confirmed <span className="italic">safety violations</span>
          </h2>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onRefresh}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-full bg-white border border-border text-xs font-medium hover:bg-secondary transition"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            Refresh
          </button>
          <a
            href={api.exportIncidentsUrl(backendUrl, "json")}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-full bg-white border border-border text-xs font-medium hover:bg-secondary transition"
          >
            <Download className="w-3.5 h-3.5" />
            JSON
          </a>
          <a
            href={api.exportIncidentsUrl(backendUrl, "csv")}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-full bg-[#111315] text-white text-xs font-medium hover:bg-[#E84C1E] transition"
          >
            <Download className="w-3.5 h-3.5" />
            Export CSV
          </a>
        </div>
      </div>

      {/* Filter bar */}
      <div className="porcelain-card rounded-2xl p-4 flex flex-wrap items-center gap-3">
        <div className="relative flex-1 min-w-[200px]">
          <Search className="w-4 h-4 text-muted-foreground absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search by zone, camera, note, or ID…"
            className="w-full pl-9 pr-3 py-2 text-xs bg-input border border-border rounded-lg outline-none focus:border-[#E84C1E]"
          />
        </div>

        <div className="inline-flex p-1 rounded-lg bg-secondary border border-border">
          {(["all", "open", "ack"] as const).map((s) => (
            <button
              key={s}
              type="button"
              onClick={() => setState(s)}
              className={`px-3 py-1 rounded-md text-xs font-medium capitalize transition ${
                state === s ? "bg-white text-foreground shadow-sm" : "text-muted-foreground"
              }`}
            >
              {s === "ack" ? "Resolved" : s}
            </button>
          ))}
        </div>

        <select
          value={severity}
          onChange={(e) => setSeverity(e.target.value)}
          className="px-3 py-2 text-xs bg-input border border-border rounded-lg outline-none"
        >
          <option value="all">All Severities</option>
          <option value="high">High</option>
          <option value="medium">Medium</option>
          <option value="low">Low</option>
        </select>
      </div>

      {/* Ledger + optional detail drawer */}
      <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_auto] gap-5 items-start">
        <div className="porcelain-card rounded-2xl overflow-hidden">
          {!backendConnected ? (
            <div className="p-14 text-center">
              <p className="font-editorial italic text-3xl text-foreground">Backend disconnected</p>
              <p className="text-xs text-muted-foreground mt-2 max-w-sm mx-auto">
                Start the FastAPI service to query, acknowledge, and export persisted SQLite violation events.
              </p>
            </div>
          ) : filtered.length === 0 ? (
            <div className="p-16 text-center">
              <div className="w-12 h-12 rounded-full bg-[#0E7C55]/10 text-[#0E7C55] flex items-center justify-center mx-auto mb-3">
                <ShieldCheck className="w-6 h-6" />
              </div>
              <p className="font-editorial italic text-3xl">All clear</p>
              <p className="text-xs text-muted-foreground mt-1.5 max-w-sm mx-auto">
                Confirmed violations logged by the temporal debouncer appear here automatically with cooldown deduplication.
              </p>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-border bg-[#FAF9F6] text-[10px] tabular-mono uppercase tracking-wider text-muted-foreground">
                    <th className="py-3 px-5">Incident</th>
                    <th className="py-3 px-4">Timestamp</th>
                    <th className="py-3 px-4">Zone</th>
                    <th className="py-3 px-4">Track</th>
                    <th className="py-3 px-4">Severity</th>
                    <th className="py-3 px-4">Confidence</th>
                    <th className="py-3 px-4">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/70">
                  {filtered.map((inc) => (
                    <tr
                      key={inc.id}
                      onClick={() => setSelected(inc)}
                      className={`cursor-pointer transition ${
                        selected?.id === inc.id ? "bg-[#FFF6F3]" : "hover:bg-[#FAF9F6]"
                      }`}
                    >
                      <td className="py-3.5 px-5 tabular-mono font-semibold">#{inc.id}</td>
                      <td className="py-3.5 px-4 tabular-mono text-muted-foreground">
                        {new Date(inc.created_at).toLocaleString()}
                      </td>
                      <td className="py-3.5 px-4 font-medium">{inc.zone_name}</td>
                      <td className="py-3.5 px-4 tabular-mono">
                        {inc.track_id !== null ? `TRK-${inc.track_id}` : "—"}
                      </td>
                      <td className="py-3.5 px-4">
                        <span
                          className={`px-2 py-0.5 rounded-full text-[10px] tabular-mono uppercase font-medium ${
                            inc.severity === "high"
                              ? "bg-[#E84C1E]/10 text-[#C23B12]"
                              : inc.severity === "medium"
                                ? "bg-amber-100 text-amber-800"
                                : "bg-blue-50 text-blue-700"
                          }`}
                        >
                          {inc.severity}
                        </span>
                      </td>
                      <td className="py-3.5 px-4 tabular-mono">{(inc.confidence * 100).toFixed(1)}%</td>
                      <td className="py-3.5 px-4">
                        {inc.acknowledged ? (
                          <span className="inline-flex items-center gap-1 text-[#0E7C55] font-medium">
                            <CheckCircle2 className="w-3.5 h-3.5" />
                            Resolved
                          </span>
                        ) : (
                          <span className="text-[#E84C1E] font-medium">Open</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Slide-in detail card */}
        {selected && (
          <div className="porcelain-card rounded-2xl p-5 w-full lg:w-80 space-y-4">
            <div className="flex items-start justify-between">
              <div>
                <p className="text-[10px] tabular-mono uppercase text-muted-foreground">Incident Detail</p>
                <p className="font-editorial text-3xl mt-0.5">#{selected.id}</p>
              </div>
              <button
                type="button"
                onClick={() => setSelected(null)}
                className="p-1 rounded-full hover:bg-secondary"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="space-y-2 text-xs">
              {[
                { k: "Zone", v: selected.zone_name },
                { k: "Camera", v: selected.camera_id },
                { k: "Consecutive Frames", v: String(selected.consecutive_frames) },
                {
                  k: "Bounding Box",
                  v: selected.bbox.map((v) => Math.round(v)).join(", "),
                },
              ].map((row) => (
                <div key={row.k} className="flex justify-between py-1.5 border-b border-border/70">
                  <span className="text-muted-foreground">{row.k}</span>
                  <span className="tabular-mono font-medium">{row.v}</span>
                </div>
              ))}
            </div>

            <textarea
              value={noteDraft}
              onChange={(e) => setNoteDraft(e.target.value)}
              placeholder={selected.notes || "Add operator review note…"}
              rows={2}
              className="w-full p-2.5 text-xs bg-input border border-border rounded-lg outline-none focus:border-[#E84C1E]"
            />

            <button
              type="button"
              disabled={busy}
              onClick={() => handleToggleAck(selected, noteDraft.trim() || undefined)}
              className={`w-full py-2.5 rounded-full text-xs font-semibold transition ${
                selected.acknowledged
                  ? "bg-secondary text-foreground hover:bg-border"
                  : "bg-[#111315] text-white hover:bg-[#0E7C55]"
              }`}
            >
              {selected.acknowledged ? "Reopen Incident" : "Mark as Resolved"}
            </button>
          </div>
        )}
      </div>
    </div>
  )
}
