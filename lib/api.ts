import type {
  DetectionResponse,
  HealthResponse,
  IncidentRecord,
  ModelInfoResponse,
  Severity,
  TelemetryResponse,
  ZonePoint,
  ZoneRecord,
} from "./types"

export const DEFAULT_BACKEND_URL =
  process.env.NEXT_PUBLIC_BACKEND_URL || "http://localhost:8000"

export function toWebSocketUrl(baseUrl: string, conf: number, iou: number, cameraId = "webcam"): string {
  const trimmed = baseUrl.replace(/\/+$/, "")
  const wsBase = trimmed.replace(/^http/i, (m) => (m.toLowerCase() === "https" ? "wss" : "ws"))
  const params = new URLSearchParams({
    confidence_threshold: conf.toFixed(2),
    iou_threshold: iou.toFixed(2),
    camera_id: cameraId,
  })
  return `${wsBase}/ws/stream?${params.toString()}`
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    throw new Error(body.detail || body.error || `Request failed (${res.status})`)
  }
  return res.json() as Promise<T>
}

export const api = {
  health(baseUrl: string): Promise<HealthResponse> {
    return fetchJson<HealthResponse>(`${baseUrl.replace(/\/+$/, "")}/health`)
  },
  telemetry(baseUrl: string): Promise<TelemetryResponse> {
    return fetchJson<TelemetryResponse>(`${baseUrl.replace(/\/+$/, "")}/api/v1/telemetry`)
  },
  modelInfo(baseUrl: string): Promise<ModelInfoResponse> {
    return fetchJson<ModelInfoResponse>(`${baseUrl.replace(/\/+$/, "")}/api/v1/model-info`)
  },
  resetSession(baseUrl: string): Promise<{ status: string }> {
    return fetchJson<{ status: string }>(`${baseUrl.replace(/\/+$/, "")}/api/v1/session/reset`, {
      method: "POST",
    })
  },
  detectFrame(
    baseUrl: string,
    blob: Blob,
    confThreshold: number,
    iouThreshold: number,
    cameraId = "upload",
  ): Promise<DetectionResponse> {
    const form = new FormData()
    form.append("frame", blob, "frame.jpg")
    form.append("confidence_threshold", confThreshold.toFixed(2))
    form.append("iou_threshold", iouThreshold.toFixed(2))
    form.append("camera_id", cameraId)
    return fetchJson<DetectionResponse>(`${baseUrl.replace(/\/+$/, "")}/api/v1/detect`, {
      method: "POST",
      body: form,
    })
  },
  listIncidents(
    baseUrl: string,
    filters?: { severity?: string; acknowledged?: string; limit?: number },
  ): Promise<IncidentRecord[]> {
    const params = new URLSearchParams()
    if (filters?.limit) params.set("limit", String(filters.limit))
    if (filters?.severity && filters.severity !== "all") params.set("severity", filters.severity)
    if (filters?.acknowledged === "open") params.set("acknowledged", "false")
    if (filters?.acknowledged === "ack") params.set("acknowledged", "true")
    const qs = params.toString()
    return fetchJson<IncidentRecord[]>(
      `${baseUrl.replace(/\/+$/, "")}/api/v1/incidents${qs ? `?${qs}` : ""}`,
    )
  },
  acknowledgeIncident(
    baseUrl: string,
    id: number,
    acknowledged: boolean,
    notes?: string,
  ): Promise<IncidentRecord> {
    return fetchJson<IncidentRecord>(`${baseUrl.replace(/\/+$/, "")}/api/v1/incidents/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ acknowledged, notes }),
    })
  },
  listZones(baseUrl: string): Promise<ZoneRecord[]> {
    return fetchJson<ZoneRecord[]>(`${baseUrl.replace(/\/+$/, "")}/api/v1/zones`)
  },
  saveZone(
    baseUrl: string,
    payload: { name: string; points: ZonePoint[]; enabled: boolean; severity: Severity },
  ): Promise<ZoneRecord> {
    return fetchJson<ZoneRecord>(`${baseUrl.replace(/\/+$/, "")}/api/v1/zones`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
  },
  deleteZone(baseUrl: string, id: number): Promise<{ deleted: boolean; id: number }> {
    return fetchJson<{ deleted: boolean; id: number }>(
      `${baseUrl.replace(/\/+$/, "")}/api/v1/zones/${id}`,
      { method: "DELETE" },
    )
  },
  exportIncidentsUrl(baseUrl: string, format: "csv" | "json"): string {
    return `${baseUrl.replace(/\/+$/, "")}/api/v1/incidents/export?format=${format}`
  },
}
