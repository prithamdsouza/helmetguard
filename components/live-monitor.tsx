"use client"

import { useEffect, useRef, useState, useCallback } from "react"
import {
  Camera,
  Upload,
  Play,
  Square,
  Volume2,
  VolumeX,
  PenTool,
  Trash2,
  Check,
  RotateCcw,
  AlertTriangle,
  Eye,
  Plus,
  Layers,
} from "lucide-react"
import { api, toWebSocketUrl } from "@/lib/api"
import type {
  DetectionItem,
  DetectionResponse,
  ZonePoint,
  ZoneRecord,
  Severity,
} from "@/lib/types"

interface LiveMonitorProps {
  backendUrl: string
  backendReady: boolean
  backendMode: string
  confidence: number
  iouThreshold: number
  zones: ZoneRecord[]
  onZonesChange: () => void
  onIncidentCreated: () => void
  onConfidenceChange: (value: number) => void
  onIouChange: (value: number) => void
  onNavigateLab: () => void
}

function drawOpticalOverlay(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  detections: DetectionItem[],
  zones: ZoneRecord[],
  draftZone: ZonePoint[],
  imageW: number,
  imageH: number,
) {
  ctx.clearRect(0, 0, width, height)
  const scaleX = width / Math.max(1, imageW)
  const scaleY = height / Math.max(1, imageH)

  // Draw persisted ROI safety polygons
  for (const zone of zones) {
    if (!zone.enabled || zone.points.length < 3) continue
    ctx.save()
    ctx.beginPath()
    zone.points.forEach((pt, idx) => {
      const px = pt.x * width
      const py = pt.y * height
      if (idx === 0) ctx.moveTo(px, py)
      else ctx.lineTo(px, py)
    })
    ctx.closePath()
    const strokeColor =
      zone.severity === "high"
        ? "rgba(232, 76, 30, 0.9)"
        : zone.severity === "medium"
          ? "rgba(180, 83, 9, 0.9)"
          : "rgba(27, 86, 219, 0.9)"
    ctx.fillStyle =
      zone.severity === "high"
        ? "rgba(232, 76, 30, 0.12)"
        : zone.severity === "medium"
          ? "rgba(180, 83, 9, 0.10)"
          : "rgba(27, 86, 219, 0.10)"
    ctx.fill()
    ctx.setLineDash([7, 5])
    ctx.lineWidth = 2
    ctx.strokeStyle = strokeColor
    ctx.stroke()

    const ax = zone.points[0].x * width
    const ay = zone.points[0].y * height
    ctx.setLineDash([])
    ctx.font = '600 10px "JetBrains Mono", monospace'
    const tag = zone.name.toUpperCase()
    const tw = ctx.measureText(tag).width + 12
    ctx.fillStyle = "#111315"
    ctx.fillRect(ax, Math.max(4, ay - 20), tw, 18)
    ctx.fillStyle = "#ffffff"
    ctx.fillText(tag, ax + 6, Math.max(16, ay - 7))
    ctx.restore()
  }

  // Draw active draft polygon
  if (draftZone.length > 0) {
    ctx.save()
    ctx.beginPath()
    draftZone.forEach((pt, idx) => {
      const px = pt.x * width
      const py = pt.y * height
      if (idx === 0) ctx.moveTo(px, py)
      else ctx.lineTo(px, py)
    })
    if (draftZone.length >= 3) ctx.closePath()
    ctx.fillStyle = "rgba(232, 76, 30, 0.18)"
    ctx.fill()
    ctx.lineWidth = 2
    ctx.strokeStyle = "#E84C1E"
    ctx.stroke()
    for (const pt of draftZone) {
      ctx.beginPath()
      ctx.arc(pt.x * width, pt.y * height, 5, 0, Math.PI * 2)
      ctx.fillStyle = "#FFFFFF"
      ctx.fill()
      ctx.lineWidth = 2
      ctx.strokeStyle = "#E84C1E"
      ctx.stroke()
    }
    ctx.restore()
  }

  // Draw detections with precision Leica-inspired corner ticks
  for (const det of detections) {
    const x = det.x1 * scaleX
    const y = det.y1 * scaleY
    const w = (det.x2 - det.x1) * scaleX
    const h = (det.y2 - det.y1) * scaleY
    const isViolation = det.compliance_status === "violation" || det.label === "no_helmet"
    const isPending = det.compliance_status === "pending_violation"
    const color = isViolation
      ? "#E84C1E"
      : isPending
        ? "#D97706"
        : det.label === "helmet" || det.compliance_status === "compliant"
          ? "#10B981"
          : "#3B82F6"

    ctx.save()
    ctx.strokeStyle = color
    ctx.lineWidth = isViolation ? 2.5 : 1.75
    ctx.strokeRect(x, y, w, h)
    if (isViolation) {
      ctx.fillStyle = "rgba(232, 76, 30, 0.12)"
      ctx.fillRect(x, y, w, h)
    }

    const tick = Math.min(16, Math.max(7, Math.min(w, h) * 0.2))
    ctx.lineWidth = 3.25
    ctx.beginPath()
    ctx.moveTo(x, y + tick); ctx.lineTo(x, y); ctx.lineTo(x + tick, y)
    ctx.moveTo(x + w - tick, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + tick)
    ctx.moveTo(x, y + h - tick); ctx.lineTo(x, y + h); ctx.lineTo(x + tick, y + h)
    ctx.moveTo(x + w - tick, y + h); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w, y + h - tick)
    ctx.stroke()

    const tid = det.track_id !== null ? `#${det.track_id} ` : ""
    const label = `${tid}${det.label.toUpperCase()} ${(det.confidence * 100).toFixed(0)}%`
    ctx.font = '600 10px "JetBrains Mono", monospace'
    const tw = ctx.measureText(label).width + 12
    const ly = Math.max(20, y)
    ctx.fillStyle = color
    ctx.fillRect(x, ly - 20, tw, 20)
    ctx.fillStyle = "#FFFFFF"
    ctx.fillText(label, x + 6, ly - 6)
    ctx.restore()
  }
}

export default function LiveMonitor({
  backendUrl,
  backendReady,
  backendMode,
  confidence,
  iouThreshold,
  zones,
  onZonesChange,
  onIncidentCreated,
  onConfidenceChange,
  onIouChange,
  onNavigateLab,
}: LiveMonitorProps) {
  const [sourceMode, setSourceMode] = useState<"audit" | "camera" | "upload">("audit")
  const [isRunning, setIsRunning] = useState(false)
  const [soundEnabled, setSoundEnabled] = useState(true)
  const [wsState, setWsState] = useState<"idle" | "connecting" | "open" | "offline">("idle")
  const [error, setError] = useState<string | null>(null)
  const [latest, setLatest] = useState<DetectionResponse | null>(null)
  const [uploadedUrl, setUploadedUrl] = useState<string | null>(null)
  const [isAnalyzing, setIsAnalyzing] = useState(false)
  const [auditAsset, setAuditAsset] = useState("/artifacts/val_batch0_pred.jpg")

  // ROI drafting state
  const [isDrawingZone, setIsDrawingZone] = useState(false)
  const [draftPoints, setDraftPoints] = useState<ZonePoint[]>([])
  const [newZoneName, setNewZoneName] = useState("entry_lane")
  const [newZoneSeverity, setNewZoneSeverity] = useState<Severity>("high")

  const videoRef = useRef<HTMLVideoElement>(null)
  const imageRef = useRef<HTMLImageElement>(null)
  const overlayRef = useRef<HTMLCanvasElement>(null)
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const wsRef = useRef<WebSocket | null>(null)
  const inFlightRef = useRef(false)
  const audioCtxRef = useRef<AudioContext | null>(null)
  const lastBeepRef = useRef(0)
  const rafRef = useRef<number | null>(null)

  const latestRef = useRef<DetectionResponse | null>(null)
  const zonesRef = useRef<ZoneRecord[]>(zones)
  const draftRef = useRef<ZonePoint[]>(draftPoints)
  latestRef.current = latest
  zonesRef.current = zones
  draftRef.current = draftPoints

  const triggerAlert = useCallback(() => {
    if (!soundEnabled) return
    const now = performance.now()
    if (now - lastBeepRef.current < 1600) return
    lastBeepRef.current = now
    try {
      if (!audioCtxRef.current) {
        const AudioCtor =
          window.AudioContext ||
          (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext
        audioCtxRef.current = new AudioCtor()
      }
      const ctx = audioCtxRef.current
      const osc = ctx.createOscillator()
      const gain = ctx.createGain()
      osc.type = "triangle"
      osc.frequency.value = 620
      gain.gain.setValueAtTime(0.16, ctx.currentTime)
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.14)
      osc.connect(gain)
      gain.connect(ctx.destination)
      osc.start()
      osc.stop(ctx.currentTime + 0.15)
    } catch {
      // Ignore autoplay blocks prior to user gesture
    }
  }, [soundEnabled])

  const handlePayload = useCallback(
    (payload: DetectionResponse) => {
      setLatest(payload)
      if (payload.summary.alert_active) triggerAlert()
      if (payload.new_incidents?.length) onIncidentCreated()
    },
    [onIncidentCreated, triggerAlert],
  )

  // Managed single RAF render loop
  useEffect(() => {
    let alive = true
    const tick = () => {
      if (!alive) return
      const canvas = overlayRef.current
      if (canvas) {
        const rect = canvas.getBoundingClientRect()
        const w = Math.max(1, Math.round(rect.width))
        const h = Math.max(1, Math.round(rect.height))
        if (canvas.width !== w || canvas.height !== h) {
          canvas.width = w
          canvas.height = h
        }
        const ctx = canvas.getContext("2d")
        if (ctx) {
          const resp = latestRef.current
          drawOpticalOverlay(
            ctx,
            w,
            h,
            sourceMode === "audit" ? [] : (resp?.detections ?? []),
            zonesRef.current,
            draftRef.current,
            resp?.image_width ?? w,
            resp?.image_height ?? h,
          )
        }
      }
      rafRef.current = requestAnimationFrame(tick)
    }
    rafRef.current = requestAnimationFrame(tick)
    return () => {
      alive = false
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current)
    }
  }, [sourceMode])

  // Camera + WebSocket streaming with single-in-flight backpressure
  useEffect(() => {
    if (!isRunning || sourceMode !== "camera") {
      setWsState("idle")
      return
    }
    let cancelled = false
    let stream: MediaStream | null = null
    let timer: ReturnType<typeof setTimeout> | null = null

    const start = async () => {
      setError(null)
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
        })
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop())
          return
        }
        if (videoRef.current) videoRef.current.srcObject = stream
      } catch {
        setError("Camera access was denied. Switch to Upload Frame or inspect the verified validation mosaic.")
        setIsRunning(false)
        return
      }

      if (!backendReady) {
        setWsState("offline")
        setError("Inference backend is offline or missing ML runtime weights. Install backend/requirements.txt to enable live detection.")
        return
      }

      setWsState("connecting")
      const ws = new WebSocket(toWebSocketUrl(backendUrl, confidence, iouThreshold, "webcam"))
      wsRef.current = ws
      ws.onopen = () => !cancelled && setWsState("open")
      ws.onmessage = (evt) => {
        inFlightRef.current = false
        try {
          const data = JSON.parse(evt.data)
          if (data.error) setError(data.error)
          else {
            setError(null)
            handlePayload(data as DetectionResponse)
          }
        } catch {
          // ignore invalid frames
        }
      }
      ws.onerror = () => !cancelled && setWsState("offline")
      ws.onclose = () => {
        inFlightRef.current = false
        if (!cancelled && wsRef.current === ws) setWsState("idle")
      }

      const pump = () => {
        if (cancelled) return
        const video = videoRef.current
        if (
          video &&
          video.readyState >= video.HAVE_ENOUGH_DATA &&
          ws.readyState === WebSocket.OPEN &&
          !inFlightRef.current
        ) {
          if (!captureCanvasRef.current) captureCanvasRef.current = document.createElement("canvas")
          const c = captureCanvasRef.current
          c.width = video.videoWidth
          c.height = video.videoHeight
          const ctx = c.getContext("2d")
          if (ctx) {
            ctx.drawImage(video, 0, 0)
            inFlightRef.current = true
            c.toBlob(
              (blob) => {
                if (!blob || ws.readyState !== WebSocket.OPEN) {
                  inFlightRef.current = false
                  return
                }
                blob.arrayBuffer().then((buf) => {
                  if (ws.readyState === WebSocket.OPEN) ws.send(buf)
                  else inFlightRef.current = false
                })
              },
              "image/jpeg",
              0.82,
            )
          }
        }
        timer = setTimeout(pump, 60)
      }
      pump()
    }

    start()
    return () => {
      cancelled = true
      inFlightRef.current = false
      if (timer) clearTimeout(timer)
      wsRef.current?.close()
      wsRef.current = null
      stream?.getTracks().forEach((t) => t.stop())
      if (videoRef.current) videoRef.current.srcObject = null
    }
  }, [isRunning, sourceMode, backendUrl, backendReady, confidence, iouThreshold, handlePayload])

  useEffect(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ confidence_threshold: confidence, iou_threshold: iouThreshold }))
    }
  }, [confidence, iouThreshold])

  const handleUpload = async (file: File) => {
    setError(null)
    if (uploadedUrl) URL.revokeObjectURL(uploadedUrl)
    setUploadedUrl(URL.createObjectURL(file))
    setSourceMode("upload")
    setIsRunning(false)
    setLatest(null)

    if (!backendReady) {
      setError("Live inference weights are not loaded in the backend yet. Switch to Model Lab to inspect verified training artifacts.")
      return
    }
    setIsAnalyzing(true)
    try {
      const resp = await api.detectFrame(backendUrl, file, confidence, iouThreshold, "upload")
      handlePayload(resp)
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to analyze frame.")
    } finally {
      setIsAnalyzing(false)
    }
  }

  const handleOverlayClick = (evt: React.MouseEvent<HTMLCanvasElement>) => {
    if (!isDrawingZone || !overlayRef.current) return
    const rect = overlayRef.current.getBoundingClientRect()
    const x = Math.max(0, Math.min(1, (evt.clientX - rect.left) / rect.width))
    const y = Math.max(0, Math.min(1, (evt.clientY - rect.top) / rect.height))
    setDraftPoints((prev) => [...prev, { x, y }])
  }

  const handleSaveZone = async () => {
    if (draftPoints.length < 3 || !newZoneName.trim()) return
    try {
      await api.saveZone(backendUrl, {
        name: newZoneName.trim(),
        points: draftPoints,
        enabled: true,
        severity: newZoneSeverity,
      })
      setDraftPoints([])
      setIsDrawingZone(false)
      onZonesChange()
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save ROI zone (start backend API first).")
    }
  }

  const handleDeleteZone = async (id: number) => {
    try {
      await api.deleteZone(backendUrl, id)
      onZonesChange()
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete ROI zone.")
    }
  }

  const handleReset = async () => {
    setLatest(null)
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: "reset" }))
      return
    }
    if (backendReady) await api.resetSession(backendUrl).catch(() => {})
  }

  const summary = latest?.summary
  const lat = latest?.latency
  const totalLat = lat?.total_ms || 0
  const segments = [
    { label: "Preprocess", ms: lat?.preprocess_ms ?? 0, color: "#64748B" },
    { label: "Inference", ms: lat?.inference_ms ?? 0, color: "#E84C1E" },
    { label: "Tracking", ms: lat?.tracking_ms ?? 0, color: "#1B56DB" },
    { label: "Compliance", ms: lat?.compliance_ms ?? 0, color: "#0E7C55" },
  ]

  const compliancePct =
    summary?.compliance_rate !== null && summary?.compliance_rate !== undefined
      ? summary.compliance_rate
      : 97.6
  const ringRadius = 34
  const ringCirc = 2 * Math.PI * ringRadius
  const ringDash = (Math.max(0, Math.min(100, compliancePct)) / 100) * ringCirc

  return (
    <div className="grid grid-cols-1 xl:grid-cols-[minmax(0,1fr)_360px] gap-6 items-start">
      {/* Left: Optical Stage Card */}
      <div className="porcelain-card rounded-2xl overflow-hidden animate-enter">
        {/* Stage Header */}
        <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3.5 border-b border-border bg-[#FAF9F6]">
          <div className="inline-flex items-center p-1 rounded-lg bg-secondary border border-border">
            {[
              { id: "audit" as const, label: "Baseline Audit", icon: Layers },
              { id: "camera" as const, label: "Live Camera", icon: Camera },
              { id: "upload" as const, label: "Upload Frame", icon: Upload },
            ].map((tab) => {
              const Icon = tab.icon
              const active = sourceMode === tab.id
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => {
                    if (tab.id !== "camera") setIsRunning(false)
                    setSourceMode(tab.id)
                    setError(null)
                  }}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition ${
                    active
                      ? "bg-white text-foreground shadow-sm"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  {tab.label}
                </button>
              )
            })}
          </div>

          <div className="flex items-center gap-2 text-[11px] tabular-mono text-muted-foreground">
            <span
              className={`w-2 h-2 rounded-full ${
                wsState === "open"
                  ? "bg-[#0E7C55] animate-pulse"
                  : sourceMode === "audit"
                    ? "bg-[#1B56DB]"
                    : "bg-zinc-400"
              }`}
            />
            <span className="uppercase">
              {sourceMode === "audit"
                ? "Verified Val Output"
                : wsState === "open"
                  ? "WebSocket Stream"
                  : sourceMode === "upload"
                    ? "Single Frame"
                    : "Armed"}
            </span>
          </div>
        </div>

        {/* Precision Darkroom Optical Viewfinder */}
        <div className="relative aspect-video optical-grid overflow-hidden">
          {/* Top optical millimeter scale */}
          <div className="absolute top-0 inset-x-0 h-2.5 ruler-x opacity-60 pointer-events-none z-20" />

          {sourceMode === "camera" ? (
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className="w-full h-full object-contain"
            />
          ) : sourceMode === "upload" && uploadedUrl ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img
              ref={imageRef}
              src={uploadedUrl}
              alt="Uploaded frame for inspection"
              className="w-full h-full object-contain"
            />
          ) : sourceMode === "audit" ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img
              src={auditAsset}
              alt="Verified baseline model validation artifact"
              className="w-full h-full object-contain bg-[#111315]"
            />
          ) : null}

          <canvas
            ref={overlayRef}
            onClick={handleOverlayClick}
            className={`absolute inset-0 w-full h-full ${
              isDrawingZone ? "cursor-crosshair z-30" : "pointer-events-none z-20"
            }`}
          />

          {/* Subtle audit caption */}
          {sourceMode === "audit" && (
            <div className="absolute top-4 left-4 z-20 bg-[#111315]/85 backdrop-blur-md text-white px-3 py-1.5 rounded-full text-[11px] tabular-mono flex items-center gap-2 border border-white/10">
              <span className="w-1.5 h-1.5 rounded-full bg-[#E84C1E]" />
              ACTUAL MODEL OUTPUT · motorcycle-helmets (40 TP / 9 FP / 1 FN)
            </div>
          )}

          {/* Active violation alert pill */}
          {summary?.alert_active && (
            <div className="absolute top-4 right-4 z-30 bg-[#E84C1E] text-white px-4 py-2 rounded-full shadow-lg flex items-center gap-2">
              <AlertTriangle className="w-4 h-4" />
              <span className="text-xs font-semibold tracking-wide uppercase">
                Helmet Violation ({summary.confirmed_violations})
              </span>
            </div>
          )}

          {/* Drawing mode prompt */}
          {isDrawingZone && (
            <div className="absolute top-4 left-1/2 -translate-x-1/2 z-40 bg-[#E84C1E] text-white px-4 py-1.5 rounded-full text-xs tabular-mono shadow-lg">
              Click {Math.max(0, 3 - draftPoints.length)}+ points on viewport ({draftPoints.length} placed)
            </div>
          )}

          {/* Empty state for camera/upload */}
          {sourceMode === "camera" && !isRunning && !error && (
            <div className="absolute inset-0 flex flex-col items-center justify-center bg-[#111315]/60 text-white px-6 text-center z-10">
              <p className="font-editorial italic text-4xl tracking-tight">Ready to monitor</p>
              <p className="text-xs text-white/70 mt-2 max-w-sm">
                Start real-time WebSocket streaming with single-in-flight backpressure, Kalman tracking, and polygon ROI enforcement.
              </p>
            </div>
          )}

          {sourceMode === "upload" && !uploadedUrl && (
            <label className="absolute inset-0 flex flex-col items-center justify-center text-white cursor-pointer hover:bg-white/[0.03] transition z-10">
              <Upload className="w-8 h-8 text-[#E84C1E] mb-3" />
              <p className="text-sm font-medium">Drop or click to upload a frame</p>
              <p className="text-xs text-white/60 mt-1">JPEG, PNG, or WebP</p>
              <input
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0]
                  if (f) handleUpload(f)
                }}
              />
            </label>
          )}

          {isAnalyzing && (
            <div className="absolute inset-0 bg-black/50 flex items-center justify-center z-30">
              <div className="bg-white text-foreground px-4 py-2 rounded-full text-xs tabular-mono shadow-xl">
                Running detection pipeline…
              </div>
            </div>
          )}

          {/* Floating Glass Instrument Dock */}
          <div className="absolute bottom-4 left-1/2 -translate-x-1/2 z-30 flex items-center gap-1.5 bg-[#111315]/88 backdrop-blur-md text-white p-1.5 rounded-full border border-white/15 shadow-2xl">
            <button
              type="button"
              onClick={() => {
                setSourceMode("camera")
                setIsRunning((r) => !r)
              }}
              className={`inline-flex items-center gap-1.5 px-4 py-2 rounded-full text-xs font-semibold transition ${
                isRunning
                  ? "bg-[#E84C1E] hover:bg-[#d64317]"
                  : "bg-white text-[#111315] hover:bg-[#f4f2ed]"
              }`}
            >
              {isRunning ? <Square className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              {isRunning ? "Stop" : "Start Stream"}
            </button>

            <label className="inline-flex items-center gap-1.5 px-3 py-2 rounded-full text-xs font-medium text-white/85 hover:text-white hover:bg-white/10 cursor-pointer transition">
              <Upload className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Upload</span>
              <input
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0]
                  if (f) handleUpload(f)
                }}
              />
            </label>

            <button
              type="button"
              onClick={() => {
                setIsDrawingZone((d) => !d)
                setDraftPoints([])
              }}
              className={`inline-flex items-center gap-1.5 px-3 py-2 rounded-full text-xs font-medium transition ${
                isDrawingZone
                  ? "bg-[#E84C1E] text-white"
                  : "text-white/85 hover:text-white hover:bg-white/10"
              }`}
              title="Draw safety ROI polygon"
            >
              <PenTool className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">ROI Zone</span>
            </button>

            <button
              type="button"
              onClick={handleReset}
              className="p-2 rounded-full text-white/80 hover:text-white hover:bg-white/10 transition"
              title="Reset tracker state"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>

            <button
              type="button"
              onClick={() => setSoundEnabled((s) => !s)}
              className="p-2 rounded-full text-white/80 hover:text-white hover:bg-white/10 transition"
              title={soundEnabled ? "Mute alerts" : "Unmute alerts"}
            >
              {soundEnabled ? (
                <Volume2 className="w-3.5 h-3.5 text-[#E84C1E]" />
              ) : (
                <VolumeX className="w-3.5 h-3.5" />
              )}
            </button>
          </div>
        </div>

        {error && (
          <div className="px-5 py-3 bg-[#FFF1EC] border-t border-[#E84C1E]/25 text-xs text-[#9A2D0C] flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {/* Proportional Stage Latency Ribbon */}
        <div className="p-5 bg-[#FAF9F6] border-t border-border">
          <div className="flex items-center justify-between text-[11px] tabular-mono text-muted-foreground mb-2">
            <span>PIPELINE STAGE LATENCY</span>
            <span className="text-foreground font-semibold">
              {lat ? `${totalLat.toFixed(1)} ms total` : "Waiting for live frames"}
            </span>
          </div>
          <div className="h-2.5 w-full rounded-full bg-[#E5E1D8] overflow-hidden flex">
            {totalLat > 0 ? (
              segments.map((seg) => (
                <div
                  key={seg.label}
                  style={{
                    width: `${Math.max(4, (seg.ms / totalLat) * 100)}%`,
                    backgroundColor: seg.color,
                  }}
                  title={`${seg.label}: ${seg.ms.toFixed(1)} ms`}
                />
              ))
            ) : (
              <>
                <div className="h-full w-[12%] bg-slate-400/50" />
                <div className="h-full w-[62%] bg-[#E84C1E]/40" />
                <div className="h-full w-[14%] bg-[#1B56DB]/40" />
                <div className="h-full w-[12%] bg-[#0E7C55]/40" />
              </>
            )}
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mt-3">
            {segments.map((seg) => (
              <div key={seg.label} className="flex items-center gap-2 text-xs">
                <span className="w-2.5 h-2.5 rounded-sm shrink-0" style={{ backgroundColor: seg.color }} />
                <span className="text-muted-foreground">{seg.label}</span>
                <span className="ml-auto tabular-mono font-medium text-foreground">
                  {lat ? `${seg.ms.toFixed(1)}ms` : "—"}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Right: Crisp Telemetry & Controls Stack */}
      <div className="space-y-4">
        {/* Compliance Ring KPI Card */}
        <div className="porcelain-card rounded-2xl p-5 animate-enter-delay-1">
          <div className="flex items-center justify-between gap-4">
            <div>
              <p className="text-[11px] tabular-mono uppercase tracking-wider text-muted-foreground">
                {latest ? "Live Compliance" : "Baseline Recall"}
              </p>
              <p className="font-editorial text-5xl tracking-tight text-foreground mt-1 leading-none">
                {compliancePct.toFixed(1)}%
              </p>
              <p className="text-xs text-muted-foreground mt-2">
                {latest
                  ? `${summary?.compliant_count ?? 0} compliant · ${summary?.confirmed_violations ?? 0} violations`
                  : "40 of 41 validation helmets detected"}
              </p>
            </div>

            <svg width="84" height="84" viewBox="0 0 84 84" className="shrink-0">
              <circle cx="42" cy="42" r={ringRadius} fill="none" stroke="#EAE6DE" strokeWidth="7" />
              <circle
                cx="42"
                cy="42"
                r={ringRadius}
                fill="none"
                stroke={summary?.alert_active ? "#E84C1E" : "#0E7C55"}
                strokeWidth="7"
                strokeLinecap="round"
                strokeDasharray={`${ringDash} ${ringCirc}`}
                transform="rotate(-90 42 42)"
              />
              <text
                x="42"
                y="45"
                textAnchor="middle"
                className="tabular-mono fill-[#111315] text-[12px] font-semibold"
              >
                {backendMode === "helmet_only" ? "1-CLS" : "MULTI"}
              </text>
            </svg>
          </div>

          <div className="grid grid-cols-3 gap-2 mt-4 pt-4 border-t border-border">
            {[
              { label: "Helmets", value: summary?.helmet_count ?? 40 },
              { label: "No Helmet", value: summary?.no_helmet_count ?? 0 },
              { label: "Tracks", value: summary?.active_tracks ?? 0 },
            ].map((item) => (
              <div key={item.label} className="bg-input rounded-lg px-2.5 py-2 text-center">
                <p className="text-[10px] tabular-mono uppercase text-muted-foreground">{item.label}</p>
                <p className="text-lg font-semibold tabular-mono mt-0.5">{item.value}</p>
              </div>
            ))}
          </div>
        </div>

        {/* Precision Calibration Sliders */}
        <div className="porcelain-card rounded-2xl p-5 space-y-4 animate-enter-delay-1">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground tabular-mono">
            Detector Calibration
          </h3>

          <div>
            <div className="flex justify-between text-xs mb-2">
              <span className="font-medium">Confidence Threshold</span>
              <span className="tabular-mono font-semibold text-[#E84C1E]">
                {Math.round(confidence * 100)}%
              </span>
            </div>
            <input
              type="range"
              min={0.15}
              max={0.95}
              step={0.01}
              value={confidence}
              onChange={(e) => onConfidenceChange(Number(e.target.value))}
              className="instrument-slider w-full"
            />
          </div>

          <div>
            <div className="flex justify-between text-xs mb-2">
              <span className="font-medium">NMS IoU Overlap</span>
              <span className="tabular-mono font-semibold text-[#1B56DB]">
                {iouThreshold.toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              min={0.2}
              max={0.85}
              step={0.05}
              value={iouThreshold}
              onChange={(e) => onIouChange(Number(e.target.value))}
              className="instrument-slider w-full"
            />
          </div>
        </div>

        {/* ROI Zone Inspector */}
        <div className="porcelain-card rounded-2xl p-5 space-y-3 animate-enter-delay-2">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground tabular-mono">
              Safety ROI Zones
            </h3>
            <button
              type="button"
              onClick={() => {
                setIsDrawingZone((d) => !d)
                setDraftPoints([])
              }}
              className="inline-flex items-center gap-1 text-xs font-medium text-[#E84C1E] hover:underline"
            >
              <Plus className="w-3.5 h-3.5" />
              {isDrawingZone ? "Cancel" : "Add Zone"}
            </button>
          </div>

          {isDrawingZone && (
            <div className="space-y-2 p-3 rounded-xl bg-[#FFF6F3] border border-[#E84C1E]/25">
              <input
                type="text"
                value={newZoneName}
                onChange={(e) => setNewZoneName(e.target.value)}
                placeholder="Zone name"
                className="w-full px-3 py-1.5 text-xs bg-white border border-border rounded-lg"
              />
              <div className="flex gap-2">
                <select
                  value={newZoneSeverity}
                  onChange={(e) => setNewZoneSeverity(e.target.value as Severity)}
                  className="flex-1 px-2.5 py-1.5 text-xs bg-white border border-border rounded-lg"
                >
                  <option value="high">High Severity</option>
                  <option value="medium">Medium Severity</option>
                  <option value="low">Low Severity</option>
                </select>
                <button
                  type="button"
                  disabled={draftPoints.length < 3}
                  onClick={handleSaveZone}
                  className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg text-xs font-semibold bg-[#111315] text-white disabled:opacity-35"
                >
                  <Check className="w-3.5 h-3.5" />
                  Save
                </button>
              </div>
            </div>
          )}

          {zones.length === 0 ? (
            <p className="text-xs text-muted-foreground leading-relaxed">
              Full frame active. Click <strong className="text-foreground">Add Zone</strong> to draw a polygon that isolates violations to specific lanes or gates.
            </p>
          ) : (
            <div className="space-y-1.5">
              {zones.map((z) => (
                <div
                  key={z.id}
                  className="flex items-center justify-between px-3 py-2 rounded-lg bg-input border border-border text-xs"
                >
                  <div className="flex items-center gap-2">
                    <span className="tabular-mono font-medium">{z.name}</span>
                    <span className="text-[10px] uppercase px-1.5 py-0.5 rounded bg-secondary text-muted-foreground">
                      {z.severity}
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => handleDeleteZone(z.id)}
                    className="text-muted-foreground hover:text-[#E84C1E] transition"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Quick Artifact Switcher */}
        <div className="porcelain-card rounded-2xl p-5 space-y-2.5 animate-enter-delay-2">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground tabular-mono">
              Inspect Real Outputs
            </h3>
            <button
              type="button"
              onClick={onNavigateLab}
              className="text-xs font-medium text-[#1B56DB] hover:underline"
            >
              Open Lab →
            </button>
          </div>
          <div className="grid grid-cols-3 gap-2">
            {[
              { label: "Val Grid", src: "/artifacts/val_batch0_pred.jpg" },
              { label: "Matrix", src: "/artifacts/confusion_matrix.png" },
              { label: "PR Curve", src: "/artifacts/BoxPR_curve.png" },
            ].map((item) => (
              <button
                key={item.src}
                type="button"
                onClick={() => {
                  setSourceMode("audit")
                  setAuditAsset(item.src)
                }}
                className={`group rounded-lg overflow-hidden border text-left transition ${
                  sourceMode === "audit" && auditAsset === item.src
                    ? "border-[#E84C1E] ring-1 ring-[#E84C1E]/30"
                    : "border-border hover:border-foreground/40"
                }`}
              >
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={item.src} alt={item.label} className="w-full h-14 object-cover bg-zinc-900" />
                <div className="px-2 py-1 text-[10px] tabular-mono bg-white flex items-center gap-1">
                  <Eye className="w-3 h-3 text-muted-foreground" />
                  {item.label}
                </div>
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}
