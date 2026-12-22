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
  ShieldCheck,
  Activity,
  Wifi,
  WifiOff,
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
}

function drawDetections(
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

  // Draw persisted ROI polygons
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
    ctx.fillStyle =
      zone.severity === "high"
        ? "rgba(239, 68, 68, 0.08)"
        : zone.severity === "medium"
          ? "rgba(245, 158, 11, 0.08)"
          : "rgba(56, 189, 248, 0.08)"
    ctx.fill()
    ctx.setLineDash([6, 4])
    ctx.lineWidth = 1.5
    ctx.strokeStyle =
      zone.severity === "high"
        ? "rgba(239, 68, 68, 0.7)"
        : zone.severity === "medium"
          ? "rgba(245, 158, 11, 0.7)"
          : "rgba(56, 189, 248, 0.7)"
    ctx.stroke()

    const anchorX = zone.points[0].x * width
    const anchorY = zone.points[0].y * height
    ctx.setLineDash([])
    ctx.font = '600 10px "IBM Plex Mono", monospace'
    const tag = `ZONE: ${zone.name.toUpperCase()}`
    const tw = ctx.measureText(tag).width + 10
    ctx.fillStyle = "rgba(11, 13, 15, 0.85)"
    ctx.fillRect(anchorX, Math.max(4, anchorY - 18), tw, 16)
    ctx.fillStyle = "#F59E0B"
    ctx.fillText(tag, anchorX + 5, Math.max(15, anchorY - 6))
    ctx.restore()
  }

  // Draw in-progress draft ROI polygon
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
    ctx.fillStyle = "rgba(245, 158, 11, 0.14)"
    ctx.fill()
    ctx.lineWidth = 2
    ctx.strokeStyle = "#F59E0B"
    ctx.stroke()
    for (const pt of draftZone) {
      ctx.beginPath()
      ctx.arc(pt.x * width, pt.y * height, 4.5, 0, Math.PI * 2)
      ctx.fillStyle = "#F59E0B"
      ctx.fill()
    }
    ctx.restore()
  }

  // Draw bounding boxes with precision corner brackets and track IDs
  for (const det of detections) {
    const x = det.x1 * scaleX
    const y = det.y1 * scaleY
    const w = (det.x2 - det.x1) * scaleX
    const h = (det.y2 - det.y1) * scaleY

    const isViolation =
      det.compliance_status === "violation" || det.label === "no_helmet"
    const isPending = det.compliance_status === "pending_violation"
    const color = isViolation
      ? "#EF4444"
      : isPending
        ? "#F59E0B"
        : det.label === "helmet" || det.compliance_status === "compliant"
          ? "#10B981"
          : "#38BDF8"

    ctx.save()
    ctx.strokeStyle = color
    ctx.lineWidth = isViolation ? 2.5 : 1.75
    ctx.strokeRect(x, y, w, h)

    // Translucent tinted wash for confirmed violation boxes
    if (isViolation) {
      ctx.fillStyle = "rgba(239, 68, 68, 0.08)"
      ctx.fillRect(x, y, w, h)
    }

    // Crisp corner ticks
    const tick = Math.min(14, Math.max(6, Math.min(w, h) * 0.22))
    ctx.lineWidth = 3
    ctx.beginPath()
    ctx.moveTo(x, y + tick)
    ctx.lineTo(x, y)
    ctx.lineTo(x + tick, y)
    ctx.moveTo(x + w - tick, y)
    ctx.lineTo(x + w, y)
    ctx.lineTo(x + w, y + tick)
    ctx.moveTo(x, y + h - tick)
    ctx.lineTo(x, y + h)
    ctx.lineTo(x + tick, y + h)
    ctx.moveTo(x + w - tick, y + h)
    ctx.lineTo(x + w, y + h)
    ctx.lineTo(x + w, y + h - tick)
    ctx.stroke()

    const tid = det.track_id !== null ? `#${det.track_id} ` : ""
    const tag = `${tid}${det.label.toUpperCase()} ${(det.confidence * 100).toFixed(0)}%`
    ctx.font = '600 11px "IBM Plex Mono", monospace'
    const textW = ctx.measureText(tag).width + 12
    const labelY = Math.max(18, y)
    ctx.fillStyle = color
    ctx.fillRect(x, labelY - 19, textW, 19)
    ctx.fillStyle = "#0B0D0F"
    ctx.fillText(tag, x + 6, labelY - 5)

    if (!det.in_zone) {
      ctx.font = '500 10px "IBM Plex Mono", monospace'
      ctx.fillStyle = "rgba(11, 13, 15, 0.85)"
      ctx.fillRect(x, y + h + 2, 74, 15)
      ctx.fillStyle = "#94A3B8"
      ctx.fillText("OUT OF ROI", x + 4, y + h + 13)
    }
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
}: LiveMonitorProps) {
  const [sourceMode, setSourceMode] = useState<"camera" | "upload">("camera")
  const [isRunning, setIsRunning] = useState(false)
  const [soundEnabled, setSoundEnabled] = useState(true)
  const [wsState, setWsState] = useState<"idle" | "connecting" | "open" | "fallback">("idle")
  const [error, setError] = useState<string | null>(null)
  const [latest, setLatest] = useState<DetectionResponse | null>(null)
  const [uploadedUrl, setUploadedUrl] = useState<string | null>(null)
  const [isAnalyzingUpload, setIsAnalyzingUpload] = useState(false)

  // ROI drawing state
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

  const triggerAlertBeep = useCallback(() => {
    if (!soundEnabled) return
    const now = performance.now()
    if (now - lastBeepRef.current < 1600) return
    lastBeepRef.current = now
    try {
      if (!audioCtxRef.current) {
        const AudioCtor = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext
        audioCtxRef.current = new AudioCtor()
      }
      const ctx = audioCtxRef.current
      const osc = ctx.createOscillator()
      const gain = ctx.createGain()
      osc.type = "triangle"
      osc.frequency.value = 660
      gain.gain.setValueAtTime(0.18, ctx.currentTime)
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.16)
      osc.connect(gain)
      gain.connect(ctx.destination)
      osc.start()
      osc.stop(ctx.currentTime + 0.17)
    } catch {
      // Ignore autoplay restrictions before user interaction
    }
  }, [soundEnabled])

  const handleDetectionPayload = useCallback(
    (payload: DetectionResponse) => {
      setLatest(payload)
      if (payload.summary.alert_active) {
        triggerAlertBeep()
      }
      if (payload.new_incidents && payload.new_incidents.length > 0) {
        onIncidentCreated()
      }
    },
    [onIncidentCreated, triggerAlertBeep],
  )

  // Clean single RAF render loop for canvas overlay (fixes legacy RAF leak)
  useEffect(() => {
    let active = true
    const render = () => {
      if (!active) return
      const canvas = overlayRef.current
      const media = sourceMode === "camera" ? videoRef.current : imageRef.current
      if (canvas && media) {
        const rect = canvas.getBoundingClientRect()
        const targetW = Math.max(1, Math.round(rect.width))
        const targetH = Math.max(1, Math.round(rect.height))
        if (canvas.width !== targetW || canvas.height !== targetH) {
          canvas.width = targetW
          canvas.height = targetH
        }
        const ctx = canvas.getContext("2d")
        if (ctx) {
          const resp = latestRef.current
          drawDetections(
            ctx,
            canvas.width,
            canvas.height,
            resp?.detections ?? [],
            zonesRef.current,
            draftRef.current,
            resp?.image_width ?? canvas.width,
            resp?.image_height ?? canvas.height,
          )
        }
      }
      rafRef.current = requestAnimationFrame(render)
    }
    rafRef.current = requestAnimationFrame(render)
    return () => {
      active = false
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current)
    }
  }, [sourceMode])

  // Camera + WebSocket streaming with strict single-in-flight backpressure
  useEffect(() => {
    if (!isRunning || sourceMode !== "camera") {
      setWsState("idle")
      return
    }

    let cancelled = false
    let stream: MediaStream | null = null
    let loopTimer: ReturnType<typeof setTimeout> | null = null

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
        if (videoRef.current) {
          videoRef.current.srcObject = stream
        }
      } catch {
        setError("Camera access denied. Switch to Image Upload mode or grant camera permission.")
        setIsRunning(false)
        return
      }

      if (!backendReady) {
        setWsState("fallback")
        setError("Inference backend is offline or model weights are not loaded.")
        return
      }

      setWsState("connecting")
      const ws = new WebSocket(toWebSocketUrl(backendUrl, confidence, iouThreshold, "webcam"))
      wsRef.current = ws

      ws.onopen = () => {
        if (!cancelled) setWsState("open")
      }
      ws.onmessage = (evt) => {
        inFlightRef.current = false
        try {
          const data = JSON.parse(evt.data)
          if (data.error) {
            setError(data.error)
          } else {
            setError(null)
            handleDetectionPayload(data as DetectionResponse)
          }
        } catch {
          // ignore malformed payload
        }
      }
      ws.onerror = () => {
        if (!cancelled) setWsState("fallback")
      }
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
          if (!captureCanvasRef.current) {
            captureCanvasRef.current = document.createElement("canvas")
          }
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
        loopTimer = setTimeout(pump, 60)
      }
      pump()
    }

    start()

    return () => {
      cancelled = true
      inFlightRef.current = false
      if (loopTimer) clearTimeout(loopTimer)
      if (wsRef.current) {
        wsRef.current.close()
        wsRef.current = null
      }
      if (stream) {
        stream.getTracks().forEach((t) => t.stop())
      }
      if (videoRef.current) {
        videoRef.current.srcObject = null
      }
    }
  }, [isRunning, sourceMode, backendUrl, backendReady, confidence, iouThreshold, handleDetectionPayload])

  // Live push updated thresholds into active WebSocket without reconnecting
  useEffect(() => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(
        JSON.stringify({
          confidence_threshold: confidence,
          iou_threshold: iouThreshold,
        }),
      )
    }
  }, [confidence, iouThreshold])

  const handleUploadFile = async (file: File) => {
    setError(null)
    if (uploadedUrl) URL.revokeObjectURL(uploadedUrl)
    const objectUrl = URL.createObjectURL(file)
    setUploadedUrl(objectUrl)
    setSourceMode("upload")
    setIsRunning(false)
    setLatest(null)

    if (!backendReady) {
      setError("Start the inference service to run live object detection on this image.")
      return
    }

    setIsAnalyzingUpload(true)
    try {
      const resp = await api.detectFrame(backendUrl, file, confidence, iouThreshold, "upload")
      handleDetectionPayload(resp)
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to analyze uploaded image.")
    } finally {
      setIsAnalyzingUpload(false)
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
      setError(err instanceof Error ? err.message : "Unable to save ROI zone.")
    }
  }

  const handleDeleteZone = async (id: number) => {
    try {
      await api.deleteZone(backendUrl, id)
      onZonesChange()
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to delete zone.")
    }
  }

  const handleResetTracker = async () => {
    setLatest(null)
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: "reset" }))
      return
    }
    if (backendReady) {
      await api.resetSession(backendUrl).catch(() => {})
    }
  }

  const summary = latest?.summary
  const complianceBadge =
    summary?.status === "violation"
      ? { label: "VIOLATION DETECTED", cls: "bg-red-500/15 text-red-400 border-red-500/40" }
      : summary?.status === "pending_violation"
        ? { label: "PENDING CONFIRM", cls: "bg-amber-500/15 text-amber-300 border-amber-500/40" }
        : summary?.status === "compliant"
          ? { label: "COMPLIANT", cls: "bg-emerald-500/15 text-emerald-400 border-emerald-500/40" }
          : summary?.status === "helmet_only"
            ? { label: "HELMET DETECTED", cls: "bg-emerald-500/15 text-emerald-400 border-emerald-500/40" }
            : { label: "STANDBY", cls: "bg-zinc-800/70 text-zinc-400 border-zinc-700" }

  return (
    <div className="grid grid-cols-1 xl:grid-cols-[minmax(0,1fr)_320px] gap-4">
      {/* Left: Camera / Upload Optical Viewport */}
      <div className="panel-surface rounded-lg overflow-hidden animate-rise">
        <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 border-b border-border bg-[#0e1115]">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setSourceMode("camera")
                setError(null)
              }}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-xs font-medium transition ${
                sourceMode === "camera"
                  ? "bg-amber-500 text-black"
                  : "bg-secondary text-muted-foreground hover:text-foreground"
              }`}
            >
              <Camera className="w-3.5 h-3.5" />
              Live Camera
            </button>
            <label className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-xs font-medium bg-secondary text-muted-foreground hover:text-foreground cursor-pointer transition">
              <Upload className="w-3.5 h-3.5" />
              Analyze Image
              <input
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0]
                  if (file) handleUploadFile(file)
                }}
              />
            </label>
            <span className={`px-2 py-0.5 rounded border text-[10px] font-mono-tabular tracking-wider ${complianceBadge.cls}`}>
              {complianceBadge.label}
            </span>
          </div>

          <div className="flex items-center gap-2 text-[11px] font-mono-tabular text-muted-foreground">
            <span className="inline-flex items-center gap-1">
              {wsState === "open" ? (
                <Wifi className="w-3.5 h-3.5 text-emerald-400" />
              ) : (
                <WifiOff className="w-3.5 h-3.5 text-zinc-500" />
              )}
              {wsState === "open" ? "WS STREAM" : sourceMode === "upload" ? "REST FRAME" : "IDLE"}
            </span>
            <span className="text-border">|</span>
            <span>MODE: {backendMode.toUpperCase()}</span>
          </div>
        </div>

        {/* Viewport stage */}
        <div className="relative aspect-video bg-[#07090b] scanline-overlay overflow-hidden">
          {/* Corner optical reticles */}
          <span className="reticle-corner top-3 left-3 border-t-2 border-l-2" />
          <span className="reticle-corner top-3 right-3 border-t-2 border-r-2" />
          <span className="reticle-corner bottom-3 left-3 border-b-2 border-l-2" />
          <span className="reticle-corner bottom-3 right-3 border-b-2 border-r-2" />

          {sourceMode === "camera" ? (
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className="w-full h-full object-contain bg-black"
            />
          ) : uploadedUrl ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img
              ref={imageRef}
              src={uploadedUrl}
              alt="Uploaded frame for helmet detection"
              className="w-full h-full object-contain bg-black"
            />
          ) : null}

          <canvas
            ref={overlayRef}
            onClick={handleOverlayClick}
            className={`absolute inset-0 w-full h-full ${isDrawingZone ? "cursor-crosshair z-20" : "pointer-events-none z-10"}`}
          />

          {/* Top-left live HUD */}
          {latest && (
            <div className="absolute top-5 left-5 z-20 flex flex-wrap gap-1.5 pointer-events-none">
              <div className="bg-black/75 border border-white/10 backdrop-blur-sm px-2 py-1 rounded text-[10px] font-mono-tabular text-zinc-200">
                INF <span className="text-amber-400">{latest.latency.inference_ms.toFixed(1)}ms</span>
              </div>
              <div className="bg-black/75 border border-white/10 backdrop-blur-sm px-2 py-1 rounded text-[10px] font-mono-tabular text-zinc-200">
                TOT <span className="text-amber-400">{latest.latency.total_ms.toFixed(1)}ms</span>
              </div>
              <div className="bg-black/75 border border-white/10 backdrop-blur-sm px-2 py-1 rounded text-[10px] font-mono-tabular text-zinc-200">
                TRK <span className="text-emerald-400">{latest.summary.active_tracks}</span>
              </div>
              <div className="bg-black/75 border border-white/10 backdrop-blur-sm px-2 py-1 rounded text-[10px] font-mono-tabular text-zinc-200">
                FRM <span className="text-zinc-400">#{latest.frame_id}</span>
              </div>
            </div>
          )}

          {/* Active violation banner */}
          {summary?.alert_active && (
            <div className="absolute bottom-5 left-1/2 -translate-x-1/2 z-20 pointer-events-none">
              <div className="flex items-center gap-2.5 bg-red-600/95 text-white px-5 py-2.5 rounded border border-red-300/40 shadow-2xl">
                <AlertTriangle className="w-5 h-5 shrink-0" />
                <div>
                  <p className="font-display text-lg tracking-wider leading-none">
                    CONFIRMED HELMET VIOLATION
                  </p>
                  <p className="text-[11px] font-mono-tabular text-red-100 mt-0.5">
                    {summary.confirmed_violations} subject(s) in monitored zone
                  </p>
                </div>
              </div>
            </div>
          )}

          {/* Empty state overlay */}
          {!isRunning && sourceMode === "camera" && !error && (
            <div className="absolute inset-0 flex flex-col items-center justify-center bg-black/55 z-10 text-center px-6">
              <ShieldCheck className="w-10 h-10 text-amber-500/80 mb-3" />
              <p className="font-display text-2xl tracking-wider uppercase text-foreground">
                Optical Feed Armed
              </p>
              <p className="text-xs text-muted-foreground mt-1 max-w-sm">
                Start live WebSocket streaming with backpressure control, or upload a frame to inspect bounding boxes, track IDs, and stage latency.
              </p>
            </div>
          )}

          {isAnalyzingUpload && (
            <div className="absolute inset-0 flex items-center justify-center bg-black/60 z-20">
              <div className="flex items-center gap-2 text-xs font-mono-tabular text-amber-400 bg-black/80 px-4 py-2 rounded border border-amber-500/30">
                <Activity className="w-4 h-4 animate-pulse" />
                RUNNING INFERENCE...
              </div>
            </div>
          )}

          {isDrawingZone && (
            <div className="absolute top-5 right-5 z-30 bg-amber-500/95 text-black px-3 py-1.5 rounded text-[11px] font-mono-tabular font-semibold">
              CLICK {Math.max(0, 3 - draftPoints.length)}+ VERTICES ({draftPoints.length} PLACED)
            </div>
          )}
        </div>

        {error && (
          <div className="px-4 py-2.5 bg-red-950/50 border-t border-red-500/30 text-xs text-red-300 flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {/* Per-stage latency breakdown bar */}
        <div className="grid grid-cols-2 sm:grid-cols-5 divide-x divide-border border-t border-border bg-[#0d1014]">
          {[
            { label: "PREPROCESS", value: latest ? `${latest.latency.preprocess_ms.toFixed(1)} ms` : "—" },
            { label: "INFERENCE", value: latest ? `${latest.latency.inference_ms.toFixed(1)} ms` : "—" },
            { label: "TRACKING", value: latest ? `${latest.latency.tracking_ms.toFixed(1)} ms` : "—" },
            { label: "COMPLIANCE", value: latest ? `${latest.latency.compliance_ms.toFixed(1)} ms` : "—" },
            {
              label: "COMPLIANCE RATE",
              value:
                summary?.compliance_rate !== null && summary?.compliance_rate !== undefined
                  ? `${summary.compliance_rate.toFixed(1)}%`
                  : "—",
            },
          ].map((item) => (
            <div key={item.label} className="px-3 py-2">
              <p className="text-[10px] font-mono-tabular text-muted-foreground tracking-wider">
                {item.label}
              </p>
              <p className="text-sm font-mono-tabular font-medium text-foreground mt-0.5">
                {item.value}
              </p>
            </div>
          ))}
        </div>
      </div>

      {/* Right: Control & ROI Inspector Rail */}
      <div className="space-y-4">
        <div className="panel-surface rounded-lg p-4 space-y-4 animate-rise">
          <div className="flex items-center justify-between">
            <h2 className="font-display text-lg tracking-wider uppercase">Stream Controls</h2>
            <button
              type="button"
              onClick={() => setSoundEnabled((s) => !s)}
              className="p-1.5 rounded bg-secondary text-muted-foreground hover:text-foreground transition"
              title={soundEnabled ? "Mute alert audio" : "Enable alert audio"}
            >
              {soundEnabled ? <Volume2 className="w-4 h-4 text-amber-400" /> : <VolumeX className="w-4 h-4" />}
            </button>
          </div>

          <div className="grid grid-cols-[1fr_auto] gap-2">
            <button
              type="button"
              onClick={() => {
                setSourceMode("camera")
                setIsRunning((r) => !r)
              }}
              className={`inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded text-sm font-semibold transition ${
                isRunning
                  ? "bg-red-500 hover:bg-red-600 text-white"
                  : "bg-amber-500 hover:bg-amber-400 text-black"
              }`}
            >
              {isRunning ? (
                <>
                  <Square className="w-4 h-4" />
                  Stop Stream
                </>
              ) : (
                <>
                  <Play className="w-4 h-4" />
                  Start Detection
                </>
              )}
            </button>
            <button
              type="button"
              onClick={handleResetTracker}
              className="px-3 rounded bg-secondary hover:bg-zinc-700/70 text-muted-foreground hover:text-foreground transition"
              title="Reset tracker IDs and debouncer state"
            >
              <RotateCcw className="w-4 h-4" />
            </button>
          </div>

          {/* Threshold sliders */}
          <div className="space-y-3 pt-3 border-t border-border">
            <div>
              <div className="flex justify-between text-xs mb-1.5">
                <span className="text-muted-foreground">Confidence Threshold</span>
                <span className="font-mono-tabular text-amber-400">{Math.round(confidence * 100)}%</span>
              </div>
              <input
                type="range"
                min={0.15}
                max={0.95}
                step={0.01}
                value={confidence}
                onChange={(e) => onConfidenceChange(Number(e.target.value))}
                className="w-full accent-amber-500"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1.5">
                <span className="text-muted-foreground">NMS IoU Threshold</span>
                <span className="font-mono-tabular text-amber-400">{iouThreshold.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.2}
                max={0.85}
                step={0.05}
                value={iouThreshold}
                onChange={(e) => onIouChange(Number(e.target.value))}
                className="w-full accent-amber-500"
              />
            </div>
          </div>

          {/* Frame counts */}
          <div className="grid grid-cols-2 gap-2 pt-3 border-t border-border">
            {[
              { label: "Helmets", val: summary?.helmet_count ?? 0, tone: "text-emerald-400" },
              { label: "No Helmet", val: summary?.no_helmet_count ?? 0, tone: "text-red-400" },
              { label: "Pending", val: summary?.pending_violations ?? 0, tone: "text-amber-400" },
              { label: "Active Tracks", val: summary?.active_tracks ?? 0, tone: "text-sky-400" },
            ].map((cell) => (
              <div key={cell.label} className="bg-background/70 border border-border rounded px-3 py-2">
                <p className="text-[10px] font-mono-tabular uppercase text-muted-foreground">
                  {cell.label}
                </p>
                <p className={`text-xl font-mono-tabular font-semibold ${cell.tone}`}>{cell.val}</p>
              </div>
            ))}
          </div>
        </div>

        {/* ROI Polygon Zone Manager */}
        <div className="panel-surface rounded-lg p-4 space-y-3 animate-rise">
          <div className="flex items-center justify-between">
            <h2 className="font-display text-lg tracking-wider uppercase">Safety ROI Zones</h2>
            <button
              type="button"
              disabled={!backendReady}
              onClick={() => {
                setIsDrawingZone((d) => !d)
                setDraftPoints([])
              }}
              className={`inline-flex items-center gap-1 px-2 py-1 rounded text-[11px] font-medium transition disabled:opacity-40 ${
                isDrawingZone
                  ? "bg-amber-500 text-black"
                  : "bg-secondary text-muted-foreground hover:text-foreground"
              }`}
            >
              <PenTool className="w-3 h-3" />
              {isDrawingZone ? "Cancel" : "Draw Zone"}
            </button>
          </div>

          {isDrawingZone && (
            <div className="space-y-2 p-2.5 rounded bg-background/80 border border-amber-500/30">
              <input
                type="text"
                value={newZoneName}
                onChange={(e) => setNewZoneName(e.target.value)}
                placeholder="Zone name"
                className="w-full px-2.5 py-1.5 text-xs bg-input border border-border rounded"
              />
              <div className="flex gap-2">
                <select
                  value={newZoneSeverity}
                  onChange={(e) => setNewZoneSeverity(e.target.value as Severity)}
                  className="flex-1 px-2 py-1.5 text-xs bg-input border border-border rounded"
                >
                  <option value="high">High Severity</option>
                  <option value="medium">Medium Severity</option>
                  <option value="low">Low Severity</option>
                </select>
                <button
                  type="button"
                  disabled={draftPoints.length < 3}
                  onClick={handleSaveZone}
                  className="inline-flex items-center gap-1 px-3 py-1.5 rounded text-xs font-semibold bg-emerald-500 text-black disabled:opacity-40"
                >
                  <Check className="w-3.5 h-3.5" />
                  Save
                </button>
              </div>
            </div>
          )}

          {zones.length === 0 ? (
            <p className="text-xs text-muted-foreground">
              Full frame monitored. Draw a polygon to restrict compliance alerts to specific entry lanes.
            </p>
          ) : (
            <div className="space-y-1.5 max-h-40 overflow-y-auto">
              {zones.map((z) => (
                <div
                  key={z.id}
                  className="flex items-center justify-between px-2.5 py-1.5 rounded bg-background/60 border border-border text-xs"
                >
                  <div>
                    <span className="font-mono-tabular text-foreground">{z.name}</span>
                    <span className="ml-2 text-[10px] uppercase text-amber-400">{z.severity}</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => handleDeleteZone(z.id)}
                    className="text-muted-foreground hover:text-red-400 transition"
                    title="Delete zone"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
