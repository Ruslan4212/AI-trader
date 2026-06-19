import { useRef, useEffect, useCallback } from 'react'
import type { OHLCV } from '../../types'
import {
  COLORS,
  computeLayout,
  getVisibleData,
  getPriceRange,
  getVolumeMax,
  priceToY,
  yToPrice,
  indexToX,
  xToIndex,
  getCandleWidth,
  formatPrice,
  formatTimeLabel,
  formatCrosshairTime,
  generatePriceGridLines,
  generateTimeGridIndices,
  clampView,
  type ViewState,
  type ChartLayout,
} from './chartUtils'

interface CanvasChartProps {
  data: OHLCV[]
  interval: string
}

interface MouseState {
  x: number
  y: number
  isDragging: boolean
  dragStartX: number
  dragStartIndex: number
}

export function CanvasChart({ data, interval }: CanvasChartProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const containerRef = useRef<HTMLDivElement>(null)
  const rafRef = useRef<number>(0)
  const viewRef = useRef<ViewState>({ startIndex: 0, visibleCount: 60 })
  const mouseRef = useRef<MouseState>({ x: -1, y: -1, isDragging: false, dragStartX: 0, dragStartIndex: 0 })
  const sizeRef = useRef<{ width: number; height: number }>({ width: 0, height: 0 })
  const dataRef = useRef(data)
  const intervalRef = useRef(interval)
  const viewInitialized = useRef(false)
  const prevLengthRef = useRef(0)
  dataRef.current = data
  intervalRef.current = interval

  const draw = useCallback(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const dpr = window.devicePixelRatio || 1
    const { width, height } = sizeRef.current
    if (width === 0 || height === 0) return

    canvas.width = width * dpr
    canvas.height = height * dpr
    canvas.style.width = `${width}px`
    canvas.style.height = `${height}px`
    ctx.scale(dpr, dpr)

    const L = computeLayout(width, height)
    const view = viewRef.current
    const d = dataRef.current
    const visible = getVisibleData(d, view)
    const pRange = getPriceRange(visible)
    const vMax = getVolumeMax(visible)
    const candleW = getCandleWidth(view.visibleCount, L.chartWidth)
    const mouse = mouseRef.current

    ctx.fillStyle = COLORS.bg
    ctx.fillRect(0, 0, width, height)

    renderGrid(ctx, L, pRange, view)
    renderVolumeBars(ctx, L, visible, view, vMax)
    renderCandles(ctx, L, visible, view, pRange, candleW)
    renderPriceScale(ctx, L, pRange)
    renderTimeScale(ctx, L, view, d, intervalRef.current)
    renderCrosshair(ctx, L, pRange, view, d, mouse)
  }, [])

  const scheduleRedraw = useCallback(() => {
    cancelAnimationFrame(rafRef.current)
    rafRef.current = requestAnimationFrame(draw)
  }, [draw])

  useEffect(() => {
    const container = containerRef.current
    if (!container) return

    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        sizeRef.current = { width: entry.contentRect.width, height: entry.contentRect.height }
        scheduleRedraw()
      }
    })
    observer.observe(container)
    sizeRef.current = { width: container.clientWidth, height: container.clientHeight }
    scheduleRedraw()

    return () => observer.disconnect()
  }, [scheduleRedraw])

  useEffect(() => {
    if (data.length > 0) {
      if (!viewInitialized.current) {
        const vc = Math.min(80, data.length)
        viewRef.current = { startIndex: Math.max(0, data.length - vc), visibleCount: vc }
        viewInitialized.current = true
      } else {
        const prevLen = prevLengthRef.current
        if (data.length > prevLen) {
          const view = viewRef.current
          if (view.startIndex + view.visibleCount >= prevLen - 1) {
            viewRef.current = {
              ...view,
              startIndex: view.startIndex + (data.length - prevLen),
            }
          }
        }
        if (data.length < prevLen) {
          const view = viewRef.current
          viewRef.current = clampView(view, data.length)
        }
      }
      prevLengthRef.current = data.length
      scheduleRedraw()
    }
  }, [data, scheduleRedraw])

  useEffect(() => {
    scheduleRedraw()
  }, [interval, scheduleRedraw])

  const handleWheel = useCallback(
    (e: WheelEvent) => {
      e.preventDefault()
      const view = viewRef.current
      const L = computeLayout(sizeRef.current.width, sizeRef.current.height)
      const rect = canvasRef.current?.getBoundingClientRect()
      if (!rect) return

      const mouseX = e.clientX - rect.left
      const mouseRatio = mouseX / L.chartWidth
      const zoomFactor = e.deltaY > 0 ? 1.1 : 0.9
      const newVisible = Math.round(view.visibleCount * zoomFactor)
      const delta = newVisible - view.visibleCount
      const newStart = view.startIndex - Math.round(delta * mouseRatio)

      viewRef.current = clampView({ startIndex: newStart, visibleCount: newVisible }, dataRef.current.length)
      scheduleRedraw()
    },
    [scheduleRedraw]
  )

  const handleMouseDown = useCallback((e: MouseEvent) => {
    mouseRef.current.isDragging = true
    mouseRef.current.dragStartX = e.clientX
    mouseRef.current.dragStartIndex = viewRef.current.startIndex
  }, [])

  const handleMouseMove = useCallback(
    (e: MouseEvent) => {
      const rect = canvasRef.current?.getBoundingClientRect()
      if (!rect) return
      mouseRef.current.x = e.clientX - rect.left
      mouseRef.current.y = e.clientY - rect.top

      if (mouseRef.current.isDragging) {
        const L = computeLayout(sizeRef.current.width, sizeRef.current.height)
        const dx = e.clientX - mouseRef.current.dragStartX
        const candleW = L.chartWidth / viewRef.current.visibleCount
        const indexDelta = Math.round(-dx / candleW)
        const newStart = mouseRef.current.dragStartIndex + indexDelta
        viewRef.current = clampView(
          { startIndex: newStart, visibleCount: viewRef.current.visibleCount },
          dataRef.current.length
        )
      }
      scheduleRedraw()
    },
    [scheduleRedraw]
  )

  const handleMouseUp = useCallback(() => {
    mouseRef.current.isDragging = false
  }, [])

  const handleMouseLeave = useCallback(() => {
    mouseRef.current.x = -1
    mouseRef.current.y = -1
    mouseRef.current.isDragging = false
    scheduleRedraw()
  }, [scheduleRedraw])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    canvas.addEventListener('wheel', handleWheel, { passive: false })
    canvas.addEventListener('mousedown', handleMouseDown)
    window.addEventListener('mousemove', handleMouseMove)
    window.addEventListener('mouseup', handleMouseUp)
    canvas.addEventListener('mouseleave', handleMouseLeave)

    return () => {
      canvas.removeEventListener('wheel', handleWheel)
      canvas.removeEventListener('mousedown', handleMouseDown)
      window.removeEventListener('mousemove', handleMouseMove)
      window.removeEventListener('mouseup', handleMouseUp)
      canvas.removeEventListener('mouseleave', handleMouseLeave)
    }
  }, [handleWheel, handleMouseDown, handleMouseMove, handleMouseUp, handleMouseLeave])

  return (
    <div
      ref={containerRef}
      style={{ flex: 1, position: 'relative', overflow: 'hidden', cursor: 'crosshair' }}
    >
      <canvas ref={canvasRef} style={{ position: 'absolute', top: 0, left: 0 }} />
    </div>
  )
}

function renderGrid(
  ctx: CanvasRenderingContext2D,
  L: ChartLayout,
  pRange: { min: number; max: number },
  view: ViewState
) {
  ctx.strokeStyle = COLORS.grid
  ctx.lineWidth = 1

  const priceLines = generatePriceGridLines(pRange.min, pRange.max, 6)
  for (const p of priceLines) {
    const y = Math.round(priceToY(p, pRange.min, pRange.max, L.chartTop, L.priceChartHeight)) + 0.5
    ctx.beginPath()
    ctx.moveTo(L.chartLeft, y)
    ctx.lineTo(L.chartLeft + L.chartWidth, y)
    ctx.stroke()
  }

  const timeIndices = generateTimeGridIndices(view.visibleCount, 8)
  for (const i of timeIndices) {
    const x = Math.round(indexToX(view.startIndex + i, view.startIndex, view.visibleCount, L.chartWidth)) + 0.5
    ctx.beginPath()
    ctx.moveTo(x, L.chartTop)
    ctx.lineTo(x, L.chartTop + L.chartHeight)
    ctx.stroke()
  }
}

function renderCandles(
  ctx: CanvasRenderingContext2D,
  L: ChartLayout,
  visible: OHLCV[],
  view: ViewState,
  pRange: { min: number; max: number },
  candleW: number
) {
  const halfW = candleW / 2

  for (let i = 0; i < visible.length; i++) {
    const c = visible[i]
    
    // Skip invalid data
    if (!c || typeof c.open !== 'number' || typeof c.close !== 'number' || 
        typeof c.high !== 'number' || typeof c.low !== 'number' ||
        isNaN(c.open) || isNaN(c.close) || isNaN(c.high) || isNaN(c.low)) {
      continue
    }
    
    const globalIdx = Math.floor(view.startIndex) + i
    const x = indexToX(globalIdx, view.startIndex, view.visibleCount, L.chartWidth)
    const isUp = c.close >= c.open
    const color = isUp ? COLORS.up : COLORS.down

    const yOpen = priceToY(c.open, pRange.min, pRange.max, L.chartTop, L.priceChartHeight)
    const yClose = priceToY(c.close, pRange.min, pRange.max, L.chartTop, L.priceChartHeight)
    const yHigh = priceToY(c.high, pRange.min, pRange.max, L.chartTop, L.priceChartHeight)
    const yLow = priceToY(c.low, pRange.min, pRange.max, L.chartTop, L.priceChartHeight)

    // Wick
    ctx.strokeStyle = color
    ctx.lineWidth = 1
    ctx.beginPath()
    ctx.moveTo(Math.round(x) + 0.5, yHigh)
    ctx.lineTo(Math.round(x) + 0.5, yLow)
    ctx.stroke()

    // Body
    const bodyTop = Math.min(yOpen, yClose)
    const bodyHeight = Math.max(1, Math.abs(yClose - yOpen))
    ctx.fillStyle = color
    ctx.fillRect(Math.round(x - halfW), bodyTop, Math.round(candleW), bodyHeight)
  }
}

function renderVolumeBars(
  ctx: CanvasRenderingContext2D,
  L: ChartLayout,
  visible: OHLCV[],
  view: ViewState,
  vMax: number
) {
  const candleW = getCandleWidth(view.visibleCount, L.chartWidth)
  const halfW = candleW / 2

  for (let i = 0; i < visible.length; i++) {
    const c = visible[i]
    
    // Skip invalid data
    if (!c || typeof c.volume !== 'number' || isNaN(c.volume) || c.volume <= 0) {
      continue
    }
    
    const globalIdx = Math.floor(view.startIndex) + i
    const x = indexToX(globalIdx, view.startIndex, view.visibleCount, L.chartWidth)
    const isUp = c.close >= c.open
    const barH = (c.volume / vMax) * L.volumeHeight

    ctx.fillStyle = isUp ? COLORS.upVolume : COLORS.downVolume
    ctx.fillRect(
      Math.round(x - halfW),
      L.volumeTop + L.volumeHeight - barH,
      Math.round(candleW),
      barH
    )
  }
}

function renderPriceScale(
  ctx: CanvasRenderingContext2D,
  L: ChartLayout,
  pRange: { min: number; max: number }
) {
  ctx.fillStyle = COLORS.bg
  ctx.fillRect(L.chartWidth, 0, L.priceScaleWidth, L.height)

  ctx.strokeStyle = COLORS.border
  ctx.lineWidth = 1
  ctx.beginPath()
  ctx.moveTo(L.chartWidth + 0.5, 0)
  ctx.lineTo(L.chartWidth + 0.5, L.chartHeight)
  ctx.stroke()

  const priceLines = generatePriceGridLines(pRange.min, pRange.max, 6)
  ctx.fillStyle = COLORS.textMuted
  ctx.font = '11px JetBrains Mono, Fira Code, monospace'
  ctx.textAlign = 'left'
  ctx.textBaseline = 'middle'

  for (const p of priceLines) {
    const y = priceToY(p, pRange.min, pRange.max, L.chartTop, L.priceChartHeight)
    ctx.fillText(formatPrice(p), L.chartWidth + 6, y)
  }
}

function renderTimeScale(
  ctx: CanvasRenderingContext2D,
  L: ChartLayout,
  view: ViewState,
  data: OHLCV[],
  interval: string
) {
  ctx.fillStyle = COLORS.bg
  ctx.fillRect(0, L.chartHeight, L.width, L.timeScaleHeight)

  ctx.strokeStyle = COLORS.border
  ctx.lineWidth = 1
  ctx.beginPath()
  ctx.moveTo(0, L.chartHeight + 0.5)
  ctx.lineTo(L.width, L.chartHeight + 0.5)
  ctx.stroke()

  const timeIndices = generateTimeGridIndices(view.visibleCount, 8)
  ctx.fillStyle = COLORS.textMuted
  ctx.font = '10px JetBrains Mono, Fira Code, monospace'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'top'

  for (const i of timeIndices) {
    const globalIdx = Math.floor(view.startIndex) + i
    if (globalIdx >= 0 && globalIdx < data.length) {
      const x = indexToX(globalIdx, view.startIndex, view.visibleCount, L.chartWidth)
      const label = formatTimeLabel(data[globalIdx].time, interval)
      ctx.fillText(label, x, L.chartHeight + 6)
    }
  }
}

function renderCrosshair(
  ctx: CanvasRenderingContext2D,
  L: ChartLayout,
  pRange: { min: number; max: number },
  view: ViewState,
  data: OHLCV[],
  mouse: MouseState
) {
  const mx = mouse.x
  const my = mouse.y
  if (mx < 0 || my < 0 || mx > L.chartWidth || my > L.chartHeight) return

  ctx.setLineDash([4, 4])
  ctx.strokeStyle = COLORS.crosshair
  ctx.lineWidth = 1

  ctx.beginPath()
  ctx.moveTo(Math.round(mx) + 0.5, 0)
  ctx.lineTo(Math.round(mx) + 0.5, L.chartHeight)
  ctx.stroke()

  ctx.beginPath()
  ctx.moveTo(0, Math.round(my) + 0.5)
  ctx.lineTo(L.chartWidth, Math.round(my) + 0.5)
  ctx.stroke()

  ctx.setLineDash([])

  if (my <= L.priceChartHeight) {
    const price = yToPrice(my, pRange.min, pRange.max, L.chartTop, L.priceChartHeight)
    ctx.fillStyle = COLORS.accentBlue
    ctx.fillRect(L.chartWidth, my - 10, L.priceScaleWidth, 20)
    ctx.fillStyle = '#fff'
    ctx.font = '11px JetBrains Mono, Fira Code, monospace'
    ctx.textAlign = 'left'
    ctx.textBaseline = 'middle'
    ctx.fillText(formatPrice(price), L.chartWidth + 6, my)
  }

  const idx = xToIndex(mx, view.startIndex, view.visibleCount, L.chartWidth)
  if (idx >= 0 && idx < data.length) {
    const label = formatCrosshairTime(data[idx].time)
    ctx.font = '10px JetBrains Mono, Fira Code, monospace'
    const labelW = ctx.measureText(label).width + 12
    const labelX = Math.max(labelW / 2, Math.min(mx, L.chartWidth - labelW / 2))
    ctx.fillStyle = COLORS.accentBlue
    ctx.fillRect(labelX - labelW / 2, L.chartHeight, labelW, L.timeScaleHeight)
    ctx.fillStyle = '#fff'
    ctx.textAlign = 'center'
    ctx.textBaseline = 'top'
    ctx.fillText(label, labelX, L.chartHeight + 6)
  }
}
