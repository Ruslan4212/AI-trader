import type { OHLCV } from '../../types'

export interface ViewState {
  startIndex: number
  visibleCount: number
}

export interface ChartLayout {
  width: number
  height: number
  priceScaleWidth: number
  timeScaleHeight: number
  chartLeft: number
  chartTop: number
  chartWidth: number
  chartHeight: number
  volumeTop: number
  volumeHeight: number
  priceChartHeight: number
}

export const COLORS = {
  bg: '#0a0e17',
  grid: '#1c2538',
  text: '#e0e6f0',
  textMuted: '#5a6478',
  border: '#2a3550',
  up: '#00c853',
  down: '#ff1744',
  upVolume: 'rgba(0, 200, 83, 0.25)',
  downVolume: 'rgba(255, 23, 68, 0.25)',
  crosshair: 'rgba(255, 255, 255, 0.3)',
  accentBlue: '#2979ff',
}

export function computeLayout(width: number, height: number): ChartLayout {
  const priceScaleWidth = 72
  const timeScaleHeight = 24
  const chartLeft = 0
  const chartTop = 0
  const chartWidth = width - priceScaleWidth
  const chartHeight = height - timeScaleHeight
  const volumeHeight = chartHeight * 0.15
  const volumeTop = chartTop + chartHeight - volumeHeight
  const priceChartHeight = chartHeight - volumeHeight

  return {
    width,
    height,
    priceScaleWidth,
    timeScaleHeight,
    chartLeft,
    chartTop,
    chartWidth,
    chartHeight,
    volumeTop,
    volumeHeight,
    priceChartHeight,
  }
}

export function getVisibleData(data: OHLCV[], view: ViewState): OHLCV[] {
  if (!data || data.length === 0) return []
  
  const start = Math.max(0, Math.floor(view.startIndex))
  const end = Math.min(data.length, start + Math.ceil(view.visibleCount))
  
  if (start >= data.length || end <= start) return []
  
  return data.slice(start, end)
}

export function getPriceRange(visible: OHLCV[]): { min: number; max: number } {
  if (visible.length === 0) return { min: 0, max: 100 }
  
  let min = Infinity
  let max = -Infinity
  
  for (const c of visible) {
    if (!c || typeof c.low !== 'number' || typeof c.high !== 'number' || 
        isNaN(c.low) || isNaN(c.high)) {
      continue
    }
    if (c.low < min) min = c.low
    if (c.high > max) max = c.high
  }
  
  // If no valid data, return default range
  if (min === Infinity || max === -Infinity) {
    return { min: 0, max: 100 }
  }
  
  const padding = (max - min) * 0.08 || max * 0.01
  return { min: min - padding, max: max + padding }
}

export function getVolumeMax(visible: OHLCV[]): number {
  let max = 0
  for (const c of visible) {
    if (c.volume > max) max = c.volume
  }
  return max || 1
}

export function priceToY(
  price: number,
  priceMin: number,
  priceMax: number,
  top: number,
  height: number
): number {
  if (priceMax === priceMin) return top + height / 2
  return top + height - ((price - priceMin) / (priceMax - priceMin)) * height
}

export function yToPrice(
  y: number,
  priceMin: number,
  priceMax: number,
  top: number,
  height: number
): number {
  if (height === 0) return priceMin
  const ratio = (top + height - y) / height
  return priceMin + ratio * (priceMax - priceMin)
}

export function indexToX(
  index: number,
  startIndex: number,
  visibleCount: number,
  chartWidth: number
): number {
  if (visibleCount <= 0) return 0
  const candleWidth = chartWidth / visibleCount
  return (index - startIndex) * candleWidth + candleWidth / 2
}

export function xToIndex(
  x: number,
  startIndex: number,
  visibleCount: number,
  chartWidth: number
): number {
  if (visibleCount <= 0 || chartWidth <= 0) return startIndex
  const candleWidth = chartWidth / visibleCount
  return Math.floor(x / candleWidth) + startIndex
}

export function getCandleWidth(visibleCount: number, chartWidth: number): number {
  if (visibleCount <= 0) return 1
  const w = (chartWidth / visibleCount) * 0.7
  return Math.max(1, Math.min(w, 40))
}

export function formatPrice(price: number): string {
  if (price >= 10000) return price.toFixed(0)
  if (price >= 100) return price.toFixed(1)
  if (price >= 1) return price.toFixed(2)
  return price.toFixed(4)
}

export function formatVolume(vol: number): string {
  if (vol >= 1_000_000) return (vol / 1_000_000).toFixed(1) + 'M'
  if (vol >= 1_000) return (vol / 1_000).toFixed(0) + 'K'
  return vol.toString()
}

export function formatTimeLabel(time: string, interval: string): string {
  try {
    const d = new Date(time)
    if (isNaN(d.getTime())) return time
    if (interval === '1D' || interval === '1d') {
      const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
      return `${months[d.getMonth()]} ${d.getDate()}`
    }
    const hh = d.getHours().toString().padStart(2, '0')
    const mm = d.getMinutes().toString().padStart(2, '0')
    return `${hh}:${mm}`
  } catch {
    return time
  }
}

export function formatCrosshairTime(time: string): string {
  try {
    const d = new Date(time)
    if (isNaN(d.getTime())) return time
    const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    return `${months[d.getMonth()]} ${d.getDate()}, ${d.getFullYear()}`
  } catch {
    return time
  }
}

export function generatePriceGridLines(min: number, max: number, targetLines: number = 6): number[] {
  const range = max - min
  if (range <= 0) return [min]
  const rawStep = range / targetLines
  const magnitude = Math.pow(10, Math.floor(Math.log10(rawStep)))
  const normalized = rawStep / magnitude
  let niceStep: number
  if (normalized <= 1) niceStep = 1
  else if (normalized <= 2) niceStep = 2
  else if (normalized <= 5) niceStep = 5
  else niceStep = 10
  niceStep *= magnitude

  const lines: number[] = []
  const start = Math.ceil(min / niceStep) * niceStep
  for (let v = start; v <= max; v += niceStep) {
    lines.push(v)
  }
  return lines
}

export function generateTimeGridIndices(
  visibleCount: number,
  targetLines: number = 8
): number[] {
  if (visibleCount <= 0) return []
  const step = Math.max(1, Math.round(visibleCount / targetLines))
  const lines: number[] = []
  for (let i = 0; i < visibleCount; i += step) {
    lines.push(i)
  }
  return lines
}

export function clampView(view: ViewState, dataLength: number): ViewState {
  const minVisible = 10
  const maxVisible = dataLength
  let visibleCount = Math.max(minVisible, Math.min(maxVisible, view.visibleCount))
  let startIndex = view.startIndex

  if (startIndex < 0) startIndex = 0
  if (startIndex + visibleCount > dataLength) {
    startIndex = Math.max(0, dataLength - visibleCount)
  }

  return { startIndex, visibleCount }
}

export function intervalToMs(interval: string): number {
  const map: Record<string, number> = {
    '1m': 60000,
    '5m': 300000,
    '15m': 900000,
    '1h': 3600000,
    '60': 3600000,
    '4h': 14400000,
    '1D': 86400000,
    '1d': 86400000,
  }
  return map[interval] || 60000
}

export function formatCountdown(seconds: number): string {
  if (seconds <= 0) return '00:00'
  const h = Math.floor(seconds / 3600)
  const m = Math.floor((seconds % 3600) / 60)
  const s = Math.floor(seconds % 60)
  if (h > 0) {
    return `${h.toString().padStart(2, '0')}:${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`
  }
  return `${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`
}
