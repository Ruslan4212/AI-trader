import { useEffect, useState, useRef, useCallback } from 'react'
import { api } from '../../services/api'
import { useStore } from '../../store/useStore'
import { CanvasChart } from './CanvasChart'
import { formatCountdown } from './chartUtils'
import type { OHLCV } from '../../types'

interface ChartContainerProps {
  symbol: string
}

const TIMEFRAMES = [
  { label: '1m', value: '1m' },
  { label: '5m', value: '5m' },
  { label: '15m', value: '15m' },
  { label: '1h', value: '60' },
  { label: '4h', value: '4h' },
  { label: '1D', value: '1D' },
]

const BINANCE_INTERVALS: Record<string, string> = {
  '1m': '1m',
  '5m': '5m',
  '15m': '15m',
  '60': '1h',
  '4h': '4h',
  '1D': '1d',
}

const INTERVAL_MS: Record<string, number> = {
  '1m': 60000,
  '5m': 300000,
  '15m': 900000,
  '60': 3600000,
  '4h': 14400000,
  '1D': 86400000,
}

export function ChartContainer({ symbol }: ChartContainerProps) {
  const [interval, setInterval] = useState('1m')
  const [data, setData] = useState<OHLCV[]>([])
  const [timeRemaining, setTimeRemaining] = useState(0)
  const [connected, setConnected] = useState(false)
  const dataRef = useRef<OHLCV[]>([])
  const wsRef = useRef<WebSocket | null>(null)
  const reconnectTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const mountedRef = useRef(true)
  const wsIdRef = useRef(0)

  // Keep ref in sync
  useEffect(() => {
    dataRef.current = data
  }, [data])

  useEffect(() => {
    mountedRef.current = true
    return () => { mountedRef.current = false }
  }, [])

  // Countdown timer
  useEffect(() => {
    const intervalMs = INTERVAL_MS[interval] || 60000
    const timerId = window.setInterval(() => {
      if (data.length > 0) {
        const lastCandle = data[data.length - 1]
        const lastTime = new Date(lastCandle.time + 'Z').getTime()
        const nextClose = lastTime + intervalMs
        const remaining = Math.max(0, (nextClose - Date.now()) / 1000)
        setTimeRemaining(remaining)
      }
    }, 1000)
    return () => clearInterval(timerId)
  }, [data, interval])

  // Fetch initial data
  useEffect(() => {
    let cancelled = false
    const binanceSymbol = symbol.replace('/', '')
    const binanceInterval = BINANCE_INTERVALS[interval] || '1m'

    async function fetchData() {
      try {
        const url = `https://api.binance.com/api/v3/klines?symbol=${binanceSymbol}&interval=${binanceInterval}&limit=300`
        const res = await fetch(url)
        if (!res.ok) throw new Error(`Binance API: ${res.status}`)
        const raw = await res.json()
        const candles: OHLCV[] = raw.map((k: any) => ({
          time: new Date(k[0]).toISOString().slice(0, -5),
          open: parseFloat(k[1]),
          high: parseFloat(k[2]),
          low: parseFloat(k[3]),
          close: parseFloat(k[4]),
          volume: parseFloat(k[5]),
        }))
        if (!cancelled) {
          setData(candles)
          dataRef.current = candles
        }
      } catch {
        if (!cancelled) {
          const mock: OHLCV[] = []
          const basePrice = symbol === 'BTCUSDT' ? 67000 : symbol === 'ETHUSDT' ? 3500 : 100
          let price = basePrice
          const now = Date.now()
          const intervalMs = INTERVAL_MS[interval] || 60000
          for (let i = 60; i >= 0; i--) {
            const t = now - i * intervalMs
            const volatility = basePrice * 0.02
            const change = (Math.random() - 0.48) * volatility
            price = Math.max(price + change, basePrice * 0.5)
            const open = price
            const close = price + (Math.random() - 0.5) * volatility * 0.5
            const high = Math.max(open, close) + Math.random() * volatility * 0.3
            const low = Math.min(open, close) - Math.random() * volatility * 0.3
            mock.push({
              time: new Date(t).toISOString().slice(0, -5),
              open, high, low, close,
              volume: Math.floor(Math.random() * 5000000 + 100000),
            })
            price = close
          }
          setData(mock)
          dataRef.current = mock
        }
      }
    }
    fetchData()
    return () => { cancelled = true }
  }, [symbol, interval])

  // WebSocket connection with race condition fix
  const connectWebSocket = useCallback((id: number) => {
    const binanceSymbol = symbol.replace('/', '').toLowerCase()
    const binanceInterval = BINANCE_INTERVALS[interval] || '1m'
    const stream = `${binanceSymbol}@kline_${binanceInterval}`
    const url = `wss://stream.binance.com:9443/ws/${stream}`

    const ws = new WebSocket(url)

    ws.onopen = () => {
      if (!mountedRef.current || wsIdRef.current !== id) {
        ws.close()
        return
      }
      wsRef.current = ws
      setConnected(true)
    }

    ws.onmessage = (event) => {
      if (!mountedRef.current || wsIdRef.current !== id) return
      try {
        const msg = JSON.parse(event.data)
        if (msg.e === 'kline') {
          const k = msg.k
          const candle = {
            time: new Date(k.t).toISOString().slice(0, -5),
            open: parseFloat(k.o),
            high: parseFloat(k.h),
            low: parseFloat(k.l),
            close: parseFloat(k.c),
            volume: parseFloat(k.v),
          }
          const candleTime = k.t

          setData((prev) => {
            if (prev.length === 0) return [candle]
            const newData = [...prev]
            const lastCandle = newData[newData.length - 1]
            const lastTime = new Date(lastCandle.time + 'Z').getTime()

            if (candleTime === lastTime) {
              newData[newData.length - 1] = candle
            } else if (candleTime > lastTime) {
              newData.push(candle)
              if (newData.length > 300) newData.shift()
            }
            return newData
          })
        }
      } catch { /* ignore */ }
    }

    ws.onclose = () => {
      if (wsRef.current === ws) {
        setConnected(false)
        wsRef.current = null
      }
      if (mountedRef.current && wsIdRef.current === id) {
        reconnectTimerRef.current = setTimeout(() => {
          connectWebSocket(wsIdRef.current)
        }, 5000)
      }
    }

    ws.onerror = () => {
      if (wsRef.current === ws) {
        wsRef.current = null
      }
      ws.close()
    }
  }, [symbol, interval])

  useEffect(() => {
    const id = ++wsIdRef.current
    connectWebSocket(id)
    return () => {
      if (reconnectTimerRef.current) {
        clearTimeout(reconnectTimerRef.current)
        reconnectTimerRef.current = null
      }
      wsIdRef.current = -1
      if (wsRef.current) {
        wsRef.current.onclose = null
        wsRef.current.onerror = null
        wsRef.current.close()
        wsRef.current = null
      }
    }
  }, [connectWebSocket])

  return (
    <div style={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
      <div style={{
        display: 'flex', alignItems: 'center', gap: 4,
        padding: '4px 8px', background: 'var(--bg-secondary)',
        borderBottom: '1px solid var(--border-color)',
      }}>
        <span style={{ fontSize: 14, fontWeight: 700 }}>{symbol}</span>
        <div style={{ marginLeft: 16, display: 'flex', gap: 2 }}>
          {TIMEFRAMES.map((tf) => (
            <button
              key={tf.value}
              onClick={() => setInterval(tf.value)}
              style={{
                padding: '2px 8px', fontSize: 11,
                background: interval === tf.value ? 'var(--accent-blue)' : 'var(--bg-tertiary)',
                color: interval === tf.value ? '#fff' : 'var(--text-secondary)',
                border: '1px solid var(--border-color)', borderRadius: 4, cursor: 'pointer',
              }}
            >
              {tf.label}
            </button>
          ))}
        </div>
        <div style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: 6 }}>
          <span style={{
            width: 8, height: 8,
            borderRadius: '50%',
            background: connected ? '#00c853' : '#ff1744',
            animation: 'pulse 2s infinite',
          }} />
          <span style={{ fontSize: 10, color: connected ? 'var(--accent-green)' : 'var(--accent-red)' }}>
            {connected ? 'LIVE' : 'DISCONNECTED'}
          </span>
          <span style={{ fontSize: 11, color: 'var(--text-muted)', fontFamily: 'monospace', marginLeft: 4 }}>
            {formatCountdown(timeRemaining)}
          </span>
        </div>
      </div>
      <CanvasChart data={data} interval={interval} />
      <style>{`
        @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.3; } }
      `}</style>
    </div>
  )
}
