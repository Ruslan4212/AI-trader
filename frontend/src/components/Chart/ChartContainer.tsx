import { useEffect, useRef, useState } from 'react'
import { createChart, IChartApi, ISeriesApi } from 'lightweight-charts'
import { api } from '../../services/api'
import type { OHLCV } from '../../types'

interface ChartContainerProps {
  symbol: string
}

export function ChartContainer({ symbol }: ChartContainerProps) {
  const chartContainerRef = useRef<HTMLDivElement>(null)
  const chartRef = useRef<IChartApi | null>(null)
  const candleSeriesRef = useRef<ISeriesApi<'Candlestick'> | null>(null)
  const volumeSeriesRef = useRef<ISeriesApi<'Histogram'> | null>(null)
  const [interval, setInterval] = useState<'1D' | '60'>('1D')
  const [data, setData] = useState<OHLCV[]>([])

  useEffect(() => {
    async function fetchData() {
      try {
        const res = await api.getOHLCV(symbol, '2026-01-01', '2026-12-31', interval)
        const ohlcv = Array.isArray(res) ? res : (res as any).data || []
        setData(ohlcv)
      } catch {
        // Generate mock data
        const mock: OHLCV[] = []
        const basePrice = symbol === 'SBER' ? 300 : symbol === 'GAZP' ? 170 : symbol === 'LKOH' ? 7000 : 2500
        let price = basePrice
        const now = new Date('2026-06-01')
        for (let i = 60; i >= 0; i--) {
          const t = new Date(now)
          t.setDate(t.getDate() - i)
          const change = (Math.random() - 0.48) * basePrice * 0.02
          price += change
          mock.push({
            time: t.toISOString().split('T')[0],
            open: price - Math.random() * basePrice * 0.005,
            high: price + Math.random() * basePrice * 0.01,
            low: price - Math.random() * basePrice * 0.01,
            close: price,
            volume: Math.floor(Math.random() * 5000000 + 100000),
          })
        }
        setData(mock)
      }
    }
    fetchData()
  }, [symbol, interval])

  useEffect(() => {
    if (!chartContainerRef.current) return
    const container = chartContainerRef.current

    const chart = createChart(container, {
      layout: {
        background: { color: '#0a0e17' },
        textColor: '#5a6478',
      },
      grid: {
        vertLines: { color: '#1c2538' },
        horzLines: { color: '#1c2538' },
      },
      crosshair: { mode: 0 },
      timeScale: {
        borderColor: '#2a3550',
        timeVisible: true,
      },
      rightPriceScale: { borderColor: '#2a3550' },
      width: container.clientWidth || 600,
      height: container.clientHeight || 400,
    })

    const candleSeries = chart.addCandlestickSeries({
      upColor: '#00c853',
      downColor: '#ff1744',
      borderDownColor: '#ff1744',
      borderUpColor: '#00c853',
      wickDownColor: '#ff1744',
      wickUpColor: '#00c853',
    })

    const volumeSeries = chart.addHistogramSeries({
      color: '#2979ff33',
      priceFormat: { type: 'volume' },
      priceScaleId: 'volume',
    })

    chart.priceScale('volume').applyOptions({
      scaleMargins: { top: 0.85, bottom: 0 },
    })

    chartRef.current = chart
    candleSeriesRef.current = candleSeries
    volumeSeriesRef.current = volumeSeries

    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        chart.applyOptions({
          width: entry.contentRect.width,
          height: entry.contentRect.height,
        })
      }
    })
    observer.observe(container)

    return () => {
      observer.disconnect()
      chart.remove()
    }
  }, [])

  useEffect(() => {
    if (candleSeriesRef.current && data.length > 0) {
      const candleData = data.map((d) => ({
        time: typeof d.time === 'string' ? d.time.split('T')[0] : d.time,
        open: d.open,
        high: d.high,
        low: d.low,
        close: d.close,
      }))
      candleSeriesRef.current.setData(candleData as any)

      if (volumeSeriesRef.current) {
        const volumeData = data.map((d) => ({
          time: typeof d.time === 'string' ? d.time.split('T')[0] : d.time,
          value: d.volume,
          color: d.close >= d.open ? '#00c85344' : '#ff174444',
        }))
        volumeSeriesRef.current.setData(volumeData as any)
      }
    }
  }, [data])

  return (
    <div style={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: 4,
          padding: '4px 8px',
          background: 'var(--bg-secondary)',
          borderBottom: '1px solid var(--border-color)',
        }}
      >
        <span style={{ fontSize: 14, fontWeight: 700 }}>{symbol}</span>
        <div style={{ marginLeft: 16, display: 'flex', gap: 2 }}>
          {['1D', '60'].map((int) => (
            <button
              key={int}
              className={`btn ${interval === int ? 'active' : ''}`}
              onClick={() => setInterval(int as any)}
              style={{
                padding: '2px 8px',
                fontSize: 11,
                background: interval === int ? 'var(--accent-blue)' : 'var(--bg-tertiary)',
                color: interval === int ? '#fff' : 'var(--text-secondary)',
              }}
            >
              {int}
            </button>
          ))}
        </div>
      </div>
      <div ref={chartContainerRef} style={{ flex: 1 }} />
    </div>
  )
}
