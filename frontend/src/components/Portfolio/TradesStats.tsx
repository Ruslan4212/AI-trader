import { useEffect, useState } from 'react'
import { api } from '../../services/api'
import type { TradesStats as TradesStatsType } from '../../types'

export function TradesStatsPanel() {
  const [stats, setStats] = useState<TradesStatsType | null>(null)
  const [tab, setTab] = useState<'symbols' | 'open' | 'trades'>('symbols')

  useEffect(() => {
    const fetch = () => api.getTradesStats().then(setStats).catch(() => {})
    fetch()
    const interval = setInterval(fetch, 15000)
    return () => clearInterval(interval)
  }, [])

  if (!stats) {
    return (
      <div className="panel">
        <div className="panel-header">Trades Statistics</div>
        <div style={{ padding: 12, color: 'var(--text-muted)', fontSize: 11 }}>Loading...</div>
      </div>
    )
  }

  const tabs = ['symbols', 'open', 'trades'] as const
  const tabLabels = { symbols: 'By Symbol', open: 'Open', trades: 'Trades' }

  return (
    <div className="panel">
      <div className="panel-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <span>Trades Statistics</span>
        <span style={{ fontSize: 10, fontWeight: 400, color: 'var(--text-muted)' }}>
          Net: <span style={{ color: stats.summary.netPnl >= 0 ? 'var(--accent-green)' : 'var(--accent-red)' }}>
            {stats.summary.netPnl >= 0 ? '+' : ''}${stats.summary.netPnl.toFixed(2)}
          </span>
          &nbsp;| WR: {stats.summary.winRatePct}%
        </span>
      </div>
      <div style={{ display: 'flex', gap: 4, padding: '4px 8px', borderBottom: '1px solid var(--border-color)' }}>
        {tabs.map(t => (
          <button key={t} onClick={() => setTab(t)}
            style={{
              flex: 1, padding: '4px 8px', fontSize: 10, cursor: 'pointer',
              background: tab === t ? 'var(--accent)' : 'transparent',
              color: tab === t ? '#fff' : 'var(--text-muted)',
              border: '1px solid var(--border-color)', borderRadius: 4,
            }}>
            {tabLabels[t]}
          </button>
        ))}
      </div>

      {tab === 'symbols' && <PerSymbolView symbols={stats.perSymbol} />}
      {tab === 'open' && <OpenPositionsView positions={stats.openPositions} />}
      {tab === 'trades' && <ClosedTradesView trades={stats.closedTrades} />}
    </div>
  )
}

function PnlBar({ pnl, maxAbs }: { pnl: number; maxAbs: number }) {
  const pct = maxAbs > 0 ? Math.abs(pnl) / maxAbs : 0
  const w = Math.max(pct * 100, 2)
  const isGreen = pnl >= 0
  return (
    <div style={{ position: 'relative', height: 14, background: 'var(--border-color)', borderRadius: 3, overflow: 'hidden', flex: 1 }}>
      <div style={{
        position: 'absolute', top: 0,
        [isGreen ? 'left' : 'right']: '50%',
        width: `${Math.min(w, 50)}%`,
        height: '100%',
        background: isGreen ? 'var(--accent-green)' : 'var(--accent-red)',
        opacity: 0.6,
        borderRadius: 3,
      }} />
      <div style={{
        position: 'absolute', top: 0, left: 0, right: 0, bottom: 0,
        display: 'flex', alignItems: 'center', justifyContent: 'center',
        fontSize: 9, fontWeight: 600,
      }}>
        {pnl >= 0 ? '+' : ''}${pnl.toFixed(2)}
      </div>
    </div>
  )
}

function PerSymbolView({ symbols }: { symbols: TradesStatsType['perSymbol'] }) {
  if (!symbols.length) return <div style={{ padding: 12, fontSize: 11, color: 'var(--text-muted)' }}>No trades yet</div>
  const maxAbs = Math.max(...symbols.map(s => Math.abs(s.totalPnl)), 1)
  return (
    <div style={{ padding: '4px 8px' }}>
      {symbols.map(s => (
        <div key={s.symbol} style={{ display: 'flex', alignItems: 'center', gap: 6, padding: '3px 0', borderBottom: '1px solid var(--border-color)', fontSize: 10 }}>
          <span style={{ width: 72, fontWeight: 600, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{s.symbol}</span>
          <span style={{ width: 28, textAlign: 'right', fontFamily: 'var(--font-mono)' }}>{s.trades}</span>
          <span style={{ width: 32, textAlign: 'right', fontFamily: 'var(--font-mono)', color: s.winRatePct >= 50 ? 'var(--accent-green)' : 'var(--accent-red)' }}>{s.winRatePct}%</span>
          <PnlBar pnl={s.totalPnl} maxAbs={maxAbs} />
        </div>
      ))}
    </div>
  )
}

function OpenPositionsView({ positions }: { positions: TradesStatsType['openPositions'] }) {
  if (!positions.length) return <div style={{ padding: 12, fontSize: 11, color: 'var(--text-muted)' }}>No open positions</div>
  return (
    <div style={{ padding: '4px 8px' }}>
      {positions.map(p => (
        <div key={p.symbol} style={{ padding: '4px 0', borderBottom: '1px solid var(--border-color)', fontSize: 10 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <span style={{ fontWeight: 600 }}>{p.symbol}</span>
            <span style={{ fontSize: 9, color: 'var(--text-muted)' }}>{p.direction} ×{p.quantity.toFixed(4)}</span>
          </div>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 9, color: 'var(--text-muted)' }}>
            <span>Entry: ${p.avgEntry.toFixed(2)}</span>
            <span>Now: ${p.currentPrice.toFixed(2)}</span>
            <span style={{ color: p.pnl >= 0 ? 'var(--accent-green)' : 'var(--accent-red)', fontWeight: 600, fontFamily: 'var(--font-mono)' }}>
              {p.pnl >= 0 ? '+' : ''}${p.pnl.toFixed(2)} ({p.returnPct >= 0 ? '+' : ''}{p.returnPct.toFixed(2)}%)
            </span>
          </div>
        </div>
      ))}
    </div>
  )
}

function ClosedTradesView({ trades }: { trades: TradesStatsType['closedTrades'] }) {
  if (!trades.length) return <div style={{ padding: 12, fontSize: 11, color: 'var(--text-muted)' }}>No closed trades</div>
  return (
    <div style={{ maxHeight: 320, overflowY: 'auto', fontSize: 10 }}>
      {trades.map((t, i) => (
        <div key={i} style={{
          display: 'flex', justifyContent: 'space-between', alignItems: 'center',
          padding: '3px 8px', borderBottom: '1px solid var(--border-color)',
        }}>
          <span style={{ fontWeight: 600, width: 60 }}>{t.symbol}</span>
          <span style={{ fontSize: 9, color: 'var(--text-muted)', width: 30 }}>{t.side}</span>
          <span style={{ fontSize: 9, color: 'var(--text-muted)', width: 80 }}>{t.openedAt}</span>
          <span style={{ fontSize: 9, color: 'var(--text-muted)', width: 45 }}>{t.closedReason}</span>
          <span style={{
            fontFamily: 'var(--font-mono)', fontWeight: 600,
            color: t.pnl >= 0 ? 'var(--accent-green)' : 'var(--accent-red)',
          }}>
            {t.pnl >= 0 ? '+' : ''}{t.pnl.toFixed(2)}
          </span>
        </div>
      ))}
    </div>
  )
}
