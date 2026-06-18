import { useEffect } from 'react'
import { useStore } from '../../store/useStore'
import { api } from '../../services/api'

export function PortfolioPanel() {
  const { portfolio, portfolioMetrics, setPortfolioMetrics } = useStore()

  useEffect(() => {
    api.getPortfolioMetrics().then(setPortfolioMetrics).catch(() => {})
  }, [])

  const totalEquity = portfolio?.totalEquity ?? 0
  const initialCapital = portfolio?.initialCapital ?? 0
  const cashBalance = portfolio?.cashBalance ?? 0
  const openPnl = portfolio?.openPnl ?? 0

  const totalReturnPct = portfolioMetrics?.totalReturnPct ?? 0
  const cagrPct = portfolioMetrics?.cagrPct ?? 0
  const sharpeRatio = portfolioMetrics?.sharpeRatio ?? 0
  const sortinoRatio = portfolioMetrics?.sortinoRatio ?? 0
  const maxDrawdownPct = portfolioMetrics?.maxDrawdownPct ?? 0
  const winRatePct = portfolioMetrics?.winRatePct ?? 0
  const profitFactor = portfolioMetrics?.profitFactor ?? 0
  const totalTrades = portfolioMetrics?.totalTrades ?? 0

  const returnColor = totalReturnPct >= 0 ? 'text-green' : 'text-red'

  return (
    <div className="panel">
      <div className="panel-header">Portfolio</div>

      <div style={{ textAlign: 'center', padding: '8px 0' }}>
        <div style={{ fontSize: 10, color: 'var(--text-muted)' }}>Total Equity</div>
        <div style={{ fontSize: 22, fontWeight: 700 }}>{totalEquity.toFixed(2)} ₽</div>
        <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
          Initial: {initialCapital.toFixed(0)} ₽
        </div>
      </div>

      <div style={{ display: 'flex', justifyContent: 'space-around', padding: '8px 0', borderTop: '1px solid var(--border-color)' }}>
        <div style={{ textAlign: 'center' }}>
          <div style={{ fontSize: 10, color: 'var(--text-muted)' }}>Cash</div>
          <div style={{ fontSize: 13, fontWeight: 600, fontFamily: 'var(--font-mono)' }}>
            {cashBalance.toFixed(2)}
          </div>
        </div>
        <div style={{ textAlign: 'center' }}>
          <div style={{ fontSize: 10, color: 'var(--text-muted)' }}>Open P&L</div>
          <div style={{ fontSize: 13, fontWeight: 600, fontFamily: 'var(--font-mono)', color: openPnl >= 0 ? 'var(--accent-green)' : 'var(--accent-red)' }}>
            {openPnl >= 0 ? '+' : ''}{openPnl.toFixed(2)}
          </div>
        </div>
      </div>

      {portfolioMetrics && (
        <div style={{ padding: '8px 0', borderTop: '1px solid var(--border-color)' }}>
          <div style={{ fontSize: 10, color: 'var(--text-muted)', marginBottom: 6 }}>Performance Metrics</div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '4px 12px' }}>
            <Metric label="Total Return" value={`${totalReturnPct.toFixed(2)}%`} className={returnColor} />
            <Metric label="CAGR" value={`${cagrPct.toFixed(2)}%`} className={returnColor} />
            <Metric label="Sharpe" value={sharpeRatio.toFixed(2)} />
            <Metric label="Sortino" value={sortinoRatio.toFixed(2)} />
            <Metric label="Max DD" value={`${maxDrawdownPct.toFixed(2)}%`} className="text-red" />
            <Metric label="Win Rate" value={`${winRatePct.toFixed(1)}%`} className="text-green" />
            <Metric label="Profit Factor" value={profitFactor.toFixed(2)} />
            <Metric label="Trades" value={totalTrades.toString()} />
          </div>
        </div>
      )}

      <style>{`
        @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.5; } }
      `}</style>
    </div>
  )
}

function Metric({ label, value, className }: { label: string; value: string; className?: string }) {
  return (
    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, padding: '2px 0' }}>
      <span style={{ color: 'var(--text-muted)' }}>{label}</span>
      <span style={{ fontFamily: 'var(--font-mono)', fontWeight: 500 }} className={className}>
        {value}
      </span>
    </div>
  )
}
