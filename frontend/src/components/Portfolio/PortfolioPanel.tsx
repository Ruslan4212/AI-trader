import { useEffect, useState } from 'react'
import { useStore } from '../../store/useStore'
import { api } from '../../services/api'

export function PortfolioPanel() {
  const { portfolio, setPortfolio, portfolioMetrics, setPortfolioMetrics } = useStore()
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    const fetchPortfolio = () => {
      api.getPortfolio().then(setPortfolio).catch(() => {})
    }
    const fetchMetrics = () => {
      api.getPortfolioMetrics().then(setPortfolioMetrics).catch(() => {})
    }
    fetchPortfolio()
    fetchMetrics()
    const interval = setInterval(() => {
      fetchPortfolio()
      fetchMetrics()
    }, 15000)
    return () => clearInterval(interval)
  }, [setPortfolio, setPortfolioMetrics])

  useEffect(() => {
    if (portfolioMetrics) setLoading(false)
  }, [portfolioMetrics])

  const positions = portfolio?.positions || []
  const totalEquity = portfolio?.totalEquity ?? 0
  const initialCapital = portfolio?.initialCapital ?? 0
  const cashBalance = portfolio?.cashBalance ?? 0
  const openPnl = portfolio?.openPnl ?? 0
  const totalReturn = totalEquity - initialCapital
  const totalReturnPct = initialCapital > 0 ? (totalReturn / initialCapital) * 100 : 0

  return (
    <div className="panel">
      <div className="panel-header">Portfolio</div>

      <div style={{ textAlign: 'center', padding: '8px 0' }}>
        <div style={{ fontSize: 10, color: 'var(--text-muted)' }}>Total Equity</div>
        <div style={{ fontSize: 22, fontWeight: 700 }}>
          ${totalEquity.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
        </div>
        <div style={{
          fontSize: 11,
          color: totalReturn >= 0 ? 'var(--accent-green)' : 'var(--accent-red)',
          fontFamily: 'var(--font-mono)',
        }}>
          {totalReturn >= 0 ? '+' : ''}{totalReturnPct.toFixed(2)}%
        </div>
      </div>

      <div style={{
        display: 'flex', justifyContent: 'space-around',
        padding: '8px 0', borderTop: '1px solid var(--border-color)',
      }}>
        <div style={{ textAlign: 'center' }}>
          <div style={{ fontSize: 10, color: 'var(--text-muted)' }}>Cash</div>
          <div style={{ fontSize: 13, fontWeight: 600, fontFamily: 'var(--font-mono)' }}>
            ${cashBalance.toFixed(2)}
          </div>
        </div>
        <div style={{ textAlign: 'center' }}>
          <div style={{ fontSize: 10, color: 'var(--text-muted)' }}>Open P&L</div>
          <div style={{
            fontSize: 13, fontWeight: 600, fontFamily: 'var(--font-mono)',
            color: openPnl >= 0 ? 'var(--accent-green)' : 'var(--accent-red)',
          }}>
            {openPnl >= 0 ? '+' : ''}{openPnl.toFixed(2)}
          </div>
        </div>
        <div style={{ textAlign: 'center' }}>
          <div style={{ fontSize: 10, color: 'var(--text-muted)' }}>Initial</div>
          <div style={{ fontSize: 13, fontWeight: 600, fontFamily: 'var(--font-mono)' }}>
            ${initialCapital.toLocaleString()}
          </div>
        </div>
      </div>

      {positions.length > 0 && (
        <div style={{ padding: '8px 0', borderTop: '1px solid var(--border-color)' }}>
          <div style={{ fontSize: 10, color: 'var(--text-muted)', marginBottom: 4 }}>Positions</div>
          {positions.map((pos) => (
            <div key={pos.symbol} style={{
              display: 'flex', justifyContent: 'space-between', alignItems: 'center',
              fontSize: 10, padding: '4px 0', borderBottom: '1px solid var(--border-color)',
            }}>
              <span style={{ fontWeight: 600 }}>{pos.symbol}</span>
              <span>×{pos.quantity.toFixed(4)}</span>
              <span style={{ fontFamily: 'var(--font-mono)' }}>${pos.currentPrice.toFixed(2)}</span>
              <span style={{ color: pos.pnl >= 0 ? 'var(--accent-green)' : 'var(--accent-red)', fontFamily: 'var(--font-mono)' }}>
                {pos.pnl >= 0 ? '+' : ''}${pos.pnl.toFixed(2)}
              </span>
            </div>
          ))}
        </div>
      )}

      {portfolioMetrics && (
        <div style={{ padding: '8px 0', borderTop: '1px solid var(--border-color)' }}>
          <div style={{ fontSize: 10, color: 'var(--text-muted)', marginBottom: 6 }}>Performance</div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '4px 12px' }}>
            <Metric label="Win Rate" value={`${(portfolioMetrics.winRatePct || 0).toFixed(1)}%`} className="text-green" />
            <Metric label="Profit Factor" value={(portfolioMetrics.profitFactor || 0).toFixed(2)} />
            <Metric label="Sharpe" value={(portfolioMetrics.sharpeRatio || 0).toFixed(2)} />
            <Metric label="Sortino" value={(portfolioMetrics.sortinoRatio || 0).toFixed(2)} />
            <Metric label="Max DD" value={`${(portfolioMetrics.maxDrawdownPct || 0).toFixed(2)}%`} className="text-red" />
            <Metric label="CAGR" value={`${(portfolioMetrics.cagrPct || 0).toFixed(2)}%`} />
            <Metric label="Total Trades" value={(portfolioMetrics.totalTrades || 0).toString()} />
            <Metric label="Total Return" value={`${(portfolioMetrics.totalReturnPct || 0).toFixed(2)}%`} className="text-green" />
          </div>
        </div>
      )}
      {loading && !portfolioMetrics && (
        <div style={{ textAlign: 'center', padding: 12, color: 'var(--text-muted)', fontSize: 11 }}>
          Loading metrics...
        </div>
      )}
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
