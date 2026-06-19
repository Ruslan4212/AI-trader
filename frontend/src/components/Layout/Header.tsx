import { useEffect, useState } from 'react'
import { useStore } from '../../store/useStore'
import { api } from '../../services/api'

interface HeaderProps {
  activeView: 'trading' | 'reports' | 'training'
  onViewChange: (view: 'trading' | 'reports' | 'training') => void
}

export function Header({ activeView, onViewChange }: HeaderProps) {
  const { wsConnected, portfolio, quotes, selectedSymbol, setPortfolio } = useStore()
  const [mlStatus, setMlStatus] = useState<any>(null)
  const quote = quotes?.[selectedSymbol]

  useEffect(() => {
    api.getMLStatus().then(setMlStatus).catch(() => {})
    api.getPortfolio().then(setPortfolio).catch(() => {})
    const mlInterval = setInterval(() => {
      api.getMLStatus().then(setMlStatus).catch(() => {})
    }, 30000)
    const portfolioInterval = setInterval(() => {
      api.getPortfolio().then(setPortfolio).catch(() => {})
    }, 15000)
    return () => { clearInterval(mlInterval); clearInterval(portfolioInterval) }
  }, [setPortfolio])

  const tracked = mlStatus?.symbols_tracked ?? 0
  const positionsCount = portfolio?.positions?.length || 0
  
  const pnl = portfolio.totalEquity - portfolio.initialCapital
  const pnlPct = portfolio.initialCapital > 0 ? (pnl / portfolio.initialCapital) * 100 : 0

  return (
    <header className="header">
      <div className="header-left">
        <div className="logo">
          <span className="logo-icon">◈</span>
          <span className="logo-text">AI Quant Trader</span>
        </div>

        <nav className="nav-tabs">
          <button
            className={`nav-tab ${activeView === 'trading' ? 'active' : ''}`}
            onClick={() => onViewChange('trading')}
          >
            Trading
          </button>
          <button
            className={`nav-tab ${activeView === 'reports' ? 'active' : ''}`}
            onClick={() => onViewChange('reports')}
          >
            Reports
          </button>
          <button
            className={`nav-tab ${activeView === 'training' ? 'active' : ''}`}
            onClick={() => onViewChange('training')}
          >
            AI Training
          </button>
        </nav>
      </div>

      <div className="header-center">
        <div className="connection-status">
          <span
            className={`status-dot ${wsConnected ? 'connected' : 'disconnected'}`}
          />
          <span className="status-label">
            {wsConnected ? 'Live' : 'Offline'}
          </span>
        </div>

        <div className="strategy-status-badge">
          <span className="strategy-name">LR</span>
          <span className={`strategy-state ${tracked > 0 ? 'active' : 'idle'}`}>
            {tracked > 0 ? (
              <><span className="pulse-dot" /> {tracked} symbols</>
            ) : (
              'Collecting data...'
            )}
          </span>
        </div>

        {quote && (
          <div className="header-quote">
            <span className="header-symbol">{selectedSymbol}</span>
            <span className="header-price">${quote.last.toFixed(quote.last < 1 ? 4 : 2)}</span>
            <span className="header-change" style={{
              color: quote.change >= 0 ? 'var(--accent-green)' : 'var(--accent-red)',
            }}>
              {quote.change >= 0 ? '+' : ''}{quote.change.toFixed(2)}%
            </span>
          </div>
        )}
      </div>

      <div className="header-right">
        <div className="header-equity">
          <span className="equity-label">Equity</span>
          <span className="equity-value" style={{ color: pnl >= 0 ? 'var(--accent-green)' : 'var(--accent-red)' }}>
            ${portfolio.totalEquity.toLocaleString('en-US', { minimumFractionDigits: 2 })}
          </span>
          <span style={{ fontSize: 10, marginLeft: 4, color: pnl >= 0 ? 'var(--accent-green)' : 'var(--accent-red)' }}>
            {pnl >= 0 ? '+' : ''}{pnlPct.toFixed(2)}%
          </span>
          {positionsCount > 0 && (
            <span style={{ fontSize: 10, marginLeft: 4, padding: '0 4px', background: 'var(--accent-blue)', borderRadius: 3, color: '#fff' }}>
              {positionsCount}
            </span>
          )}
        </div>
        <div className="last-update">
          <span className="update-label">Strategy</span>
          <span className="update-time">Universal Soldier</span>
        </div>
      </div>
    </header>
  )
}
