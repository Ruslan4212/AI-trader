import { useStore } from '../../store/useStore'

interface HeaderProps {
  activeView: 'trading' | 'reports' | 'training'
  onViewChange: (view: 'trading' | 'reports' | 'training') => void
}

export function Header({ activeView, onViewChange }: HeaderProps) {
  const { wsConnected, strategyStatus, portfolio, quotes, selectedSymbol } = useStore()
  const quote = quotes?.[selectedSymbol]

  const lastUpdateStr = strategyStatus?.last_update
    ? new Date(strategyStatus.last_update).toLocaleTimeString('ru-RU')
    : '—'

  const signalCount = strategyStatus?.symbols_with_signals ?? 0

  return (
    <header className="header">
      <div className="header-left">
        <div className="logo">
          <span className="logo-icon">▣</span>
          <span className="logo-text">AI Quant Trader MOEX</span>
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
            title={wsConnected ? 'Connected' : 'Disconnected'}
          />
          <span className="status-label">
            {wsConnected ? 'Live' : 'Offline'}
          </span>
        </div>

        <div className="strategy-status-badge">
          <span className="strategy-name">EMA50</span>
          <span className={`strategy-state ${signalCount > 0 ? 'active' : 'idle'}`}>
            {signalCount > 0 ? (
              <>
                <span className="pulse-dot" />
                {' '}Analyzing ({signalCount}{' '}signals)
              </>
            ) : (
              'Waiting for data...'
            )}
          </span>
        </div>

        {quote && (
          <div className="header-quote">
            <span className="header-symbol">{selectedSymbol}</span>
            <span className="header-price">{quote.last.toFixed(2)}</span>
            <span
              className="header-change"
              style={{ color: quote.change >= 0 ? 'var(--accent-green)' : 'var(--accent-red)' }}
            >
              {quote.change >= 0 ? '+' : ''}{quote.change.toFixed(2)}%
            </span>
          </div>
        )}
      </div>

      <div className="header-right">
        <div className="header-equity">
          <span className="equity-label">Equity</span>
          <span className="equity-value">
            {portfolio.totalEquity.toLocaleString('ru-RU', { minimumFractionDigits: 2 })} ₽
          </span>
        </div>
        <div className="last-update">
          <span className="update-label">Updated</span>
          <span className="update-time">{lastUpdateStr}</span>
        </div>
      </div>
    </header>
  )
}
