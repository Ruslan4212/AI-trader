import { useEffect, useState } from 'react'
import { useStore } from '../../store/useStore'
import { api } from '../../services/api'

export function AIPanel() {
  const { selectedSymbol, strategySignals, wsConnected } = useStore()
  const signal = strategySignals[selectedSymbol]
  const [mlStatus, setMlStatus] = useState<any>(null)
  const [bestSignal, setBestSignal] = useState<any>(null)

  useEffect(() => {
    const fetch = () => {
      api.getMLStatus().then(setMlStatus).catch(() => {})
      api.getMLBestSignal().then(setBestSignal).catch(() => {})
    }
    fetch()
    const interval = setInterval(fetch, 30000)
    return () => clearInterval(interval)
  }, [])

  if (!wsConnected) {
    return (
      <div className="panel">
        <div className="panel-header">AI Strategy: Pure ML</div>
        <div className="panel-body" style={{ textAlign: 'center', padding: '20px 0' }}>
          <div className="status-offline-icon">◉</div>
          <div className="text-muted" style={{ marginTop: 8 }}>Connecting to server...</div>
        </div>
      </div>
    )
  }

  if (!mlStatus?.trained) {
    return (
      <div className="panel">
        <div className="panel-header">AI Strategy: Pure ML</div>
        <div className="panel-body" style={{ textAlign: 'center', padding: '20px 0' }}>
          <div className="spinner" />
          <div className="text-muted" style={{ marginTop: 12, fontWeight: 600 }}>
            Initializing ML model...
          </div>
          <div className="text-sm text-muted" style={{ marginTop: 4 }}>
            Loading LightGBM (next-day direction, 20 pairs)
          </div>
        </div>
      </div>
    )
  }

  const currentSignal = bestSignal
  const isHold = !currentSignal || currentSignal.signal === 'WAIT' || currentSignal.signal === 'HOLD'

  return (
    <div className="panel">
      <div className="panel-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <span>Pure ML</span>
        {!isHold && (
          <span className={`signal-badge ${currentSignal.direction === 'LONG' ? 'signal-buy' : 'signal-sell'}`}>
            {currentSignal.direction === 'LONG' ? 'BUY' : 'SELL'}
          </span>
        )}
      </div>

      <div className="panel-body">
        {isHold ? (
          <div style={{ textAlign: 'center', padding: '12px 0' }}>
            <div className="pulse-ring">
              <div className="pulse-dot-inner" />
            </div>
            <div style={{ marginTop: 12, fontWeight: 600, color: 'var(--accent-yellow)' }}>
              WAITING
            </div>
            <div className="text-sm text-muted" style={{ marginTop: 4 }}>
              No high-confidence signal available
            </div>
          </div>
        ) : (
          <>
            <div style={{ textAlign: 'center', padding: '8px 0 12px' }}>
              <div style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 2 }}>
                {currentSignal.symbol}
              </div>
              <div style={{
                fontSize: 28, fontWeight: 800,
                color: currentSignal.direction === 'LONG' ? 'var(--accent-green)' : 'var(--accent-red)',
                letterSpacing: 2,
              }}>
                {currentSignal.direction === 'LONG' ? '▲' : '▼'} {currentSignal.direction}
              </div>
              <div style={{ marginTop: 8 }}>
                <div className="confidence-bar">
                  <div className="confidence-fill" style={{
                    width: `${currentSignal.confidence}%`,
                    background: currentSignal.direction === 'LONG' ? 'var(--accent-green)' : 'var(--accent-red)',
                  }} />
                </div>
                <div style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 4 }}>
                  Confidence: {currentSignal.confidence}%
                </div>
              </div>
            </div>

            <div style={{ marginTop: 8 }}>
              <div className="metric-row">
                <span className="metric-label">Entry</span>
                <span className="metric-value">
                  ${currentSignal.entry_price?.toFixed(currentSignal.entry_price < 1 ? 4 : 2)}
                </span>
              </div>
              <div className="metric-row">
                <span className="metric-label">Holding Period</span>
                <span className="metric-value">1 day</span>
              </div>
              <div className="metric-row">
                <span className="metric-label">Model</span>
                <span className="metric-value">{currentSignal.model || 'pure_ml_v1'}</span>
              </div>
            </div>
          </>
        )}

        <div style={{ marginTop: 8, borderTop: '1px solid var(--border-color)', paddingTop: 8 }}>
          <div style={{ fontSize: 10, color: 'var(--text-muted)' }}>
            Model: LightGBM | Pairs: {mlStatus?.symbols ?? 20} | Retrain: daily
          </div>
          <div style={{ fontSize: 10, color: 'var(--text-muted)', marginTop: 2 }}>
            Signals: {mlStatus?.symbols_with_signals ?? 0}/{mlStatus?.symbols ?? 20}
          </div>
        </div>
      </div>
    </div>
  )
}
