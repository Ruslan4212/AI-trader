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
        <div className="panel-header">AI Strategy: Universal Soldier</div>
        <div className="panel-body" style={{ textAlign: 'center', padding: '20px 0' }}>
          <div className="status-offline-icon">◉</div>
          <div className="text-muted" style={{ marginTop: 8 }}>Connecting to server...</div>
        </div>
      </div>
    )
  }

  if (!mlStatus?.model_loaded) {
    return (
      <div className="panel">
        <div className="panel-header">AI Strategy: Universal Soldier</div>
        <div className="panel-body" style={{ textAlign: 'center', padding: '20px 0' }}>
          <div className="spinner" />
          <div className="text-muted" style={{ marginTop: 12, fontWeight: 600 }}>
            Initializing ML model...
          </div>
          <div className="text-sm text-muted" style={{ marginTop: 4 }}>
            Loading LogisticRegression (30 features, 17 pairs)
          </div>
        </div>
      </div>
    )
  }

  const currentSignal = signal && signal.signal !== 'WAIT' ? signal : bestSignal
  const isHold = !currentSignal || currentSignal.signal === 'WAIT' || currentSignal.signal === 'HOLD'

  return (
    <div className="panel">
      <div className="panel-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <span>Universal Soldier</span>
        {!isHold && (
          <span className={`signal-badge ${currentSignal.signal === 'BUY' ? 'signal-buy' : 'signal-sell'}`}>
            {currentSignal.signal}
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
              {currentSignal?.reason || 'Analyzing market data...'}
            </div>
            {currentSignal?.symbol && (
              <div className="text-sm text-muted" style={{ marginTop: 2 }}>
                Best candidate: {currentSignal.symbol}
              </div>
            )}
          </div>
        ) : (
          <>
            <div style={{ textAlign: 'center', padding: '8px 0 12px' }}>
              <div style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 2 }}>
                {currentSignal.symbol}
              </div>
              <div style={{
                fontSize: 28, fontWeight: 800,
                color: currentSignal.signal === 'BUY' ? 'var(--accent-green)' : 'var(--accent-red)',
                letterSpacing: 2,
              }}>
                {currentSignal.signal === 'BUY' ? '▲' : '▼'} {currentSignal.signal}
              </div>
              <div style={{ marginTop: 8 }}>
                <div className="confidence-bar">
                  <div className="confidence-fill" style={{
                    width: `${(currentSignal.confidence * 100).toFixed(0)}%`,
                    background: currentSignal.signal === 'BUY' ? 'var(--accent-green)' : 'var(--accent-red)',
                  }} />
                </div>
                <div style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 4 }}>
                  Confidence: {(currentSignal.confidence * 100).toFixed(1)}%
                </div>
              </div>
            </div>

            <div className="levels-grid">
              <div className="level-item">
                <span className="level-label">Entry</span>
                <span className="level-value">
                  ${currentSignal.price?.toFixed(currentSignal.price < 1 ? 4 : 2)}
                </span>
              </div>
              <div className="level-item">
                <span className="level-label">SL</span>
                <span className="level-value" style={{ color: 'var(--accent-red)' }}>
                  {currentSignal.stop_loss
                    ? '$' + currentSignal.stop_loss.toFixed(currentSignal.stop_loss < 1 ? 4 : 2)
                    : 'adaptive'}
                </span>
              </div>
              <div className="level-item">
                <span className="level-label">TP</span>
                <span className="level-value" style={{ color: 'var(--accent-green)' }}>
                  {currentSignal.take_profit
                    ? '$' + currentSignal.take_profit.toFixed(currentSignal.take_profit < 1 ? 4 : 2)
                    : 'cascading'}
                </span>
              </div>
            </div>

            <div style={{ marginTop: 8 }}>
              <div style={{ fontSize: 10, color: 'var(--text-muted)', marginBottom: 4 }}>REASON</div>
              <div style={{ fontSize: 11, color: 'var(--text-secondary)', padding: '6px 8px', background: 'var(--bg-tertiary)', borderRadius: 4, lineHeight: 1.4 }}>
                {currentSignal.reason}
              </div>
            </div>

            <div style={{ marginTop: 8 }}>
              <div className="metric-row">
                <span className="metric-label">Market Regime</span>
                <span className="metric-value">
                  {currentSignal.market_regime || currentSignal.marketRegime || 'unknown'}
                </span>
              </div>
              <div className="metric-row">
                <span className="metric-label">Risk Level</span>
                <span className={`metric-value ${
                  currentSignal.risk === 'Low' ? 'text-green'
                  : currentSignal.risk === 'High' ? 'text-red'
                  : 'text-yellow'
                }`}>
                  {currentSignal.risk}
                </span>
              </div>
              {currentSignal.position_size_pct != null && (
                <div className="metric-row">
                  <span className="metric-label">Position Size</span>
                  <span className="metric-value">{(currentSignal.position_size_pct * 100).toFixed(1)}%</span>
                </div>
              )}
            </div>
          </>
        )}

        <div style={{ marginTop: 8, borderTop: '1px solid var(--border-color)', paddingTop: 8 }}>
          <div style={{ fontSize: 10, color: 'var(--text-muted)' }}>
            Model: LogisticRegression | Pairs: {mlStatus?.pairs_count ?? 17} | Features: {mlStatus?.features_count ?? 30}
          </div>
          <div style={{ fontSize: 10, color: 'var(--text-muted)', marginTop: 2 }}>
            Signals track: {mlStatus?.symbols_tracked ?? 0} symbols
          </div>
        </div>
      </div>
    </div>
  )
}
