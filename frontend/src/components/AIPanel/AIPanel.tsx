import { useEffect, useState } from 'react'
import { useStore } from '../../store/useStore'
import { api } from '../../services/api'

export function AIPanel() {
  const { selectedSymbol, strategySignals, strategyStatus, wsConnected } = useStore()
  const signal = strategySignals[selectedSymbol]

  const hasData = strategyStatus?.symbols_tracked && strategyStatus.symbols_tracked > 0
  const hasSignal = signal && signal.signal !== 'WAIT'
  const isAnalyzing = hasData && strategyStatus?.symbols_with_signals !== undefined

  if (!wsConnected) {
    return (
      <div className="panel">
        <div className="panel-header">Strategy: EMA50 Binary</div>
        <div className="panel-body" style={{ textAlign: 'center', padding: '20px 0' }}>
          <div className="status-offline-icon">◉</div>
          <div className="text-muted" style={{ marginTop: 8 }}>
            Connecting to server...
          </div>
          <div className="text-sm text-muted" style={{ marginTop: 4 }}>
            Waiting for WebSocket connection
          </div>
        </div>
      </div>
    )
  }

  if (!hasData) {
    return (
      <div className="panel">
        <div className="panel-header">Strategy: EMA50 Binary</div>
        <div className="panel-body" style={{ textAlign: 'center', padding: '20px 0' }}>
          <div className="spinner" />
          <div className="text-muted" style={{ marginTop: 12, fontWeight: 600 }}>
            Initializing strategy...
          </div>
          <div className="text-sm text-muted" style={{ marginTop: 4 }}>
            Collecting market data for EMA50 computation
          </div>
        </div>
      </div>
    )
  }

  if (!hasSignal) {
    return (
      <div className="panel">
        <div className="panel-header">Strategy: EMA50 Binary</div>
        <div className="panel-body">
          <div style={{ textAlign: 'center', padding: '12px 0' }}>
            <div className="pulse-ring">
              <div className="pulse-dot-inner" />
            </div>
            <div style={{ marginTop: 12, fontWeight: 600, color: 'var(--accent-yellow)' }}>
              Analyzing Market
            </div>
            <div className="text-sm text-muted" style={{ marginTop: 4 }}>
              {signal?.reason || 'Waiting for entry signal...'}
            </div>
          </div>

          {/* Strategy Parameters */}
          {signal?.strategy_params && (
            <div style={{ marginTop: 12, padding: '8px 10px', background: 'var(--bg-tertiary)', borderRadius: 6 }}>
              <div style={{ fontSize: 10, color: 'var(--text-muted)', marginBottom: 4 }}>STRATEGY PARAMS</div>
              <div className="param-grid">
                <div className="param-item">
                  <span className="param-label">EMA</span>
                  <span className="param-value">{signal.strategy_params.ema_span}</span>
                </div>
                <div className="param-item">
                  <span className="param-label">Buffer</span>
                  <span className="param-value">{((signal.strategy_params.long_buffer - 1) * 100).toFixed(0)}%</span>
                </div>
                <div className="param-item">
                  <span className="param-label">SL</span>
                  <span className="param-value">{(signal.strategy_params.stop_loss_pct * 100).toFixed(0)}%</span>
                </div>
                <div className="param-item">
                  <span className="param-label">TP</span>
                  <span className="param-value">{(signal.strategy_params.take_profit_pct * 100).toFixed(0)}%</span>
                </div>
              </div>
            </div>
          )}

          {/* Price vs EMA */}
          {signal && (
            <div style={{ marginTop: 8 }}>
              <div className="metric-row">
                <span className="metric-label">Price vs EMA50</span>
                <span className={`metric-value ${(signal.price_position_pct || 0) > 0 ? 'text-green' : 'text-red'}`}>
                  {(signal.price_position_pct || 0) > 0 ? '+' : ''}{signal.price_position_pct?.toFixed(2)}%
                </span>
              </div>
              {signal.ema50 && (
                <div className="metric-row">
                  <span className="metric-label">EMA50</span>
                  <span className="metric-value">{signal.ema50.toFixed(2)}</span>
                </div>
              )}
              <div className="metric-row">
                <span className="metric-label">Price</span>
                <span className="metric-value">{signal.price?.toFixed(2)}</span>
              </div>
            </div>
          )}
        </div>
      </div>
    )
  }

  // SIGNAL DETECTED STATE
  const signalColor =
    signal.signal === 'BUY'
      ? 'var(--accent-green)'
      : signal.signal === 'SELL'
      ? 'var(--accent-red)'
      : 'var(--accent-yellow)'

  return (
    <div className="panel">
      <div className="panel-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <span>Strategy: EMA50 Binary</span>
        <span className={`signal-badge ${signal.signal === 'BUY' ? 'signal-buy' : signal.signal === 'SELL' ? 'signal-sell' : 'signal-hold'}`}>
          {signal.signal}
        </span>
      </div>
      <div className="panel-body">
        {/* Signal Display */}
        <div style={{ textAlign: 'center', padding: '8px 0 12px' }}>
          <div style={{ fontSize: 28, fontWeight: 800, color: signalColor, letterSpacing: 2 }}>
            {signal.signal === 'BUY' ? '▲' : signal.signal === 'SELL' ? '▼' : '◆'} {signal.signal}
          </div>
          <div style={{ marginTop: 8 }}>
            <div className="confidence-bar">
              <div
                className="confidence-fill"
                style={{ width: `${signal.confidence}%`, background: signalColor }}
              />
            </div>
            <div style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 4 }}>
              Confidence: {signal.confidence.toFixed(1)}%
            </div>
          </div>
        </div>

        {/* Entry / SL / TP */}
        <div className="levels-grid">
          <div className="level-item">
            <span className="level-label">Entry</span>
            <span className="level-value">{signal.price?.toFixed(2)}</span>
          </div>
          <div className="level-item">
            <span className="level-label">SL</span>
            <span className="level-value" style={{ color: 'var(--accent-red)' }}>{signal.stop_loss?.toFixed(2)}</span>
          </div>
          <div className="level-item">
            <span className="level-label">TP</span>
            <span className="level-value" style={{ color: 'var(--accent-green)' }}>{signal.take_profit?.toFixed(2)}</span>
          </div>
        </div>

        {/* Reason */}
        <div style={{ marginTop: 8 }}>
          <div style={{ fontSize: 10, color: 'var(--text-muted)', marginBottom: 4 }}>REASON</div>
          <div style={{ fontSize: 11, color: 'var(--text-secondary)', padding: '6px 8px', background: 'var(--bg-tertiary)', borderRadius: 4, lineHeight: 1.4 }}>
            {signal.reason}
          </div>
        </div>

        {/* Market Context */}
        <div style={{ marginTop: 8 }}>
          <div className="metric-row">
            <span className="metric-label">Market Regime</span>
            <span className="metric-value">{signal.market_regime === 'trending_up' ? 'Trending Up ↑' : signal.market_regime === 'trending_down' ? 'Trending Down ↓' : signal.market_regime === 'ranging' ? 'Ranging ↔' : signal.market_regime}</span>
          </div>
          <div className="metric-row">
            <span className="metric-label">Risk Level</span>
            <span className={`metric-value ${signal.risk === 'Low' ? 'text-green' : signal.risk === 'High' ? 'text-red' : 'text-yellow'}`}>{signal.risk}</span>
          </div>
          {signal.ema50 && (
            <div className="metric-row">
              <span className="metric-label">EMA50</span>
              <span className="metric-value">{signal.ema50.toFixed(2)}</span>
            </div>
          )}
          <div className="metric-row">
            <span className="metric-label">Price vs EMA50</span>
            <span className={`metric-value ${(signal.price_position_pct || 0) > 0 ? 'text-green' : 'text-red'}`}>
              {(signal.price_position_pct || 0) > 0 ? '+' : ''}{signal.price_position_pct?.toFixed(2)}%
            </span>
          </div>
        </div>

        {/* Strategy Params */}
        {signal.strategy_params && (
          <div style={{ marginTop: 8, padding: '6px 8px', background: 'var(--bg-tertiary)', borderRadius: 4 }}>
            <div style={{ fontSize: 10, color: 'var(--text-muted)', marginBottom: 4 }}>PARAMS</div>
            <div className="param-grid">
              <div className="param-item">
                <span className="param-label">EMA</span>
                <span className="param-value">{signal.strategy_params.ema_span}</span>
              </div>
              <div className="param-item">
                <span className="param-label">Buffer</span>
                <span className="param-value">{((signal.strategy_params.long_buffer - 1) * 100).toFixed(0)}%</span>
              </div>
              <div className="param-item">
                <span className="param-label">SL</span>
                <span className="param-value">{(signal.strategy_params.stop_loss_pct * 100).toFixed(0)}%</span>
              </div>
              <div className="param-item">
                <span className="param-label">TP</span>
                <span className="param-value">{(signal.strategy_params.take_profit_pct * 100).toFixed(0)}%</span>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
