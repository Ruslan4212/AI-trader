import { useEffect, useState, useCallback } from 'react'
import { api } from '../../services/api'
import { useStore } from '../../store/useStore'

const CRYPTO_SYMBOLS = [
  'BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'BNBUSDT', 'XRPUSDT', 'DOGEUSDT',
  'ADAUSDT', 'APTUSDT', 'ARBUSDT', 'ATOMUSDT', 'AVAXUSDT',
  'DOTUSDT', 'FILUSDT', 'ICPUSDT', 'LINKUSDT', 'OPUSDT', 'UNIUSDT',
]

export function TrainingDashboard() {
  const { strategyStatus, setStrategyStatus } = useStore()
  const [signals, setSignals] = useState<Record<string, any>>({})
  const [mlStatus, setMlStatus] = useState<any>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const fetchData = useCallback(async () => {
    try {
      const [status, ml] = await Promise.all([
        api.getStrategyStatus().catch(() => null),
        api.getMLStatus().catch(() => null),
      ])
      if (status) setStrategyStatus(status)
      setMlStatus(ml)

      const sigs: Record<string, any> = {}
      const results = await Promise.all(
        CRYPTO_SYMBOLS.map((s) =>
          api.getMLPrediction(s).then((r) => ({ symbol: s, data: r })).catch(() => ({ symbol: s, data: null }))
        )
      )
      results.forEach(({ symbol, data }) => {
        if (data) sigs[symbol] = data
      })
      setSignals(sigs)
      setError(null)
    } catch (e) {
      setError('Failed to fetch strategy data')
    } finally {
      setLoading(false)
    }
  }, [setStrategyStatus])

  useEffect(() => {
    fetchData()
  }, [fetchData])

  useEffect(() => {
    const interval = setInterval(fetchData, 60000)
    return () => clearInterval(interval)
  }, [fetchData])

  const modelInfo = mlStatus?.model_loaded || strategyStatus?.status
    ? {
        model: 'UniversalSoldier (LogisticRegression)',
        pairs: mlStatus?.pairs_count ?? strategyStatus?.symbols_tracked ?? 17,
        features: mlStatus?.features_count ?? 30,
        version: mlStatus?.model_version ?? 'production_v2',
      }
    : null

  return (
    <div style={{ flex: 1, overflow: 'auto', padding: 16 }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 16 }}>
        <h2 style={{ fontSize: 18, fontWeight: 700 }}>AI Trading Engine</h2>
        <span style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 11, color: loading ? 'var(--text-muted)' : 'var(--accent-green)' }}>
          <span style={{ width: 8, height: 8, borderRadius: '50%', background: loading ? 'var(--text-muted)' : 'var(--accent-green)' }} />
          {loading ? 'Updating...' : 'Live'}
        </span>
      </div>

      {error && (
        <div style={{
          padding: 12, marginBottom: 16,
          background: 'rgba(255,23,68,0.1)', border: '1px solid rgba(255,23,68,0.3)',
          borderRadius: 8, fontSize: 12, color: 'var(--accent-red)',
        }}>
          {error}
        </div>
      )}

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 12, marginBottom: 24 }}>
        <InfoCard title="Strategy" value="Universal Soldier" sub={modelInfo?.model} />
        <InfoCard title="Pairs Tracked" value={String(modelInfo?.pairs ?? 17)} />
        <InfoCard title="Features" value={String(modelInfo?.features ?? 30)} />
        <InfoCard title="Model" value={modelInfo?.version ?? 'production_v2'} />
      </div>

      <div style={{
        background: 'var(--bg-card)', border: '1px solid var(--border-color)',
        borderRadius: 8, padding: 16, marginBottom: 24,
      }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 12 }}>
          <h3 style={{ fontSize: 14, fontWeight: 600 }}>Current Signals</h3>
          <button className="btn" onClick={fetchData} style={{ fontSize: 11 }}>
            Refresh
          </button>
        </div>
        <div style={{ overflowX: 'auto' }}>
          <table className="table">
            <thead>
              <tr>
                <th>Symbol</th>
                <th>Signal</th>
                <th>Confidence</th>
                <th>Price</th>
                <th>Stop Loss</th>
                <th>Take Profit</th>
                <th>Regime</th>
                <th>Risk</th>
              </tr>
            </thead>
            <tbody>
              {Object.keys(signals).length === 0 ? (
                <tr>
                  <td colSpan={8} style={{ textAlign: 'center', color: 'var(--text-muted)', padding: 16 }}>
                    {loading ? 'Loading signals...' : 'No signals yet. Accumulating data (~24h needed).'}
                  </td>
                </tr>
              ) : (
                Object.entries(signals).map(([symbol, sig]) => {
                  const signal = sig.signal || sig.prediction || 'WAIT'
                  const confidence = sig.confidence || 0
                  const price = sig.price || sig.current_price || 0
                  const sl = sig.stop_loss || sig.stopLoss
                  const tp = sig.take_profit || sig.takeProfit
                  const regime = sig.market_regime || sig.marketRegime || 'unknown'
                  const risk = sig.risk || 'N/A'
                  return (
                    <tr key={symbol}>
                      <td style={{ fontWeight: 600 }}>{symbol}</td>
                      <td>
                        <span className={`signal-badge signal-${signal.toLowerCase()}`}>
                          {signal}
                        </span>
                      </td>
                      <td>{(confidence * 100).toFixed(1)}%</td>
                      <td style={{ fontFamily: 'var(--font-mono)' }}>
                        ${price.toFixed(2)}
                      </td>
                      <td style={{ fontFamily: 'var(--font-mono)', color: 'var(--accent-red)' }}>
                        {sl ? '$' + sl.toFixed(2) : '--'}
                      </td>
                      <td style={{ fontFamily: 'var(--font-mono)', color: 'var(--accent-green)' }}>
                        {tp ? '$' + tp.toFixed(2) : '--'}
                      </td>
                      <td>
                        <span className={`badge badge-${regime === 'trending' ? 'buy' : 'hold'}`}>
                          {regime}
                        </span>
                      </td>
                      <td style={{
                        color: risk === 'Low' ? 'var(--accent-green)'
                          : risk === 'Medium' ? 'var(--accent-yellow)'
                          : 'var(--accent-red)',
                      }}>
                        {risk}
                      </td>
                    </tr>
                  )
                })
              )}
            </tbody>
          </table>
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16, marginBottom: 24 }}>
        <div style={{
          background: 'var(--bg-card)', border: '1px solid var(--border-color)',
          borderRadius: 8, padding: 16,
        }}>
          <h3 style={{ fontSize: 14, fontWeight: 600, marginBottom: 12 }}>Model Info</h3>
          <div style={{ display: 'grid', gap: 6 }}>
            <MetricRow label="Architecture" value="LogisticRegression (C=0.5, balanced)" />
            <MetricRow label="Training" value="Full history + retrain every 30 days" />
            <MetricRow label="Features" value="30 technical indicators" />
            <MetricRow label="Pairs" value="17 crypto pairs" />
            <MetricRow label="Direction Accuracy" value="51.5% (2026)" />
            <MetricRow label="Adaptive SL" value="1.3-2.5% based on ATR" />
          </div>
        </div>
        <div style={{
          background: 'var(--bg-card)', border: '1px solid var(--border-color)',
          borderRadius: 8, padding: 16,
        }}>
          <h3 style={{ fontSize: 14, fontWeight: 600, marginBottom: 12 }}>Strategy Parameters</h3>
          <div style={{ display: 'grid', gap: 6 }}>
            <MetricRow label="TOP_K" value="1 (best signal per 2h)" />
            <MetricRow label="Take Profit" value="Cascading 2.5% / 3% / 4%" />
            <MetricRow label="Stop Loss" value="1.5% base, adaptive by ATR" />
            <MetricRow label="Min ADX" value="20 (trend filter)" />
            <MetricRow label="Leverage" value="1x (test)" />
            <MetricRow label="DD Protection" value="50% cap on position size" />
          </div>
        </div>
      </div>
    </div>
  )
}

function InfoCard({ title, value, sub }: { title: string; value: string; sub?: string }) {
  return (
    <div style={{
      background: 'var(--bg-card)', border: '1px solid var(--border-color)',
      borderRadius: 8, padding: 12, textAlign: 'center',
    }}>
      <div style={{ fontSize: 10, color: 'var(--text-muted)', marginBottom: 4 }}>{title}</div>
      <div style={{ fontSize: 16, fontWeight: 700 }}>{value}</div>
      {sub && <div style={{ fontSize: 10, color: 'var(--text-muted)', marginTop: 2 }}>{sub}</div>}
    </div>
  )
}

function MetricRow({ label, value }: { label: string; value: string }) {
  return (
    <div style={{ display: 'flex', justifyContent: 'space-between', padding: '4px 0', fontSize: 12, borderBottom: '1px solid rgba(42,53,80,0.3)' }}>
      <span style={{ color: 'var(--text-muted)' }}>{label}</span>
      <span style={{ fontWeight: 600, fontFamily: 'var(--font-mono)', color: 'var(--text-primary)' }}>{value}</span>
    </div>
  )
}
