import { useEffect, useState, useCallback } from 'react'
import { api } from '../../services/api'
import { useStore } from '../../store/useStore'

const CRYPTO_SYMBOLS = [
  'BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'BNBUSDT', 'XRPUSDT', 'DOGEUSDT',
  'ADAUSDT', 'APTUSDT', 'ARBUSDT', 'ATOMUSDT', 'AVAXUSDT',
  'DOTUSDT', 'FILUSDT', 'ICPUSDT', 'LINKUSDT', 'OPUSDT', 'UNIUSDT',
  'LTCUSDT', 'TRXUSDT', 'MATICUSDT',
]

export function TrainingDashboard() {
  const { strategyStatus, setStrategyStatus } = useStore()
  const [signals, setSignals] = useState<any[]>([])
  const [mlStatus, setMlStatus] = useState<any>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const fetchData = useCallback(async () => {
    try {
      const [status, ml, sigs] = await Promise.all([
        api.getStrategyStatus().catch(() => null),
        api.getMLStatus().catch(() => null),
        api.getSignals().catch(() => ({ count: 0, signals: [] })),
      ])
      if (status) setStrategyStatus(status)
      setMlStatus(ml)
      setSignals(sigs.signals ?? [])
      setError(null)
    } catch (e) {
      setError('Failed to fetch strategy data')
    } finally {
      setLoading(false)
    }
  }, [setStrategyStatus])

  useEffect(() => { fetchData() }, [fetchData])
  useEffect(() => {
    const interval = setInterval(fetchData, 60000)
    return () => clearInterval(interval)
  }, [fetchData])

  const pairs = mlStatus?.symbols ?? 20
  const trained = mlStatus?.trained ?? false
  const lastTrain = mlStatus?.last_train_date ?? '--'
  const preds = mlStatus?.predictions_count ?? 0
  const thresh = mlStatus?.threshold ?? 0.5

  return (
    <div style={{ flex: 1, overflow: 'auto', padding: 16 }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 16 }}>
        <h2 style={{ fontSize: 18, fontWeight: 700 }}>Pure ML — LightGBM</h2>
        <span style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 11, color: loading ? 'var(--text-muted)' : 'var(--accent-green)' }}>
          <span style={{ width: 8, height: 8, borderRadius: '50%', background: loading ? 'var(--text-muted)' : 'var(--accent-green)' }} />
          {loading ? 'Updating...' : trained ? 'Trained' : 'Training...'}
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
        <InfoCard title="Strategy" value="Pure ML" sub="LightGBM next-day direction" />
        <InfoCard title="Pairs" value={String(pairs)} sub="20 crypto USDT" />
        <InfoCard title="Training" value={trained ? lastTrain : '--'} sub={`${preds} predictions`} />
        <InfoCard title="Threshold" value={String(thresh)} sub="min confidence" />
      </div>

      <div style={{
        background: 'var(--bg-card)', border: '1px solid var(--border-color)',
        borderRadius: 8, padding: 16, marginBottom: 24,
      }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 12 }}>
          <h3 style={{ fontSize: 14, fontWeight: 600 }}>Current Pure ML Signals</h3>
          <button className="btn" onClick={fetchData} style={{ fontSize: 11 }}>
            Refresh
          </button>
        </div>
        <div style={{ overflowX: 'auto' }}>
          <table className="table">
            <thead>
              <tr>
                <th>Symbol</th>
                <th>Direction</th>
                <th>Confidence</th>
              </tr>
            </thead>
            <tbody>
              {signals.length === 0 ? (
                <tr>
                  <td colSpan={3} style={{ textAlign: 'center', color: 'var(--text-muted)', padding: 16 }}>
                    {loading ? 'Loading signals...' : 'No signals. Run initial training (~1 min).'}
                  </td>
                </tr>
              ) : (
                signals.map((sig: any) => {
                  const isLong = sig.direction === 'LONG'
                  return (
                    <tr key={sig.symbol}>
                      <td style={{ fontWeight: 600 }}>{sig.symbol}</td>
                      <td>
                        <span className={`signal-badge signal-${isLong ? 'buy' : 'sell'}`}>
                          {sig.direction}
                        </span>
                      </td>
                      <td style={{ fontFamily: 'var(--font-mono)' }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                          <div style={{
                            flex: 1, height: 6, borderRadius: 3,
                            background: 'var(--border-color)', overflow: 'hidden',
                          }}>
                            <div style={{
                              width: `${Math.min(sig.confidence, 100)}%`,
                              height: '100%',
                              background: isLong ? 'var(--accent-green)' : 'var(--accent-red)',
                              borderRadius: 3,
                            }} />
                          </div>
                          {sig.confidence.toFixed(1)}%
                        </div>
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
            <MetricRow label="Architecture" value="LightGBM (gradient boosting)" />
            <MetricRow label="Training" value={`${preds ? '~22k' : '--'} samples, full history`} />
            <MetricRow label="Retrain" value="Every 24 hours" />
            <MetricRow label="Target" value="Next-day direction (binary)" />
            <MetricRow label="Pairs" value="20 crypto USDT" />
            <MetricRow label="Prediction Count" value={String(preds)} />
          </div>
        </div>
        <div style={{
          background: 'var(--bg-card)', border: '1px solid var(--border-color)',
          borderRadius: 8, padding: 16,
        }}>
          <h3 style={{ fontSize: 14, fontWeight: 600, marginBottom: 12 }}>Strategy Parameters</h3>
          <div style={{ display: 'grid', gap: 6 }}>
            <MetricRow label="Leverage" value="5x" />
            <MetricRow label="Risk/Trade" value="1% (flat sizing)" />
            <MetricRow label="Max Concurrent" value="50% of equity" />
            <MetricRow label="Positions" value="Long + Short" />
            <MetricRow label="Hold Time" value="1 day (next-day prediction)" />
            <MetricRow label="Threshold" value={String(thresh)} />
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
