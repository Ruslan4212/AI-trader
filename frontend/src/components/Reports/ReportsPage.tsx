import { useEffect, useState, useCallback } from 'react'
import { api } from '../../services/api'
import { useStore } from '../../store/useStore'
import type { MonthlyReport } from '../../types'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, LineChart, Line } from 'recharts'

function safeNum(v: any, fallback = 0): number {
  const n = typeof v === 'number' ? v : Number(v)
  return isNaN(n) ? fallback : n
}

const YEARS = [2024, 2025, 2026]

export function ReportsPage() {
  const { monthlyReports, setMonthlyReports } = useStore()
  const [leaderboard, setLeaderboard] = useState<any[]>([])
  const [aiVsBuyHold, setAiVsBuyHold] = useState<any>(null)
  const [selectedYear, setSelectedYear] = useState(2026)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const fetchData = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const [reportsRes, leaderboardRes, aiVs] = await Promise.all([
        api.getMonthlyReport(selectedYear).catch(() => []),
        api.getLeaderboard().catch(() => []),
        api.getAiVsBuyHold().catch(() => null),
      ])
      const reports = Array.isArray(reportsRes)
        ? reportsRes
        : (reportsRes as any)?.months || []
      setMonthlyReports(reports)
      setLeaderboard(Array.isArray(leaderboardRes)
        ? leaderboardRes
        : (leaderboardRes as any)?.leaderboard || [])
      setAiVsBuyHold(aiVs)
    } catch (e) {
      setError('Failed to load reports')
    } finally {
      setLoading(false)
    }
  }, [selectedYear, setMonthlyReports])

  useEffect(() => {
    fetchData()
  }, [fetchData])

  useEffect(() => {
    const interval = setInterval(fetchData, 60000)
    return () => clearInterval(interval)
  }, [fetchData])

  const aiReturn = aiVsBuyHold
    ? safeNum(aiVsBuyHold.ai_return_pct ?? aiVsBuyHold.aiReturnPct)
    : 0
  const bhReturn = aiVsBuyHold
    ? safeNum(aiVsBuyHold.buy_hold_return_pct ?? aiVsBuyHold.buyHoldReturnPct)
    : 0
  const diff = aiVsBuyHold
    ? safeNum(aiVsBuyHold.difference_pct ?? aiVsBuyHold.differencePct)
    : 0
  const aiEquity = aiVsBuyHold
    ? safeNum(aiVsBuyHold.ai_final_equity ?? aiVsBuyHold.aiFinalEquity)
    : 0

  return (
    <div style={{ flex: 1, overflow: 'auto', padding: 16 }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 16 }}>
        <h2 style={{ fontSize: 18, fontWeight: 700 }}>Performance Reports</h2>
        <div style={{ display: 'flex', gap: 4 }}>
          {YEARS.map((y) => (
            <button
              key={y}
              className={`btn ${selectedYear === y ? 'active' : ''}`}
              onClick={() => setSelectedYear(y)}
              style={{
                padding: '4px 12px',
                fontSize: 11,
                background: selectedYear === y ? 'var(--accent-blue)' : 'var(--bg-tertiary)',
                color: selectedYear === y ? '#fff' : 'var(--text-secondary)',
                border: '1px solid var(--border-color)',
                borderRadius: 4,
                cursor: 'pointer',
                fontWeight: selectedYear === y ? 700 : 500,
              }}
            >
              {y}
            </button>
          ))}
        </div>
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

      {loading && !aiVsBuyHold && !error && (
        <div style={{ textAlign: 'center', padding: 40, color: 'var(--text-muted)' }}>
          <div className="spinner" />
          <div style={{ marginTop: 12, fontSize: 12 }}>Loading reports...</div>
        </div>
      )}

      {aiVsBuyHold && (
        <div style={{
          display: 'flex', gap: 16, marginBottom: 24, padding: 16,
          background: 'var(--bg-card)', border: '1px solid var(--border-color)', borderRadius: 8,
        }}>
          <div style={{ flex: 1, textAlign: 'center' }}>
            <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 4 }}>AI Trader</div>
            <div style={{ fontSize: 32, fontWeight: 800, color: aiReturn >= 0 ? 'var(--accent-green)' : 'var(--accent-red)' }}>
              {aiReturn >= 0 ? '+' : ''}{aiReturn.toFixed(2)}%
            </div>
            <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
              {aiEquity.toFixed(2)} ₽
            </div>
          </div>
          <div style={{ flex: 1, textAlign: 'center' }}>
            <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 4 }}>Buy & Hold</div>
            <div style={{ fontSize: 32, fontWeight: 800, color: bhReturn >= 0 ? 'var(--accent-green)' : 'var(--accent-red)' }}>
              {bhReturn >= 0 ? '+' : ''}{bhReturn.toFixed(2)}%
            </div>
            <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>Market</div>
          </div>
          <div style={{ flex: 1, textAlign: 'center', display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
            <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 4 }}>AI Advantage</div>
            <div style={{ fontSize: 28, fontWeight: 800, color: diff >= 0 ? 'var(--accent-green)' : 'var(--accent-red)' }}>
              {diff >= 0 ? '+' : ''}{diff.toFixed(2)}%
            </div>
          </div>
        </div>
      )}

      <div style={{
        background: 'var(--bg-card)', border: '1px solid var(--border-color)',
        borderRadius: 8, padding: 16, marginBottom: 24,
      }}>
        <h3 style={{ fontSize: 14, fontWeight: 600, marginBottom: 12 }}>Monthly Performance — {selectedYear}</h3>
        {monthlyReports.length > 0 && (
          <div style={{ height: 200, marginBottom: 16 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={monthlyReports.map(r => ({ ...r, month: r.month?.slice(0, 7) || r.month }))}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-color)" />
                <XAxis dataKey="month" tick={{ fill: 'var(--text-muted)', fontSize: 10 }} />
                <YAxis tick={{ fill: 'var(--text-muted)', fontSize: 10 }} />
                <Tooltip
                  contentStyle={{
                    background: 'var(--bg-secondary)',
                    border: '1px solid var(--border-color)',
                    borderRadius: 4,
                    fontSize: 12,
                  }}
                />
                <Bar dataKey="totalPnl" fill="var(--accent-blue)" radius={[2, 2, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
        <div style={{ overflowX: 'auto' }}>
          <table className="table">
            <thead>
              <tr>
                <th>Month</th>
                <th>Trades</th>
                <th>Winning</th>
                <th>Win Rate</th>
                <th>Total P&L</th>
                <th>Best Trade</th>
                <th>Worst Trade</th>
              </tr>
            </thead>
            <tbody>
              {monthlyReports.length === 0 ? (
                <tr>
                  <td colSpan={7} style={{ textAlign: 'center', color: 'var(--text-muted)', padding: 16 }}>
                    No data yet. Run backtest first.
                  </td>
                </tr>
              ) : (
                monthlyReports.map((report) => {
                  const trades = report.trades ?? 0
                  const winningTrades = report.winningTrades ?? 0
                  const winRate = trades > 0 ? (winningTrades / trades * 100) : 0
                  const totalPnl = report.totalPnl ?? 0
                  const bestTrade = report.bestTrade ?? 0
                  const worstTrade = report.worstTrade ?? 0
                  return (
                    <tr key={report.month || Math.random()}>
                      <td style={{ fontWeight: 600 }}>{report.month || '--'}</td>
                      <td>{trades}</td>
                      <td>{winningTrades}</td>
                      <td>{winRate.toFixed(1)}%</td>
                      <td className={totalPnl >= 0 ? 'text-green' : 'text-red'}>
                        {totalPnl >= 0 ? '+' : ''}{totalPnl.toFixed(2)}
                      </td>
                      <td className="text-green">+{bestTrade.toFixed(2)}</td>
                      <td className="text-red">{worstTrade.toFixed(2)}</td>
                    </tr>
                  )
                })
              )}
            </tbody>
          </table>
        </div>
      </div>

      {leaderboard.length > 0 && (
        <div style={{
          background: 'var(--bg-card)', border: '1px solid var(--border-color)',
          borderRadius: 8, padding: 16,
        }}>
          <h3 style={{ fontSize: 14, fontWeight: 600, marginBottom: 12 }}>Model Leaderboard</h3>
          <div style={{ overflowX: 'auto' }}>
            <table className="table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Model</th>
                  <th>Trades</th>
                  <th>Total P&L</th>
                  <th>Win Rate</th>
                  <th>Avg Confidence</th>
                </tr>
              </thead>
              <tbody>
                {leaderboard.map((model, i) => (
                  <tr key={model.name || i}>
                    <td style={{ color: 'var(--text-muted)' }}>{i + 1}</td>
                    <td style={{ fontWeight: 600 }}>{model.name}</td>
                    <td>{model.trades != null ? model.trades : '-'}</td>
                    <td className={(model.total_pnl ?? model.totalPnl) >= 0 ? 'text-green' : 'text-red'}>
                      {(model.total_pnl ?? model.totalPnl) >= 0 ? '+' : ''}{safeNum(model.total_pnl ?? model.totalPnl).toFixed(2)}
                    </td>
                    <td>{model.win_rate != null ? (model.win_rate * 100).toFixed(1) : model.winRate != null ? (model.winRate * 100).toFixed(1) : '-'}%</td>
                    <td>{((model.avg_confidence ?? model.avgConfidence) || 0).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}
