import { useEffect, useState } from 'react'
import { api } from '../../services/api'
import { useStore } from '../../store/useStore'
import type { MonthlyReport } from '../../types'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, LineChart, Line } from 'recharts'

export function ReportsPage() {
  const { monthlyReports, setMonthlyReports } = useStore()
  const [leaderboard, setLeaderboard] = useState<any[]>([])
  const [aiVsBuyHold, setAiVsBuyHold] = useState<any>(null)
  const [selectedYear, setSelectedYear] = useState(2026)

  useEffect(() => {
    api.getMonthlyReport(selectedYear).then((res: any) => {
      setMonthlyReports(res?.months || res || [])
    }).catch(() => {})
    api.getLeaderboard().then((res: any) => {
      setLeaderboard(res?.leaderboard || res || [])
    }).catch(() => {})
    api.getAiVsBuyHold().then(setAiVsBuyHold).catch(() => {})
  }, [selectedYear])

  return (
    <div style={{ flex: 1, overflow: 'auto', padding: 16 }}>
      <h2 style={{ fontSize: 18, fontWeight: 700, marginBottom: 16 }}>Performance Reports — {selectedYear}</h2>

      {/* AI vs Buy & Hold */}
      {aiVsBuyHold && (
        <div
          style={{
            display: 'flex',
            gap: 16,
            marginBottom: 24,
            padding: 16,
            background: 'var(--bg-card)',
            border: '1px solid var(--border-color)',
            borderRadius: 8,
          }}
        >
          <div style={{ flex: 1, textAlign: 'center' }}>
            <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 4 }}>AI Trader</div>
            <div style={{ fontSize: 32, fontWeight: 800, color: (aiVsBuyHold.ai_return_pct ?? aiVsBuyHold.aiReturnPct) >= 0 ? 'var(--accent-green)' : 'var(--accent-red)' }}>
              {(aiVsBuyHold.ai_return_pct ?? aiVsBuyHold.aiReturnPct) >= 0 ? '+' : ''}{(aiVsBuyHold.ai_return_pct ?? aiVsBuyHold.aiReturnPct ?? 0).toFixed(2)}%
            </div>
            <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
              {(aiVsBuyHold.ai_final_equity ?? aiVsBuyHold.aiFinalEquity ?? 0).toFixed(2)} ₽
            </div>
          </div>
          <div style={{ flex: 1, textAlign: 'center' }}>
            <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 4 }}>Buy & Hold</div>
            <div style={{ fontSize: 32, fontWeight: 800, color: (aiVsBuyHold.buy_hold_return_pct ?? aiVsBuyHold.buyHoldReturnPct) >= 0 ? 'var(--accent-green)' : 'var(--accent-red)' }}>
              {(aiVsBuyHold.buy_hold_return_pct ?? aiVsBuyHold.buyHoldReturnPct) >= 0 ? '+' : ''}{(aiVsBuyHold.buy_hold_return_pct ?? aiVsBuyHold.buyHoldReturnPct ?? 0).toFixed(2)}%
            </div>
            <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>SBER</div>
          </div>
          <div style={{ flex: 1, textAlign: 'center', display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
            <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 4 }}>AI Advantage</div>
            <div style={{ fontSize: 28, fontWeight: 800, color: (aiVsBuyHold.difference_pct ?? aiVsBuyHold.differencePct) >= 0 ? 'var(--accent-green)' : 'var(--accent-red)' }}>
              {(aiVsBuyHold.difference_pct ?? aiVsBuyHold.differencePct) >= 0 ? '+' : ''}{(aiVsBuyHold.difference_pct ?? aiVsBuyHold.differencePct ?? 0).toFixed(2)}%
            </div>
          </div>
        </div>
      )}

      {/* Monthly Performance Table */}
      <div
        style={{
          background: 'var(--bg-card)',
          border: '1px solid var(--border-color)',
          borderRadius: 8,
          padding: 16,
          marginBottom: 24,
        }}
      >
        <h3 style={{ fontSize: 14, fontWeight: 600, marginBottom: 12 }}>Monthly Performance</h3>
        <table className="table">
          <thead>
            <tr>
              <th>Month</th>
              <th>Trades</th>
              <th>Winning</th>
              <th>Total P&L</th>
              <th>Best Trade</th>
              <th>Worst Trade</th>
              <th>Avg P&L</th>
            </tr>
          </thead>
          <tbody>
            {Array.isArray(monthlyReports) ? monthlyReports.map((report) => (
              <tr key={report.month}>
                <td style={{ fontWeight: 600 }}>{report.month}</td>
                <td>{report.trades}</td>
                <td>{report.winning_trades ?? report.winningTrades}</td>
                <td className={(report.total_pnl ?? report.totalPnl) >= 0 ? 'text-green' : 'text-red'}>
                  {(report.total_pnl ?? report.totalPnl) >= 0 ? '+' : ''}{(report.total_pnl ?? report.totalPnl ?? 0).toFixed(2)}
                </td>
                <td className="text-green">+{(report.best_trade ?? report.bestTrade ?? 0).toFixed(2)}</td>
                <td className="text-red">{(report.worst_trade ?? report.worstTrade ?? 0).toFixed(2)}</td>
                <td className={(report.avg_pnl ?? report.avgPnl) >= 0 ? 'text-green' : 'text-red'}>
                  {(report.avg_pnl ?? report.avgPnl) >= 0 ? '+' : ''}{(report.avg_pnl ?? report.avgPnl ?? 0).toFixed(2)}
                </td>
              </tr>
            )) : null}
            {(!Array.isArray(monthlyReports) || monthlyReports.length === 0) && (
              <tr>
                <td colSpan={7} style={{ textAlign: 'center', color: 'var(--text-muted)', padding: 16 }}>
                  No data yet. Run backtest first.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {/* Model Leaderboard */}
      {leaderboard.length > 0 && (
        <div
          style={{
            background: 'var(--bg-card)',
            border: '1px solid var(--border-color)',
            borderRadius: 8,
            padding: 16,
          }}
        >
          <h3 style={{ fontSize: 14, fontWeight: 600, marginBottom: 12 }}>Model Leaderboard</h3>
          <table className="table">
            <thead>
              <tr>
                <th>#</th>
                <th>Model</th>
                <th>Trades</th>
                <th>Total P&L</th>
                <th>Avg Confidence</th>
              </tr>
            </thead>
            <tbody>
              {leaderboard.map((model, i) => (
                <tr key={model.name}>
                  <td style={{ color: 'var(--text-muted)' }}>{i + 1}</td>
                  <td style={{ fontWeight: 600 }}>{model.name}</td>
                  <td>{model.trades}</td>
                    <td className={(model.total_pnl ?? model.totalPnl) >= 0 ? 'text-green' : 'text-red'}>
                      {(model.total_pnl ?? model.totalPnl) >= 0 ? '+' : ''}{(model.total_pnl ?? model.totalPnl ?? 0).toFixed(2)}
                  </td>
                    <td>{((model.avg_confidence ?? model.avgConfidence) || 0).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
