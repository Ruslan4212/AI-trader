import type { OHLCV, Order, PortfolioState, PortfolioMetrics, AIPrediction, MonthlyReport } from '../types'

const API_BASE = '/api/v1'

async function fetchJSON<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, options)
  if (!res.ok) throw new Error(`API error: ${res.status}`)
  return res.json()
}

export const api = {
  // Market Data
  getOHLCV: (symbol: string, from?: string, to?: string, interval?: string) =>
    fetchJSON<OHLCV[]>(`${API_BASE}/market/ohlcv/${symbol}?from=${from || '2026-01-01'}&to=${to || '2026-12-31'}&interval=${interval || '1d'}`),

  getQuote: (symbol: string) =>
    fetchJSON<any>(`${API_BASE}/market/quote/${symbol}`),

  // Trading
  createOrder: (order: { symbol: string; side: string; orderType: string; quantity: number; price?: number }) =>
    fetchJSON<Order>(`${API_BASE}/trading/order`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(order),
    }),

  cancelOrder: (id: string) =>
    fetchJSON<void>(`${API_BASE}/trading/order/${id}`, { method: 'DELETE' }),

  getOrders: () => fetchJSON<Order[]>(`${API_BASE}/trading/orders`),

  getTrades: (symbol?: string) =>
    fetchJSON<Order[]>(`${API_BASE}/trading/trades${symbol ? `?symbol=${symbol}` : ''}`),

  // Portfolio
  getPortfolio: () => fetchJSON<PortfolioState>(`${API_BASE}/portfolio`),

  getPortfolioMetrics: () => fetchJSON<PortfolioMetrics>(`${API_BASE}/portfolio/metrics`),

  getEquityCurve: () => fetchJSON<{ time: string; totalEquity: number }[]>(`${API_BASE}/portfolio/history`),

  // AI
  getPrediction: (symbol: string) => fetchJSON<AIPrediction>(`${API_BASE}/ai/predict/${symbol}`),

  getExplanation: (tradeId: string) => fetchJSON<any>(`${API_BASE}/ai/explain/${tradeId}`),

  getModels: () => fetchJSON<any[]>(`${API_BASE}/ai/models`),

  getModelMetrics: () => fetchJSON<any>(`${API_BASE}/ai/metrics`),

  // Reports
  getMonthlyReport: (year: number = 2026) =>
    fetchJSON<MonthlyReport[]>(`${API_BASE}/reports/monthly/${year}`),

  getLeaderboard: () => fetchJSON<any[]>(`${API_BASE}/reports/leaderboard`),

  getAiVsBuyHold: () => fetchJSON<any>(`${API_BASE}/reports/ai-vs-buyhold`),

  // Strategy
  getStrategyStatus: () => fetchJSON<any>(`${API_BASE}/strategy/status`),
  getStrategySignal: (symbol: string) => fetchJSON<any>(`${API_BASE}/strategy/signal/${symbol}`),
}
