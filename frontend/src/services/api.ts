import type { OHLCV, Order, PortfolioState, PortfolioMetrics, AIPrediction, MonthlyReport } from '../types'

const API_BASE = '/api/v1'

function mapOrder(d: any): Order {
  return {
    id: d.id,
    symbol: d.symbol,
    side: d.side,
    orderType: d.order_type ?? d.orderType ?? 'market',
    quantity: d.quantity,
    price: d.price ?? 0,
    commission: d.commission ?? 0,
    slippage: d.slippage ?? 0,
    pnl: d.pnl ?? null,
    openedAt: d.openedAt ?? d.opened_at ?? '',
    closedAt: d.closedAt ?? d.closed_at ?? null,
    status: d.status ?? 'open',
    aiConfidence: d.ai_confidence ?? d.aiConfidence ?? null,
    aiReasoning: d.ai_reasoning ?? d.aiReasoning ?? null,
  }
}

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
  createOrder: (order: { symbol: string; side: string; orderType: string; quantity: number; price?: number; stopLoss?: number; takeProfit?: number }) =>
    fetchJSON<{ success: boolean; trade_id: string; execution_price: number }>(`${API_BASE}/trading/order`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        symbol: order.symbol,
        side: order.side,
        order_type: order.orderType,
        quantity: order.quantity,
        price: order.price,
        stop_loss: order.stopLoss,
        take_profit: order.takeProfit,
      }),
    }),

  cancelOrder: (id: string) =>
    fetchJSON<void>(`${API_BASE}/trading/order/${id}`, { method: 'DELETE' }),

  getOrders: () =>
    fetchJSON<any[]>(`${API_BASE}/trading/orders`).then((list) => list.map(mapOrder)),

  getTrades: (symbol?: string) =>
    fetchJSON<any[]>(`${API_BASE}/trading/trades${symbol ? `?symbol=${symbol}` : ''}`).then((list) => list.map(mapOrder)),

  // Portfolio
  getPortfolio: () =>
    fetchJSON<any>(`${API_BASE}/portfolio`).then((d) => ({
      totalEquity: d.total_equity ?? d.totalEquity ?? d.total_equity,
      cashBalance: d.cash_balance ?? d.cashBalance ?? d.cash_balance,
      openPnl: d.open_pnl ?? d.openPnl ?? d.open_pnl,
      initialCapital: d.initial_capital ?? d.initialCapital ?? 20000,
      positions: (d.positions || []).map((p: any) => ({
        symbol: p.symbol,
        quantity: p.quantity,
        avgEntry: p.avg_entry ?? p.avgEntry,
        currentPrice: p.current_price ?? p.currentPrice,
        pnl: p.pnl,
        pnlPct: p.pnl_pct ?? p.pnlPct,
        side: p.side,
        stopLoss: p.stop_loss ?? p.stopLoss,
        takeProfit: p.take_profit ?? p.takeProfit,
      })),
    } as PortfolioState)),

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

  // ML Trading
  getMLStatus: () => fetchJSON<any>(`${API_BASE}/ml/universal/status`),
  getMLPrediction: (symbol: string) => fetchJSON<any>(`${API_BASE}/ml/universal/predict/${symbol}`),
  getMLSignals: () => fetchJSON<Record<string, any>>(`${API_BASE}/ml/universal/signals`),
  getMLBestSignal: () => fetchJSON<any>(`${API_BASE}/ml/universal/best`),
  setAutoTrade: (enabled: boolean, minConfidence: number = 0.6) =>
    fetchJSON<any>(`${API_BASE}/ml/auto-trade`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled, min_confidence: minConfidence }),
    }),
  getAutoTradeStatus: () => fetchJSON<any>(`${API_BASE}/ml/auto-trade/status`),
}
