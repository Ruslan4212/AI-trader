import type { OHLCV, Order, PortfolioState, PortfolioMetrics, AIPrediction, MonthlyReport, TradesStats } from '../types'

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
      realizedPnl: d.realized_pnl ?? d.realizedPnl ?? 0,
      initialCapital: d.initial_capital ?? d.initialCapital ?? 20000,
      originalCapital: d.original_capital ?? d.originalCapital ?? 20000,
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

  getTradesStats: () =>
    fetchJSON<any>(`${API_BASE}/portfolio/trades-stats`).then((d: any) => ({
      summary: {
        totalTrades: d.summary.total_trades,
        wins: d.summary.wins,
        losses: d.summary.losses,
        winRatePct: d.summary.win_rate_pct,
        grossProfit: d.summary.gross_profit,
        grossLoss: d.summary.gross_loss,
        profitFactor: d.summary.profit_factor,
        netPnl: d.summary.net_pnl,
      },
      openPositions: (d.open_positions || []).map((p: any) => ({
        symbol: p.symbol,
        direction: p.direction,
        quantity: p.quantity,
        avgEntry: p.avg_entry,
        currentPrice: p.current_price,
        pnl: p.pnl,
        returnPct: p.return_pct,
        stopLoss: p.stop_loss ?? null,
      })),
      perSymbol: (d.per_symbol || []).map((s: any) => ({
        symbol: s.symbol,
        trades: s.trades,
        wins: s.wins,
        losses: s.losses,
        winRatePct: s.win_rate_pct,
        totalPnl: s.total_pnl,
        avgWin: s.avg_win,
        avgLoss: s.avg_loss,
        grossProfit: s.gross_profit,
        grossLoss: s.gross_loss,
      })),
      pnlBuckets: d.pnl_buckets || {},
      closedTrades: (d.closed_trades || []).map((t: any) => ({
        symbol: t.symbol,
        side: t.side,
        pnl: t.pnl,
        price: t.price,
        quantity: t.quantity,
        openedAt: t.opened_at,
        closedAt: t.closed_at,
        closedReason: t.closed_reason ?? 'CLOSE',
      })),
    } as TradesStats)),

  getEquityCurve: () =>
    fetchJSON<any>(`${API_BASE}/portfolio/history`).then((d: any) => ({
      days: d.days ?? 365,
      data: (d.data || []).map((row: any) => ({
        time: row.time,
        totalEquity: row.total_equity ?? row.totalEquity ?? 0,
        cashBalance: row.cash_balance ?? row.cashBalance ?? 0,
        openPnl: row.open_pnl ?? row.openPnl ?? 0,
        dailyReturn: row.daily_return ?? row.dailyReturn ?? 0,
      })),
    })) as Promise<{ days: number; data: { time: string; totalEquity: number; cashBalance: number; openPnl: number; dailyReturn: number }[] }>,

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

  // Pure ML Trading
  getMLStatus: () => fetchJSON<any>(`${API_BASE}/ml/pure/status`),
  getMLPrediction: (symbol: string) => fetchJSON<any>(`${API_BASE}/ml/pure/predict/${symbol}`),
  getMLSignals: () => fetchJSON<Record<string, any>>(`${API_BASE}/ml/pure/signals`),
  getMLBestSignal: () => fetchJSON<any>(`${API_BASE}/ml/pure/best`),
  getSignals: () => fetchJSON<{ count: number; signals: any[] }>(`${API_BASE}/ml/pure/signals`),
  setAutoTrade: (enabled: boolean) =>
    fetchJSON<any>(`${API_BASE}/ml/pure/auto-trade`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled }),
    }),
  getAutoTradeStatus: () => fetchJSON<any>(`${API_BASE}/ml/pure/auto-trade/status`),
}
