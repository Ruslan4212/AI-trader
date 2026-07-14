export interface OHLCV {
  time: string
  open: number
  high: number
  low: number
  close: number
  volume: number
}

export interface Quote {
  symbol: string
  last: number
  bid: number
  ask: number
  spread: number
  change: number
  volume: number
}

export interface Order {
  id: string
  symbol: string
  side: 'buy' | 'sell'
  orderType: string
  quantity: number
  price: number
  commission: number
  slippage: number
  pnl: number | null
  openedAt: string
  closedAt: string | null
  status: string
  aiConfidence: number | null
  aiReasoning: any | null
}

export interface Position {
  symbol: string
  quantity: number
  avgEntry: number
  currentPrice: number
  pnl: number
  pnlPct?: number
  side?: 'LONG' | 'SHORT'
  stopLoss: number
  takeProfit: number
}

export interface PortfolioState {
  totalEquity: number
  cashBalance: number
  openPnl: number
  realizedPnl: number
  initialCapital: number
  originalCapital: number
  positions?: Position[]
}

export interface PortfolioMetrics {
  totalReturnPct: number
  cagrPct: number
  sharpeRatio: number
  sortinoRatio: number
  maxDrawdownPct: number
  winRatePct: number
  profitFactor: number
  totalTrades: number
  finalEquity: number
}

export interface AIPrediction {
  symbol: string
  signal: 'BUY' | 'SELL' | 'HOLD' | 'WAIT'
  confidence: number
  reasons: string[]
  risk: 'Low' | 'Medium' | 'High' | 'N/A'
  marketRegime: string
  modelContributions: Record<string, number>
}

export interface StrategySignal {
  symbol: string
  signal: 'BUY' | 'SELL' | 'HOLD' | 'WAIT'
  confidence: number
  price: number
  ema50: number | null
  ema20: number | null
  reason: string
  risk: string
  market_regime: string
  timestamp: string
  position_size_pct: number
  stop_loss: number
  take_profit: number
  in_position: boolean
  position_type: string | null
  price_position_pct: number
  strategy_params?: {
    ema_span: number
    long_buffer: number
    short_buffer: number
    stop_loss_pct: number
    take_profit_pct: number
    risk_per_trade_pct: number
  }
}

export interface StrategyStatus {
  status: string
  status_message: string
  symbols_tracked: number
  symbols_with_signals: number
  last_update: string | null
  strategy: string
  description?: string
  parameters?: Record<string, number>
  performance?: Record<string, number | string>
}

export interface MonthlyReport {
  month: string
  trades: number
  winningTrades: number
  totalPnl: number
  bestTrade: number
  worstTrade: number
  avgPnl: number
}

export interface TradesStats {
  summary: {
    totalTrades: number
    wins: number
    losses: number
    winRatePct: number
    grossProfit: number
    grossLoss: number
    profitFactor: number
    netPnl: number
  }
  openPositions: {
    symbol: string
    direction: string
    quantity: number
    avgEntry: number
    currentPrice: number
    pnl: number
    returnPct: number
    stopLoss: number | null
  }[]
  perSymbol: {
    symbol: string
    trades: number
    wins: number
    losses: number
    winRatePct: number
    totalPnl: number
    avgWin: number
    avgLoss: number
    grossProfit: number
    grossLoss: number
  }[]
  pnlBuckets: Record<string, number>
  closedTrades: {
    symbol: string
    side: string
    pnl: number
    price: number
    quantity: number
    openedAt: string
    closedAt: string
    closedReason: string
  }[]
}
