import { create } from 'zustand'
import type { Quote, OHLCV, Order, PortfolioState, PortfolioMetrics, AIPrediction, MonthlyReport, StrategyStatus, StrategySignal } from '../types'

interface KlineUpdate {
  symbol: string
  interval: string
  candle: {
    time: number
    open: number
    high: number
    low: number
    close: number
    volume: number
    is_closed: boolean
  }
}

interface CandleTick {
  symbol: string
  interval: string
  open_time: number
  close_time: number
  open: number
  high: number
  low: number
  close: number
  volume: number
}

interface AppState {
  wsConnected: boolean
  quotes: Record<string, Quote>
  selectedSymbol: string
  ohlcvData: Record<string, OHLCV[]>
  klineUpdates: Record<string, Record<string, KlineUpdate>>
  candleTicks: Record<string, Record<string, CandleTick>>
  orders: Order[]
  activeOrders: Order[]
  portfolio: PortfolioState
  portfolioMetrics: PortfolioMetrics | null
  equityCurve: { time: string; totalEquity: number }[]
  aiPredictions: Record<string, AIPrediction>
  strategySignals: Record<string, StrategySignal>
  strategyStatus: StrategyStatus | null
  monthlyReports: MonthlyReport[]
  lastMLTrade: any
  orderRefreshTick: number

  connect: () => void
  disconnect: () => void
  setSelectedSymbol: (symbol: string) => void
  setQuotes: (quotes: Record<string, Quote>) => void
  setOHLCV: (symbol: string, data: OHLCV[]) => void
  setOrders: (orders: Order[]) => void
  setPortfolio: (portfolio: PortfolioState) => void
  setPortfolioMetrics: (metrics: PortfolioMetrics) => void
  setEquityCurve: (curve: { time: string; totalEquity: number }[]) => void
  setAIPrediction: (symbol: string, prediction: AIPrediction) => void
  setStrategySignal: (symbol: string, signal: StrategySignal) => void
  setStrategyStatus: (status: StrategyStatus) => void
  setMonthlyReports: (reports: MonthlyReport[]) => void
  setWsConnected: (connected: boolean) => void
  handleKlineUpdate: (update: KlineUpdate) => void
  handleCandleTick: (tick: CandleTick) => void
}

let wsReconnectTimer: ReturnType<typeof setTimeout> | null = null

export const useStore = create<AppState>((set, get) => ({
  wsConnected: false,
  quotes: {},
  selectedSymbol: 'ADAUSDT',
  ohlcvData: {},
  klineUpdates: {},
  candleTicks: {},
  orders: [],
  activeOrders: [],
  portfolio: { totalEquity: 20000, cashBalance: 20000, openPnl: 0, realizedPnl: 0, initialCapital: 20000, originalCapital: 20000 },
  portfolioMetrics: null,
  equityCurve: [],
  aiPredictions: {},
  strategySignals: {},
  strategyStatus: null,
  monthlyReports: [],
  lastMLTrade: null,
  orderRefreshTick: 0,

  connect: () => {
    const existing = (window as any).__ws
    if (existing && (existing.readyState === WebSocket.OPEN || existing.readyState === WebSocket.CONNECTING)) return
    if (existing) {
      existing.onclose = null
      existing.onerror = null
      existing.onmessage = null
      existing.close()
    }

    const hostname = window.location.hostname
    const ws = new WebSocket(`ws://${hostname}:8000/ws/market/ADAUSDT`)

    ws.onopen = () => {
      set({ wsConnected: true })
    }

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data)
        const type = msg.type

        if (type === 'quote') {
          if (msg.data && typeof msg.data === 'object') {
            set({ quotes: msg.data })
          }
        } else if (type === 'ai_signal') {
          const signal: StrategySignal = msg.data
          set((state) => ({
            strategySignals: { ...state.strategySignals, [signal.symbol]: signal },
            aiPredictions: {
              ...state.aiPredictions,
              [signal.symbol]: {
                symbol: signal.symbol,
                signal: signal.signal,
                confidence: signal.confidence,
                reasons: [signal.reason],
                risk: signal.risk as any,
                marketRegime: signal.market_regime,
                modelContributions: {},
              },
            },
          }))
        } else if (type === 'strategy_status') {
          set({ strategyStatus: msg.data })
        } else if (type === 'portfolio_update') {
          const d = msg.data
          set({
            portfolio: {
              totalEquity: d.total_equity ?? d.totalEquity,
              cashBalance: d.cash_balance ?? d.cashBalance,
              openPnl: d.open_pnl ?? d.openPnl,
              realizedPnl: d.realized_pnl ?? d.realizedPnl ?? 0,
              initialCapital: d.initial_capital ?? d.initialCapital,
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
            },
            orderRefreshTick: get().orderRefreshTick + 1,
          })
        } else if (type === 'order_update') {
          set({ orderRefreshTick: get().orderRefreshTick + 1 })
        } else if (type === 'ml_trade') {
          set({ lastMLTrade: msg.data, orderRefreshTick: get().orderRefreshTick + 1 })
        } else if (type === 'kline_update') {
          get().handleKlineUpdate(msg.data)
        } else if (type === 'candle_tick') {
          get().handleCandleTick(msg.data)
        } else if (type === 'ping') {
          ws.send('pong')
        }
      } catch { /* ignore */ }
    }

    ws.onclose = () => {
      set({ wsConnected: false })
      if ((window as any).__ws === ws) {
        (window as any).__ws = null
      }
      if (wsReconnectTimer) clearTimeout(wsReconnectTimer)
      wsReconnectTimer = setTimeout(() => {
        const w = (window as any).__ws
        if (!w || w.readyState === WebSocket.CLOSED) {
          get().connect()
        }
      }, 3000)
    }

    ws.onerror = () => {
      set({ wsConnected: false })
    }

    ;(window as any).__ws = ws
  },

  disconnect: () => {
    if (wsReconnectTimer) {
      clearTimeout(wsReconnectTimer)
      wsReconnectTimer = null
    }
    const ws = (window as any).__ws
    if (ws) {
      ws.onclose = null
      ws.onerror = null
      ws.onmessage = null
      if (ws.readyState === WebSocket.OPEN) {
        ws.close()
      }
      (window as any).__ws = null
    }
    set({ wsConnected: false })
  },

  setSelectedSymbol: (symbol) => set({ selectedSymbol: symbol }),
  setQuotes: (quotes) => set({ quotes }),
  setOHLCV: (symbol, data) => set((state) => ({ ohlcvData: { ...state.ohlcvData, [symbol]: data } })),
  setOrders: (orders) => set({ orders, activeOrders: orders.filter((o) => o.status === 'open') }),
  setPortfolio: (portfolio) => set({ portfolio }),
  setPortfolioMetrics: (metrics) => set({ portfolioMetrics: metrics }),
  setEquityCurve: (curve) => set({ equityCurve: curve }),
  setAIPrediction: (symbol, prediction) =>
    set((state) => ({ aiPredictions: { ...state.aiPredictions, [symbol]: prediction } })),
  setStrategySignal: (symbol, signal) =>
    set((state) => ({ strategySignals: { ...state.strategySignals, [symbol]: signal } })),
  setStrategyStatus: (status) => set({ strategyStatus: status }),
  setMonthlyReports: (reports) => set({ monthlyReports: reports }),
  setWsConnected: (connected) => set({ wsConnected: connected }),

  handleKlineUpdate: (update) => set((state) => {
    const { symbol, interval, candle } = update
    const currentUpdates = state.klineUpdates[symbol] || {}
    return {
      klineUpdates: {
        ...state.klineUpdates,
        [symbol]: {
          ...currentUpdates,
          [interval]: update,
        },
      },
    }
  }),

  handleCandleTick: (tick) => set((state) => {
    const { symbol, interval } = tick
    const currentTicks = state.candleTicks[symbol] || {}
    return {
      candleTicks: {
        ...state.candleTicks,
        [symbol]: {
          ...currentTicks,
          [interval]: tick,
        },
      },
    }
  }),
}))
