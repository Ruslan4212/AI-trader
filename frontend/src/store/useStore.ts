import { create } from 'zustand'
import type { Quote, OHLCV, Order, PortfolioState, PortfolioMetrics, AIPrediction, MonthlyReport, StrategyStatus, StrategySignal } from '../types'

interface AppState {
  // Connection
  wsConnected: boolean

  // Market data
  quotes: Record<string, Quote>
  selectedSymbol: string
  ohlcvData: Record<string, OHLCV[]>

  // Trading
  orders: Order[]
  activeOrders: Order[]

  // Portfolio
  portfolio: PortfolioState
  portfolioMetrics: PortfolioMetrics | null
  equityCurve: { time: string; totalEquity: number }[]

  // AI / Strategy
  aiPredictions: Record<string, AIPrediction>
  strategySignals: Record<string, StrategySignal>
  strategyStatus: StrategyStatus | null

  // Reports
  monthlyReports: MonthlyReport[]

  // Actions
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
}

export const useStore = create<AppState>((set, get) => ({
  wsConnected: false,
  quotes: {},
  selectedSymbol: 'SBER',
  ohlcvData: {},
  orders: [],
  activeOrders: [],
  portfolio: { totalEquity: 20000, cashBalance: 20000, openPnl: 0, initialCapital: 20000 },
  portfolioMetrics: null,
  equityCurve: [],
  aiPredictions: {},
  strategySignals: {},
  strategyStatus: null,
  monthlyReports: [],

  connect: () => {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const host = window.location.hostname
    const ws = new WebSocket(`${protocol}//${host}:8000/ws/market/SBER`)

    ws.onopen = () => {
      set({ wsConnected: true })
      console.log('WebSocket connected')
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
          set({ portfolio: msg.data })
        }
      } catch (e) {
        console.error('WS parse error:', e)
      }
    }

    ws.onclose = () => {
      set({ wsConnected: false })
      console.log('WebSocket disconnected')
    }

    ws.onerror = (err) => {
      console.error('WebSocket error:', err)
      set({ wsConnected: false })
    }

    ;(window as any).__ws = ws
  },

  disconnect: () => {
    const ws = (window as any).__ws
    if (ws) ws.close()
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
}))
