import { useState, useEffect } from 'react'
import { useStore } from './store/useStore'
import { ChartContainer } from './components/Chart/ChartContainer'
import { Watchlist } from './components/Watchlist/Watchlist'
import { AIPanel } from './components/AIPanel/AIPanel'
import { OrdersPanel } from './components/Orders/OrdersPanel'
import { PortfolioPanel } from './components/Portfolio/PortfolioPanel'
import { TradesStatsPanel } from './components/Portfolio/TradesStats'
import { ReportsPage } from './components/Reports/ReportsPage'
import { TrainingDashboard } from './components/TrainingDashboard/TrainingDashboard'
import { Header } from './components/Layout/Header'
import { ErrorBoundary } from './components/ErrorBoundary'
import './styles/global.css'

function App() {
  const [activeView, setActiveView] = useState<'trading' | 'reports' | 'training'>('trading')
  const { selectedSymbol, connect, disconnect } = useStore()

  useEffect(() => {
    connect()
    return () => disconnect()
  }, [connect, disconnect])

  return (
    <div className="app-container">
      <ErrorBoundary>
        <Header activeView={activeView} onViewChange={setActiveView} />
      </ErrorBoundary>
      <main className="main-content">
        {activeView === 'trading' && (
          <>
            <aside className="sidebar-left">
              <ErrorBoundary><Watchlist /></ErrorBoundary>
            </aside>
            <section className="center-area">
              <div className="chart-section">
                <ChartContainer symbol={selectedSymbol} />
              </div>
              <div className="bottom-section">
                <OrdersPanel />
              </div>
            </section>
            <aside className="sidebar-right">
              <AIPanel />
              <ErrorBoundary><PortfolioPanel /></ErrorBoundary>
              <ErrorBoundary><TradesStatsPanel /></ErrorBoundary>
            </aside>
          </>
        )}
        {activeView === 'reports' && <ReportsPage />}
        {activeView === 'training' && <TrainingDashboard />}
      </main>
    </div>
  )
}

export default App
