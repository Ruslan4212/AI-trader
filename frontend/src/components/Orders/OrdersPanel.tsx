import { useEffect, useState, useRef, useCallback } from 'react'
import { useStore } from '../../store/useStore'
import { api } from '../../services/api'
import type { Position } from '../../types'

export function OrdersPanel() {
  const { selectedSymbol, orders, setOrders, portfolio, setPortfolio, quotes, orderRefreshTick, lastMLTrade } = useStore()
  const prevSymbolRef = useRef(selectedSymbol)
  const [activeTab, setActiveTab] = useState<'orders' | 'history'>('orders')
  const [orderSide, setOrderSide] = useState<'buy' | 'sell'>('buy')
  const [quantity, setQuantity] = useState(0.01)
  const [stopLoss, setStopLoss] = useState('')
  const [takeProfit, setTakeProfit] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [success, setSuccess] = useState<string | null>(null)

  const refreshOrders = useCallback(() => {
    api.getOrders().then(setOrders).catch(() => {})
  }, [setOrders])

  useEffect(() => {
    refreshOrders()
    const interval = setInterval(refreshOrders, 30000)
    return () => clearInterval(interval)
  }, [refreshOrders])

  useEffect(() => {
    if (orderRefreshTick > 0) refreshOrders()
  }, [orderRefreshTick, refreshOrders])

  const quote = quotes?.[selectedSymbol]
  const currentPrice = quote?.last || 0

  useEffect(() => {
    if (selectedSymbol !== prevSymbolRef.current) {
      prevSymbolRef.current = selectedSymbol
      if (currentPrice > 0) {
        const suggested = Math.max(0.001, Math.round((200 / currentPrice) * 1000) / 1000)
        setQuantity(suggested)
        setStopLoss((currentPrice * 0.985).toFixed(2))
        setTakeProfit((currentPrice * 1.05).toFixed(2))
      }
    }
  }, [selectedSymbol, currentPrice])

  const handleSubmit = async (overrides?: { side?: string; quantity?: number; stopLoss?: number; takeProfit?: number }) => {
    setError(null)
    setSuccess(null)
    const qty = overrides?.quantity ?? quantity
    if (qty <= 0) {
      setError('Quantity must be > 0')
      return
    }
    try {
      const res = await api.createOrder({
        symbol: selectedSymbol,
        side: overrides?.side ?? orderSide,
        orderType: 'market',
        quantity: qty,
        stopLoss: overrides?.stopLoss ?? (stopLoss ? parseFloat(stopLoss) : undefined),
        takeProfit: overrides?.takeProfit ?? (takeProfit ? parseFloat(takeProfit) : undefined),
      })
      setSuccess(`${(overrides?.side ?? orderSide).toUpperCase()} ${qty} ${selectedSymbol} @ $${res.execution_price?.toFixed(2) || 'market'}`)
      setTimeout(() => setSuccess(null), 3000)
      refreshOrders()
      api.getPortfolio().then(setPortfolio).catch(() => {})
    } catch (e: any) {
      setError(e.message || 'Order failed')
      setTimeout(() => setError(null), 5000)
    }
  }

  const handleClosePosition = async (pos: Position) => {
    setError(null)
    setSuccess(null)
    try {
      const res = await api.createOrder({
        symbol: pos.symbol,
        side: 'sell',
        orderType: 'market',
        quantity: pos.quantity,
      })
      setSuccess(`CLOSED ${pos.symbol} × ${pos.quantity} @ $${res.execution_price?.toFixed(2)}`)
      setTimeout(() => setSuccess(null), 3000)
      refreshOrders()
      api.getPortfolio().then(setPortfolio).catch(() => {})
    } catch (e: any) {
      setError(e.message || 'Close failed')
      setTimeout(() => setError(null), 5000)
    }
  }

  const positions = portfolio?.positions || []
  const activeOrders = orders.filter((o) => o.status === 'open')
  const estimatedCost = quantity * currentPrice
  const maxAffordable = currentPrice > 0 ? Math.floor(6000 / currentPrice * 1000) / 1000 : 0.01

  return (
    <div style={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
      <div style={{ display: 'flex', borderBottom: '1px solid var(--border-color)', padding: '0 8px' }}>
        <button className="nav-tab" style={{
          padding: '8px 16px',
          borderBottom: activeTab === 'orders' ? '2px solid var(--accent-blue)' : '2px solid transparent',
          color: activeTab === 'orders' ? 'var(--text-primary)' : 'var(--text-muted)',
        }} onClick={() => setActiveTab('orders')}>
          Place Order
        </button>
        <button className="nav-tab" style={{
          padding: '8px 16px',
          borderBottom: activeTab === 'history' ? '2px solid var(--accent-blue)' : '2px solid transparent',
          color: activeTab === 'history' ? 'var(--text-primary)' : 'var(--text-muted)',
        }} onClick={() => setActiveTab('history')}>
          History
        </button>
      </div>

      {activeTab === 'orders' ? (
        <div style={{ display: 'flex', flex: 1, overflow: 'hidden' }}>
          <div style={{ width: 260, padding: 12, borderRight: '1px solid var(--border-color)', overflowY: 'auto' }}>
            <div style={{ display: 'flex', gap: 4, marginBottom: 12 }}>
              <button className={`btn ${orderSide === 'buy' ? 'btn-buy' : ''}`} style={{ flex: 1 }} onClick={() => setOrderSide('buy')}>Buy</button>
              <button className={`btn ${orderSide === 'sell' ? 'btn-sell' : ''}`} style={{ flex: 1 }} onClick={() => setOrderSide('sell')}>Sell</button>
            </div>

            {error && <div style={{ padding: '6px 8px', marginBottom: 8, background: 'rgba(255,23,68,0.15)', border: '1px solid rgba(255,23,68,0.3)', borderRadius: 4, fontSize: 11, color: 'var(--accent-red)' }}>{error}</div>}
            {success && <div style={{ padding: '6px 8px', marginBottom: 8, background: 'rgba(0,200,83,0.15)', border: '1px solid rgba(0,200,83,0.3)', borderRadius: 4, fontSize: 11, color: 'var(--accent-green)' }}>{success}</div>}
            {lastMLTrade && (
              <div style={{ padding: '6px 8px', marginBottom: 8, background: 'rgba(41,121,255,0.12)', border: '1px solid rgba(41,121,255,0.25)', borderRadius: 4, fontSize: 11, color: 'var(--accent-blue)' }}>
                ML {lastMLTrade.side?.toUpperCase()} {lastMLTrade.quantity?.toFixed(4)} {lastMLTrade.symbol} @ ${lastMLTrade.price?.toFixed(2)} ({(lastMLTrade.confidence || 0).toFixed(0)}%)
              </div>
            )}

            <div style={{ marginBottom: 8 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
                <label style={{ fontSize: 11, color: 'var(--text-muted)' }}>Quantity</label>
                <button onClick={() => setQuantity(maxAffordable)} style={{
                  fontSize: 10, padding: '1px 6px', background: 'var(--bg-tertiary)', border: '1px solid var(--border-color)',
                  borderRadius: 3, color: 'var(--accent-blue)', cursor: 'pointer',
                }}>Max</button>
              </div>
              <input type="number" value={quantity} step="any" onChange={(e) => setQuantity(parseFloat(e.target.value) || 0)} style={{
                width: '100%', padding: '6px 8px', background: 'var(--bg-tertiary)',
                border: '1px solid var(--border-color)', borderRadius: 3, color: 'var(--text-primary)', fontSize: 12,
              }} />
            </div>

            <div style={{ marginBottom: 8 }}>
              <label style={{ fontSize: 11, color: 'var(--text-muted)', display: 'block', marginBottom: 4 }}>Stop Loss ($)</label>
              <input type="number" value={stopLoss} step="any" onChange={(e) => setStopLoss(e.target.value)} style={{
                width: '100%', padding: '6px 8px', background: 'var(--bg-tertiary)',
                border: '1px solid var(--border-color)', borderRadius: 3, color: 'var(--text-primary)', fontSize: 12,
              }} />
            </div>

            <div style={{ marginBottom: 12 }}>
              <label style={{ fontSize: 11, color: 'var(--text-muted)', display: 'block', marginBottom: 4 }}>Take Profit ($)</label>
              <input type="number" value={takeProfit} step="any" onChange={(e) => setTakeProfit(e.target.value)} style={{
                width: '100%', padding: '6px 8px', background: 'var(--bg-tertiary)',
                border: '1px solid var(--border-color)', borderRadius: 3, color: 'var(--text-primary)', fontSize: 12,
              }} />
            </div>

            {currentPrice > 0 && (
              <div style={{ fontSize: 10, color: 'var(--text-muted)', marginBottom: 8 }}>
                Est. cost: ${estimatedCost.toFixed(2)} &middot; Max: ${maxAffordable > 0 ? (maxAffordable * currentPrice).toFixed(2) : '-'}
              </div>
            )}

            <button
              className={orderSide === 'buy' ? 'btn-buy' : 'btn-sell'}
              style={{ width: '100%', padding: '8px 0', fontSize: 13, fontWeight: 600 }}
              onClick={() => handleSubmit()}
            >
              {orderSide === 'buy' ? 'BUY' : 'SELL'} {selectedSymbol}
            </button>

            {positions.length > 0 && (
              <div style={{ marginTop: 16 }}>
                <div style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 4 }}>
                  Open Positions ({positions.length})
                </div>
                {positions.map((pos) => (
                  <div key={pos.symbol} style={{
                    fontSize: 10, padding: '6px', background: 'var(--bg-tertiary)', borderRadius: 3, marginBottom: 4,
                  }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 2 }}>
                      <span style={{ fontWeight: 600, color: 'var(--text-primary)' }}>{pos.symbol}</span>
                      <span style={{ color: pos.pnl >= 0 ? 'var(--accent-green)' : 'var(--accent-red)' }}>
                        {pos.pnl >= 0 ? '+' : ''}{pos.pnl.toFixed(2)}
                      </span>
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', color: 'var(--text-muted)' }}>
                      <span>×{pos.quantity} @ ${pos.avgEntry.toFixed(2)}</span>
                      <span>${pos.currentPrice.toFixed(2)}</span>
                    </div>
                    <div style={{ marginTop: 4, display: 'flex', gap: 4 }}>
                      <button
                        className="btn btn-sell"
                        style={{ flex: 1, padding: '3px 0', fontSize: 10, fontWeight: 600 }}
                        onClick={() => handleClosePosition(pos)}
                      >
                        Close
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}

            {activeOrders.length > 0 && (
              <div style={{ marginTop: 12 }}>
                <div style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 4 }}>Active Orders ({activeOrders.length})</div>
                {activeOrders.map((order) => (
                  <div key={order.id} style={{ fontSize: 10, padding: '4px 6px', background: 'var(--bg-tertiary)', borderRadius: 3, marginBottom: 2 }}>
                    <span className={`badge ${order.side === 'buy' ? 'badge-buy' : 'badge-sell'}`}>{order.side.toUpperCase()}</span> {order.symbol} × {order.quantity} @ ${order.price.toFixed(2)}
                  </div>
                ))}
              </div>
            )}
          </div>

          <div style={{ flex: 1, overflow: 'auto', padding: 8 }}>
            <table className="table">
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Symbol</th>
                  <th>Side</th>
                  <th>Qty</th>
                  <th>Price</th>
                  <th>P&L</th>
                </tr>
              </thead>
              <tbody>
                {orders.slice(0, 50).map((order) => (
                  <tr key={order.id}>
                    <td>{new Date(order.openedAt).toLocaleTimeString()}</td>
                    <td>{order.symbol}</td>
                    <td><span className={`badge ${order.side === 'buy' ? 'badge-buy' : 'badge-sell'}`}>{order.side.toUpperCase()}</span></td>
                    <td>{order.quantity}</td>
                    <td>${order.price.toFixed(2)}</td>
                    <td className={order.pnl && order.pnl >= 0 ? 'text-green' : 'text-red'}>
                      {order.pnl ? (order.pnl >= 0 ? '+' : '') + order.pnl.toFixed(2) : '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ) : (
        <div style={{ flex: 1, overflow: 'auto', padding: 8 }}>
          <table className="table">
            <thead>
              <tr>
                <th>Time</th>
                <th>Symbol</th>
                <th>Side</th>
                <th>Qty</th>
                <th>Price</th>
                <th>P&L</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {orders.map((order) => (
                <tr key={order.id}>
                  <td>{new Date(order.openedAt).toLocaleDateString()}</td>
                  <td>{order.symbol}</td>
                  <td><span className={`badge ${order.side === 'buy' ? 'badge-buy' : 'badge-sell'}`}>{order.side.toUpperCase()}</span></td>
                  <td>{order.quantity}</td>
                  <td>${order.price.toFixed(2)}</td>
                  <td className={order.pnl && order.pnl >= 0 ? 'text-green' : 'text-red'}>
                    {order.pnl ? (order.pnl >= 0 ? '+' : '') + order.pnl.toFixed(2) : '—'}
                  </td>
                  <td><span className={`badge badge-${order.status}`}>{order.status}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <style>{`
        .badge-open { background: rgba(41, 121, 255, 0.15); color: var(--accent-blue); }
        .badge-closed { background: rgba(0, 200, 83, 0.15); color: var(--accent-green); }
        .badge-cancelled { background: rgba(90, 100, 120, 0.15); color: var(--text-muted); }
      `}</style>
    </div>
  )
}
