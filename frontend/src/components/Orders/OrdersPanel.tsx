import { useEffect, useState } from 'react'
import { useStore } from '../../store/useStore'
import { api } from '../../services/api'

export function OrdersPanel() {
  const { selectedSymbol, orders } = useStore()
  const [activeTab, setActiveTab] = useState<'orders' | 'history'>('orders')
  const [orderSide, setOrderSide] = useState<'buy' | 'sell'>('buy')
  const [orderType, setOrderType] = useState<'market' | 'limit'>('market')
  const [quantity, setQuantity] = useState(10)
  const [price, setPrice] = useState('')

  useEffect(() => {
    api.getOrders().catch(() => {})
  }, [])

  const handleSubmit = async () => {
    try {
      await api.createOrder({
        symbol: selectedSymbol,
        side: orderSide,
        orderType,
        quantity,
        price: orderType === 'limit' ? parseFloat(price) : undefined,
      })
    } catch (e) {
      console.error('Order failed:', e)
    }
  }

  const activeOrders = orders.filter((o) => o.status === 'open')

  return (
    <div style={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
      <div
        style={{
          display: 'flex',
          borderBottom: '1px solid var(--border-color)',
          padding: '0 8px',
        }}
      >
        <button
          className="nav-tab"
          style={{
            padding: '8px 16px',
            borderBottom: activeTab === 'orders' ? '2px solid var(--accent-blue)' : '2px solid transparent',
            color: activeTab === 'orders' ? 'var(--text-primary)' : 'var(--text-muted)',
          }}
          onClick={() => setActiveTab('orders')}
        >
          Place Order
        </button>
        <button
          className="nav-tab"
          style={{
            padding: '8px 16px',
            borderBottom: activeTab === 'history' ? '2px solid var(--accent-blue)' : '2px solid transparent',
            color: activeTab === 'history' ? 'var(--text-primary)' : 'var(--text-muted)',
          }}
          onClick={() => setActiveTab('history')}
        >
          History
        </button>
      </div>

      {activeTab === 'orders' ? (
        <div style={{ display: 'flex', flex: 1, overflow: 'hidden' }}>
          <div style={{ width: 260, padding: 12, borderRight: '1px solid var(--border-color)' }}>
            <div style={{ display: 'flex', gap: 4, marginBottom: 12 }}>
              <button
                className={`btn ${orderSide === 'buy' ? 'btn-buy' : ''}`}
                style={{ flex: 1 }}
                onClick={() => setOrderSide('buy')}
              >
                Buy
              </button>
              <button
                className={`btn ${orderSide === 'sell' ? 'btn-sell' : ''}`}
                style={{ flex: 1 }}
                onClick={() => setOrderSide('sell')}
              >
                Sell
              </button>
            </div>

            <div style={{ marginBottom: 8 }}>
              <label style={{ fontSize: 11, color: 'var(--text-muted)', display: 'block', marginBottom: 4 }}>
                Type
              </label>
              <select
                value={orderType}
                onChange={(e) => setOrderType(e.target.value as any)}
                style={{
                  width: '100%',
                  padding: '6px 8px',
                  background: 'var(--bg-tertiary)',
                  border: '1px solid var(--border-color)',
                  borderRadius: 3,
                  color: 'var(--text-primary)',
                  fontSize: 12,
                }}
              >
                <option value="market">Market</option>
                <option value="limit">Limit</option>
              </select>
            </div>

            <div style={{ marginBottom: 8 }}>
              <label style={{ fontSize: 11, color: 'var(--text-muted)', display: 'block', marginBottom: 4 }}>
                Quantity
              </label>
              <input
                type="number"
                value={quantity}
                onChange={(e) => setQuantity(parseInt(e.target.value) || 0)}
                style={{
                  width: '100%',
                  padding: '6px 8px',
                  background: 'var(--bg-tertiary)',
                  border: '1px solid var(--border-color)',
                  borderRadius: 3,
                  color: 'var(--text-primary)',
                  fontSize: 12,
                }}
              />
            </div>

            {orderType === 'limit' && (
              <div style={{ marginBottom: 12 }}>
                <label style={{ fontSize: 11, color: 'var(--text-muted)', display: 'block', marginBottom: 4 }}>
                  Price
                </label>
                <input
                  type="number"
                  value={price}
                  onChange={(e) => setPrice(e.target.value)}
                  style={{
                    width: '100%',
                    padding: '6px 8px',
                    background: 'var(--bg-tertiary)',
                    border: '1px solid var(--border-color)',
                    borderRadius: 3,
                    color: 'var(--text-primary)',
                    fontSize: 12,
                  }}
                />
              </div>
            )}

            <button
              className={orderSide === 'buy' ? 'btn-buy' : 'btn-sell'}
              style={{ width: '100%', padding: '8px 0', fontSize: 13, fontWeight: 600 }}
              onClick={handleSubmit}
            >
              {orderSide === 'buy' ? 'BUY' : 'SELL'} {selectedSymbol}
            </button>

            {activeOrders.length > 0 && (
              <div style={{ marginTop: 16 }}>
                <div style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 4 }}>
                  Active Orders ({activeOrders.length})
                </div>
                {activeOrders.map((order) => (
                  <div
                    key={order.id}
                    style={{
                      fontSize: 10,
                      padding: '4px 6px',
                      background: 'var(--bg-tertiary)',
                      borderRadius: 3,
                      marginBottom: 2,
                    }}
                  >
                    <span className={`badge ${order.side === 'buy' ? 'badge-buy' : 'badge-sell'}`}>
                      {order.side.toUpperCase()}
                    </span>{' '}
                    {order.symbol} × {order.quantity} @ {order.price.toFixed(2)}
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
                    <td>
                      <span className={`badge ${order.side === 'buy' ? 'badge-buy' : 'badge-sell'}`}>
                        {order.side.toUpperCase()}
                      </span>
                    </td>
                    <td>{order.quantity}</td>
                    <td>{order.price.toFixed(2)}</td>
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
                  <td>
                    <span className={`badge ${order.side === 'buy' ? 'badge-buy' : 'badge-sell'}`}>
                      {order.side.toUpperCase()}
                    </span>
                  </td>
                  <td>{order.quantity}</td>
                  <td>{order.price.toFixed(2)}</td>
                  <td className={order.pnl && order.pnl >= 0 ? 'text-green' : 'text-red'}>
                    {order.pnl ? (order.pnl >= 0 ? '+' : '') + order.pnl.toFixed(2) : '—'}
                  </td>
                  <td>
                    <span className={`badge badge-${order.status}`}>{order.status}</span>
                  </td>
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
