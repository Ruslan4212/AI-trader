import { useStore } from '../../store/useStore'
import type { Position } from '../../types'

// Assets actively traded by the SMC POI v5 model.
const WATCHLIST_SYMBOLS = [
  // Crypto
  'ADAUSDT', 'ATOMUSDT', 'DOGEUSDT', 'DOTUSDT',
  'ICPUSDT', 'OPUSDT', 'TRXUSDT', 'XRPUSDT',
  // MOEX stocks (baseline v1 subset)
  'APTK', 'DZRD', 'GTRK', 'JNOS', 'JNOSP',
  'MFGS', 'MFGSP', 'MGTS', 'MISBP', 'PRFN',
  'RBCM', 'RNFT', 'ROLO', 'RTSB', 'RTSBP',
  'RUAL', 'SARE', 'SAREP', 'SOFL', 'SVETP',
  'TASB', 'TASBP', 'TGKB', 'TGKBP', 'TGKN',
  'TORS', 'VGSB', 'VGSBP', 'VJGZP',
]

function displaySymbol(symbol: string): string {
  if (symbol.endsWith('USDT')) {
    return symbol.replace('USDT', '')
  }
  return symbol
}

function formatPrice(symbol: string, price: number | undefined): string {
  if (price === undefined) return '—'
  if (symbol.endsWith('USDT')) {
    return '$' + price.toFixed(price < 1 ? 4 : price < 100 ? 2 : 1)
  }
  // MOEX prices in rubles
  return '₽' + price.toFixed(price < 100 ? 2 : 1)
}

export function Watchlist() {
  const { quotes, selectedSymbol, setSelectedSymbol, portfolio } = useStore()
  const positionsBySymbol: Record<string, Position> = {}
  portfolio?.positions?.forEach((p) => { positionsBySymbol[p.symbol] = p })

  return (
    <div className="panel" style={{ margin: 0, border: 'none', height: '100%' }}>
      <div className="panel-header">Watchlist — SMC POI v5</div>
      <table className="table">
        <thead>
          <tr>
            <th>Symbol</th>
            <th style={{ textAlign: 'right' }}>Price</th>
            <th style={{ textAlign: 'right' }}>P&L</th>
          </tr>
        </thead>
        <tbody>
          {WATCHLIST_SYMBOLS.map((symbol) => {
            const quote = quotes?.[symbol]
            const isSelected = symbol === selectedSymbol
            const pos = positionsBySymbol[symbol]
            return (
              <tr
                key={symbol}
                onClick={() => setSelectedSymbol(symbol)}
                style={{
                  cursor: 'pointer',
                  background: isSelected ? 'var(--bg-tertiary)' : 'transparent',
                  transition: 'background 0.15s',
                }}
              >
                <td style={{ fontWeight: isSelected ? 700 : 400 }}>
                  <span style={{
                    color: isSelected ? 'var(--accent-blue)' : 'var(--text-primary)',
                  }}>
                    {displaySymbol(symbol)}
                  </span>
                  {pos && (
                    <span style={{
                      marginLeft: 6,
                      fontSize: 9,
                      padding: '1px 4px',
                      borderRadius: 3,
                      background: pos.side === 'LONG' ? 'rgba(0,200,83,0.15)' : 'rgba(255,23,68,0.15)',
                      color: pos.side === 'LONG' ? 'var(--accent-green)' : 'var(--accent-red)',
                    }}>
                      {pos.side === 'LONG' ? 'L' : 'S'}
                    </span>
                  )}
                </td>
                <td style={{ textAlign: 'right', fontFamily: 'var(--font-mono)', fontSize: 11 }}>
                  {formatPrice(symbol, quote?.last)}
                </td>
                <td
                  style={{
                    textAlign: 'right',
                    fontSize: 11,
                    fontFamily: 'var(--font-mono)',
                    color: pos ? (pos.pnl >= 0 ? 'var(--accent-green)' : 'var(--accent-red)') : 'var(--text-muted)',
                  }}
                >
                  {pos ? (pos.pnl >= 0 ? '+' : '') + pos.pnl.toFixed(2) : '—'}
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
