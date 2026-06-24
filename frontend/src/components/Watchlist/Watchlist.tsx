import { useStore } from '../../store/useStore'

// Assets actively traded by the baseline v1 SMC model.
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
  const { quotes, selectedSymbol, setSelectedSymbol } = useStore()

  return (
    <div className="panel" style={{ margin: 0, border: 'none', height: '100%' }}>
      <div className="panel-header">Watchlist</div>
      <table className="table">
        <thead>
          <tr>
            <th>Symbol</th>
            <th style={{ textAlign: 'right' }}>Price</th>
            <th style={{ textAlign: 'right' }}>Chg %</th>
          </tr>
        </thead>
        <tbody>
          {WATCHLIST_SYMBOLS.map((symbol) => {
            const quote = quotes?.[symbol]
            const isSelected = symbol === selectedSymbol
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
                </td>
                <td style={{ textAlign: 'right', fontFamily: 'var(--font-mono)', fontSize: 11 }}>
                  {formatPrice(symbol, quote?.last)}
                </td>
                <td
                  style={{
                    textAlign: 'right',
                    fontSize: 11,
                    color: quote && quote.change >= 0 ? 'var(--accent-green)' : 'var(--accent-red)',
                  }}
                >
                  {quote ? (quote.change >= 0 ? '+' : '') + quote.change.toFixed(2) + '%' : '—'}
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
