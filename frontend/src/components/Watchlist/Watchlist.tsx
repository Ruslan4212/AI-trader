import { useStore } from '../../store/useStore'

const CRYPTO_SYMBOLS = [
  'BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'BNBUSDT', 'XRPUSDT', 'DOGEUSDT',
  'ADAUSDT', 'APTUSDT', 'ARBUSDT', 'ATOMUSDT', 'AVAXUSDT',
  'DOTUSDT', 'FILUSDT', 'ICPUSDT', 'LINKUSDT', 'OPUSDT', 'UNIUSDT',
]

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
          {CRYPTO_SYMBOLS.map((symbol) => {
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
                    {symbol.replace('USDT', '')}
                  </span>
                </td>
                <td style={{ textAlign: 'right', fontFamily: 'var(--font-mono)', fontSize: 11 }}>
                  ${quote ? quote.last.toFixed(quote.last < 1 ? 4 : quote.last < 100 ? 2 : 1) : '—'}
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
