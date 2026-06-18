import { useStore } from '../../store/useStore'

const SYMBOLS = ['SBER', 'GAZP', 'LKOH', 'YNDX', 'ROSN', 'TATN', 'NVTK', 'MGNT', 'MOEX', 'VTBR']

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
          {SYMBOLS.map((symbol) => {
            const quote = quotes?.[symbol]
            const isSelected = symbol === selectedSymbol
            return (
              <tr
                key={symbol}
                onClick={() => setSelectedSymbol(symbol)}
                style={{
                  cursor: 'pointer',
                  background: isSelected ? 'var(--bg-tertiary)' : 'transparent',
                }}
              >
                <td style={{ fontWeight: isSelected ? 700 : 400 }}>{symbol}</td>
                <td style={{ textAlign: 'right', fontFamily: 'var(--font-mono)' }}>
                  {quote ? quote.last.toFixed(2) : '—'}
                </td>
                <td
                  style={{
                    textAlign: 'right',
                    color: quote && quote.change >= 0 ? 'var(--accent-green)' : 'var(--accent-red)',
                  }}
                >
                  {quote ? (quote.change >= 0 ? '+' : '') + quote.change.toFixed(2) : '—'}
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
      <style>{`
        .table tbody tr:hover {
          background: var(--bg-tertiary);
        }
      `}</style>
    </div>
  )
}
