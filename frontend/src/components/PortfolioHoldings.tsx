import { useEffect, useState } from 'react';
import type { PortfolioHoldings as PortfolioHoldingsData, Position } from '../types/portfolio.ts';
import { getPortfolioHoldings } from '../api/portfolio.ts';

/** Number of momentum stocks targeted for equal weight. */
const TARGET_POSITION_COUNT = 10;

/** Format a number as USD currency. */
function formatCurrency(value: number): string {
  return new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency: 'USD',
    minimumFractionDigits: 2,
  }).format(value);
}

/** Format a number as percentage with 2 decimal places. */
function formatPct(value: number): string {
  return `${value >= 0 ? '' : ''}${value.toFixed(2)}%`;
}

/** Format shares — show fractional if needed. */
function formatShares(value: number): string {
  if (Number.isInteger(value)) return value.toString();
  return value.toFixed(4);
}

/** Compute the target weight for each position.
 *  Equal weight across TARGET_POSITION_COUNT positions.
 *  If there are fewer positions, each gets a proportionally higher target.
 */
function computeTargetWeight(positionCount: number): number {
  const count = Math.min(positionCount, TARGET_POSITION_COUNT);
  if (count === 0) return 0;
  return 100.0 / TARGET_POSITION_COUNT;
}

/** Color class for PnL values. */
function pnlColor(value: number | null): string {
  if (value === null || value === 0) return '';
  return value > 0 ? 'pnl-positive' : 'pnl-negative';
}

export default function PortfolioHoldings() {
  const [data, setData] = useState<PortfolioHoldingsData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [lastRefresh, setLastRefresh] = useState<Date | null>(null);

  const fetchData = async () => {
    setLoading(true);
    setError(null);
    try {
      const holdings = await getPortfolioHoldings();
      setData(holdings);
      setLastRefresh(new Date());
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to fetch holdings');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchData();
    // Auto-refresh every 60 seconds
    const interval = setInterval(fetchData, 60_000);
    return () => clearInterval(interval);
  }, []);

  const targetWeight = data ? computeTargetWeight(data.position_count) : 0;

  return (
    <div className="holdings-container">
      <div className="holdings-header">
        <h2>Portfolio Holdings</h2>
        <div className="holdings-controls">
          {data && (
            <span className={`badge ${data.is_paper ? 'badge-paper' : 'badge-live'}`}>
              {data.is_paper ? 'PAPER' : 'LIVE'}
            </span>
          )}
          <button onClick={fetchData} disabled={loading} className="btn-refresh">
            {loading ? 'Loading...' : 'Refresh'}
          </button>
        </div>
      </div>

      {error && (
        <div className="alert alert-error">
          <strong>Error:</strong> {error}
        </div>
      )}

      {data && (
        <>
          {/* Account summary row */}
          <div className="account-summary">
            <div className="summary-item">
              <span className="summary-label">Total Equity</span>
              <span className="summary-value">{formatCurrency(data.total_equity)}</span>
            </div>
            <div className="summary-item">
              <span className="summary-label">Market Value</span>
              <span className="summary-value">{formatCurrency(data.total_market_value)}</span>
            </div>
            <div className="summary-item">
              <span className="summary-label">Cash</span>
              <span className="summary-value">{formatCurrency(data.cash)}</span>
            </div>
            <div className="summary-item">
              <span className="summary-label">Positions</span>
              <span className="summary-value">{data.position_count} / {TARGET_POSITION_COUNT}</span>
            </div>
          </div>

          {/* Holdings table */}
          {data.positions.length === 0 ? (
            <div className="empty-state">No positions currently held.</div>
          ) : (
            <div className="table-wrapper">
              <table className="holdings-table">
                <thead>
                  <tr>
                    <th className="col-symbol">Symbol</th>
                    <th className="col-shares">Shares</th>
                    <th className="col-price">Price</th>
                    <th className="col-value">Market Value</th>
                    <th className="col-weight">Current Weight</th>
                    <th className="col-target">Target Weight</th>
                    <th className="col-pnl">Unrealized P&amp;L</th>
                  </tr>
                </thead>
                <tbody>
                  {data.positions.map((pos: Position) => {
                    const weightDiff = pos.weight_pct - targetWeight;
                    return (
                      <tr key={pos.symbol}>
                        <td className="col-symbol">
                          <strong>{pos.symbol}</strong>
                        </td>
                        <td className="col-shares">{formatShares(pos.shares)}</td>
                        <td className="col-price">{formatCurrency(pos.current_price)}</td>
                        <td className="col-value">{formatCurrency(pos.market_value)}</td>
                        <td className="col-weight">
                          <span className={Math.abs(weightDiff) > 2 ? 'weight-drift' : ''}>
                            {formatPct(pos.weight_pct)}
                          </span>
                        </td>
                        <td className="col-target">{formatPct(targetWeight)}</td>
                        <td className={`col-pnl ${pnlColor(pos.unrealized_pnl)}`}>
                          {pos.unrealized_pnl !== null ? (
                            <>
                              {formatCurrency(pos.unrealized_pnl)}
                              {pos.unrealized_pnl_pct !== null && (
                                <span className="pnl-pct"> ({formatPct(pos.unrealized_pnl_pct)})</span>
                              )}
                            </>
                          ) : (
                            '—'
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {/* Footer */}
          <div className="holdings-footer">
            <span className="data-source">Source: {data.data_source}</span>
            {lastRefresh && (
              <span className="last-refresh">
                Last updated: {lastRefresh.toLocaleTimeString()}
              </span>
            )}
          </div>
        </>
      )}
    </div>
  );
}
