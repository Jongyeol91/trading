import { useEffect, useState, useCallback, useMemo } from 'react';
import type { TradeRecord, TradeHistoryResponse } from '../types/trades.ts';
import { getTradeHistory } from '../api/trades.ts';

/** Page size for pagination. */
const PAGE_SIZE = 20;

/** Sortable column keys. */
type SortKey = 'timestamp' | 'symbol' | 'side' | 'shares' | 'fill_price' | 'dollars' | 'status';

/** Sort direction. */
type SortDir = 'asc' | 'desc';

/** Format a number as USD currency. */
function fmtCurrency(value: number): string {
  if (!value) return '--';
  return new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency: 'USD',
    minimumFractionDigits: 2,
  }).format(value);
}

/** Format shares — show fractional if needed. */
function fmtShares(value: number): string {
  if (!value) return '--';
  if (Number.isInteger(value)) return value.toString();
  return value.toFixed(4);
}

/** Format ISO timestamp to a readable local date+time. */
function fmtTimestamp(ts: string): string {
  if (!ts) return '--';
  try {
    const d = new Date(ts);
    return d.toLocaleDateString('en-US', {
      month: 'short',
      day: 'numeric',
      year: 'numeric',
    }) + ' ' + d.toLocaleTimeString('en-US', {
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
  } catch {
    return ts;
  }
}

/** CSS class for trade status. */
function statusClass(status: string): string {
  switch (status.toLowerCase()) {
    case 'filled': return 'status-filled';
    case 'failed': return 'status-failed';
    case 'skipped': return 'status-skipped';
    case 'partial': return 'status-partial';
    default: return '';
  }
}

/** CSS class for trade side. */
function sideClass(side: string): string {
  return side.toLowerCase() === 'buy' ? 'side-buy' : 'side-sell';
}

/** Compare function for sorting. */
function compare(a: TradeRecord, b: TradeRecord, key: SortKey, dir: SortDir): number {
  let va: string | number = a[key];
  let vb: string | number = b[key];

  // Numeric comparison for number fields
  if (typeof va === 'number' && typeof vb === 'number') {
    return dir === 'asc' ? va - vb : vb - va;
  }

  // String comparison
  const sa = String(va).toLowerCase();
  const sb = String(vb).toLowerCase();
  if (sa < sb) return dir === 'asc' ? -1 : 1;
  if (sa > sb) return dir === 'asc' ? 1 : -1;
  return 0;
}

export default function TradeHistory() {
  const [data, setData] = useState<TradeHistoryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [lastRefresh, setLastRefresh] = useState<Date | null>(null);

  // Filters
  const [filterSymbol, setFilterSymbol] = useState('');
  const [filterSide, setFilterSide] = useState('');
  const [filterStatus, setFilterStatus] = useState('');
  const [filterDateFrom, setFilterDateFrom] = useState('');
  const [filterDateTo, setFilterDateTo] = useState('');

  // Sorting
  const [sortKey, setSortKey] = useState<SortKey>('timestamp');
  const [sortDir, setSortDir] = useState<SortDir>('desc');

  // Pagination
  const [page, setPage] = useState(0);

  const fetchData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const result = await getTradeHistory({
        symbol: filterSymbol || undefined,
        side: filterSide || undefined,
        status: filterStatus || undefined,
        date_from: filterDateFrom || undefined,
        date_to: filterDateTo || undefined,
        limit: 500, // Fetch larger batch for client-side sort
        offset: 0,
      });
      setData(result);
      setLastRefresh(new Date());
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to fetch trade history');
    } finally {
      setLoading(false);
    }
  }, [filterSymbol, filterSide, filterStatus, filterDateFrom, filterDateTo]);

  // Fetch on mount and when filters change
  useEffect(() => {
    fetchData();
  }, [fetchData]);

  // Reset page when filters change
  useEffect(() => {
    setPage(0);
  }, [filterSymbol, filterSide, filterStatus, filterDateFrom, filterDateTo]);

  // Sort and paginate client-side
  const sortedTrades = useMemo(() => {
    if (!data) return [];
    const sorted = [...data.trades].sort((a, b) => compare(a, b, sortKey, sortDir));
    return sorted;
  }, [data, sortKey, sortDir]);

  const paginatedTrades = useMemo(() => {
    const start = page * PAGE_SIZE;
    return sortedTrades.slice(start, start + PAGE_SIZE);
  }, [sortedTrades, page]);

  const totalPages = Math.max(1, Math.ceil(sortedTrades.length / PAGE_SIZE));

  // Unique values for filter dropdowns (from fetched data)
  const uniqueSymbols = useMemo(() => {
    if (!data) return [];
    const symbols = new Set(data.trades.map(t => t.symbol));
    return Array.from(symbols).sort();
  }, [data]);

  const uniqueStatuses = useMemo(() => {
    if (!data) return [];
    const statuses = new Set(data.trades.map(t => t.status));
    return Array.from(statuses).sort();
  }, [data]);

  /** Handle clicking a sortable column header. */
  const handleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortDir(d => (d === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortKey(key);
      setSortDir(key === 'timestamp' ? 'desc' : 'asc');
    }
  };

  /** Render sort indicator arrow. */
  const sortIndicator = (key: SortKey) => {
    if (sortKey !== key) return <span className="sort-indicator sort-inactive">&uarr;&darr;</span>;
    return <span className="sort-indicator">{sortDir === 'asc' ? '\u25B2' : '\u25BC'}</span>;
  };

  const handleClearFilters = () => {
    setFilterSymbol('');
    setFilterSide('');
    setFilterStatus('');
    setFilterDateFrom('');
    setFilterDateTo('');
  };

  const hasActiveFilters = filterSymbol || filterSide || filterStatus || filterDateFrom || filterDateTo;

  return (
    <div className="trades-container">
      <div className="trades-header">
        <h2>Trade History</h2>
        <div className="trades-controls">
          {data && (
            <span className="trades-count">{sortedTrades.length} trade{sortedTrades.length !== 1 ? 's' : ''}</span>
          )}
          <button onClick={fetchData} disabled={loading} className="btn-refresh">
            {loading ? 'Loading...' : 'Refresh'}
          </button>
        </div>
      </div>

      {/* Filters bar */}
      <div className="trades-filters">
        <div className="filter-group">
          <label className="filter-label">Symbol</label>
          <select
            value={filterSymbol}
            onChange={e => setFilterSymbol(e.target.value)}
            className="filter-select"
          >
            <option value="">All</option>
            {uniqueSymbols.map(s => (
              <option key={s} value={s}>{s}</option>
            ))}
          </select>
        </div>

        <div className="filter-group">
          <label className="filter-label">Action</label>
          <select
            value={filterSide}
            onChange={e => setFilterSide(e.target.value)}
            className="filter-select"
          >
            <option value="">All</option>
            <option value="buy">Buy</option>
            <option value="sell">Sell</option>
          </select>
        </div>

        <div className="filter-group">
          <label className="filter-label">Status</label>
          <select
            value={filterStatus}
            onChange={e => setFilterStatus(e.target.value)}
            className="filter-select"
          >
            <option value="">All</option>
            {uniqueStatuses.map(s => (
              <option key={s} value={s}>{s}</option>
            ))}
          </select>
        </div>

        <div className="filter-group">
          <label className="filter-label">From</label>
          <input
            type="date"
            value={filterDateFrom}
            onChange={e => setFilterDateFrom(e.target.value)}
            className="filter-input"
          />
        </div>

        <div className="filter-group">
          <label className="filter-label">To</label>
          <input
            type="date"
            value={filterDateTo}
            onChange={e => setFilterDateTo(e.target.value)}
            className="filter-input"
          />
        </div>

        {hasActiveFilters && (
          <button onClick={handleClearFilters} className="btn-clear-filters">
            Clear
          </button>
        )}
      </div>

      {error && (
        <div className="alert alert-error">
          <strong>Error:</strong> {error}
        </div>
      )}

      {data && sortedTrades.length === 0 && !loading && (
        <div className="empty-state">
          {hasActiveFilters
            ? 'No trades match the current filters.'
            : 'No trade history found.'}
        </div>
      )}

      {data && sortedTrades.length > 0 && (
        <>
          <div className="table-wrapper">
            <table className="trades-table">
              <thead>
                <tr>
                  <th className="col-date sortable" onClick={() => handleSort('timestamp')}>
                    Date {sortIndicator('timestamp')}
                  </th>
                  <th className="col-symbol sortable" onClick={() => handleSort('symbol')}>
                    Symbol {sortIndicator('symbol')}
                  </th>
                  <th className="col-action sortable" onClick={() => handleSort('side')}>
                    Action {sortIndicator('side')}
                  </th>
                  <th className="col-qty sortable" onClick={() => handleSort('shares')}>
                    Quantity {sortIndicator('shares')}
                  </th>
                  <th className="col-fill-price sortable" onClick={() => handleSort('fill_price')}>
                    Price {sortIndicator('fill_price')}
                  </th>
                  <th className="col-total sortable" onClick={() => handleSort('dollars')}>
                    Total Value {sortIndicator('dollars')}
                  </th>
                  <th className="col-status sortable" onClick={() => handleSort('status')}>
                    Status {sortIndicator('status')}
                  </th>
                </tr>
              </thead>
              <tbody>
                {paginatedTrades.map((trade, idx) => (
                  <tr key={`${trade.timestamp}-${trade.symbol}-${idx}`}>
                    <td className="col-date" title={trade.timestamp}>
                      {fmtTimestamp(trade.timestamp)}
                    </td>
                    <td className="col-symbol">
                      <strong>{trade.symbol}</strong>
                    </td>
                    <td className="col-action">
                      <span className={`side-badge ${sideClass(trade.side)}`}>
                        {trade.side.toUpperCase()}
                      </span>
                    </td>
                    <td className="col-qty">{fmtShares(trade.shares)}</td>
                    <td className="col-fill-price">{fmtCurrency(trade.fill_price)}</td>
                    <td className="col-total">{fmtCurrency(trade.dollars)}</td>
                    <td className="col-status">
                      <span className={`status-badge ${statusClass(trade.status)}`}>
                        {trade.status}
                      </span>
                      {trade.error_message && (
                        <span className="error-tooltip" title={trade.error_message}>
                          !
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Pagination */}
          {totalPages > 1 && (
            <div className="trades-pagination">
              <button
                onClick={() => setPage(p => Math.max(0, p - 1))}
                disabled={page === 0}
                className="btn-page"
              >
                Previous
              </button>
              <span className="page-info">
                Page {page + 1} of {totalPages}
              </span>
              <button
                onClick={() => setPage(p => Math.min(totalPages - 1, p + 1))}
                disabled={page >= totalPages - 1}
                className="btn-page"
              >
                Next
              </button>
            </div>
          )}
        </>
      )}

      {/* Footer */}
      <div className="trades-footer">
        {lastRefresh && (
          <span className="last-refresh">
            Last updated: {lastRefresh.toLocaleTimeString()}
          </span>
        )}
      </div>
    </div>
  );
}
