import { useEffect, useState, useCallback, useRef } from 'react';
import type { StructuredLogResponse } from '../types/logs.ts';
import { LOG_LEVELS, LOG_CATEGORIES } from '../types/logs.ts';
import { getLogs } from '../api/logs.ts';

/** Page size for pagination. */
const PAGE_SIZE = 50;

/** Auto-refresh interval in milliseconds (30 seconds). */
const AUTO_REFRESH_MS = 30_000;

/** Format ISO timestamp to a readable local date+time. */
function fmtTimestamp(ts: string): string {
  if (!ts) return '--';
  try {
    const d = new Date(ts);
    return (
      d.toLocaleDateString('en-US', {
        month: 'short',
        day: 'numeric',
      }) +
      ' ' +
      d.toLocaleTimeString('en-US', {
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
      })
    );
  } catch {
    return ts;
  }
}

/** CSS class for log level color coding. */
function levelClass(level: string): string {
  switch (level.toLowerCase()) {
    case 'info':
      return 'log-level-info';
    case 'warning':
      return 'log-level-warning';
    case 'error':
      return 'log-level-error';
    case 'critical':
      return 'log-level-critical';
    default:
      return '';
  }
}

/** CSS class for log category badge. */
function categoryClass(category: string): string {
  switch (category.toLowerCase()) {
    case 'trade':
      return 'log-cat-trade';
    case 'rebalance':
      return 'log-cat-rebalance';
    case 'error':
      return 'log-cat-error';
    case 'regime_change':
      return 'log-cat-regime';
    case 'stop_loss':
      return 'log-cat-stoploss';
    case 'retry':
      return 'log-cat-retry';
    case 'system':
      return 'log-cat-system';
    default:
      return '';
  }
}

/** Human-readable label for log category. */
function categoryLabel(category: string): string {
  switch (category.toLowerCase()) {
    case 'regime_change':
      return 'Regime';
    case 'stop_loss':
      return 'Stop Loss';
    default:
      return category.charAt(0).toUpperCase() + category.slice(1);
  }
}

export default function LogsPanel() {
  const [data, setData] = useState<StructuredLogResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [lastRefresh, setLastRefresh] = useState<Date | null>(null);
  const [autoRefresh, setAutoRefresh] = useState(true);

  // Filters
  const [filterLevel, setFilterLevel] = useState('');
  const [filterCategory, setFilterCategory] = useState('');

  // Pagination
  const [page, setPage] = useState(0);

  // Expanded rows (to show details)
  const [expandedRows, setExpandedRows] = useState<Set<number>>(new Set());

  // Ref for scrollable table body
  const tableBodyRef = useRef<HTMLDivElement>(null);

  const fetchData = useCallback(
    async (isAutoRefresh = false) => {
      if (!isAutoRefresh) setLoading(true);
      setError(null);
      try {
        const result = await getLogs({
          level: filterLevel || undefined,
          category: filterCategory || undefined,
          limit: PAGE_SIZE,
          offset: page * PAGE_SIZE,
        });
        setData(result);
        setLastRefresh(new Date());
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to fetch logs');
      } finally {
        setLoading(false);
      }
    },
    [filterLevel, filterCategory, page],
  );

  // Fetch on mount and when filters/page change
  useEffect(() => {
    fetchData();
  }, [fetchData]);

  // Reset page when filters change
  useEffect(() => {
    setPage(0);
  }, [filterLevel, filterCategory]);

  // Auto-refresh timer
  useEffect(() => {
    if (!autoRefresh) return;
    const timer = setInterval(() => {
      fetchData(true);
    }, AUTO_REFRESH_MS);
    return () => clearInterval(timer);
  }, [autoRefresh, fetchData]);

  const totalPages = data ? Math.max(1, Math.ceil(data.total / PAGE_SIZE)) : 1;

  const toggleExpanded = (id: number) => {
    setExpandedRows((prev) => {
      const next = new Set(prev);
      if (next.has(id)) {
        next.delete(id);
      } else {
        next.add(id);
      }
      return next;
    });
  };

  const handleClearFilters = () => {
    setFilterLevel('');
    setFilterCategory('');
  };

  const hasActiveFilters = filterLevel || filterCategory;

  return (
    <div className="logs-container">
      <div className="logs-header">
        <h2>Execution Logs</h2>
        <div className="logs-controls">
          {data && (
            <span className="logs-count">
              {data.total} log{data.total !== 1 ? 's' : ''}
            </span>
          )}

          {/* Summary badges */}
          {data?.summary && (
            <div className="logs-summary-badges">
              {data.summary.level_counts.error ? (
                <span className="log-summary-badge log-summary-error">
                  {data.summary.level_counts.error} error{data.summary.level_counts.error !== 1 ? 's' : ''}
                </span>
              ) : null}
              {data.summary.level_counts.critical ? (
                <span className="log-summary-badge log-summary-critical">
                  {data.summary.level_counts.critical} critical
                </span>
              ) : null}
              {data.summary.level_counts.warning ? (
                <span className="log-summary-badge log-summary-warning">
                  {data.summary.level_counts.warning} warning{data.summary.level_counts.warning !== 1 ? 's' : ''}
                </span>
              ) : null}
            </div>
          )}

          <label className="auto-refresh-toggle">
            <input
              type="checkbox"
              checked={autoRefresh}
              onChange={(e) => setAutoRefresh(e.target.checked)}
            />
            <span className="auto-refresh-label">Auto</span>
          </label>

          <button onClick={() => fetchData()} disabled={loading} className="btn-refresh">
            {loading ? 'Loading...' : 'Refresh'}
          </button>
        </div>
      </div>

      {/* Filters bar */}
      <div className="logs-filters">
        <div className="filter-group">
          <label className="filter-label">Level</label>
          <select
            value={filterLevel}
            onChange={(e) => setFilterLevel(e.target.value)}
            className="filter-select"
          >
            <option value="">All</option>
            {LOG_LEVELS.map((lvl) => (
              <option key={lvl} value={lvl}>
                {lvl.charAt(0).toUpperCase() + lvl.slice(1)}
              </option>
            ))}
          </select>
        </div>

        <div className="filter-group">
          <label className="filter-label">Category</label>
          <select
            value={filterCategory}
            onChange={(e) => setFilterCategory(e.target.value)}
            className="filter-select"
          >
            <option value="">All</option>
            {LOG_CATEGORIES.map((cat) => (
              <option key={cat} value={cat}>
                {categoryLabel(cat)}
              </option>
            ))}
          </select>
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

      {data && data.entries.length === 0 && !loading && (
        <div className="empty-state">
          {hasActiveFilters ? 'No logs match the current filters.' : 'No execution logs found.'}
        </div>
      )}

      {data && data.entries.length > 0 && (
        <>
          <div className="logs-table-wrapper" ref={tableBodyRef}>
            <table className="logs-table">
              <thead>
                <tr>
                  <th className="log-col-time">Time</th>
                  <th className="log-col-level">Level</th>
                  <th className="log-col-category">Category</th>
                  <th className="log-col-message">Message</th>
                  <th className="log-col-session">Session</th>
                </tr>
              </thead>
              <tbody>
                {data.entries.map((entry) => {
                  const isExpanded = expandedRows.has(entry.id);
                  const hasDetails =
                    entry.details && Object.keys(entry.details).length > 0;

                  return (
                    <tr
                      key={entry.id}
                      className={`log-row ${levelClass(entry.level)} ${hasDetails ? 'log-row-expandable' : ''} ${isExpanded ? 'log-row-expanded' : ''}`}
                      onClick={hasDetails ? () => toggleExpanded(entry.id) : undefined}
                    >
                      <td className="log-col-time" title={entry.timestamp}>
                        {fmtTimestamp(entry.timestamp)}
                      </td>
                      <td className="log-col-level">
                        <span className={`log-level-badge ${levelClass(entry.level)}`}>
                          {entry.level.toUpperCase()}
                        </span>
                      </td>
                      <td className="log-col-category">
                        <span className={`log-category-badge ${categoryClass(entry.category)}`}>
                          {categoryLabel(entry.category)}
                        </span>
                      </td>
                      <td className="log-col-message">
                        <div className="log-message-text">{entry.message}</div>
                        {isExpanded && hasDetails && (
                          <pre className="log-details-pre">
                            {JSON.stringify(entry.details, null, 2)}
                          </pre>
                        )}
                      </td>
                      <td className="log-col-session">
                        <span className="log-session-id" title={entry.session_id}>
                          {entry.session_id ? entry.session_id.slice(0, 8) : '--'}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Pagination */}
          {totalPages > 1 && (
            <div className="logs-pagination">
              <button
                onClick={() => setPage((p) => Math.max(0, p - 1))}
                disabled={page === 0}
                className="btn-page"
              >
                Previous
              </button>
              <span className="page-info">
                Page {page + 1} of {totalPages}
              </span>
              <button
                onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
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
      <div className="logs-footer">
        {lastRefresh && (
          <span className="last-refresh">
            Last updated: {lastRefresh.toLocaleTimeString()}
            {autoRefresh && <span className="auto-refresh-indicator"> (auto-refresh on)</span>}
          </span>
        )}
      </div>
    </div>
  );
}
