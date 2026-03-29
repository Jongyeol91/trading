import { useEffect, useState } from 'react';
import type { RetryStatus, RetryHistoryEntry } from '../types/alerts.ts';
import type { StructuredLogEntry } from '../types/logs.ts';
import { getRetryStatus, getRetryHistory, getRetryLogs } from '../api/alerts.ts';

/** Format an ISO timestamp into a readable local string. */
function formatTimestamp(ts: string | null): string {
  if (!ts) return '—';
  try {
    return new Date(ts).toLocaleString();
  } catch {
    return ts;
  }
}

/** Badge color based on status. */
function statusColor(status: string | null): string {
  if (!status) return '#888';
  switch (status) {
    case 'success': return '#22c55e';
    case 'retry_scheduled': return '#f59e0b';
    case 'partial': return '#f59e0b';
    case 'failed': return '#ef4444';
    case 'in_progress': return '#3b82f6';
    default: return '#888';
  }
}

/** Log level badge color */
function logLevelColor(level: string): string {
  switch (level) {
    case 'critical': return '#dc2626';
    case 'error': return '#ef4444';
    case 'warning': return '#f59e0b';
    case 'info': return '#3b82f6';
    default: return '#888';
  }
}

export default function RetryStatusPanel() {
  const [retryStatus, setRetryStatus] = useState<RetryStatus | null>(null);
  const [history, setHistory] = useState<RetryHistoryEntry[]>([]);
  const [retryLogs, setRetryLogs] = useState<StructuredLogEntry[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [showLogs, setShowLogs] = useState(false);

  useEffect(() => {
    let cancelled = false;

    async function load() {
      try {
        const [status, hist, logs] = await Promise.all([
          getRetryStatus(),
          getRetryHistory(10),
          getRetryLogs({ limit: 20 }),
        ]);
        if (!cancelled) {
          setRetryStatus(status);
          setHistory(hist.entries);
          setRetryLogs(logs.entries);
          setError(null);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to load retry status');
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    load();
    const interval = setInterval(load, 30000); // refresh every 30s
    return () => { cancelled = true; clearInterval(interval); };
  }, []);

  if (loading) return <div className="panel loading">Loading retry status...</div>;
  if (error) return <div className="panel error">Error: {error}</div>;
  if (!retryStatus) return null;

  const hasIssue = retryStatus.has_pending_retry || retryStatus.consecutive_failures > 0;

  return (
    <div className="panel retry-status-panel">
      <h2>Rebalance & Retry Status</h2>

      {/* Status Summary */}
      <div className="retry-summary">
        <div className="status-indicator" style={{
          borderLeft: `4px solid ${statusColor(retryStatus.current_status)}`,
          padding: '12px',
          marginBottom: '12px',
          background: hasIssue ? '#fef3c7' : '#f0fdf4',
          borderRadius: '4px',
        }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <strong>Status: </strong>
            <span style={{
              color: statusColor(retryStatus.current_status),
              fontWeight: 'bold',
              textTransform: 'uppercase',
            }}>
              {retryStatus.current_status || 'No active rebalance'}
            </span>
          </div>

          {retryStatus.last_successful_date && (
            <div style={{ fontSize: '0.85em', color: '#666', marginTop: '4px' }}>
              Last successful: {formatTimestamp(retryStatus.last_successful_date)}
            </div>
          )}
        </div>

        {/* Failure details */}
        {retryStatus.has_pending_retry && (
          <div className="failure-details" style={{
            background: '#fef2f2',
            padding: '12px',
            borderRadius: '4px',
            marginBottom: '12px',
          }}>
            <h3 style={{ margin: '0 0 8px 0', color: '#dc2626' }}>Pending Retry</h3>
            <table style={{ width: '100%', fontSize: '0.9em' }}>
              <tbody>
                <tr>
                  <td><strong>Consecutive Failures:</strong></td>
                  <td>{retryStatus.consecutive_failures} / {retryStatus.max_retry_days} max</td>
                </tr>
                <tr>
                  <td><strong>Pending Orders:</strong></td>
                  <td>
                    {retryStatus.retryable_order_count} retryable,{' '}
                    {retryStatus.exhausted_order_count} exhausted
                  </td>
                </tr>
                {retryStatus.current_failure_phase && (
                  <tr>
                    <td><strong>Failure Phase:</strong></td>
                    <td>{retryStatus.current_failure_phase}</td>
                  </tr>
                )}
                {retryStatus.current_failure_reason && (
                  <tr>
                    <td><strong>Failure Reason:</strong></td>
                    <td style={{ color: '#dc2626' }}>{retryStatus.current_failure_reason}</td>
                  </tr>
                )}
                {retryStatus.next_retry_date && (
                  <tr>
                    <td><strong>Next Retry:</strong></td>
                    <td style={{ color: '#3b82f6', fontWeight: 'bold' }}>
                      {retryStatus.next_retry_date}
                    </td>
                  </tr>
                )}
                {retryStatus.last_updated && (
                  <tr>
                    <td><strong>Last Updated:</strong></td>
                    <td>{formatTimestamp(retryStatus.last_updated)}</td>
                  </tr>
                )}
              </tbody>
            </table>
            {retryStatus.retry_exhausted && (
              <div style={{
                marginTop: '8px',
                padding: '8px 12px',
                background: '#dc2626',
                color: '#fff',
                borderRadius: '4px',
                fontWeight: 'bold',
                textAlign: 'center',
              }}>
                RETRIES EXHAUSTED — Manual intervention required
              </div>
            )}
          </div>
        )}

        {/* Pending Orders */}
        {retryStatus.pending_orders.length > 0 && (
          <div style={{ marginBottom: '12px' }}>
            <h3 style={{ margin: '0 0 8px 0' }}>Pending Orders</h3>
            <table className="data-table" style={{ width: '100%', fontSize: '0.85em' }}>
              <thead>
                <tr>
                  <th>Symbol</th>
                  <th>Side</th>
                  <th>Shares</th>
                  <th>$</th>
                  <th>Attempts</th>
                  <th>Error</th>
                </tr>
              </thead>
              <tbody>
                {retryStatus.pending_orders.map((order, i) => (
                  <tr key={`${order.symbol}-${i}`}>
                    <td><strong>{order.symbol}</strong></td>
                    <td>{order.side}</td>
                    <td>{order.shares.toFixed(4)}</td>
                    <td>${order.dollars.toFixed(2)}</td>
                    <td>{order.attempts} / {retryStatus.max_order_attempts}</td>
                    <td style={{ color: '#dc2626', fontSize: '0.85em' }}>
                      {order.error_message || '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Attempt History */}
      {history.length > 0 && (
        <div>
          <h3>Recent Attempts</h3>
          <table className="data-table" style={{ width: '100%', fontSize: '0.85em' }}>
            <thead>
              <tr>
                <th>Date</th>
                <th>Status</th>
                <th>Orders</th>
                <th>Filled</th>
                <th>Failed</th>
                <th>Regime</th>
                <th>Failure</th>
              </tr>
            </thead>
            <tbody>
              {history.map((entry, i) => (
                <tr key={entry.attempt_id || i}>
                  <td>{formatTimestamp(entry.started_at)}</td>
                  <td style={{ color: statusColor(entry.status), fontWeight: 'bold' }}>
                    {entry.status}
                  </td>
                  <td>{entry.total_orders}</td>
                  <td>{entry.filled_orders}</td>
                  <td style={{ color: entry.failed_orders > 0 ? '#dc2626' : undefined }}>
                    {entry.failed_orders}
                  </td>
                  <td>{entry.regime_signal || '—'}</td>
                  <td style={{ fontSize: '0.85em', maxWidth: '200px', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                    {entry.failure_reason || '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Retry Log Timeline */}
      {retryLogs.length > 0 && (
        <div style={{ marginTop: '12px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <h3 style={{ margin: '0 0 8px 0' }}>Retry Log Timeline</h3>
            <button
              onClick={() => setShowLogs(!showLogs)}
              style={{
                padding: '2px 10px',
                fontSize: '0.8em',
                background: '#e5e7eb',
                border: '1px solid #d1d5db',
                borderRadius: '4px',
                cursor: 'pointer',
              }}
            >
              {showLogs ? 'Hide' : `Show (${retryLogs.length})`}
            </button>
          </div>
          {showLogs && (
            <div style={{ maxHeight: '300px', overflowY: 'auto' }}>
              {retryLogs.map((log, i) => (
                <div
                  key={log.id || i}
                  style={{
                    borderLeft: `3px solid ${logLevelColor(log.level)}`,
                    padding: '6px 10px',
                    marginBottom: '4px',
                    background: log.level === 'critical' ? '#fef2f2' :
                               log.level === 'error' ? '#fef2f2' :
                               log.level === 'warning' ? '#fffbeb' : '#f0fdf4',
                    borderRadius: '2px',
                    fontSize: '0.85em',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                    <span style={{
                      color: logLevelColor(log.level),
                      fontWeight: 'bold',
                      fontSize: '0.8em',
                      textTransform: 'uppercase',
                    }}>
                      {log.level}
                    </span>
                    <span style={{ fontSize: '0.8em', color: '#888' }}>
                      {formatTimestamp(log.timestamp)}
                    </span>
                  </div>
                  <div style={{ marginTop: '2px' }}>{log.message}</div>
                  {log.details && Object.keys(log.details).length > 0 && (
                    <div style={{ marginTop: '4px', fontSize: '0.8em', color: '#666' }}>
                      {Object.entries(log.details).map(([k, v]) => (
                        <span key={k} style={{ marginRight: '12px' }}>
                          <strong>{k}:</strong> {String(v)}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
