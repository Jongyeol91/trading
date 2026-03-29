import { useEffect, useState } from 'react';
import { fetchJSON } from '../api/client.ts';

interface ExecutionLogEntry {
  timestamp: string;
  event_type: string;
  message: string;
  details: Record<string, unknown>;
  level: string;
  session_id: string;
}

interface ExecutionLogSummary {
  total_entries: number;
  type_counts: Record<string, number>;
  level_counts: Record<string, number>;
}

interface ExecutionLogResponse {
  entries: ExecutionLogEntry[];
  summary: ExecutionLogSummary;
}

function levelColor(level: string): string {
  switch (level) {
    case 'error': return '#dc2626';
    case 'warning': return '#f59e0b';
    case 'info': return '#3b82f6';
    default: return '#888';
  }
}

function eventTypeLabel(type: string): string {
  return type.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
}

function formatTimestamp(ts: string): string {
  try {
    return new Date(ts).toLocaleTimeString();
  } catch {
    return ts;
  }
}

export default function ExecutionLogs() {
  const [data, setData] = useState<ExecutionLogResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [levelFilter, setLevelFilter] = useState<string>('all');
  const [typeFilter, setTypeFilter] = useState<string>('all');

  useEffect(() => {
    let cancelled = false;

    async function load() {
      try {
        const params = new URLSearchParams();
        if (levelFilter !== 'all') params.set('level', levelFilter);
        if (typeFilter !== 'all') params.set('event_type', typeFilter);
        params.set('limit', '100');
        const query = params.toString();
        const result = await fetchJSON<ExecutionLogResponse>(`/execution-logs${query ? `?${query}` : ''}`);
        if (!cancelled) {
          setData(result);
          setError(null);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to load logs');
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    load();
    const interval = setInterval(load, 30000);
    return () => { cancelled = true; clearInterval(interval); };
  }, [levelFilter, typeFilter]);

  if (loading) return <div className="panel loading">Loading execution logs...</div>;
  if (error) return <div className="panel error">Error: {error}</div>;
  if (!data) return null;

  const { entries, summary } = data;

  return (
    <div className="panel execution-logs-panel">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
        <h2 style={{ margin: 0 }}>
          Execution Logs
          <span style={{ fontSize: '0.7em', color: '#888', marginLeft: '8px', fontWeight: 'normal' }}>
            ({summary.total_entries} today)
          </span>
        </h2>
        <div style={{ display: 'flex', gap: '8px' }}>
          <select
            value={levelFilter}
            onChange={(e) => setLevelFilter(e.target.value)}
            style={{ padding: '4px 8px', borderRadius: '4px', border: '1px solid #ccc' }}
          >
            <option value="all">All Levels</option>
            <option value="info">Info</option>
            <option value="warning">Warning</option>
            <option value="error">Error</option>
          </select>
          <select
            value={typeFilter}
            onChange={(e) => setTypeFilter(e.target.value)}
            style={{ padding: '4px 8px', borderRadius: '4px', border: '1px solid #ccc' }}
          >
            <option value="all">All Types</option>
            <option value="rebalance_start">Rebalance Start</option>
            <option value="rebalance_complete">Rebalance Complete</option>
            <option value="order_executed">Order Executed</option>
            <option value="retry_triggered">Retry Triggered</option>
            <option value="retry_complete">Retry Complete</option>
            <option value="full_rebalance_retry">Full Rebalance Retry</option>
            <option value="error">Error</option>
            <option value="stop_loss">Stop Loss</option>
          </select>
        </div>
      </div>

      {/* Summary badges */}
      {Object.keys(summary.level_counts).length > 0 && (
        <div style={{ display: 'flex', gap: '8px', marginBottom: '12px', flexWrap: 'wrap' }}>
          {Object.entries(summary.level_counts).map(([level, count]) => (
            <span key={level} style={{
              background: levelColor(level),
              color: '#fff',
              padding: '2px 8px',
              borderRadius: '4px',
              fontSize: '0.8em',
              fontWeight: 'bold',
            }}>
              {level}: {count}
            </span>
          ))}
        </div>
      )}

      {entries.length === 0 ? (
        <div style={{ padding: '20px', textAlign: 'center', color: '#888' }}>
          No log entries found for the selected filters.
        </div>
      ) : (
        <div style={{ maxHeight: '400px', overflowY: 'auto' }}>
          <table className="data-table" style={{ width: '100%', fontSize: '0.85em' }}>
            <thead>
              <tr>
                <th>Time</th>
                <th>Level</th>
                <th>Type</th>
                <th>Message</th>
              </tr>
            </thead>
            <tbody>
              {entries.map((entry, i) => (
                <tr key={`${entry.timestamp}-${i}`} style={{
                  background: entry.level === 'error' ? '#fef2f2' :
                    entry.level === 'warning' ? '#fffbeb' : undefined,
                }}>
                  <td style={{ whiteSpace: 'nowrap' }}>{formatTimestamp(entry.timestamp)}</td>
                  <td>
                    <span style={{
                      color: levelColor(entry.level),
                      fontWeight: 'bold',
                      textTransform: 'uppercase',
                      fontSize: '0.85em',
                    }}>
                      {entry.level}
                    </span>
                  </td>
                  <td style={{ whiteSpace: 'nowrap' }}>{eventTypeLabel(entry.event_type)}</td>
                  <td>{entry.message}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
