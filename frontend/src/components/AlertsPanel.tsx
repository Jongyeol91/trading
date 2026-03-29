import { useEffect, useState, useCallback } from 'react';
import type { Alert, AlertsResponse } from '../types/alerts.ts';
import { getAlerts, acknowledgeAlert } from '../api/alerts.ts';

/** Badge styling by alert level. */
function levelStyle(level: string): React.CSSProperties {
  switch (level) {
    case 'critical':
      return { background: '#dc2626', color: '#fff', padding: '2px 8px', borderRadius: '4px', fontWeight: 'bold', fontSize: '0.8em' };
    case 'warning':
      return { background: '#f59e0b', color: '#000', padding: '2px 8px', borderRadius: '4px', fontWeight: 'bold', fontSize: '0.8em' };
    case 'info':
      return { background: '#3b82f6', color: '#fff', padding: '2px 8px', borderRadius: '4px', fontSize: '0.8em' };
    default:
      return { background: '#888', color: '#fff', padding: '2px 8px', borderRadius: '4px', fontSize: '0.8em' };
  }
}

function formatTimestamp(ts: string): string {
  try {
    return new Date(ts).toLocaleString();
  } catch {
    return ts;
  }
}

export default function AlertsPanel() {
  const [alertsData, setAlertsData] = useState<AlertsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [filter, setFilter] = useState<string>('all');
  const [acknowledging, setAcknowledging] = useState<string | null>(null);

  const handleAcknowledge = useCallback(async (alertId: string) => {
    if (!alertId) return;
    setAcknowledging(alertId);
    try {
      await acknowledgeAlert(alertId);
      // Reload alerts
      const level = filter === 'all' ? undefined : filter;
      const data = await getAlerts({ level, days: 7, limit: 50 });
      setAlertsData(data);
    } catch (err) {
      // Ignore acknowledgment errors silently
    } finally {
      setAcknowledging(null);
    }
  }, [filter]);

  useEffect(() => {
    let cancelled = false;

    async function load() {
      try {
        const level = filter === 'all' ? undefined : filter;
        const data = await getAlerts({ level, days: 7, limit: 50 });
        if (!cancelled) {
          setAlertsData(data);
          setError(null);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to load alerts');
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    load();
    const interval = setInterval(load, 30000); // refresh every 30s
    return () => { cancelled = true; clearInterval(interval); };
  }, [filter]);

  if (loading) return <div className="panel loading">Loading alerts...</div>;
  if (error) return <div className="panel error">Error: {error}</div>;
  if (!alertsData) return null;

  const { alerts, active_counts } = alertsData;
  const criticalCount = active_counts['critical'] || 0;
  const warningCount = active_counts['warning'] || 0;

  return (
    <div className="panel alerts-panel">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
        <h2 style={{ margin: 0 }}>
          Alerts
          {criticalCount > 0 && (
            <span style={{ ...levelStyle('critical'), marginLeft: '8px' }}>
              {criticalCount} critical
            </span>
          )}
          {warningCount > 0 && (
            <span style={{ ...levelStyle('warning'), marginLeft: '8px' }}>
              {warningCount} warning
            </span>
          )}
        </h2>

        <select
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          style={{ padding: '4px 8px', borderRadius: '4px', border: '1px solid #ccc' }}
        >
          <option value="all">All Levels</option>
          <option value="critical">Critical</option>
          <option value="warning">Warning</option>
          <option value="info">Info</option>
        </select>
      </div>

      {alerts.length === 0 ? (
        <div style={{ padding: '20px', textAlign: 'center', color: '#888' }}>
          No alerts found for the selected filter.
        </div>
      ) : (
        <div className="alerts-list">
          {alerts.map((alert: Alert, i: number) => (
            <div
              key={`${alert.timestamp}-${i}`}
              style={{
                borderLeft: `4px solid ${
                  alert.level === 'critical' ? '#dc2626' :
                  alert.level === 'warning' ? '#f59e0b' : '#3b82f6'
                }`,
                padding: '10px 12px',
                marginBottom: '8px',
                background: alert.acknowledged ? '#f9fafb' : '#fff',
                borderRadius: '4px',
                opacity: alert.acknowledged ? 0.7 : 1,
                boxShadow: '0 1px 2px rgba(0,0,0,0.05)',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
                <div>
                  <span style={levelStyle(alert.level)}>{alert.level.toUpperCase()}</span>
                  <span style={{ marginLeft: '8px', fontWeight: 'bold' }}>{alert.title}</span>
                </div>
                <span style={{ fontSize: '0.8em', color: '#888', whiteSpace: 'nowrap' }}>
                  {formatTimestamp(alert.timestamp)}
                </span>
              </div>
              {alert.message && (
                <div style={{ marginTop: '6px', fontSize: '0.9em', color: '#555' }}>
                  {alert.message}
                </div>
              )}
              {!alert.acknowledged && alert.alert_id && (
                <div style={{ marginTop: '6px', textAlign: 'right' }}>
                  <button
                    onClick={() => handleAcknowledge(alert.alert_id!)}
                    disabled={acknowledging === alert.alert_id}
                    style={{
                      padding: '2px 10px',
                      fontSize: '0.8em',
                      background: '#e5e7eb',
                      border: '1px solid #d1d5db',
                      borderRadius: '4px',
                      cursor: 'pointer',
                    }}
                  >
                    {acknowledging === alert.alert_id ? 'Acknowledging...' : 'Acknowledge'}
                  </button>
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
