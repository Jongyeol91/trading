import type { AlertsResponse, RetryStatus, RetryHistoryResponse } from '../types/alerts.ts';
import type { StructuredLogResponse } from '../types/logs.ts';
import { fetchJSON } from './client.ts';

/** Fetch alerts from the backend API with optional filters. */
export async function getAlerts(params: {
  level?: string;
  acknowledged?: boolean;
  days?: number;
  limit?: number;
} = {}): Promise<AlertsResponse> {
  const searchParams = new URLSearchParams();
  if (params.level) searchParams.set('level', params.level);
  if (params.acknowledged !== undefined) searchParams.set('acknowledged', String(params.acknowledged));
  if (params.days !== undefined) searchParams.set('days', String(params.days));
  if (params.limit !== undefined) searchParams.set('limit', String(params.limit));

  const query = searchParams.toString();
  const path = `/alerts${query ? `?${query}` : ''}`;
  return fetchJSON<AlertsResponse>(path);
}

/** Acknowledge an alert by ID. */
export async function acknowledgeAlert(alertId: string): Promise<void> {
  const response = await fetch(`/api/alerts/${alertId}/acknowledge`, { method: 'POST' });
  if (!response.ok) {
    throw new Error(`Failed to acknowledge alert: ${response.statusText}`);
  }
}

/** Fetch current retry/rebalance status. */
export async function getRetryStatus(): Promise<RetryStatus> {
  return fetchJSON<RetryStatus>('/retry-status');
}

/** Fetch retry/rebalance attempt history. */
export async function getRetryHistory(limit: number = 20): Promise<RetryHistoryResponse> {
  return fetchJSON<RetryHistoryResponse>(`/retry-history?limit=${limit}`);
}

/** Fetch retry-specific structured logs for the retry timeline. */
export async function getRetryLogs(params: {
  level?: string;
  limit?: number;
  offset?: number;
} = {}): Promise<StructuredLogResponse> {
  const searchParams = new URLSearchParams();
  if (params.level) searchParams.set('level', params.level);
  if (params.limit !== undefined) searchParams.set('limit', String(params.limit));
  if (params.offset !== undefined) searchParams.set('offset', String(params.offset));

  const query = searchParams.toString();
  return fetchJSON<StructuredLogResponse>(`/retry-logs${query ? `?${query}` : ''}`);
}
