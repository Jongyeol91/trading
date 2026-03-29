/** A single alert notification from the backend. */
export interface Alert {
  timestamp: string;
  level: 'info' | 'warning' | 'critical';
  alert_type: string;
  title: string;
  message: string;
  details: Record<string, unknown>;
  acknowledged: boolean;
  alert_id?: string;
}

/** Response from the alerts API endpoint. */
export interface AlertsResponse {
  alerts: Alert[];
  total: number;
  active_counts: Record<string, number>;
}

/** A single retry/rebalance history entry. */
export interface RetryHistoryEntry {
  attempt_id: string;
  started_at: string;
  completed_at: string | null;
  status: string;
  failure_phase: string | null;
  failure_reason: string;
  total_orders: number;
  filled_orders: number;
  failed_orders: number;
  pending_count: number;
  regime_signal: string;
  is_retry: boolean;
}

/** Response from the retry history API endpoint. */
export interface RetryHistoryResponse {
  entries: RetryHistoryEntry[];
  total: number;
}

/** A pending order awaiting retry. */
export interface PendingOrder {
  symbol: string;
  side: string;
  shares: number;
  dollars: number;
  reason: string;
  error_message: string;
  attempts: number;
}

/** Current retry/rebalance status from the API. */
export interface RetryStatus {
  has_pending_retry: boolean;
  pending_order_count: number;
  retryable_order_count: number;
  exhausted_order_count: number;
  consecutive_failures: number;
  max_retry_days: number;
  max_order_attempts: number;
  current_status: string | null;
  current_failure_reason: string | null;
  current_failure_phase: string | null;
  current_attempt_started: string | null;
  last_successful_date: string | null;
  pending_orders: PendingOrder[];
  history_count: number;
  next_retry_date: string | null;
  retry_exhausted: boolean;
  last_updated: string;
}
