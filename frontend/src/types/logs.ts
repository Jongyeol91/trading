/** A single structured log entry from the SQLite log store. */
export interface StructuredLogEntry {
  id: number;
  timestamp: string;
  level: string;
  category: string;
  message: string;
  details: Record<string, unknown>;
  session_id: string;
}

/** Summary statistics for structured log queries. */
export interface StructuredLogSummary {
  total_entries: number;
  category_counts: Record<string, number>;
  level_counts: Record<string, number>;
  latest_entry: Record<string, unknown> | null;
  latest_error: Record<string, unknown> | null;
}

/** Paginated structured log response from GET /api/logs. */
export interface StructuredLogResponse {
  entries: StructuredLogEntry[];
  total: number;
  offset: number;
  limit: number;
  has_more: boolean;
  summary: StructuredLogSummary;
}

/** Query parameters for filtering logs. */
export interface LogQueryParams {
  level?: string;
  category?: string;
  date_from?: string;
  date_to?: string;
  session_id?: string;
  limit?: number;
  offset?: number;
}

/** Available log levels. */
export const LOG_LEVELS = ['info', 'warning', 'error', 'critical'] as const;
export type LogLevel = (typeof LOG_LEVELS)[number];

/** Available log categories. */
export const LOG_CATEGORIES = [
  'trade',
  'rebalance',
  'error',
  'regime_change',
  'stop_loss',
  'retry',
  'system',
] as const;
export type LogCategory = (typeof LOG_CATEGORIES)[number];
