import type { StructuredLogResponse, LogQueryParams } from '../types/logs.ts';
import { fetchJSON } from './client.ts';

/** Fetch structured execution logs from the backend API with optional filters. */
export async function getLogs(params: LogQueryParams = {}): Promise<StructuredLogResponse> {
  const searchParams = new URLSearchParams();

  if (params.level) searchParams.set('level', params.level);
  if (params.category) searchParams.set('category', params.category);
  if (params.date_from) searchParams.set('date_from', params.date_from);
  if (params.date_to) searchParams.set('date_to', params.date_to);
  if (params.session_id) searchParams.set('session_id', params.session_id);
  if (params.limit !== undefined) searchParams.set('limit', String(params.limit));
  if (params.offset !== undefined) searchParams.set('offset', String(params.offset));

  const query = searchParams.toString();
  const path = `/logs${query ? `?${query}` : ''}`;
  return fetchJSON<StructuredLogResponse>(path);
}
