import type { TradeHistoryResponse, TradeHistoryParams } from '../types/trades.ts';
import { fetchJSON } from './client.ts';

/** Fetch trade execution history from the backend API with optional filters. */
export async function getTradeHistory(params: TradeHistoryParams = {}): Promise<TradeHistoryResponse> {
  const searchParams = new URLSearchParams();

  if (params.symbol) searchParams.set('symbol', params.symbol);
  if (params.side) searchParams.set('side', params.side);
  if (params.status) searchParams.set('status', params.status);
  if (params.date_from) searchParams.set('date_from', params.date_from);
  if (params.date_to) searchParams.set('date_to', params.date_to);
  if (params.limit !== undefined) searchParams.set('limit', String(params.limit));
  if (params.offset !== undefined) searchParams.set('offset', String(params.offset));

  const query = searchParams.toString();
  const path = `/trades${query ? `?${query}` : ''}`;
  return fetchJSON<TradeHistoryResponse>(path);
}
