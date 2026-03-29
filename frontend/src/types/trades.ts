/** A single executed trade from the execution log. */
export interface TradeRecord {
  timestamp: string;
  symbol: string;
  side: string;
  shares: number;
  dollars: number;
  status: string;
  fill_price: number;
  reason: string;
  error_message: string | null;
  alpaca_order_id: string | null;
  session_id: string;
  event_type: string;
}

/** Paginated trade history response from the API. */
export interface TradeHistoryResponse {
  trades: TradeRecord[];
  total: number;
  offset: number;
  limit: number;
  has_more: boolean;
}

/** Query parameters for filtering trade history. */
export interface TradeHistoryParams {
  symbol?: string;
  side?: string;
  status?: string;
  date_from?: string;
  date_to?: string;
  limit?: number;
  offset?: number;
}
