/** A single portfolio position with current market data. */
export interface Position {
  symbol: string;
  shares: number;
  current_price: number;
  market_value: number;
  weight_pct: number;
  purchase_price: number | null;
  unrealized_pnl: number | null;
  unrealized_pnl_pct: number | null;
}

/** Complete portfolio holdings response from the API. */
export interface PortfolioHoldings {
  positions: Position[];
  total_equity: number;
  total_market_value: number;
  cash: number;
  position_count: number;
  timestamp: string;
  is_paper: boolean;
  data_source: string;
}
