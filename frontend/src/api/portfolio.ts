import type { PortfolioHoldings } from '../types/portfolio.ts';
import { fetchJSON } from './client.ts';

/** Fetch current portfolio holdings from the backend API. */
export async function getPortfolioHoldings(): Promise<PortfolioHoldings> {
  return fetchJSON<PortfolioHoldings>('/portfolio/holdings');
}
