/** API client for the momentum trading system backend. */

const BASE_URL = '/api';

async function fetchJSON<T>(path: string): Promise<T> {
  const response = await fetch(`${BASE_URL}${path}`);
  if (!response.ok) {
    const detail = await response.text().catch(() => response.statusText);
    throw new Error(`API ${path} failed (${response.status}): ${detail}`);
  }
  return response.json() as Promise<T>;
}

export { fetchJSON };
