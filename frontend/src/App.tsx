import AlertsPanel from './components/AlertsPanel.tsx';
import ExecutionLogs from './components/ExecutionLogs.tsx';
import LogsPanel from './components/LogsPanel.tsx';
import PortfolioHoldings from './components/PortfolioHoldings.tsx';
import RetryStatusPanel from './components/RetryStatus.tsx';
import TradeHistory from './components/TradeHistory.tsx';

export default function App() {
  return (
    <div className="app">
      <header className="app-header">
        <h1>Momentum Trading Dashboard</h1>
      </header>
      <main className="app-main">
        <AlertsPanel />
        <PortfolioHoldings />
        <RetryStatusPanel />
        <TradeHistory />
        <ExecutionLogs />
        <LogsPanel />
      </main>
    </div>
  );
}
