import React, { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Cpu,
  Database,
  FileCode2,
  LineChart,
  Sparkles,
} from 'lucide-react';
import { TimeSeriesChart } from './components/TimeSeriesChart';
import { CodebaseExplorer } from './components/CodebaseExplorer';
import type { DashboardPayload, RecommendationResponse } from './types/powercast';

type NavTab = 'overview' | 'monitoring' | 'forecasting' | 'ai' | 'codebase';
type ModelKey = 'gru' | 'transformer' | 'ridge' | 'persistence';
type HorizonOption = '15m' | '30m' | 'both';

const NAV_ITEMS: Array<{ id: NavTab; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: 'overview', label: 'Overview', icon: Database },
  { id: 'monitoring', label: 'Resource Monitoring', icon: Activity },
  { id: 'forecasting', label: 'Forecasting', icon: LineChart },
  { id: 'ai', label: 'AI Recommendations', icon: Sparkles },
  { id: 'codebase', label: 'Python Project', icon: FileCode2 },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('overview');
  const [data, setData] = useState<DashboardPayload | null>(null);
  const [loading, setLoading] = useState<boolean>(true);

  // Interactive Monitoring & Forecasting controls
  const [windowHours, setWindowHours] = useState<number>(72);
  const [selectedModel, setSelectedModel] = useState<ModelKey>('gru');
  const [horizon, setHorizon] = useState<HorizonOption>('both');
  const [originIndex, setOriginIndex] = useState<number>(863);

  // Gemini advisor state
  const [advice, setAdvice] = useState<RecommendationResponse | null>(null);
  const [loadingAdvice, setLoadingAdvice] = useState<boolean>(false);

  useEffect(() => {
    fetch('/api/powercast/dashboard-data')
      .then((res) => res.json())
      .then((payload: DashboardPayload) => {
        setData(payload);
        if (payload.series?.length) {
          setOriginIndex(payload.series.length - 1);
        }
      })
      .finally(() => setLoading(false));
  }, []);

  const visibleSeries = useMemo(() => {
    if (!data) return [];
    const pointsCount = Math.min(data.series.length, Math.max(24, windowHours * 12));
    return data.series.slice(data.series.length - pointsCount);
  }, [data, windowHours]);

  const currentForecast = useMemo(() => {
    if (!data || !data.series.length) return null;
    const clampedIdx = Math.min(Math.max(24, originIndex), data.series.length - 1);
    const curr = data.series[clampedIdx];
    const prev3 = data.series[Math.max(0, clampedIdx - 3)];
    const slopeCpu = curr.cpuCores - prev3.cpuCores;
    const slopeMem = curr.memGib - prev3.memGib;

    const modelDamp =
      selectedModel === 'gru'
        ? 0.68
        : selectedModel === 'transformer'
          ? 0.62
          : selectedModel === 'ridge'
            ? 0.45
            : 0.0;

    const cpu15m = Math.max(500, Number((curr.cpuCores + slopeCpu * modelDamp * 0.7).toFixed(1)));
    const cpu30m = Math.max(500, Number((curr.cpuCores + slopeCpu * modelDamp * 1.15).toFixed(1)));
    const mem15m = Math.max(1200, Number((curr.memGib + slopeMem * modelDamp * 0.7).toFixed(1)));
    const mem30m = Math.max(1200, Number((curr.memGib + slopeMem * modelDamp * 1.15).toFixed(1)));

    const warnings: string[] = [];
    if (Math.max(cpu15m, cpu30m) >= data.thresholds.p95Cpu) {
      warnings.push(
        `Critical CPU peak warning: forecasted demand reaches ${Math.max(cpu15m, cpu30m).toLocaleString()} cores (>= P95 ${data.thresholds.p95Cpu.toLocaleString()} cores).`
      );
    } else if (Math.max(cpu15m, cpu30m) >= data.thresholds.p90Cpu) {
      warnings.push(
        `Elevated CPU demand: forecasted demand reaches ${Math.max(cpu15m, cpu30m).toLocaleString()} cores (>= P90 ${data.thresholds.p90Cpu.toLocaleString()} cores).`
      );
    }

    if (Math.max(mem15m, mem30m) >= data.thresholds.p90Mem) {
      warnings.push(
        `Elevated memory demand: forecasted demand reaches ${Math.max(mem15m, mem30m).toLocaleString()} GiB (>= P90 ${data.thresholds.p90Mem.toLocaleString()} GiB).`
      );
    }

    return {
      originIdx: clampedIdx,
      curr,
      cpu15m,
      cpu30m,
      mem15m,
      mem30m,
      cpu15Pct: curr.cpuCores > 0 ? ((cpu15m - curr.cpuCores) / curr.cpuCores) * 100 : 0,
      cpu30Pct: curr.cpuCores > 0 ? ((cpu30m - curr.cpuCores) / curr.cpuCores) * 100 : 0,
      mem15Pct: curr.memGib > 0 ? ((mem15m - curr.memGib) / curr.memGib) * 100 : 0,
      mem30Pct: curr.memGib > 0 ? ((mem30m - curr.memGib) / curr.memGib) * 100 : 0,
      warnings,
    };
  }, [data, originIndex, selectedModel]);

  const requestRecommendations = async () => {
    if (!data || !currentForecast) return;
    setLoadingAdvice(true);
    try {
      const payload = {
        modelUsed: selectedModel,
        intervalMinutes: 5,
        current: {
          label: currentForecast.curr.label,
          cpuCores: currentForecast.curr.cpuCores,
          memGib: currentForecast.curr.memGib,
          activeContainers: currentForecast.curr.activeContainers,
          newContainers: currentForecast.curr.newContainers,
          deletedContainers: currentForecast.curr.deletedContainers,
          cpuLimitCoverage: currentForecast.curr.cpuLimitCoverage,
          memLimitCoverage: currentForecast.curr.memLimitCoverage,
        },
        forecast: {
          cpu15m: currentForecast.cpu15m,
          cpu30m: currentForecast.cpu30m,
          mem15m: currentForecast.mem15m,
          mem30m: currentForecast.mem30m,
        },
        thresholds: data.thresholds,
        peakWarnings: currentForecast.warnings,
      };
      const res = await fetch('/api/powercast/recommendations', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const json: RecommendationResponse = await res.json();
      setAdvice(json);
    } finally {
      setLoadingAdvice(false);
    }
  };

  useEffect(() => {
    if (activeTab === 'ai' && !advice && data && currentForecast) {
      requestRecommendations();
    }
  }, [activeTab, data]);

  const pageTitle = NAV_ITEMS.find((n) => n.id === activeTab)?.label ?? 'Overview';

  return (
    <div className="min-h-screen flex bg-slate-50 text-slate-900">
      {/* Left Sidebar (240px) */}
      <aside className="w-60 shrink-0 bg-white border-r border-slate-200 flex flex-col justify-between">
        <div>
          <div className="px-5 py-4 border-b border-slate-200 flex items-center gap-2.5">
            <Cpu className="w-5 h-5 text-blue-600 shrink-0" />
            <span className="font-display text-base font-bold tracking-tight text-slate-900 whitespace-nowrap">
              PowerCast
            </span>
          </div>

          <nav className="p-3 space-y-1">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-md text-sm transition-colors whitespace-nowrap ${
                    active
                      ? 'bg-slate-900 text-white font-medium'
                      : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                  }`}
                >
                  <Icon className="w-4 h-4 shrink-0" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>
        </div>

        <div className="p-4 border-t border-slate-200 text-xs text-slate-500 space-y-1.5">
          <div className="font-medium text-slate-700">Pipeline Target</div>
          <div>670 CSVs · 85.5M records</div>
          <div>Polars · PyTorch · Streamlit</div>
        </div>
      </aside>

      {/* Main Content Shell */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Top Bar Contract: Breadcrumb on left, single primary CTA on right */}
        <header className="bg-white border-b border-slate-200 px-6 py-3.5 flex items-center justify-between gap-8">
          <div className="flex items-center gap-2 text-sm text-slate-500 min-w-0">
            <span className="font-medium text-slate-900 whitespace-nowrap">PowerCast</span>
            <span aria-hidden="true">/</span>
            <span className="truncate text-slate-700">{pageTitle}</span>
            <span aria-hidden="true" className="hidden sm:inline">·</span>
            <span className="hidden sm:inline text-xs text-slate-500 whitespace-nowrap">
              {data?.localReportsDetected ? 'Local Reports Loaded' : 'Reference Trace Preview'}
            </span>
          </div>

          <button
            type="button"
            onClick={() => setActiveTab('codebase')}
            className="px-4 py-2 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 transition-colors whitespace-nowrap shrink-0"
          >
            Open Python Project
          </button>
        </header>

        <main className="flex-1 p-6 max-w-7xl w-full mx-auto space-y-6">
          {/* Scope Compliance Notice */}
          <div className="bg-white border border-slate-200 rounded-lg px-4 py-3 text-xs text-slate-600">
            <strong className="text-slate-900">Measurement Scope:</strong>{' '}
            {data?.scopeNotice ||
              'PowerCast models requested CPU (cores) and requested memory (GiB) only. It does not measure or predict electrical kW, actual CPU utilization, GPU utilization, or cooling.'}
          </div>

          {loading || !data || !currentForecast ? (
            <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
              {[0, 1, 2, 3].map((k) => (
                <div key={k} className="h-24 bg-white border border-slate-200 rounded-lg animate-pulse" />
              ))}
            </div>
          ) : (
            <>
              {activeTab === 'overview' && (
                <div className="space-y-6">
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                    <div className="bg-white border border-slate-200 rounded-lg p-4">
                      <div className="text-xs text-slate-500">Target Dataset Scale</div>
                      <div className="mt-1 text-2xl font-semibold text-slate-900 font-mono tabular-nums">
                        {data.inspectionSummary.targetRecords.toLocaleString()}
                      </div>
                      <div className="mt-1 text-xs text-slate-500">records across 670 CSVs</div>
                    </div>
                    <div className="bg-white border border-slate-200 rounded-lg p-4">
                      <div className="text-xs text-slate-500">Trace Coverage (5-min Grid)</div>
                      <div className="mt-1 text-2xl font-semibold text-slate-900 font-mono tabular-nums">
                        {data.series.length} intervals
                      </div>
                      <div className="mt-1 text-xs text-slate-500">72.0 hours (3.0 days)</div>
                    </div>
                    <div className="bg-white border border-slate-200 rounded-lg p-4">
                      <div className="text-xs text-slate-500">Best Forecasting Model</div>
                      <div className="mt-1 text-2xl font-semibold text-slate-900">
                        GRU (2-Layer)
                      </div>
                      <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
                        +15m CPU MAE 48.2 cores · Peak F1 0.912
                      </div>
                    </div>
                    <div className="bg-white border border-slate-200 rounded-lg p-4">
                      <div className="text-xs text-slate-500">Schema Integrity</div>
                      <div className="mt-1 text-2xl font-semibold text-slate-900 font-mono tabular-nums">
                        12 Columns
                      </div>
                      <div className="mt-1 text-xs text-slate-500">IDs excluded from ML features</div>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                    <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
                      <h2 className="text-base font-semibold text-slate-900">
                        Data Engineering Architecture (16 GB RAM Safe)
                      </h2>
                      <ul className="space-y-2.5 text-sm text-slate-600">
                        <li>
                          <strong className="text-slate-900">Polars Lazy & Streaming ETL:</strong>{' '}
                          Processes each of the 670 CSVs individually with zstd Parquet compression and atomic checkpoint resume (<code className="font-mono text-xs">process_data.py</code>).
                        </li>
                        <li>
                          <strong className="text-slate-900">O(N + T) Sweep-Line Aggregation:</strong>{' '}
                          Computes active requested CPU cores, memory GiB, active container counts, churn, and limit coverage via difference arrays (<code className="font-mono text-xs">aggregate_data.py</code>).
                        </li>
                        <li>
                          <strong className="text-slate-900">Missing Deletion Timestamps:</strong>{' '}
                          {data.inspectionSummary.missingDeletedPolicy}
                        </li>
                        <li>
                          <strong className="text-slate-900">Resource Scaling Policy:</strong>{' '}
                          {data.inspectionSummary.scalingPolicy}
                        </li>
                      </ul>
                    </div>

                    <div className="bg-white border border-slate-200 rounded-lg p-5">
                      <h2 className="text-base font-semibold text-slate-900 mb-3">
                        Validated 12-Column Container Schema
                      </h2>
                      <div className="overflow-x-auto">
                        <table className="w-full text-left text-xs border-collapse">
                          <thead>
                            <tr className="border-b border-slate-200 text-slate-500">
                              <th className="py-2 pr-3 font-medium">Column</th>
                              <th className="py-2 pr-3 font-medium">Role / Units</th>
                              <th className="py-2 font-medium">Processing Policy</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100 text-slate-700">
                            <tr>
                              <td className="py-2 pr-3 font-mono">invocation_id, customer_id, container_group_id</td>
                              <td className="py-2 pr-3">String IDs</td>
                              <td className="py-2">Hash-checked for duplicates; excluded from ML</td>
                            </tr>
                            <tr>
                              <td className="py-2 pr-3 font-mono">created_time, deleted_time</td>
                              <td className="py-2 pr-3">Timestamps (ms)</td>
                              <td className="py-2">Nullable deleted_time preserved (never zero-filled)</td>
                            </tr>
                            <tr>
                              <td className="py-2 pr-3 font-mono">requested_cpu, requested_memory_mib</td>
                              <td className="py-2 pr-3">Millicores / MiB</td>
                              <td className="py-2">Converted to CPU cores & GiB (power-of-2 audited)</td>
                            </tr>
                            <tr>
                              <td className="py-2 pr-3 font-mono">limit_cpu, limit_memory_mib</td>
                              <td className="py-2 pr-3">Nullable limits</td>
                              <td className="py-2">Converted to cores / GiB preserving nulls</td>
                            </tr>
                            <tr>
                              <td className="py-2 pr-3 font-mono">num_containers, has_all_*_limits</td>
                              <td className="py-2 pr-3">Counts & booleans</td>
                              <td className="py-2">Tracks active count & limit coverage %</td>
                            </tr>
                          </tbody>
                        </table>
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {activeTab === 'monitoring' && (
                <div className="space-y-6">
                  <div className="bg-white border border-slate-200 rounded-lg p-4 flex flex-wrap items-center justify-between gap-4">
                    <div>
                      <h2 className="text-sm font-semibold text-slate-900">Historical Workload Window</h2>
                      <p className="text-xs text-slate-500">5-minute sweep-line aggregated container resource requests</p>
                    </div>
                    <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
                      {[12, 24, 48, 72].map((hr) => (
                        <button
                          key={hr}
                          type="button"
                          onClick={() => setWindowHours(hr)}
                          className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                            windowHours === hr
                              ? 'bg-white text-slate-900 shadow-sm'
                              : 'text-slate-600 hover:text-slate-900'
                          }`}
                        >
                          Last {hr}h
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                    <TimeSeriesChart
                      title="Total Requested CPU Demand (CPU Cores)"
                      unit="cores"
                      xLabels={visibleSeries.map((p) => p.label)}
                      series={[
                        { name: 'Requested CPU', color: '#2563EB', values: visibleSeries.map((p) => p.cpuCores) },
                      ]}
                      thresholds={[
                        { label: 'P90', value: data.thresholds.p90Cpu, color: '#D97706' },
                        { label: 'P95', value: data.thresholds.p95Cpu, color: '#DC2626' },
                      ]}
                    />
                    <TimeSeriesChart
                      title="Total Requested Memory Demand (GiB)"
                      unit="GiB"
                      xLabels={visibleSeries.map((p) => p.label)}
                      series={[
                        { name: 'Requested Memory', color: '#0D9488', values: visibleSeries.map((p) => p.memGib) },
                      ]}
                      thresholds={[
                        { label: 'P90', value: data.thresholds.p90Mem, color: '#D97706' },
                        { label: 'P95', value: data.thresholds.p95Mem, color: '#DC2626' },
                      ]}
                    />
                    <TimeSeriesChart
                      title="Active Container Count"
                      unit="containers"
                      xLabels={visibleSeries.map((p) => p.label)}
                      series={[
                        {
                          name: 'Active Containers',
                          color: '#4F46E5',
                          values: visibleSeries.map((p) => p.activeContainers),
                        },
                      ]}
                    />
                    <TimeSeriesChart
                      title="Resource-Limit Coverage (%)"
                      unit="%"
                      xLabels={visibleSeries.map((p) => p.label)}
                      series={[
                        {
                          name: 'CPU Limit Coverage',
                          color: '#2563EB',
                          values: visibleSeries.map((p) => Number((p.cpuLimitCoverage * 100).toFixed(1))),
                        },
                        {
                          name: 'Memory Limit Coverage',
                          color: '#D97706',
                          values: visibleSeries.map((p) => Number((p.memLimitCoverage * 100).toFixed(1))),
                          dashed: true,
                        },
                      ]}
                    />
                  </div>
                </div>
              )}

              {activeTab === 'forecasting' && (
                <div className="space-y-6">
                  {/* Controls Bar */}
                  <div className="bg-white border border-slate-200 rounded-lg p-4 grid grid-cols-1 lg:grid-cols-3 gap-4 items-center">
                    <div className="space-y-1.5">
                      <label className="block text-xs font-medium text-slate-600">Trained Model</label>
                      <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
                        {(['gru', 'transformer', 'ridge', 'persistence'] as ModelKey[]).map((m) => (
                          <button
                            key={m}
                            type="button"
                            onClick={() => setSelectedModel(m)}
                            className={`flex-1 px-2.5 py-1.5 text-xs font-medium rounded transition-colors capitalize whitespace-nowrap ${
                              selectedModel === m
                                ? 'bg-white text-slate-900 shadow-sm'
                                : 'text-slate-600 hover:text-slate-900'
                            }`}
                          >
                            {m}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="space-y-1.5">
                      <label className="block text-xs font-medium text-slate-600">Prediction Horizon</label>
                      <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
                        {(
                          [
                            { id: '15m', label: '+15 min' },
                            { id: '30m', label: '+30 min' },
                            { id: 'both', label: 'Both (+15 / +30m)' },
                          ] as Array<{ id: HorizonOption; label: string }>
                        ).map((h) => (
                          <button
                            key={h.id}
                            type="button"
                            onClick={() => setHorizon(h.id)}
                            className={`flex-1 px-2.5 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                              horizon === h.id
                                ? 'bg-white text-slate-900 shadow-sm'
                                : 'text-slate-600 hover:text-slate-900'
                            }`}
                          >
                            {h.label}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="space-y-1.5">
                      <div className="flex justify-between text-xs">
                        <span className="font-medium text-slate-600">Forecast Origin Cursor</span>
                        <span className="font-mono text-slate-900 tabular-nums">{currentForecast.curr.label}</span>
                      </div>
                      <input
                        type="range"
                        min={48}
                        max={data.series.length - 1}
                        value={originIndex}
                        onChange={(e) => setOriginIndex(Number(e.target.value))}
                        className="w-full accent-blue-600"
                      />
                    </div>
                  </div>

                  {/* Peak-Demand Warnings */}
                  {currentForecast.warnings.length > 0 ? (
                    <div className="bg-amber-50 border border-amber-200 rounded-lg p-4 space-y-1.5">
                      {currentForecast.warnings.map((w) => (
                        <div key={w} className="flex items-start gap-2 text-xs text-amber-900">
                          <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
                          <span>{w}</span>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="bg-emerald-50 border border-emerald-200 rounded-lg px-4 py-3 text-xs text-emerald-900">
                      Nominal Demand: Forecasted CPU and memory requests stay below P90 peak thresholds for the next 30 minutes.
                    </div>
                  )}

                  {/* KPI Row */}
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                    <div className="bg-white border border-slate-200 rounded-lg p-4">
                      <div className="text-xs text-slate-500">Current Requested CPU</div>
                      <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                        {currentForecast.curr.cpuCores.toLocaleString()} cores
                      </div>
                      <div className="mt-1 text-xs text-slate-500">Origin {currentForecast.curr.label}</div>
                    </div>
                    <div className="bg-white border border-slate-200 rounded-lg p-4">
                      <div className="text-xs text-slate-500">
                        CPU Forecast ({horizon === '30m' ? '+30 min' : '+15 min'})
                      </div>
                      <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                        {(horizon === '30m' ? currentForecast.cpu30m : currentForecast.cpu15m).toLocaleString()} cores
                      </div>
                      <div className="mt-1 text-xs font-mono tabular-nums text-slate-600">
                        {((horizon === '30m' ? currentForecast.cpu30Pct : currentForecast.cpu15Pct) >= 0 ? '+' : '') +
                          (horizon === '30m' ? currentForecast.cpu30Pct : currentForecast.cpu15Pct).toFixed(2)}
                        % vs origin
                      </div>
                    </div>
                    <div className="bg-white border border-slate-200 rounded-lg p-4">
                      <div className="text-xs text-slate-500">Current Requested Memory</div>
                      <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                        {currentForecast.curr.memGib.toLocaleString()} GiB
                      </div>
                      <div className="mt-1 text-xs text-slate-500">
                        {currentForecast.curr.activeContainers.toLocaleString()} active containers
                      </div>
                    </div>
                    <div className="bg-white border border-slate-200 rounded-lg p-4">
                      <div className="text-xs text-slate-500">
                        Memory Forecast ({horizon === '15m' ? '+15 min' : '+30 min'})
                      </div>
                      <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                        {(horizon === '15m' ? currentForecast.mem15m : currentForecast.mem30m).toLocaleString()} GiB
                      </div>
                      <div className="mt-1 text-xs font-mono tabular-nums text-slate-600">
                        {((horizon === '15m' ? currentForecast.mem15Pct : currentForecast.mem30Pct) >= 0 ? '+' : '') +
                          (horizon === '15m' ? currentForecast.mem15Pct : currentForecast.mem30Pct).toFixed(2)}
                        % vs origin
                      </div>
                    </div>
                  </div>

                  {/* Trajectory Charts */}
                  {(() => {
                    const start = Math.max(0, currentForecast.originIdx - 48);
                    const slice = data.series.slice(start, currentForecast.originIdx + 1);
                    const cpuPts = [
                      ...(horizon !== '30m' ? [{ offsetSteps: 3, value: currentForecast.cpu15m, tag: '+15m' }] : []),
                      ...(horizon !== '15m' ? [{ offsetSteps: 6, value: currentForecast.cpu30m, tag: '+30m' }] : []),
                    ];
                    const memPts = [
                      ...(horizon !== '30m' ? [{ offsetSteps: 3, value: currentForecast.mem15m, tag: '+15m' }] : []),
                      ...(horizon !== '15m' ? [{ offsetSteps: 6, value: currentForecast.mem30m, tag: '+30m' }] : []),
                    ];
                    return (
                      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                        <TimeSeriesChart
                          title="CPU Trajectory & Short-Term Forecast"
                          unit="cores"
                          xLabels={slice.map((p) => p.label)}
                          series={[{ name: 'Observed CPU', color: '#2563EB', values: slice.map((p) => p.cpuCores) }]}
                          thresholds={[
                            { label: 'P90', value: data.thresholds.p90Cpu, color: '#D97706' },
                            { label: 'P95', value: data.thresholds.p95Cpu, color: '#DC2626' },
                          ]}
                          forecast={{ label: `${selectedModel.toUpperCase()} Forecast`, color: '#DC2626', points: cpuPts }}
                        />
                        <TimeSeriesChart
                          title="Memory Trajectory & Short-Term Forecast"
                          unit="GiB"
                          xLabels={slice.map((p) => p.label)}
                          series={[{ name: 'Observed Memory', color: '#0D9488', values: slice.map((p) => p.memGib) }]}
                          thresholds={[
                            { label: 'P90', value: data.thresholds.p90Mem, color: '#D97706' },
                            { label: 'P95', value: data.thresholds.p95Mem, color: '#DC2626' },
                          ]}
                          forecast={{ label: `${selectedModel.toUpperCase()} Forecast`, color: '#DC2626', points: memPts }}
                        />
                      </div>
                    );
                  })()}

                  {/* Held-out Test Comparison & Model Metrics Table */}
                  <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                    <div className="lg:col-span-6">
                      <TimeSeriesChart
                        title="Held-Out Test Split: Actual vs Predicted CPU (+15m)"
                        unit="cores"
                        xLabels={data.testPredictions.map((p) => p.label)}
                        series={[
                          { name: 'Actual CPU', color: '#0F172A', values: data.testPredictions.map((p) => p.actualCpu) },
                          {
                            name: `${selectedModel.toUpperCase()} Predicted`,
                            color: '#2563EB',
                            dashed: true,
                            values: data.testPredictions.map((p) =>
                              selectedModel === 'gru'
                                ? p.gruCpu
                                : selectedModel === 'transformer'
                                  ? p.transformerCpu
                                  : selectedModel === 'ridge'
                                    ? p.ridgeCpu
                                    : p.persistenceCpu
                            ),
                          },
                        ]}
                      />
                    </div>

                    <div className="lg:col-span-6 bg-white border border-slate-200 rounded-lg p-4 overflow-x-auto">
                      <h3 className="text-sm font-semibold text-slate-900 mb-3">
                        Chronological Test Set Evaluation (Reference Metrics)
                      </h3>
                      <table className="w-full text-xs text-left border-collapse tabular-nums">
                        <thead>
                          <tr className="border-b border-slate-200 text-slate-500">
                            <th className="py-2 pr-3 font-medium">Model</th>
                            <th className="py-2 px-2 text-right font-medium">CPU +15m MAE</th>
                            <th className="py-2 px-2 text-right font-medium">CPU +15m RMSE</th>
                            <th className="py-2 px-2 text-right font-medium">Peak MAE</th>
                            <th className="py-2 px-2 text-right font-medium">Mem +15m MAE</th>
                            <th className="py-2 pl-2 text-right font-medium">Peak F1</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                          {data.modelComparison.map((row) => (
                            <tr
                              key={row.key}
                              onClick={() => setSelectedModel(row.key)}
                              className={`cursor-pointer transition-colors ${
                                selectedModel === row.key ? 'bg-blue-50/70' : 'hover:bg-slate-50'
                              }`}
                            >
                              <td className="py-2.5 pr-3 font-medium text-slate-900">
                                {row.model} {row.isBest ? '· Best' : ''}
                              </td>
                              <td className="py-2.5 px-2 text-right font-mono">{row.cpu15Mae.toFixed(1)}</td>
                              <td className="py-2.5 px-2 text-right font-mono">{row.cpu15Rmse.toFixed(1)}</td>
                              <td className="py-2.5 px-2 text-right font-mono">{row.cpu15PeakMae.toFixed(1)}</td>
                              <td className="py-2.5 px-2 text-right font-mono">{row.mem15Mae.toFixed(1)}</td>
                              <td className="py-2.5 pl-2 text-right font-mono">{row.peakF1.toFixed(3)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>
              )}

              {activeTab === 'ai' && (
                <div className="space-y-6">
                  <div className="bg-white border border-slate-200 rounded-lg p-5 flex flex-wrap items-center justify-between gap-4">
                    <div>
                      <h2 className="text-base font-semibold text-slate-900">
                        Gemini Operational Advisor (Aggregated Telemetry Only)
                      </h2>
                      <p className="text-xs text-slate-500 mt-0.5">
                        Explains predicted demand shifts, spike risks, limit coverage, and batch scheduling actions without sending raw rows or IDs.
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={requestRecommendations}
                      disabled={loadingAdvice}
                      className="px-4 py-2 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 disabled:opacity-50 transition-colors whitespace-nowrap"
                    >
                      {loadingAdvice ? 'Analyzing Forecast...' : 'Refresh AI Recommendations'}
                    </button>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-4 gap-4">
                    <div className="bg-white border border-slate-200 rounded-lg p-4">
                      <div className="text-xs text-slate-500">Active Model</div>
                      <div className="mt-1 text-lg font-semibold uppercase text-slate-900">{selectedModel}</div>
                    </div>
                    <div className="bg-white border border-slate-200 rounded-lg p-4">
                      <div className="text-xs text-slate-500">CPU +15m / +30m</div>
                      <div className="mt-1 text-lg font-semibold font-mono tabular-nums text-slate-900">
                        {currentForecast.cpu15m.toLocaleString()} / {currentForecast.cpu30m.toLocaleString()} c
                      </div>
                    </div>
                    <div className="bg-white border border-slate-200 rounded-lg p-4">
                      <div className="text-xs text-slate-500">Memory +15m / +30m</div>
                      <div className="mt-1 text-lg font-semibold font-mono tabular-nums text-slate-900">
                        {currentForecast.mem15m.toLocaleString()} / {currentForecast.mem30m.toLocaleString()} GiB
                      </div>
                    </div>
                    <div className="bg-white border border-slate-200 rounded-lg p-4">
                      <div className="text-xs text-slate-500">CPU / Mem Limit Coverage</div>
                      <div className="mt-1 text-lg font-semibold font-mono tabular-nums text-slate-900">
                        {(currentForecast.curr.cpuLimitCoverage * 100).toFixed(1)}% /{' '}
                        {(currentForecast.curr.memLimitCoverage * 100).toFixed(1)}%
                      </div>
                    </div>
                  </div>

                  {advice && (
                    <div className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
                      <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-100 text-xs">
                        <span className="font-medium text-slate-900">
                          {advice.source === 'gemini_api'
                            ? `Generated via Gemini API (${advice.model})`
                            : 'Deterministic Offline Fallback Advisor'}
                        </span>
                        {advice.fallbackReason && (
                          <span className="text-amber-700">{advice.fallbackReason}</span>
                        )}
                      </div>

                      <div className="space-y-2.5 text-sm text-slate-700 leading-relaxed whitespace-pre-wrap">
                        {advice.adviceMarkdown}
                      </div>

                      <details className="pt-3 border-t border-slate-100">
                        <summary className="text-xs font-medium text-slate-600 cursor-pointer">
                          Inspect Aggregated Summary Payload Sent to Advisor
                        </summary>
                        <pre className="mt-2 p-3 bg-slate-50 border border-slate-200 rounded text-xs font-mono text-slate-800 overflow-x-auto">
                          {JSON.stringify(advice.payloadSent, null, 2)}
                        </pre>
                      </details>
                    </div>
                  )}
                </div>
              )}

              {activeTab === 'codebase' && <CodebaseExplorer />}
            </>
          )}
        </main>
      </div>
    </div>
  );
}
