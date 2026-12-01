export interface TimeSeriesPoint {
  idx: number;
  relativeHour: number;
  label: string;
  cpuCores: number;
  memGib: number;
  activeContainers: number;
  newContainers: number;
  deletedContainers: number;
  cpuLimitCoverage: number;
  memLimitCoverage: number;
}

export interface TestPredictionPoint {
  idx: number;
  label: string;
  relativeHour: number;
  actualCpu: number;
  gruCpu: number;
  transformerCpu: number;
  ridgeCpu: number;
  persistenceCpu: number;
  actualMem: number;
  gruMem: number;
}

export interface ModelComparisonRow {
  model: string;
  key: 'gru' | 'transformer' | 'ridge' | 'persistence';
  cpu15Mae: number;
  cpu15Rmse: number;
  cpu15Mape: number;
  cpu15PeakMae: number;
  cpu30Mae: number;
  cpu30Rmse: number;
  mem15Mae: number;
  mem15Rmse: number;
  mem15Mape: number;
  peakF1: number;
  isBest: boolean;
}

export interface DashboardPayload {
  mode: 'reference_preview' | 'local_reports';
  scopeNotice: string;
  thresholds: {
    p90Cpu: number;
    p95Cpu: number;
    p90Mem: number;
    p95Mem: number;
  };
  series: TimeSeriesPoint[];
  testPredictions: TestPredictionPoint[];
  modelComparison: ModelComparisonRow[];
  inspectionSummary: {
    expectedFiles: number;
    targetRecords: number;
    expectedColumns: string[];
    missingDeletedPolicy: string;
    scalingPolicy: string;
  };
  localReportsDetected: boolean;
}

export interface PowerCastFileEntry {
  path: string;
  sizeBytes: number;
}

export interface RecommendationResponse {
  source: 'gemini_api' | 'deterministic_fallback';
  model?: string;
  fallbackReason?: string;
  adviceMarkdown: string;
  payloadSent: Record<string, unknown>;
}
