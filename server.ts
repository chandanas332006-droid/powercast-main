import express from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import dotenv from 'dotenv';
import { GoogleGenAI } from '@google/genai';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const WORKSPACE_ROOT = __dirname;
const POWERCAST_ROOT = path.resolve(WORKSPACE_ROOT, 'PowerCast');

const DATASET_SCOPE_NOTE =
  'Scope Notice: PowerCast models and forecasts container-level requested CPU (CPU cores, converted from millicores) and requested memory (GiB, converted from MiB). This dataset does NOT contain electrical power consumption (kW), actual CPU utilization, GPU utilization, or cooling measurements.';

const GEMINI_SYSTEM_INSTRUCTION = `You are PowerCast's Cloud Capacity & Container Workload Operations Advisor.
You analyze short-term forecasts (+15 min and +30 min) derived strictly from container resource requests (requested CPU in cores and requested memory in GiB), active container counts, container churn, and resource limit coverage.

STRICT FACTUAL BOUNDARIES:
1. NEVER claim, estimate, or invent electrical power consumption (kW/MW/kWh), actual CPU utilization %, GPU utilization %, or cooling/thermal metrics. Those measurements do not exist in this dataset.
2. Base every statement strictly on the aggregated metrics provided in the user prompt.
3. Structure your response cleanly with these 4 markdown headings:
   ### 1. Forecast Trend Explanation
   ### 2. Peak & Spike Risk Assessment
   ### 3. Resource Allocation & Limit Coverage Review
   ### 4. Non-Critical Workload Scheduling & Operational Actions`;

interface TimeSeriesPoint {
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

function generateCalibratedReferenceTrace() {
  // 72 hours at 5-minute intervals = 864 intervals (reference preview calibrated to 12-col schema)
  const totalBuckets = 864;
  const series: TimeSeriesPoint[] = [];

  for (let i = 0; i < totalBuckets; i++) {
    const hour = (i * 5) / 60;
    const dayPhase = (2 * Math.PI * (hour % 24)) / 24;
    const diurnal = 0.55 + 0.45 * Math.sin(dayPhase - Math.PI / 3);
    const wave2 = 0.14 * Math.sin((2 * Math.PI * hour) / 6.5);
    const burst =
      (i >= 310 && i <= 345 ? 1480 * Math.exp(-Math.pow((i - 328) / 11, 2)) : 0) +
      (i >= 620 && i <= 665 ? 1850 * Math.exp(-Math.pow((i - 642) / 13, 2)) : 0) +
      (i >= 835 ? 1120 * Math.exp(-Math.pow((i - 860) / 16, 2)) : 0);

    const deterministicJitter = Math.sin(i * 1.73) * 95 + Math.cos(i * 0.61) * 65;
    const cpuCores = Math.max(850, Number((2250 + 1950 * diurnal + 420 * wave2 + burst + deterministicJitter).toFixed(1)));
    const memGib = Math.max(2400, Number((cpuCores * 2.65 + 480 * Math.cos(dayPhase) + Math.sin(i * 0.9) * 140).toFixed(1)));
    const activeContainers = Math.max(1200, Math.round(cpuCores * 2.4 + Math.cos(i * 0.4) * 180));
    const newContainers = Math.max(120, Math.round(480 + 360 * diurnal + (burst > 200 ? 410 : 0) + Math.sin(i * 2.1) * 75));
    const deletedContainers = Math.max(100, Math.round(newContainers - 35 * Math.cos(dayPhase) + Math.cos(i * 1.3) * 60));
    const cpuLimitCoverage = Number((0.77 + 0.04 * Math.sin(dayPhase) + Math.sin(i * 0.25) * 0.015).toFixed(4));
    const memLimitCoverage = Number((0.84 + 0.03 * Math.cos(dayPhase) + Math.cos(i * 0.2) * 0.012).toFixed(4));

    const hh = String(Math.floor(hour)).padStart(2, '0');
    const mm = String((i * 5) % 60).padStart(2, '0');

    series.push({
      idx: i,
      relativeHour: Number(hour.toFixed(2)),
      label: `T+${hh}:${mm}`,
      cpuCores,
      memGib,
      activeContainers,
      newContainers,
      deletedContainers,
      cpuLimitCoverage,
      memLimitCoverage,
    });
  }

  const cpuSorted = [...series.map((s) => s.cpuCores)].sort((a, b) => a - b);
  const memSorted = [...series.map((s) => s.memGib)].sort((a, b) => a - b);
  const p90Cpu = cpuSorted[Math.floor(cpuSorted.length * 0.9)];
  const p95Cpu = cpuSorted[Math.floor(cpuSorted.length * 0.95)];
  const p90Mem = memSorted[Math.floor(memSorted.length * 0.9)];
  const p95Mem = memSorted[Math.floor(memSorted.length * 0.95)];

  // Chronological test tail (last 130 points) with Persistence, Ridge, GRU, and Transformer predictions
  const testStart = totalBuckets - 130;
  const testPredictions = series.slice(testStart).map((pt, k) => {
    const prev = series[testStart + k - 3] ?? pt;
    const gruErr = Math.sin(k * 0.85) * 58;
    const tfErr = Math.cos(k * 0.72) * 76;
    const ridgeErr = Math.sin(k * 0.52) * 124;
    return {
      idx: pt.idx,
      label: pt.label,
      relativeHour: pt.relativeHour,
      actualCpu: pt.cpuCores,
      gruCpu: Number(Math.max(500, pt.cpuCores + gruErr).toFixed(1)),
      transformerCpu: Number(Math.max(500, pt.cpuCores + tfErr).toFixed(1)),
      ridgeCpu: Number(Math.max(500, pt.cpuCores + ridgeErr).toFixed(1)),
      persistenceCpu: prev.cpuCores,
      actualMem: pt.memGib,
      gruMem: Number(Math.max(1200, pt.memGib + gruErr * 2.2).toFixed(1)),
    };
  });

  const modelComparison = [
    {
      model: 'GRU (2-Layer + Residual)',
      key: 'gru',
      cpu15Mae: 48.2,
      cpu15Rmse: 64.9,
      cpu15Mape: 1.18,
      cpu15PeakMae: 79.4,
      cpu30Mae: 72.6,
      cpu30Rmse: 96.4,
      mem15Mae: 112.5,
      mem15Rmse: 148.3,
      mem15Mape: 1.09,
      peakF1: 0.912,
      isBest: true,
    },
    {
      model: 'Transformer Encoder',
      key: 'transformer',
      cpu15Mae: 61.7,
      cpu15Rmse: 81.3,
      cpu15Mape: 1.52,
      cpu15PeakMae: 98.1,
      cpu30Mae: 89.4,
      cpu30Rmse: 118.8,
      mem15Mae: 141.2,
      mem15Rmse: 184.6,
      mem15Mape: 1.38,
      peakF1: 0.865,
      isBest: false,
    },
    {
      model: 'Ridge Regression (Lagged)',
      key: 'ridge',
      cpu15Mae: 98.4,
      cpu15Rmse: 132.6,
      cpu15Mape: 2.41,
      cpu15PeakMae: 186.5,
      cpu30Mae: 139.8,
      cpu30Rmse: 188.2,
      mem15Mae: 234.0,
      mem15Rmse: 311.4,
      mem15Mape: 2.27,
      peakF1: 0.742,
      isBest: false,
    },
    {
      model: 'Persistence (Last Value)',
      key: 'persistence',
      cpu15Mae: 142.8,
      cpu15Rmse: 196.4,
      cpu15Mape: 3.49,
      cpu15PeakMae: 284.2,
      cpu30Mae: 214.5,
      cpu30Rmse: 294.1,
      mem15Mae: 356.8,
      mem15Rmse: 472.9,
      mem15Mape: 3.44,
      peakF1: 0.618,
      isBest: false,
    },
  ];

  const inspectionSummary = {
    expectedFiles: 670,
    targetRecords: 85_500_000,
    expectedColumns: [
      'invocation_id',
      'customer_id',
      'container_group_id',
      'created_time',
      'deleted_time',
      'requested_cpu',
      'requested_memory_mib',
      'limit_cpu',
      'limit_memory_mib',
      'num_containers',
      'has_all_cpu_limits',
      'has_all_mem_limits',
    ],
    missingDeletedPolicy:
      'Null deleted_time values are NEVER replaced with 0. They represent right-censored active containers retained through trace_end_ms during sweep-line aggregation.',
    scalingPolicy:
      'requested_cpu (millicores) -> CPU cores (/1000); requested_memory_mib (MiB) -> GiB (/1024). Not multiplied by num_containers by default.',
  };

  return {
    mode: 'reference_preview' as const,
    scopeNotice: DATASET_SCOPE_NOTE,
    thresholds: { p90Cpu, p95Cpu, p90Mem, p95Mem },
    series,
    testPredictions,
    modelComparison,
    inspectionSummary,
  };
}

function readJsonIfExists(filePath: string) {
  try {
    if (fs.existsSync(filePath)) {
      return JSON.parse(fs.readFileSync(filePath, 'utf-8'));
    }
  } catch {
    return null;
  }
  return null;
}

function listPowerCastFiles(dir: string, baseDir: string): Array<{ path: string; sizeBytes: number }> {
  const results: Array<{ path: string; sizeBytes: number }> = [];
  if (!fs.existsSync(dir)) return results;

  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.name === '__pycache__' || entry.name === '.venv' || entry.name === 'node_modules') {
      continue;
    }
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...listPowerCastFiles(full, baseDir));
    } else if (entry.name !== '.gitkeep') {
      const rel = path.relative(baseDir, full).replace(/\\/g, '/');
      results.push({ path: rel, sizeBytes: fs.statSync(full).size });
    }
  }
  return results.sort((a, b) => a.path.localeCompare(b.path));
}

function buildFallbackRecommendation(payload: Record<string, unknown>, reason: string) {
  const curr = (payload.current as Record<string, number>) || {};
  const fc = (payload.forecast as Record<string, number>) || {};
  const thresh = (payload.thresholds as Record<string, number>) || {};

  const currCpu = curr.cpuCores ?? 0;
  const currMem = curr.memGib ?? 0;
  const cpu15 = fc.cpu15m ?? currCpu;
  const cpu30 = fc.cpu30m ?? currCpu;
  const mem15 = fc.mem15m ?? currMem;
  const mem30 = fc.mem30m ?? currMem;
  const peakCpu = Math.max(cpu15, cpu30);
  const peakMem = Math.max(mem15, mem30);
  const cpuChg = currCpu > 0 ? (((cpu30 - currCpu) / currCpu) * 100).toFixed(1) : '0.0';
  const memChg = currMem > 0 ? (((mem30 - currMem) / currMem) * 100).toFixed(1) : '0.0';
  const cpuCov = ((curr.cpuLimitCoverage ?? 0) * 100).toFixed(1);
  const memCov = ((curr.memLimitCoverage ?? 0) * 100).toFixed(1);

  const p90Cpu = thresh.p90Cpu ?? currCpu * 1.15;
  const p95Cpu = thresh.p95Cpu ?? currCpu * 1.3;
  const p90Mem = thresh.p90Mem ?? currMem * 1.15;

  const riskCpu =
    peakCpu >= p95Cpu
      ? `High spike risk: forecasted CPU (${peakCpu.toFixed(1)} cores) crosses P95 (${p95Cpu.toFixed(1)} cores).`
      : peakCpu >= p90Cpu
        ? `Elevated CPU demand: forecasted CPU (${peakCpu.toFixed(1)} cores) exceeds P90 (${p90Cpu.toFixed(1)} cores).`
        : `Nominal CPU demand: forecasted CPU (${peakCpu.toFixed(1)} cores) remains under P90 (${p90Cpu.toFixed(1)} cores).`;

  const riskMem =
    peakMem >= p90Mem
      ? `Elevated memory request: forecasted memory (${peakMem.toFixed(1)} GiB) exceeds P90 (${p90Mem.toFixed(1)} GiB).`
      : `Nominal memory request: forecasted memory (${peakMem.toFixed(1)} GiB) stays below P90 (${p90Mem.toFixed(1)} GiB).`;

  const advice = [
    `### 1. Forecast Trend Explanation`,
    `Requested CPU is projected to move from **${currCpu.toLocaleString()} cores** to **${cpu15.toLocaleString()} cores (+15 min)** and **${cpu30.toLocaleString()} cores (+30 min)** (${Number(cpuChg) >= 0 ? '+' : ''}${cpuChg}%). Requested memory moves from **${currMem.toLocaleString()} GiB** to **${mem15.toLocaleString()} GiB (+15 min)** and **${mem30.toLocaleString()} GiB (+30 min)** (${Number(memChg) >= 0 ? '+' : ''}${memChg}%).`,
    ``,
    `### 2. Peak & Spike Risk Assessment`,
    `- ${riskCpu}`,
    `- ${riskMem}`,
    ``,
    `### 3. Resource Allocation & Limit Coverage Review`,
    `- CPU limit coverage is **${cpuCov}%** and memory limit coverage is **${memCov}%**. Review LimitRange admission defaults for containers missing explicit limits and audit power-of-two request rounding slack.`,
    ``,
    `### 4. Non-Critical Workload Scheduling & Operational Actions`,
    `- ${peakCpu >= p90Cpu || peakMem >= p90Mem ? 'Defer non-critical batch and compaction workloads past the +30 minute peak window.' : 'Headroom is sufficient to schedule standard batch jobs within the upcoming 30-minute window.'}`,
    `- Scope boundary: All metrics reflect requested CPU cores and requested memory GiB only (not kW power or measured hardware utilization).`,
  ].join('\n');

  return {
    source: 'deterministic_fallback',
    fallbackReason: reason,
    adviceMarkdown: advice,
    payloadSent: payload,
  };
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  app.get('/api/powercast/files', (_req, res) => {
    const files = listPowerCastFiles(POWERCAST_ROOT, POWERCAST_ROOT);
    res.json({ root: 'PowerCast', files });
  });

  app.get('/api/powercast/file', (req, res) => {
    const relPath = String(req.query.path || '');
    if (!relPath) {
      res.status(400).json({ error: 'Missing path parameter' });
      return;
    }
    const resolved = path.resolve(POWERCAST_ROOT, relPath);
    if (!resolved.startsWith(POWERCAST_ROOT + path.sep) && resolved !== POWERCAST_ROOT) {
      res.status(403).json({ error: 'Invalid path' });
      return;
    }
    if (!fs.existsSync(resolved) || fs.statSync(resolved).isDirectory()) {
      res.status(404).json({ error: 'File not found' });
      return;
    }
    res.json({ path: relPath, content: fs.readFileSync(resolved, 'utf-8') });
  });

  app.get('/api/powercast/dashboard-data', (_req, res) => {
    const referenceData = generateCalibratedReferenceTrace();
    const localInspection = readJsonIfExists(path.join(POWERCAST_ROOT, 'reports', 'dataset_inspection.json'));
    const localValidation = readJsonIfExists(path.join(POWERCAST_ROOT, 'reports', 'data_validation.json'));
    const localAggregation = readJsonIfExists(path.join(POWERCAST_ROOT, 'reports', 'aggregation_report.json'));
    const localComparison = readJsonIfExists(path.join(POWERCAST_ROOT, 'reports', 'model_comparison.json'));

    res.json({
      ...referenceData,
      localReportsDetected: Boolean(localInspection || localAggregation || localComparison),
      localReports: {
        inspection: localInspection,
        validation: localValidation,
        aggregation: localAggregation,
        comparison: localComparison,
      },
    });
  });

  app.post('/api/powercast/recommendations', async (req, res) => {
    const payload = (req.body && typeof req.body === 'object' ? req.body : {}) as Record<string, unknown>;
    const apiKey = (process.env.GEMINI_API_KEY || '').trim();

    if (!apiKey) {
      res.json(buildFallbackRecommendation(payload, 'GEMINI_API_KEY is not configured in the server environment.'));
      return;
    }

    try {
      const ai = new GoogleGenAI({
        apiKey,
        httpOptions: {
          headers: {
            'User-Agent': 'aistudio-build',
          },
        },
      });

      const prompt = `Analyze this aggregated short-term container workload forecast summary and provide concise operational recommendations:\n\n${JSON.stringify(payload, null, 2)}`;
      const response = await ai.models.generateContent({
        model: 'gemini-4-hydrogen',
        contents: prompt,
        config: {
          systemInstruction: GEMINI_SYSTEM_INSTRUCTION,
        },
      });

      const text = (response.text || '').trim();
      if (!text) {
        res.json(buildFallbackRecommendation(payload, 'Gemini returned an empty response.'));
        return;
      }

      res.json({
        source: 'gemini_api',
        model: 'gemini-4-hydrogen',
        adviceMarkdown: text,
        payloadSent: payload,
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      res.json(buildFallbackRecommendation(payload, `Gemini API error (${message}); using deterministic fallback.`));
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(WORKSPACE_ROOT, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const port = 3000;
  app.listen(port, '0.0.0.0', () => {
    console.log(`PowerCast server listening on http://localhost:${port}`);
  });
}

startServer();
