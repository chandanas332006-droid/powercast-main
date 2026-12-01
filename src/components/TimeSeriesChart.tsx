import React, { useMemo, useState } from 'react';

interface SeriesInput {
  name: string;
  color: string;
  values: number[];
  dashed?: boolean;
}

interface ThresholdLine {
  label: string;
  value: number;
  color: string;
}

interface ForecastExtension {
  label: string;
  color: string;
  points: Array<{ offsetSteps: number; value: number; tag: string }>;
}

interface TimeSeriesChartProps {
  title: string;
  unit: string;
  xLabels: string[];
  series: SeriesInput[];
  thresholds?: ThresholdLine[];
  forecast?: ForecastExtension;
  height?: number;
}

export const TimeSeriesChart: React.FC<TimeSeriesChartProps> = ({
  title,
  unit,
  xLabels,
  series,
  thresholds = [],
  forecast,
  height = 250,
}) => {
  const [hoverIndex, setHoverIndex] = useState<number | null>(null);

  const width = 760;
  const padLeft = 62;
  const padRight = forecast ? 84 : 24;
  const padTop = 18;
  const padBottom = 32;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const extraCols = forecast
    ? Math.max(...forecast.points.map((p) => p.offsetSteps), 0)
    : 0;
  const totalSlots = Math.max(2, xLabels.length + extraCols);

  const { minY, maxY } = useMemo(() => {
    const allVals: number[] = [];
    series.forEach((s) => allVals.push(...s.values));
    thresholds.forEach((t) => allVals.push(t.value));
    if (forecast) {
      forecast.points.forEach((p) => allVals.push(p.value));
    }
    if (allVals.length === 0) return { minY: 0, maxY: 100 };
    const rawMin = Math.min(...allVals);
    const rawMax = Math.max(...allVals);
    const span = Math.max(1, rawMax - rawMin);
    return {
      minY: Math.max(0, rawMin - span * 0.08),
      maxY: rawMax + span * 0.1,
    };
  }, [series, thresholds, forecast]);

  const xFor = (idx: number) => padLeft + (idx / Math.max(1, totalSlots - 1)) * plotW;
  const yFor = (val: number) =>
    padTop + plotH - ((val - minY) / Math.max(1e-6, maxY - minY)) * plotH;

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => minY + (maxY - minY) * f);

  const xTickIndices = useMemo(() => {
    const n = xLabels.length;
    if (n <= 1) return [0];
    return [0, Math.floor((n - 1) * 0.25), Math.floor((n - 1) * 0.5), Math.floor((n - 1) * 0.75), n - 1];
  }, [xLabels]);

  const lastHistIdx = Math.max(0, xLabels.length - 1);
  const lastHistVal = series[0]?.values[lastHistIdx] ?? 0;

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-4">
      <div className="flex items-center justify-between gap-4 mb-3">
        <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
        <div className="flex items-center gap-4 text-xs text-slate-600">
          {series.map((s) => (
            <span key={s.name} className="flex items-center gap-1.5 whitespace-nowrap">
              <span
                className="inline-block w-3 h-0.5"
                style={{
                  backgroundColor: s.color,
                  borderTop: s.dashed ? `2px dashed ${s.color}` : undefined,
                }}
              />
              {s.name}
            </span>
          ))}
          {forecast && (
            <span className="flex items-center gap-1.5 whitespace-nowrap">
              <span className="inline-block w-3 h-0.5" style={{ backgroundColor: forecast.color }} />
              {forecast.label}
            </span>
          )}
        </div>
      </div>

      <div className="relative w-full">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-auto select-none"
          onMouseLeave={() => setHoverIndex(null)}
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const relX = ((e.clientX - rect.left) / rect.width) * width;
            const slot = Math.round(((relX - padLeft) / plotW) * (totalSlots - 1));
            if (slot >= 0 && slot < xLabels.length) {
              setHoverIndex(slot);
            } else {
              setHoverIndex(null);
            }
          }}
        >
          {/* Horizontal gridlines */}
          {yTicks.map((tv, i) => {
            const y = yFor(tv);
            return (
              <g key={i}>
                <line x1={padLeft} y1={y} x2={width - padRight} y2={y} stroke="#E2E8F0" strokeWidth="1" />
                <text
                  x={padLeft - 8}
                  y={y + 4}
                  textAnchor="end"
                  className="fill-slate-500 font-mono text-[10px]"
                >
                  {tv >= 1000 ? `${(tv / 1000).toFixed(1)}k` : tv.toFixed(0)}
                </text>
              </g>
            );
          })}

          {/* Threshold lines */}
          {thresholds.map((t) => {
            const y = yFor(t.value);
            return (
              <g key={t.label}>
                <line
                  x1={padLeft}
                  y1={y}
                  x2={width - padRight}
                  y2={y}
                  stroke={t.color}
                  strokeWidth="1.2"
                  strokeDasharray="4 4"
                />
                <text
                  x={width - padRight + 4}
                  y={y + 3}
                  className="font-mono text-[10px]"
                  fill={t.color}
                >
                  {t.label}
                </text>
              </g>
            );
          })}

          {/* Data series */}
          {series.map((s) => {
            const d = s.values
              .map((v, idx) => `${idx === 0 ? 'M' : 'L'} ${xFor(idx).toFixed(1)} ${yFor(v).toFixed(1)}`)
              .join(' ');
            return (
              <path
                key={s.name}
                d={d}
                fill="none"
                stroke={s.color}
                strokeWidth={s.dashed ? 1.6 : 2}
                strokeDasharray={s.dashed ? '5 4' : undefined}
              />
            );
          })}

          {/* Optional +15m / +30m forecast trajectory */}
          {forecast && forecast.points.length > 0 && (
            <g>
              <path
                d={[
                  `M ${xFor(lastHistIdx).toFixed(1)} ${yFor(lastHistVal).toFixed(1)}`,
                  ...forecast.points.map(
                    (p) =>
                      `L ${xFor(lastHistIdx + p.offsetSteps).toFixed(1)} ${yFor(p.value).toFixed(1)}`
                  ),
                ].join(' ')}
                fill="none"
                stroke={forecast.color}
                strokeWidth="2.2"
                strokeDasharray="4 3"
              />
              {forecast.points.map((p) => {
                const cx = xFor(lastHistIdx + p.offsetSteps);
                const cy = yFor(p.value);
                return (
                  <g key={p.tag}>
                    <circle cx={cx} cy={cy} r="4" fill={forecast.color} />
                    <text
                      x={cx + 6}
                      y={cy + 3}
                      className="font-mono text-[10px] font-medium"
                      fill={forecast.color}
                    >
                      {p.tag}
                    </text>
                  </g>
                );
              })}
            </g>
          )}

          {/* X-axis labels */}
          {xTickIndices.map((idx) => (
            <text
              key={idx}
              x={xFor(idx)}
              y={height - 10}
              textAnchor="middle"
              className="fill-slate-500 font-mono text-[10px]"
            >
              {xLabels[idx]}
            </text>
          ))}

          {/* Hover cursor */}
          {hoverIndex !== null && series[0]?.values[hoverIndex] !== undefined && (
            <g>
              <line
                x1={xFor(hoverIndex)}
                y1={padTop}
                x2={xFor(hoverIndex)}
                y2={padTop + plotH}
                stroke="#94A3B8"
                strokeWidth="1"
              />
              <circle
                cx={xFor(hoverIndex)}
                cy={yFor(series[0].values[hoverIndex])}
                r="4"
                fill={series[0].color}
              />
            </g>
          )}
        </svg>

        {hoverIndex !== null && series[0]?.values[hoverIndex] !== undefined && (
          <div className="mt-2 flex flex-wrap items-center gap-4 text-xs text-slate-600 border-t border-slate-100 pt-2 font-mono tabular-nums">
            <span className="font-semibold text-slate-900">{xLabels[hoverIndex]}</span>
            {series.map((s) => (
              <span key={s.name}>
                {s.name}:{' '}
                <strong className="text-slate-900">
                  {s.values[hoverIndex]?.toLocaleString(undefined, { maximumFractionDigits: 2 })} {unit}
                </strong>
              </span>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
