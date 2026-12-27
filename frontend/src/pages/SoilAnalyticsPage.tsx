import { useCallback, useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts';
import { Activity, AlertOctagon, Layers, Radar } from 'lucide-react';
import { extractApiError, fetchEda } from '../api/client';
import type { EdaResponse, RegionMeta } from '../types/api';
import {
  Badge,
  Card,
  CardHeader,
  ErrorBanner,
  KpiCard,
  LoadingSkeleton,
  SectionHeading,
} from '../components/ui';

const REGIME_COLORS: Record<string, string> = {
  'Fast-Draining / High Evaporation': '#C26A1B',
  'Balanced Regime': '#2D5A3D',
  'High-Moisture / Low Drainage': '#2C6E91',
};

function corrColor(val: number | null): { bg: string; text: string } {
  if (val === null || Number.isNaN(val)) return { bg: '#F7F6F2', text: '#94A3B8' };
  const clamped = Math.max(-1, Math.min(1, val));
  if (clamped >= 0) {
    const alpha = 0.08 + clamped * 0.72;
    return {
      bg: `rgba(45, 90, 61, ${alpha.toFixed(2)})`,
      text: clamped > 0.55 ? '#FFFFFF' : '#1E293B',
    };
  }
  const alpha = 0.08 + Math.abs(clamped) * 0.72;
  return {
    bg: `rgba(181, 69, 46, ${alpha.toFixed(2)})`,
    text: clamped < -0.55 ? '#FFFFFF' : '#1E293B',
  };
}

function shortFeatureName(col: string): string {
  return col
    .replace('soil_moisture_pct', 'moisture')
    .replace('moisture_drying_rate', 'dry_rate')
    .replace('rolling_3d_rain_mm', 'rain_3d')
    .replace('rolling_3d_et0_mm', 'et0_3d')
    .replace('water_balance_3d', 'wb_3d')
    .replace('wind_speed_kmh', 'wind')
    .replace('gw_stress_weight', 'gw_wt')
    .replace('soil_ec_ds_m', 'ec')
    .replace('rainfall_mm', 'rain')
    .replace('et0_mm', 'et0')
    .replace('temp_c', 'temp');
}

export default function SoilAnalyticsPage({
  region,
  selectedDistrictId,
  onSelectDistrict,
}: {
  region: RegionMeta | null;
  selectedDistrictId: string;
  onSelectDistrict: (id: string) => void;
}) {
  const [data, setData] = useState<EdaResponse | null>(null);
  const [decompDays, setDecompDays] = useState<number>(365);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const districts = region?.districts ?? [];

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const resp = await fetchEda(selectedDistrictId || null, decompDays);
      setData(resp);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  }, [selectedDistrictId, decompDays]);

  useEffect(() => {
    void load();
  }, [load]);

  const reasonCounts = data?.anomalies.counts_by_reason ?? {};
  const lagChartData = data
    ? data.lag_correlations.map((l) => ({
        label: `${shortFeatureName(l.driver_day_t)} → ${shortFeatureName(l.target)} (${l.lag_days})`,
        pearson_r: l.pearson_r ?? 0,
        driver: l.driver_day_t,
        target: l.target,
        lag: l.lag_days,
      }))
    : [];

  const pointsByRegime = data
    ? data.clusters.summary.map((s) => ({
        regime: s.regime_name,
        color: REGIME_COLORS[s.regime_name] ?? '#64748B',
        points: data.clusters.sampled_points.filter((p) => p.regime_name === s.regime_name),
      }))
    : [];

  const decompPoints = data
    ? data.seasonal_decomposition.points.map((p) => ({
        ...p,
        shortDate: p.date.slice(5),
      }))
    : [];

  return (
    <div>
      <SectionHeading
        title="Soil Analytics & Intelligent EDA"
        description="Sensor/statistical anomaly detection, correlation heatmap, multi-day weather lag effects, additive seasonal decomposition, and PCA + K-Means soil behaviour regimes."
        actions={
          <>
            <select
              aria-label="Filter EDA by district"
              value={selectedDistrictId}
              onChange={(e) => onSelectDistrict(e.target.value)}
              className="rounded-lg border border-[#D8D4CA] bg-white px-3 py-2 text-sm text-slate-800 focus:outline-none focus:ring-2 focus:ring-[#4A7C59]/40"
            >
              <option value="">All Districts (Decomp: Meerut/default)</option>
              {districts.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} ({d.soil_texture})
                </option>
              ))}
            </select>
            <select
              aria-label="Decomposition window"
              value={decompDays}
              onChange={(e) => setDecompDays(Number(e.target.value))}
              className="rounded-lg border border-[#D8D4CA] bg-white px-3 py-2 text-sm text-slate-800 focus:outline-none focus:ring-2 focus:ring-[#4A7C59]/40"
            >
              <option value={180}>Decomp: 180d</option>
              <option value={365}>Decomp: 365d</option>
              <option value={730}>Decomp: 730d</option>
            </select>
          </>
        }
      />

      {error && <ErrorBanner message={error} onRetry={load} />}
      {loading && !error && <LoadingSkeleton rows={2} />}

      {!loading && !error && data && (
        <div className="space-y-5">
          {/* Anomaly KPIs */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <KpiCard
              label="Total Flagged Anomalies"
              value={data.anomalies.total_flagged.toLocaleString()}
              subtext={`of ${data.anomalies.total_records.toLocaleString()} daily records`}
              icon={<AlertOctagon className="w-4 h-4" />}
              tone="terracotta"
            />
            <KpiCard
              label="Isolation Forest Outliers"
              value={(reasonCounts['Statistical Outlier (IF)'] ?? 0).toLocaleString()}
              subtext="Multivariate moisture/temp/ET₀ outliers"
              icon={<Radar className="w-4 h-4" />}
              tone="amber"
            />
            <KpiCard
              label="Stuck Sensor Readings"
              value={(reasonCounts['Stuck Reading'] ?? 0).toLocaleString()}
              subtext="3-day rolling std < 0.05%"
              icon={<Activity className="w-4 h-4" />}
              tone="water"
            />
            <KpiCard
              label="Sudden Moisture Drops"
              value={(reasonCounts['Sudden Moisture Drop'] ?? 0).toLocaleString()}
              subtext="Single-day Δ < -6.0% v/v"
              icon={<Layers className="w-4 h-4" />}
              tone="forest"
            />
          </div>

          {/* Flagged Events Table */}
          <Card>
            <CardHeader
              title="Recent Flagged Anomaly Events"
              subtitle={`Top ${data.anomalies.recent_flagged.length} most recent anomalies (${data.scope === 'district' ? data.district_name : 'All Districts'})`}
            />
            <div className="overflow-x-auto max-h-[280px] overflow-y-auto">
              <table className="w-full text-xs sm:text-sm text-left">
                <thead className="sticky top-0 bg-[#F7F6F2] text-[11px] uppercase tracking-wider text-slate-500 border-b border-[#E2DFD7]">
                  <tr>
                    <th className="py-2 px-4 font-semibold">Date</th>
                    <th className="py-2 px-3 font-semibold">District</th>
                    <th className="py-2 px-3 font-semibold text-right">Moisture</th>
                    <th className="py-2 px-3 font-semibold text-right">24h Δ</th>
                    <th className="py-2 px-3 font-semibold text-right">Temp</th>
                    <th className="py-2 px-3 font-semibold text-right">ET₀</th>
                    <th className="py-2 px-3 font-semibold">Reason</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#EFEDE6]">
                  {data.anomalies.recent_flagged.length === 0 ? (
                    <tr>
                      <td colSpan={7} className="py-6 text-center text-slate-500">
                        No anomalies flagged in this scope.
                      </td>
                    </tr>
                  ) : (
                    data.anomalies.recent_flagged.map((row, idx) => (
                      <tr key={`${row.district_id}-${row.timestamp}-${idx}`} className="hover:bg-[#FAF9F5]">
                        <td className="py-2 px-4 font-mono text-slate-700">{row.timestamp}</td>
                        <td className="py-2 px-3 text-slate-900 font-medium">{row.district_name}</td>
                        <td className="py-2 px-3 text-right font-mono tabular-nums">{row.soil_moisture_pct.toFixed(2)}%</td>
                        <td className="py-2 px-3 text-right font-mono tabular-nums">
                          {row.moisture_drying_rate >= 0 ? '+' : ''}
                          {row.moisture_drying_rate.toFixed(2)}%
                        </td>
                        <td className="py-2 px-3 text-right font-mono tabular-nums">{row.temp_c.toFixed(1)}°C</td>
                        <td className="py-2 px-3 text-right font-mono tabular-nums">{row.et0_mm.toFixed(2)}</td>
                        <td className="py-2 px-3">
                          <Badge
                            tone={
                              row.anomaly_reason === 'Sudden Moisture Drop'
                                ? 'terracotta'
                                : row.anomaly_reason === 'Stuck Reading'
                                  ? 'water'
                                  : 'amber'
                            }
                          >
                            {row.anomaly_reason}
                          </Badge>
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </Card>

          {/* Correlation Matrix + Lag Effects */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
            <Card className="xl:col-span-7">
              <CardHeader
                title="Feature Correlation Matrix (Pearson r)"
                subtitle="Green = positive correlation, Terracotta = negative correlation"
              />
              <div className="p-4 overflow-x-auto">
                <table className="border-collapse text-[10px] font-mono w-full">
                  <thead>
                    <tr>
                      <th className="p-1 text-left text-slate-500 font-sans font-medium" />
                      {data.correlation_matrix.features.map((f) => (
                        <th key={f} className="p-1 text-slate-600 font-medium whitespace-nowrap align-bottom">
                          <span className="inline-block [writing-mode:vertical-rl] rotate-180 max-h-20">
                            {shortFeatureName(f)}
                          </span>
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {data.correlation_matrix.features.map((rowFeat, rIdx) => (
                      <tr key={rowFeat}>
                        <td className="pr-2 py-0.5 text-slate-700 font-sans whitespace-nowrap text-right text-[11px]">
                          {shortFeatureName(rowFeat)}
                        </td>
                        {data.correlation_matrix.matrix[rIdx].map((val, cIdx) => {
                          const { bg, text } = corrColor(val);
                          return (
                            <td
                              key={`${rIdx}-${cIdx}`}
                              title={`${rowFeat} vs ${data.correlation_matrix.features[cIdx]}: ${val ?? 'N/A'}`}
                              style={{ backgroundColor: bg, color: text }}
                              className="p-1 text-center min-w-[30px] border border-white/60 tabular-nums"
                            >
                              {val !== null ? val.toFixed(1) : '—'}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>

            <Card className="xl:col-span-5">
              <CardHeader
                title="Weather Lag Correlations (t → t+1..t+3)"
                subtitle="Delayed response of soil moisture & drying rate to rainfall and ET₀"
              />
              <div className="p-4">
                <div className="h-[260px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={lagChartData} layout="vertical" margin={{ top: 0, right: 20, left: 10, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#ECE9E1" horizontal={false} />
                      <XAxis type="number" domain={[-0.5, 0.5]} tick={{ fontSize: 10, fill: '#64748B' }} />
                      <YAxis
                        type="category"
                        dataKey="label"
                        width={145}
                        tick={{ fontSize: 10, fill: '#334155' }}
                      />
                      <Tooltip
                        formatter={(v) => Number(v).toFixed(4)}
                        contentStyle={{ borderColor: '#E2DFD7', borderRadius: 10, fontSize: 12 }}
                      />
                      <Bar dataKey="pearson_r" name="Pearson r" fill="#4A7C59" radius={[0, 3, 3, 0]} barSize={12} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <div className="mt-3 max-h-[140px] overflow-y-auto border-t border-[#EFEDE6] pt-2">
                  <table className="w-full text-[11px] font-mono">
                    <tbody>
                      {data.lag_correlations.map((l, i) => (
                        <tr key={i} className="border-b border-[#F3F1EB] last:border-0">
                          <td className="py-1 font-sans text-slate-600">{l.driver_day_t} → {l.target}</td>
                          <td className="py-1 text-center text-slate-500">{l.lag_days}</td>
                          <td className="py-1 text-right font-semibold text-slate-800">
                            {l.pearson_r !== null ? l.pearson_r.toFixed(4) : '—'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </Card>
          </div>

          {/* Seasonal Decomposition */}
          <Card>
            <CardHeader
              title={`Additive Seasonal Soil Moisture Decomposition — ${data.seasonal_decomposition.district_name}`}
              subtitle={`period = ${data.seasonal_decomposition.period} days | trailing ${data.seasonal_decomposition.points.length} daily steps`}
            />
            <div className="p-4 grid grid-cols-1 lg:grid-cols-2 gap-4">
              {[
                { key: 'observed', label: 'Observed Moisture (%)', color: '#1E293B' },
                { key: 'trend', label: 'Trend Component (%)', color: '#2D5A3D' },
                { key: 'seasonal', label: 'Seasonal Cycle (30d)', color: '#C26A1B' },
                { key: 'residual', label: 'Residual Component', color: '#B5452E' },
              ].map((panel) => (
                <div key={panel.key} className="rounded-lg border border-[#EFEDE6] p-3 bg-[#FCFBF8]">
                  <div className="text-xs font-semibold text-slate-700 mb-2">{panel.label}</div>
                  <div className="h-[155px]">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={decompPoints}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#ECE9E1" />
                        <XAxis dataKey="shortDate" tick={{ fontSize: 10, fill: '#64748B' }} minTickGap={30} />
                        <YAxis tick={{ fontSize: 10, fill: '#64748B' }} width={36} domain={['auto', 'auto']} />
                        <Tooltip
                          contentStyle={{ borderColor: '#E2DFD7', borderRadius: 8, fontSize: 11 }}
                          labelFormatter={(_, payload) => payload?.[0]?.payload?.date ?? ''}
                        />
                        <Line
                          type="monotone"
                          dataKey={panel.key}
                          stroke={panel.color}
                          strokeWidth={1.6}
                          dot={false}
                          connectNulls={false}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              ))}
            </div>
          </Card>

          {/* PCA Clusters */}
          <Card>
            <CardHeader
              title="PCA (2D) + K-Means Soil Behaviour Regimes"
              subtitle={`Deterministic sample of ${data.clusters.sampled_points.length} of ${data.clusters.total_points.toLocaleString()} observations`}
            />
            <div className="p-4 space-y-4">
              <div className="h-[340px]">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 10, right: 20, bottom: 10, left: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#ECE9E1" />
                    <XAxis type="number" dataKey="pca_1" name="PC1" tick={{ fontSize: 11, fill: '#64748B' }} />
                    <YAxis type="number" dataKey="pca_2" name="PC2" tick={{ fontSize: 11, fill: '#64748B' }} />
                    <ZAxis range={[22, 22]} />
                    <Tooltip
                      cursor={{ strokeDasharray: '3 3' }}
                      contentStyle={{ borderColor: '#E2DFD7', borderRadius: 10, fontSize: 12 }}
                      formatter={(val, name) => [typeof val === 'number' ? val.toFixed(2) : String(val), String(name)]}
                    />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    {pointsByRegime.map((grp) => (
                      <Scatter
                        key={grp.regime}
                        name={grp.regime}
                        data={grp.points}
                        fill={grp.color}
                        fillOpacity={0.62}
                      />
                    ))}
                  </ScatterChart>
                </ResponsiveContainer>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-xs sm:text-sm text-left">
                  <thead>
                    <tr className="bg-[#F7F6F2] text-[11px] uppercase tracking-wider text-slate-500 border-b border-[#E2DFD7]">
                      <th className="py-2 px-4 font-semibold">Regime</th>
                      <th className="py-2 px-3 font-semibold text-right">Count</th>
                      <th className="py-2 px-3 font-semibold text-right">Share</th>
                      <th className="py-2 px-3 font-semibold text-right">Avg SM (%)</th>
                      <th className="py-2 px-3 font-semibold text-right">Avg 24h Δ</th>
                      <th className="py-2 px-3 font-semibold text-right">Avg ET₀</th>
                      <th className="py-2 px-3 font-semibold text-right">Avg Temp</th>
                      <th className="py-2 px-3 font-semibold text-right">3d WB</th>
                      <th className="py-2 px-3 font-semibold text-right">Avg EC</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#EFEDE6]">
                    {data.clusters.summary.map((s) => (
                      <tr key={s.regime_cluster} className="hover:bg-[#FAF9F5]">
                        <td className="py-2 px-4 font-medium text-slate-800 flex items-center gap-2">
                          <span
                            className="w-2.5 h-2.5 rounded-full shrink-0"
                            style={{ backgroundColor: REGIME_COLORS[s.regime_name] ?? '#64748B' }}
                          />
                          {s.regime_name}
                        </td>
                        <td className="py-2 px-3 text-right font-mono tabular-nums">{s.count.toLocaleString()}</td>
                        <td className="py-2 px-3 text-right font-mono tabular-nums">{s.share_pct.toFixed(1)}%</td>
                        <td className="py-2 px-3 text-right font-mono tabular-nums">{s.soil_moisture_pct.toFixed(2)}</td>
                        <td className="py-2 px-3 text-right font-mono tabular-nums">{s.moisture_drying_rate.toFixed(2)}</td>
                        <td className="py-2 px-3 text-right font-mono tabular-nums">{s.et0_mm.toFixed(2)}</td>
                        <td className="py-2 px-3 text-right font-mono tabular-nums">{s.temp_c.toFixed(1)}</td>
                        <td className="py-2 px-3 text-right font-mono tabular-nums">{s.water_balance_3d.toFixed(2)}</td>
                        <td className="py-2 px-3 text-right font-mono tabular-nums">{s.soil_ec_ds_m.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </Card>
        </div>
      )}
    </div>
  );
}
