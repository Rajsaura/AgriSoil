import { useCallback, useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Legend,
  Line,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  AlertTriangle,
  CloudRain,
  Droplets,
  Gauge,
  Sprout,
  Thermometer,
  Waves,
} from 'lucide-react';
import { extractApiError, fetchOverview } from '../api/client';
import type { OverviewResponse, RegionMeta } from '../types/api';
import {
  Badge,
  Card,
  CardHeader,
  cgwbTone,
  ErrorBanner,
  formatShortLabel,
  KpiCard,
  LoadingSkeleton,
  SectionHeading,
  statusTone,
} from '../components/ui';

const STATUS_COLORS: Record<string, string> = {
  'Under-Irrigated': '#B5452E',
  Optimal: '#2D5A3D',
  'Over-Irrigated': '#2C6E91',
};

const STRESS_META: { key: keyof OverviewResponse['stress_counts_window']; label: string; color: string; desc: string }[] = [
  { key: 'salinity_risk', label: 'Salinity Risk', color: '#B45309', desc: 'EC ≥ 2.2 dS/m' },
  { key: 'alkalinity_risk', label: 'Alkalinity Risk', color: '#9A3412', desc: 'pH ≥ 8.4' },
  { key: 'groundwater_stress', label: 'Groundwater Stress', color: '#B5452E', desc: 'CGWB Over-Exploited' },
  { key: 'moisture_depletion_stress', label: 'Moisture Depletion', color: '#7C5E10', desc: 'Depletion ≥ 65% TAW' },
];

export default function OverviewPage({
  region,
  selectedDistrictId,
  onSelectDistrict,
}: {
  region: RegionMeta | null;
  selectedDistrictId: string;
  onSelectDistrict: (id: string) => void;
}) {
  const [windowDays, setWindowDays] = useState<number>(180);
  const [data, setData] = useState<OverviewResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const resp = await fetchOverview(selectedDistrictId || null, windowDays);
      setData(resp);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  }, [selectedDistrictId, windowDays]);

  useEffect(() => {
    void load();
  }, [load]);

  const districts = region?.districts ?? [];

  const statusData = data
    ? Object.entries(data.irrigation_status_distribution).map(([name, value]) => ({
        name,
        value,
        color: STATUS_COLORS[name] ?? '#64748B',
      }))
    : [];

  const stressData = data
    ? STRESS_META.map((item) => ({
        name: item.label,
        windowDays: data.stress_counts_window[item.key],
        totalDays: data.stress_counts_total[item.key],
        desc: item.desc,
        color: item.color,
      }))
    : [];

  const trendSample = data
    ? data.trend_series.map((p) => ({
        ...p,
        shortDate: p.date.slice(5),
      }))
    : [];

  return (
    <div>
      <SectionHeading
        title="Overview & Hydro-Agronomic Status"
        description={
          region
            ? `${region.name} (${region.agro_zone}) — live summary from cached Open-Meteo weather and simulated soil-water balance series.`
            : 'Regional and district-level soil moisture, evaporative demand, and stress monitoring.'
        }
        actions={
          <>
            <select
              aria-label="Select district scope"
              value={selectedDistrictId}
              onChange={(e) => onSelectDistrict(e.target.value)}
              className="rounded-lg border border-[#D8D4CA] bg-white px-3 py-2 text-sm text-slate-800 focus:outline-none focus:ring-2 focus:ring-[#4A7C59]/40"
            >
              <option value="">All Districts (Regional Mean)</option>
              {districts.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} ({d.soil_texture})
                </option>
              ))}
            </select>
            <div className="inline-flex rounded-lg border border-[#D8D4CA] bg-white p-0.5 text-xs">
              {[90, 180, 365].map((days) => (
                <button
                  key={days}
                  type="button"
                  onClick={() => setWindowDays(days)}
                  className={`px-2.5 py-1.5 rounded-md font-medium transition-colors cursor-pointer ${
                    windowDays === days
                      ? 'bg-[#2D5A3D] text-white'
                      : 'text-slate-600 hover:bg-[#F0EEE8]'
                  }`}
                >
                  {days}d
                </button>
              ))}
            </div>
          </>
        }
      />

      {error && <ErrorBanner message={error} onRetry={load} />}
      {loading && !error && <LoadingSkeleton rows={2} />}

      {!loading && !error && data && (
        <div className="space-y-5">
          {/* Context Ribbon */}
          <Card className="px-5 py-3 flex flex-wrap items-center justify-between gap-3 bg-[#FCFBF8]">
            <div className="flex flex-wrap items-center gap-2 text-xs text-slate-600">
              <span className="font-semibold text-slate-800">
                {data.kpis.scope === 'district'
                  ? `${data.kpis.district_name} District`
                  : 'All 8 Western UP Districts'}
              </span>
              <span className="text-slate-300">|</span>
              <span>Latest date: <strong className="font-mono text-slate-800">{data.kpis.latest_date}</strong></span>
              <span className="text-slate-300">|</span>
              <span>Window: <strong>{data.window_days} days</strong></span>
              {data.kpis.soil_texture && (
                <Badge tone="sage">Texture: {data.kpis.soil_texture}</Badge>
              )}
              {data.kpis.crop_type && (
                <Badge tone="neutral">
                  <Sprout className="w-3 h-3" /> {data.kpis.crop_type}
                </Badge>
              )}
              {data.kpis.cgwb_status && (
                <Badge tone={cgwbTone(data.kpis.cgwb_status)}>
                  CGWB {data.kpis.cgwb_status} ({data.kpis.extraction_pct}%)
                </Badge>
              )}
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              {data.kpis.latest_irrigation_status && (
                <Badge tone={statusTone(data.kpis.latest_irrigation_status)}>
                  {data.kpis.latest_irrigation_status}
                </Badge>
              )}
              {data.kpis.latest_urgency && (
                <Badge
                  tone={
                    data.kpis.latest_urgency === 'High'
                      ? 'terracotta'
                      : data.kpis.latest_urgency === 'Medium'
                        ? 'amber'
                        : 'forest'
                  }
                >
                  Urgency: {data.kpis.latest_urgency}
                </Badge>
              )}
            </div>
          </Card>

          {/* KPI Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-5 gap-4">
            <KpiCard
              label="Latest Soil Moisture"
              value={`${data.kpis.latest_soil_moisture_pct.toFixed(1)}%`}
              subtext={`Window avg: ${data.kpis.avg_soil_moisture_pct.toFixed(1)}% v/v`}
              icon={<Droplets className="w-4 h-4" />}
              tone="forest"
            />
            <KpiCard
              label="Avg Reference ET₀"
              value={`${data.kpis.avg_et0_mm.toFixed(2)} mm`}
              subtext="Daily Penman-Monteith (Real)"
              icon={<Waves className="w-4 h-4" />}
              tone="water"
            />
            <KpiCard
              label="Cumulative Rainfall"
              value={`${data.kpis.total_rainfall_mm.toFixed(0)} mm`}
              subtext={`Over trailing ${data.window_days} days (Real)`}
              icon={<CloudRain className="w-4 h-4" />}
              tone="water"
            />
            <KpiCard
              label="Mean Temperature"
              value={`${data.kpis.avg_temp_c.toFixed(1)} °C`}
              subtext="Open-Meteo daily mean (Real)"
              icon={<Thermometer className="w-4 h-4" />}
              tone="amber"
            />
            <KpiCard
              label="Soil EC / pH"
              value={`${data.kpis.avg_soil_ec_ds_m.toFixed(2)} dS/m`}
              subtext={`Mean soil pH: ${data.kpis.avg_soil_ph.toFixed(2)} (Simulated)`}
              icon={<Gauge className="w-4 h-4" />}
              tone={data.kpis.avg_soil_ec_ds_m >= 2.0 ? 'amber' : 'default'}
            />
          </div>

          {/* Dual-Axis Trend Chart */}
          <Card>
            <CardHeader
              title="Soil Moisture vs. Rainfall & Reference ET₀"
              subtitle={`Trailing ${data.window_days} days — left axis: volumetric moisture (% v/v); right axis: rainfall & ET₀ (mm/day)`}
            />
            <div className="p-4 h-[360px]">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={trendSample} margin={{ top: 10, right: 16, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#ECE9E1" />
                  <XAxis
                    dataKey="shortDate"
                    tick={{ fontSize: 11, fill: '#64748B' }}
                    minTickGap={24}
                  />
                  <YAxis
                    yAxisId="left"
                    tick={{ fontSize: 11, fill: '#2D5A3D' }}
                    label={{ value: 'Moisture (%)', angle: -90, position: 'insideLeft', style: { fontSize: 11, fill: '#2D5A3D' } }}
                  />
                  <YAxis
                    yAxisId="right"
                    orientation="right"
                    tick={{ fontSize: 11, fill: '#2C6E91' }}
                    label={{ value: 'Rain / ET₀ (mm)', angle: 90, position: 'insideRight', style: { fontSize: 11, fill: '#2C6E91' } }}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#FFFFFF',
                      borderColor: '#E2DFD7',
                      borderRadius: 10,
                      fontSize: 12,
                    }}
                    labelFormatter={(_, payload) => payload?.[0]?.payload?.date ?? ''}
                  />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Bar
                    yAxisId="right"
                    dataKey="rainfall_mm"
                    name="Rainfall (mm)"
                    fill="#7EB0C9"
                    fillOpacity={0.55}
                    barSize={4}
                    radius={[2, 2, 0, 0]}
                  />
                  <Line
                    yAxisId="right"
                    type="monotone"
                    dataKey="et0_mm"
                    name="ET₀ (mm/day)"
                    stroke="#C26A1B"
                    strokeWidth={1.6}
                    strokeDasharray="4 3"
                    dot={false}
                  />
                  <Line
                    yAxisId="left"
                    type="monotone"
                    dataKey="soil_moisture_pct"
                    name="Soil Moisture (%)"
                    stroke="#2D5A3D"
                    strokeWidth={2.4}
                    dot={false}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </Card>

          {/* Bottom Split: Status Distribution & Active Soil Stress Counts */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <Card>
              <CardHeader
                title="Decoupled Irrigation Status Distribution"
                subtitle={`Record counts across ${data.total_records.toLocaleString()} daily observations (excludes salinity override)`}
              />
              <div className="p-4 grid grid-cols-1 sm:grid-cols-2 gap-4 items-center">
                <div className="h-[240px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Pie
                        data={statusData}
                        dataKey="value"
                        nameKey="name"
                        innerRadius={56}
                        outerRadius={88}
                        paddingAngle={2}
                      >
                        {statusData.map((entry) => (
                          <Cell key={entry.name} fill={entry.color} />
                        ))}
                      </Pie>
                      <Tooltip
                        formatter={(val) => `${Number(val).toLocaleString()} rows`}
                        contentStyle={{ borderColor: '#E2DFD7', borderRadius: 10, fontSize: 12 }}
                      />
                    </PieChart>
                  </ResponsiveContainer>
                </div>
                <div className="space-y-3">
                  {statusData.map((entry) => {
                    const pct = data.total_records > 0 ? (entry.value / data.total_records) * 100 : 0;
                    return (
                      <div key={entry.name} className="space-y-1">
                        <div className="flex items-center justify-between text-xs">
                          <span className="flex items-center gap-2 font-medium text-slate-700">
                            <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: entry.color }} />
                            {entry.name}
                          </span>
                          <span className="font-mono text-slate-600 tabular-nums">
                            {entry.value.toLocaleString()} ({pct.toFixed(1)}%)
                          </span>
                        </div>
                        <div className="h-2 rounded-full bg-[#F0EEE8] overflow-hidden">
                          <div
                            className="h-full rounded-full"
                            style={{ width: `${pct}%`, backgroundColor: entry.color }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </Card>

            <Card>
              <CardHeader
                title="Soil Stress Indicator Prevalence"
                subtitle={`Multi-flag record-day counts in trailing ${data.window_days} days vs. full history`}
              />
              <div className="p-4">
                <div className="h-[205px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={stressData} layout="vertical" margin={{ top: 4, right: 20, left: 10, bottom: 4 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#ECE9E1" horizontal={false} />
                      <XAxis type="number" tick={{ fontSize: 11, fill: '#64748B' }} />
                      <YAxis
                        type="category"
                        dataKey="name"
                        width={126}
                        tick={{ fontSize: 11, fill: '#334155' }}
                      />
                      <Tooltip
                        formatter={(val) => `${Number(val).toLocaleString()} record-days`}
                        contentStyle={{ borderColor: '#E2DFD7', borderRadius: 10, fontSize: 12 }}
                      />
                      <Bar dataKey="windowDays" name={`Last ${data.window_days}d`} radius={[0, 5, 5, 0]} barSize={18}>
                        {stressData.map((item) => (
                          <Cell key={item.name} fill={item.color} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <div className="mt-3 pt-3 border-t border-[#EFEDE6] flex flex-wrap items-center gap-2">
                  <span className="text-xs font-medium text-slate-500 flex items-center gap-1">
                    <AlertTriangle className="w-3.5 h-3.5 text-[#B45309]" />
                    Active on latest date:
                  </span>
                  {data.active_latest_flags.length > 0 ? (
                    data.active_latest_flags.map((flag) => (
                      <Badge key={flag} tone={flag === 'groundwater_stress' ? 'terracotta' : 'amber'}>
                        {formatShortLabel(flag)}
                      </Badge>
                    ))
                  ) : (
                    <Badge tone="forest">None active</Badge>
                  )}
                </div>
              </div>
            </Card>
          </div>
        </div>
      )}
    </div>
  );
}
