import { useCallback, useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Droplets, RotateCcw, SlidersHorizontal } from 'lucide-react';
import { extractApiError, postSimulate } from '../api/client';
import type { RegionMeta, SimulateResponse } from '../types/api';
import {
  Badge,
  Card,
  CardHeader,
  ErrorBanner,
  SectionHeading,
  statusTone,
} from '../components/ui';

function extractProbs(pred: Record<string, unknown>, prefix: string): Record<string, number> {
  const out: Record<string, number> = {};
  for (const [k, v] of Object.entries(pred)) {
    if (k.startsWith(prefix) && typeof v === 'number') {
      const label = k
        .slice(prefix.length)
        .replace(/_/g, ' ')
        .replace(/\b\w/g, (ch) => ch.toUpperCase());
      out[label] = Number((v * 100).toFixed(1));
    }
  }
  return out;
}

export default function SimulatorPage({
  region,
  selectedDistrictId,
  onSelectDistrict,
}: {
  region: RegionMeta | null;
  selectedDistrictId: string;
  onSelectDistrict: (id: string) => void;
}) {
  const districts = region?.districts ?? [];
  const [districtId, setDistrictId] = useState<string>(selectedDistrictId || districts[0]?.id || 'up_meerut');

  const [rainfallDelta, setRainfallDelta] = useState<number>(0);
  const [tempDelta, setTempDelta] = useState<number>(0);
  const [moistureDelta, setMoistureDelta] = useState<number>(0);
  const [zeroTillage, setZeroTillage] = useState<boolean>(false);

  const [data, setData] = useState<SimulateResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (selectedDistrictId && selectedDistrictId !== districtId) {
      setDistrictId(selectedDistrictId);
    }
  }, [selectedDistrictId, districtId]);

  const runSim = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const resp = await postSimulate({
        base_state: { district_id: districtId || 'up_meerut' },
        rainfall_delta: rainfallDelta,
        temp_delta: tempDelta,
        soil_moisture_delta: moistureDelta,
        zero_tillage_enabled: zeroTillage,
      });
      setData(resp);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  }, [districtId, rainfallDelta, tempDelta, moistureDelta, zeroTillage]);

  // Debounce slider updates slightly so dragging stays snappy
  useEffect(() => {
    const timer = setTimeout(() => {
      void runSim();
    }, 180);
    return () => clearTimeout(timer);
  }, [runSim]);

  const reset = () => {
    setRainfallDelta(0);
    setTempDelta(0);
    setMoistureDelta(0);
    setZeroTillage(false);
  };

  const probShiftData = data
    ? (() => {
        const b = extractProbs(data.baseline_risk_prediction, 'prob_');
        const s = extractProbs(data.simulated_risk_prediction, 'prob_');
        return Object.keys(b).map((label) => ({
          name: label,
          Baseline: b[label] ?? 0,
          Simulated: s[label] ?? 0,
        }));
      })()
    : [];

  return (
    <div>
      <SectionHeading
        title="What-If Irrigation Simulator"
        description="Perturb rainfall, ambient temperature, root-zone moisture, and zero-tillage crop residue cover (−22% ET₀) to inspect real-time risk probability shifts and estimated water savings."
        actions={
          <>
            <select
              aria-label="Select base district"
              value={districtId}
              onChange={(e) => {
                setDistrictId(e.target.value);
                onSelectDistrict(e.target.value);
              }}
              className="rounded-lg border border-[#D8D4CA] bg-white px-3 py-2 text-sm text-slate-800 focus:outline-none focus:ring-2 focus:ring-[#4A7C59]/40"
            >
              {districts.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} ({d.soil_texture} · {d.assigned_crop})
                </option>
              ))}
            </select>
            <button
              type="button"
              onClick={reset}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#D8D4CA] bg-white hover:bg-[#F0EEE8] px-3 py-2 text-xs font-medium text-slate-700 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" /> Reset
            </button>
          </>
        }
      />

      {/* Interactive Sliders */}
      <Card className="p-5 mb-5">
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-500 mb-4">
          <SlidersHorizontal className="w-3.5 h-3.5 text-[#4A7C59]" /> Scenario Shock Controls
          {loading && <span className="ml-auto text-[11px] font-normal normal-case text-slate-400">Updating…</span>}
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6 items-center">
          <div>
            <div className="flex justify-between text-xs mb-1.5">
              <span className="font-medium text-slate-700">Rainfall Shock</span>
              <span className="font-mono font-semibold text-[#2C6E91]">
                {rainfallDelta >= 0 ? '+' : ''}{rainfallDelta} mm
              </span>
            </div>
            <input
              type="range"
              min={-15}
              max={50}
              step={1}
              value={rainfallDelta}
              onChange={(e) => setRainfallDelta(Number(e.target.value))}
              className="w-full agri-slider"
            />
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1.5">
              <span className="font-medium text-slate-700">Temperature Spike</span>
              <span className="font-mono font-semibold text-[#B45309]">
                {tempDelta >= 0 ? '+' : ''}{tempDelta.toFixed(1)} °C
              </span>
            </div>
            <input
              type="range"
              min={-6}
              max={10}
              step={0.5}
              value={tempDelta}
              onChange={(e) => setTempDelta(Number(e.target.value))}
              className="w-full agri-slider"
            />
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1.5">
              <span className="font-medium text-slate-700">Soil Moisture Delta</span>
              <span className="font-mono font-semibold text-[#2D5A3D]">
                {moistureDelta >= 0 ? '+' : ''}{moistureDelta.toFixed(1)}%
              </span>
            </div>
            <input
              type="range"
              min={-15}
              max={15}
              step={0.5}
              value={moistureDelta}
              onChange={(e) => setMoistureDelta(Number(e.target.value))}
              className="w-full agri-slider"
            />
          </div>

          <div className="rounded-lg border border-[#D2E2D5] bg-[#EEF4EF]/60 p-3">
            <label className="flex items-start gap-2.5 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={zeroTillage}
                onChange={(e) => setZeroTillage(e.target.checked)}
                className="accent-[#2D5A3D] mt-0.5 w-4 h-4 rounded"
              />
              <div>
                <div className="text-xs font-semibold text-[#21442D]">Zero-Tillage Residue Cover</div>
                <div className="text-[11px] text-slate-600">−22% ET₀ loss, +2.5% moisture</div>
              </div>
            </label>
          </div>
        </div>
      </Card>

      {error && <ErrorBanner message={error} onRetry={runSim} />}

      {data && (
        <div className="space-y-5">
          {/* Baseline vs Simulated Summary Cards */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <Card className="p-5">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                Baseline Prediction
              </div>
              <div className="mt-2 flex items-center gap-2">
                <Badge tone={statusTone(String(data.baseline_risk_prediction.predicted_label))}>
                  {String(data.baseline_risk_prediction.predicted_label)}
                </Badge>
                <span className="font-mono text-sm font-semibold text-slate-700">
                  {(Number(data.baseline_risk_prediction.confidence) * 100).toFixed(1)}%
                </span>
              </div>
              <p className="mt-2 text-xs text-slate-500">
                irrigation_status: <strong className="text-slate-700">{String(data.baseline_irrigation_status.predicted_label)}</strong>
              </p>
            </Card>

            <Card className="p-5 border-[#C6DBC9]">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                Simulated Prediction
              </div>
              <div className="mt-2 flex items-center gap-2">
                <Badge tone={statusTone(String(data.simulated_risk_prediction.predicted_label))}>
                  {String(data.simulated_risk_prediction.predicted_label)}
                </Badge>
                <span className="font-mono text-sm font-semibold text-slate-700">
                  {(Number(data.simulated_risk_prediction.confidence) * 100).toFixed(1)}%
                </span>
              </div>
              <p className="mt-2 text-xs text-slate-500">
                irrigation_status: <strong className="text-slate-700">{String(data.simulated_irrigation_status.predicted_label)}</strong>
              </p>
            </Card>

            <Card className="p-5 bg-[#EEF4EF]/55 border-[#C6DBC9]">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-[#21442D] flex items-center gap-1.5">
                <Droplets className="w-3.5 h-3.5" /> Estimated Water Saved
              </div>
              <div className="mt-1.5 font-mono text-3xl font-semibold text-[#2D5A3D] tabular-nums">
                {data.estimated_water_saved_pct.toFixed(1)}%
              </div>
              <p className="mt-1 text-xs text-slate-600">
                This cycle vs. fixed-schedule baseline irrigation
              </p>
            </Card>
          </div>

          {/* Probability Shift Chart + Feature Deltas */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <Card className="lg:col-span-7">
              <CardHeader
                title="Baseline vs. Simulated Probability Shift"
                subtitle="Legacy 4-class calibrated risk probabilities (%)"
              />
              <div className="p-4 h-[310px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={probShiftData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#ECE9E1" />
                    <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#334155' }} />
                    <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11, fill: '#64748B' }} />
                    <Tooltip
                      formatter={(v) => `${Number(v).toFixed(1)}%`}
                      contentStyle={{ borderColor: '#E2DFD7', borderRadius: 10, fontSize: 12 }}
                    />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Bar dataKey="Baseline" fill="#94A3B8" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Simulated" fill="#2D5A3D" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <Card className="lg:col-span-5">
              <CardHeader
                title="Feature Delta Table"
                subtitle="Recomputed daily & 3-day rolling hydro-meteorological features"
              />
              <div className="overflow-x-auto">
                <table className="w-full text-xs sm:text-sm text-left">
                  <thead>
                    <tr className="bg-[#F7F6F2] text-[11px] uppercase tracking-wider text-slate-500 border-b border-[#E2DFD7]">
                      <th className="py-2.5 px-4 font-semibold">Feature</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Baseline</th>
                      <th className="py-2.5 px-3 font-semibold text-right">Simulated</th>
                      <th className="py-2.5 px-4 font-semibold text-right">Delta</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#EFEDE6]">
                    {data.feature_deltas.map((d) => (
                      <tr key={d.feature} className="hover:bg-[#FAF9F5]">
                        <td className="py-2 px-4 font-mono text-xs text-slate-700">{d.feature}</td>
                        <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-600">{d.baseline.toFixed(2)}</td>
                        <td className="py-2 px-3 text-right font-mono tabular-nums font-medium text-slate-900">{d.simulated.toFixed(2)}</td>
                        <td
                          className={`py-2 px-4 text-right font-mono tabular-nums font-semibold ${
                            d.change > 0
                              ? 'text-[#2D5A3D]'
                              : d.change < 0
                                ? 'text-[#B5452E]'
                                : 'text-slate-400'
                          }`}
                        >
                          {d.change > 0 ? '+' : ''}
                          {d.change.toFixed(2)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          </div>
        </div>
      )}
    </div>
  );
}
