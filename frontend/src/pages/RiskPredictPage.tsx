import { useCallback, useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Droplets,
  Play,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import { extractApiError, postPredict } from '../api/client';
import type { FieldStateInput, PredictResponse, RegionMeta } from '../types/api';
import {
  Badge,
  Card,
  CardHeader,
  ErrorBanner,
  SectionHeading,
  statusTone,
} from '../components/ui';

function formatProbKey(key: string): string {
  return key
    .replace(/^prob_/, '')
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

const STRESS_BADGES: {
  key: keyof PredictResponse['soil_stress_flags'];
  label: string;
  rule: string;
}[] = [
  { key: 'salinity_risk', label: 'Salinity', rule: 'EC ≥ 2.2 dS/m' },
  { key: 'alkalinity_risk', label: 'Alkalinity', rule: 'pH ≥ 8.4' },
  { key: 'groundwater_stress', label: 'Groundwater', rule: 'Over-Exploited' },
  { key: 'moisture_depletion_stress', label: 'Moisture Depletion', rule: '≥ 65% TAW' },
];

export default function RiskPredictPage({
  region,
  selectedDistrictId,
  onSelectDistrict,
}: {
  region: RegionMeta | null;
  selectedDistrictId: string;
  onSelectDistrict: (id: string) => void;
}) {
  const districts = region?.districts ?? [];
  const defaultDist = selectedDistrictId || districts[0]?.id || 'up_meerut';

  const [districtId, setDistrictId] = useState<string>(defaultDist);
  const [dateStr, setDateStr] = useState<string>('');
  const [enableOverrides, setEnableOverrides] = useState<boolean>(false);

  // Editable override controls (allows extreme OOD testing)
  const [soilMoisture, setSoilMoisture] = useState<string>('24.0');
  const [tempC, setTempC] = useState<string>('29.0');
  const [rainfallMm, setRainfallMm] = useState<string>('0.0');
  const [et0Mm, setEt0Mm] = useState<string>('4.8');
  const [soilEc, setSoilEc] = useState<string>('1.6');
  const [soilPh, setSoilPh] = useState<string>('7.8');
  const [soilTexture, setSoilTexture] = useState<string>('loamy');
  const [isCritical, setIsCritical] = useState<string>('0');

  const [result, setResult] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (selectedDistrictId && selectedDistrictId !== districtId) {
      setDistrictId(selectedDistrictId);
    }
  }, [selectedDistrictId, districtId]);

  const runPrediction = useCallback(
    async (payloadOverride?: FieldStateInput) => {
      setLoading(true);
      setError(null);
      try {
        const payload: FieldStateInput = payloadOverride ?? {
          district_id: districtId || null,
          date: dateStr.trim() || null,
          ...(enableOverrides
            ? {
                soil_moisture_pct: Number(soilMoisture),
                temp_c: Number(tempC),
                rainfall_mm: Number(rainfallMm),
                et0_mm: Number(et0Mm),
                soil_ec_ds_m: Number(soilEc),
                soil_ph: Number(soilPh),
                soil_texture: soilTexture.trim() || null,
                is_critical_stage: Number(isCritical),
              }
            : {}),
        };
        const resp = await postPredict(payload);
        setResult(resp);

        // Sync inputs to resolved state on initial preset loads so overrides start realistic
        if (!payloadOverride && !enableOverrides) {
          const st = resp.resolved_state;
          if (typeof st.soil_moisture_pct === 'number') setSoilMoisture(String(st.soil_moisture_pct));
          if (typeof st.temp_c === 'number') setTempC(String(st.temp_c));
          if (typeof st.rainfall_mm === 'number') setRainfallMm(String(st.rainfall_mm));
          if (typeof st.et0_mm === 'number') setEt0Mm(String(st.et0_mm));
          if (typeof st.soil_ec_ds_m === 'number') setSoilEc(String(st.soil_ec_ds_m));
          if (typeof st.soil_ph === 'number') setSoilPh(String(st.soil_ph));
          if (typeof st.soil_texture === 'string') setSoilTexture(st.soil_texture);
          if (typeof st.is_critical_stage === 'number') setIsCritical(String(st.is_critical_stage));
        }
      } catch (err) {
        setError(extractApiError(err));
      } finally {
        setLoading(false);
      }
    },
    [districtId, dateStr, enableOverrides, soilMoisture, tempC, rainfallMm, et0Mm, soilEc, soilPh, soilTexture, isCritical],
  );

  useEffect(() => {
    void runPrediction({ district_id: districtId || 'up_meerut' });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [districtId]);

  const applyOodPreset = () => {
    setEnableOverrides(true);
    setTempC('51.5');
    setSoilEc('6.2');
    setSoilTexture('peat');
    setSoilMoisture('12.5');
    void runPrediction({
      district_id: districtId,
      temp_c: 51.5,
      soil_ec_ds_m: 6.2,
      soil_texture: 'peat',
      soil_moisture_pct: 12.5,
    });
  };

  const probData = result
    ? Object.entries(result.irrigation_status.probabilities).map(([k, v]) => ({
        name: formatProbKey(k),
        pct: Number((v * 100).toFixed(2)),
      }))
    : [];

  const legacyProbData = result
    ? Object.entries(result.legacy_risk.probabilities).map(([k, v]) => ({
        name: formatProbKey(k),
        pct: Number((v * 100).toFixed(2)),
      }))
    : [];

  const shapItems = result
    ? [
        ...result.shap_explanation.top_positive_features,
        ...result.shap_explanation.top_negative_features,
      ]
        .sort((a, b) => a.shap_value - b.shap_value)
        .map((c) => ({
          label: `${c.feature} (${c.value.toFixed(2)})`,
          shap_value: c.shap_value,
        }))
    : [];

  const allOodWarnings = result
    ? Array.from(
        new Set([
          ...result.irrigation_status.ood_check.warnings,
          ...result.legacy_risk.ood_check.warnings,
        ]),
      )
    : [];

  const tierTone = (tier: string): 'forest' | 'amber' | 'terracotta' =>
    tier === 'High' ? 'forest' : tier === 'Medium' ? 'amber' : 'terracotta';

  const decision = result?.decision_support;

  return (
    <div>
      <SectionHeading
        title="Risk Prediction & Decision Support"
        description="Decoupled ML predictions with sigmoid-calibrated probabilities, Shannon entropy confidence tiers, out-of-distribution (OOD) safety checks, SHAP attribution, and agronomic water-balance advisories."
        actions={
          <button
            type="button"
            onClick={applyOodPreset}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#E3B2A7] bg-[#FBEAE6] hover:bg-[#F7DCD6] px-3 py-2 text-xs font-medium text-[#8F3220] transition-colors cursor-pointer"
          >
            <ShieldAlert className="w-3.5 h-3.5" />
            Test OOD Extreme Preset
          </button>
        }
      />

      {/* Preset & Override Controls */}
      <Card className="p-4 mb-5">
        <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-end">
          <div className="md:col-span-4">
            <label className="block text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-1">
              District Preset
            </label>
            <select
              value={districtId}
              onChange={(e) => {
                setDistrictId(e.target.value);
                onSelectDistrict(e.target.value);
              }}
              className="w-full rounded-lg border border-[#D8D4CA] bg-white px-3 py-2 text-sm text-slate-800 focus:outline-none focus:ring-2 focus:ring-[#4A7C59]/40"
            >
              {districts.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} ({d.soil_texture} · {d.assigned_crop})
                </option>
              ))}
            </select>
          </div>
          <div className="md:col-span-3">
            <label className="block text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-1">
              Date (optional, YYYY-MM-DD)
            </label>
            <input
              type="text"
              placeholder="Latest record"
              value={dateStr}
              onChange={(e) => setDateStr(e.target.value)}
              className="w-full rounded-lg border border-[#D8D4CA] bg-white px-3 py-2 text-sm font-mono text-slate-800 focus:outline-none focus:ring-2 focus:ring-[#4A7C59]/40"
            />
          </div>
          <div className="md:col-span-3 flex items-center h-[38px]">
            <label className="inline-flex items-center gap-2 text-sm text-slate-700 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={enableOverrides}
                onChange={(e) => setEnableOverrides(e.target.checked)}
                className="accent-[#2D5A3D] w-4 h-4 rounded"
              />
              Enable custom input overrides
            </label>
          </div>
          <div className="md:col-span-2">
            <button
              type="button"
              disabled={loading}
              onClick={() => void runPrediction()}
              className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg bg-[#2D5A3D] hover:bg-[#21442D] disabled:opacity-60 text-white px-4 py-2 text-sm font-medium transition-colors cursor-pointer"
            >
              <Play className="w-3.5 h-3.5" />
              {loading ? 'Running…' : 'Assess'}
            </button>
          </div>
        </div>

        {enableOverrides && (
          <div className="mt-4 pt-4 border-t border-[#EFEDE6] grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-3">
            {[
              { label: 'Moisture (%)', val: soilMoisture, set: setSoilMoisture },
              { label: 'Temp (°C)', val: tempC, set: setTempC },
              { label: 'Rain (mm)', val: rainfallMm, set: setRainfallMm },
              { label: 'ET₀ (mm)', val: et0Mm, set: setEt0Mm },
              { label: 'EC (dS/m)', val: soilEc, set: setSoilEc },
              { label: 'pH', val: soilPh, set: setSoilPh },
            ].map((f) => (
              <div key={f.label}>
                <label className="block text-[10px] font-semibold uppercase tracking-wider text-slate-500 mb-1">
                  {f.label}
                </label>
                <input
                  type="number"
                  step="0.1"
                  value={f.val}
                  onChange={(e) => f.set(e.target.value)}
                  className="w-full rounded-lg border border-[#D8D4CA] bg-[#FCFBF8] px-2.5 py-1.5 text-sm font-mono text-slate-800 focus:outline-none focus:ring-2 focus:ring-[#4A7C59]/40"
                />
              </div>
            ))}
            <div>
              <label className="block text-[10px] font-semibold uppercase tracking-wider text-slate-500 mb-1">
                Texture
              </label>
              <input
                type="text"
                value={soilTexture}
                onChange={(e) => setSoilTexture(e.target.value)}
                placeholder="sandy/loamy/clayey"
                className="w-full rounded-lg border border-[#D8D4CA] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-slate-800 focus:outline-none focus:ring-2 focus:ring-[#4A7C59]/40"
              />
            </div>
            <div>
              <label className="block text-[10px] font-semibold uppercase tracking-wider text-slate-500 mb-1">
                Critical Stage
              </label>
              <select
                value={isCritical}
                onChange={(e) => setIsCritical(e.target.value)}
                className="w-full rounded-lg border border-[#D8D4CA] bg-[#FCFBF8] px-2.5 py-1.5 text-sm text-slate-800 focus:outline-none focus:ring-2 focus:ring-[#4A7C59]/40"
              >
                <option value="0">0 (Normal)</option>
                <option value="1">1 (Critical)</option>
              </select>
            </div>
          </div>
        )}
      </Card>

      {error && <ErrorBanner message={error} onRetry={() => void runPrediction()} />}

      {result && decision && (
        <div className="space-y-5">
          {/* OOD Warning Banner */}
          {allOodWarnings.length > 0 && (
            <div className="rounded-xl border border-[#E3B2A7] bg-[#FBEAE6] p-4 flex items-start gap-3">
              <ShieldAlert className="w-5 h-5 text-[#B5452E] shrink-0 mt-0.5" />
              <div className="text-xs sm:text-sm text-[#7A2A1B]">
                <strong className="font-semibold">
                  Out-of-Distribution (OOD) Warning — Confidence tier downgraded automatically
                </strong>
                <ul className="mt-1.5 list-disc list-inside space-y-0.5 font-mono text-xs">
                  {allOodWarnings.map((w, i) => (
                    <li key={i}>{w}</li>
                  ))}
                </ul>
              </div>
            </div>
          )}

          {/* Top Row: Decoupled irrigation_status + Soil Stress Badges */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <Card className="lg:col-span-5 p-5 flex flex-col justify-between">
              <div>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                    Decoupled Irrigation Status
                  </span>
                  <Badge tone={tierTone(result.irrigation_status.confidence_tier)}>
                    {result.irrigation_status.confidence_tier} confidence
                  </Badge>
                </div>
                <div className="mt-3 flex items-center gap-3">
                  <Badge
                    tone={statusTone(result.irrigation_status.predicted_label)}
                    className="text-base px-3.5 py-1 font-semibold"
                  >
                    <Droplets className="w-4 h-4" />
                    {result.irrigation_status.predicted_label}
                  </Badge>
                  <span className="font-mono text-lg font-semibold text-slate-800">
                    {(result.irrigation_status.confidence * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="mt-4 grid grid-cols-3 gap-2 text-xs bg-[#F7F6F2] p-3 rounded-lg border border-[#EAE7DF]">
                  <div>
                    <span className="text-slate-500 block">Entropy</span>
                    <span className="font-mono font-semibold text-slate-800">
                      {result.irrigation_status.entropy.toFixed(4)}
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500 block">Norm. Entropy</span>
                    <span className="font-mono font-semibold text-slate-800">
                      {result.irrigation_status.normalized_entropy.toFixed(4)}
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500 block">Calibrated</span>
                    <span className="font-mono font-semibold text-[#2D5A3D]">
                      {result.irrigation_status.is_calibrated_prob ? 'Sigmoid' : 'Raw'}
                    </span>
                  </div>
                </div>
              </div>
              <p className="mt-3 text-[11px] text-slate-500">
                Composite legacy label: <strong>{result.legacy_risk.predicted_label}</strong> (
                {(result.legacy_risk.confidence * 100).toFixed(1)}%, {result.legacy_risk.confidence_tier} tier)
              </p>
            </Card>

            <Card className="lg:col-span-7 p-5">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-3">
                Independent Multi-Flag Soil Stress Indicators
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {STRESS_BADGES.map((item) => {
                  const active = Boolean(result.soil_stress_flags[item.key]);
                  return (
                    <div
                      key={item.key}
                      className={`rounded-lg border p-3.5 flex items-center justify-between gap-2 ${
                        active
                          ? 'bg-[#FBEAE6] border-[#EBC4BB] text-[#7A2A1B]'
                          : 'bg-[#F7F6F2] border-[#E2DFD7] text-slate-600'
                      }`}
                    >
                      <div>
                        <div className="text-sm font-semibold flex items-center gap-1.5">
                          {active ? (
                            <AlertTriangle className="w-4 h-4 text-[#B5452E]" />
                          ) : (
                            <CheckCircle2 className="w-4 h-4 text-[#4A7C59]" />
                          )}
                          {item.label}
                        </div>
                        <div className="text-[11px] opacity-80 mt-0.5">{item.rule}</div>
                      </div>
                      <Badge tone={active ? 'terracotta' : 'forest'}>
                        {active ? 'Active' : 'Clear'}
                      </Badge>
                    </div>
                  );
                })}
              </div>
            </Card>
          </div>

          {/* Irrigation Decision Support Engine Panel */}
          <Card>
            <CardHeader
              title="Agronomic Irrigation Decision Support"
              subtitle={`Root-zone water balance for ${decision.crop_type} on ${decision.soil_texture} soil (FC ${decision.field_capacity_pct}% · Trigger ${decision.trigger_moisture_pct}% · PWP ${decision.wilting_point_pct}%)`}
              action={
                <div className="flex items-center gap-2">
                  <Badge tone={decision.irrigation_required ? 'terracotta' : 'forest'}>
                    {decision.irrigation_required ? 'Irrigation Required' : 'Hold / Pause Irrigation'}
                  </Badge>
                  <Badge
                    tone={
                      decision.urgency === 'High'
                        ? 'terracotta'
                        : decision.urgency === 'Medium'
                          ? 'amber'
                          : 'forest'
                    }
                  >
                    Urgency: {decision.urgency}
                  </Badge>
                </div>
              }
            />
            <div className="p-5 space-y-4">
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 text-center">
                {[
                  { label: 'Crop Demand (ETc)', value: `${decision.crop_water_demand_mm.toFixed(2)} mm` },
                  { label: 'Effective Rain', value: `${decision.effective_rainfall_mm.toFixed(2)} mm` },
                  { label: 'Net Deficit', value: `${decision.water_deficit_mm.toFixed(1)} mm` },
                  { label: 'Suggested Gross', value: `${decision.gross_irrigation_mm.toFixed(1)} mm` },
                  { label: 'Days to Stress', value: `${decision.days_to_stress_estimate.toFixed(1)} d` },
                  {
                    label: 'Proj. 2–3d Moisture',
                    value: `${decision.projected_moisture_2d_pct.toFixed(1)}–${decision.projected_moisture_3d_pct.toFixed(1)}%`,
                  },
                ].map((m) => (
                  <div key={m.label} className="rounded-lg bg-[#F7F6F2] border border-[#EAE7DF] p-2.5">
                    <div className="text-[10px] uppercase tracking-wider text-slate-500">{m.label}</div>
                    <div className="font-mono text-sm font-semibold text-slate-900 mt-1 tabular-nums">
                      {m.value}
                    </div>
                  </div>
                ))}
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <div className="rounded-lg border border-[#D2E2D5] bg-[#EEF4EF]/65 p-4">
                  <div className="text-xs font-semibold uppercase tracking-wider text-[#21442D] mb-1.5 flex items-center gap-1.5">
                    <Sparkles className="w-3.5 h-3.5" /> Plain-English Recommendation
                  </div>
                  <p className="text-sm text-slate-800 leading-relaxed">{decision.recommendation}</p>
                </div>
                <div className="rounded-lg border border-[#F2CE84] bg-[#FEF7E6]/75 p-4">
                  <div className="text-xs font-semibold uppercase tracking-wider text-[#92400E] mb-1.5 flex items-center gap-1.5">
                    <Clock className="w-3.5 h-3.5" /> Impact of Delaying 2–3 Days
                  </div>
                  <p className="text-sm text-slate-800 leading-relaxed">{decision.delay_impact}</p>
                </div>
              </div>
            </div>
          </Card>

          {/* Calibrated Probabilities + SHAP Explanation */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <Card>
              <CardHeader
                title="Calibrated Class Probabilities"
                subtitle="Decoupled irrigation_status (top) and legacy composite risk (bottom)"
              />
              <div className="p-4 space-y-5">
                <div className="h-[175px]">
                  <div className="text-[11px] font-semibold text-slate-500 mb-1">irrigation_status (3-class)</div>
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={probData} margin={{ top: 6, right: 16, left: 0, bottom: 8 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#ECE9E1" />
                      <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#334155' }} />
                      <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 10, fill: '#64748B' }} />
                      <Tooltip formatter={(v) => `${Number(v).toFixed(2)}%`} contentStyle={{ borderColor: '#E2DFD7', borderRadius: 10, fontSize: 12 }} />
                      <Bar dataKey="pct" fill="#2D5A3D" radius={[5, 5, 0, 0]} barSize={44} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <div className="h-[175px] pt-2 border-t border-[#EFEDE6]">
                  <div className="text-[11px] font-semibold text-slate-500 mb-1">Legacy risk_label (4-class)</div>
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={legacyProbData} margin={{ top: 6, right: 16, left: 0, bottom: 8 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#ECE9E1" />
                      <XAxis dataKey="name" tick={{ fontSize: 10, fill: '#334155' }} />
                      <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 10, fill: '#64748B' }} />
                      <Tooltip formatter={(v) => `${Number(v).toFixed(2)}%`} contentStyle={{ borderColor: '#E2DFD7', borderRadius: 10, fontSize: 12 }} />
                      <Bar dataKey="pct" fill="#4A7C59" radius={[5, 5, 0, 0]} barSize={34} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </Card>

            <Card>
              <CardHeader
                title="SHAP Feature Contributions"
                subtitle="Log-odds impact on the predicted class (terracotta = pushes toward class, water blue = pushes away)"
              />
              <div className="p-4 space-y-3">
                <div className="rounded-lg bg-[#F7F6F2] border border-[#EAE7DF] p-3 text-xs sm:text-sm text-slate-700 leading-relaxed">
                  {result.shap_explanation.summary}
                </div>
                <div className="h-[275px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={shapItems} layout="vertical" margin={{ top: 4, right: 20, left: 10, bottom: 4 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#ECE9E1" horizontal={false} />
                      <XAxis type="number" tick={{ fontSize: 10, fill: '#64748B' }} />
                      <YAxis type="category" dataKey="label" width={165} tick={{ fontSize: 10, fill: '#334155' }} />
                      <ReferenceLine x={0} stroke="#94A3B8" />
                      <Tooltip formatter={(v) => Number(v).toFixed(4)} contentStyle={{ borderColor: '#E2DFD7', borderRadius: 10, fontSize: 12 }} />
                      <Bar dataKey="shap_value" name="SHAP impact" radius={[3, 3, 3, 3]} barSize={16}>
                        {shapItems.map((item, idx) => (
                          <Cell key={idx} fill={item.shap_value >= 0 ? '#B5452E' : '#2C6E91'} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </Card>
          </div>
          <p className="text-[11px] text-slate-500 text-right">{result.disclaimer}</p>
        </div>
      )}
    </div>
  );
}
