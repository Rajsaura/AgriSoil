import { useCallback, useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AlertTriangle, FlaskConical, ShieldCheck } from 'lucide-react';
import { extractApiError, fetchModelLab } from '../api/client';
import type { ModelLabResponse } from '../types/api';
import {
  Badge,
  Card,
  CardHeader,
  ErrorBanner,
  LoadingSkeleton,
  SectionHeading,
} from '../components/ui';

export default function ModelLabPage() {
  const [data, setData] = useState<ModelLabResponse | null>(null);
  const [targetKey, setTargetKey] = useState<'irrigation_status' | 'risk_label'>('irrigation_status');
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const resp = await fetchModelLab();
      setData(resp);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const suite = data?.targets[targetKey];
  const l1 = suite?.level_1_temporal_benchmark;
  const l2 = suite?.level_2_spatial_lodo;
  const l3 = suite?.level_3_rule_based_baseline;
  const bestName = suite?.best_model ?? '';
  const bestL1 = l1?.models[bestName];
  const bestCal = l1?.best_model_calibrated;
  const bestSpatialName = l2?.best_spatial_model ?? '';
  const bestL2 = l2?.models[bestSpatialName];

  const comparisonRows =
    suite && l1 && l2 && l3
      ? [
          ...Object.entries(l1.models).map(([name, m]) => ({
            level: 'L1 · Temporal 80/20',
            model: name + (name === bestName ? ' ★' : ''),
            accuracy: m.accuracy,
            macroF1: m.macro_f1,
            brier: m.calibration?.brier_score_multiclass,
            logLoss: m.calibration?.log_loss,
            ece: m.calibration?.ece_10bin,
            note: 'Uncalibrated test split',
          })),
          ...(bestCal
            ? [
                {
                  level: 'L1 · Calibrated Best',
                  model: `${bestName} (sigmoid)`,
                  accuracy: bestCal.accuracy,
                  macroF1: bestCal.macro_f1,
                  brier: bestCal.calibration?.brier_score_multiclass,
                  logLoss: bestCal.calibration?.log_loss,
                  ece: bestCal.calibration?.ece_10bin,
                  note: bestCal.calibration_strategy ?? 'Calibrated',
                },
              ]
            : []),
          ...Object.entries(l2.models).map(([name, m]) => ({
            level: `L2 · Spatial LODO (${l2.n_districts}d)`,
            model: name + (name === bestSpatialName ? ' ★' : ''),
            accuracy: m.accuracy,
            macroF1: m.macro_f1,
            brier: m.calibration?.brier_score_multiclass,
            logLoss: m.calibration?.log_loss,
            ece: m.calibration?.ece_10bin,
            note: `Mean fold F1: ${m.mean_fold_macro_f1_present?.toFixed(3)} ± ${m.std_fold_macro_f1_present?.toFixed(3)}`,
          })),
          {
            level: 'L3 · Rule Baseline',
            model: 'Static 22% / 36%',
            accuracy: l3.temporal_test_set.accuracy,
            macroF1: l3.temporal_test_set.macro_f1,
            brier: undefined,
            logLoss: undefined,
            ece: undefined,
            note: `ML − Rule ΔF1: ${l3.ml_minus_rule_macro_f1_test >= 0 ? '+' : ''}${l3.ml_minus_rule_macro_f1_test.toFixed(4)}`,
          },
        ]
      : [];

  const recallChartData = bestL1
    ? Object.entries(bestL1.per_class_recall).map(([cls, recall]) => ({
        name: cls,
        temporal: Number((recall * 100).toFixed(1)),
        spatial: Number(((bestL2?.per_class_recall[cls] ?? 0) * 100).toFixed(1)),
        rule: Number(((l3?.temporal_test_set.per_class_recall[cls] ?? 0) * 100).toFixed(1)),
      }))
    : [];

  const reliabilityData = bestCal?.calibration?.reliability_bins
    ? bestCal.calibration.reliability_bins.map((b) => ({
        bin: b.bin,
        meanConf: Number((b.mean_confidence * 100).toFixed(1)),
        empAcc: Number((b.empirical_accuracy * 100).toFixed(1)),
        count: b.count,
      }))
    : [];

  return (
    <div>
      <SectionHeading
        title="Model Lab & Scientific Validation"
        description="Three-level evaluation comparing temporal generalization, Leave-One-District-Out spatial robustness, a static rule-based baseline, and probability calibration diagnostics."
        actions={
          <div className="inline-flex rounded-lg border border-[#D8D4CA] bg-white p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setTargetKey('irrigation_status')}
              className={`px-3 py-1.5 rounded-md font-medium transition-colors cursor-pointer ${
                targetKey === 'irrigation_status'
                  ? 'bg-[#2D5A3D] text-white'
                  : 'text-slate-600 hover:bg-[#F0EEE8]'
              }`}
            >
              Decoupled irrigation_status (3-class)
            </button>
            <button
              type="button"
              onClick={() => setTargetKey('risk_label')}
              className={`px-3 py-1.5 rounded-md font-medium transition-colors cursor-pointer ${
                targetKey === 'risk_label'
                  ? 'bg-[#2D5A3D] text-white'
                  : 'text-slate-600 hover:bg-[#F0EEE8]'
              }`}
            >
              Legacy risk_label (4-class)
            </button>
          </div>
        }
      />

      {error && <ErrorBanner message={error} onRetry={load} />}
      {loading && !error && <LoadingSkeleton rows={2} />}

      {!loading && !error && data && suite && l1 && l2 && l3 && (
        <div className="space-y-5">
          {/* Mandatory Synthetic-Label Disclaimer Banner */}
          <div className="rounded-xl border border-[#F2CE84] bg-[#FEF7E6] p-4 flex items-start gap-3">
            <AlertTriangle className="w-5 h-5 text-[#B45309] shrink-0 mt-0.5" />
            <div className="text-xs sm:text-sm text-[#78350F]">
              <strong className="font-semibold block">
                Synthetic-Label Benchmark Performance — NOT Real-World Field Accuracy
              </strong>
              <p className="mt-1 leading-relaxed">{data.evaluation_disclaimer}</p>
            </div>
          </div>

          {/* Summary Strip */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <Card className="p-4">
              <div className="text-[11px] uppercase tracking-wider text-slate-500 font-semibold">
                L1 Temporal Best ({bestName})
              </div>
              <div className="mt-1.5 font-mono text-2xl font-semibold text-[#2D5A3D] tabular-nums">
                {bestL1?.macro_f1.toFixed(4)}
              </div>
              <div className="text-xs text-slate-500 mt-1">
                Macro F1 · Acc {bestL1?.accuracy.toFixed(4)} (cutoff {l1.cutoff_date})
              </div>
            </Card>
            <Card className="p-4">
              <div className="text-[11px] uppercase tracking-wider text-slate-500 font-semibold">
                L2 Spatial LODO ({bestSpatialName})
              </div>
              <div className="mt-1.5 font-mono text-2xl font-semibold text-[#2C6E91] tabular-nums">
                {bestL2?.macro_f1.toFixed(4)}
              </div>
              <div className="text-xs text-slate-500 mt-1">
                Pooled F1 · Gap vs L1: {((bestL2?.macro_f1 ?? 0) - (bestL1?.macro_f1 ?? 0)).toFixed(4)}
              </div>
            </Card>
            <Card className="p-4">
              <div className="text-[11px] uppercase tracking-wider text-slate-500 font-semibold">
                L3 Static Rule Baseline
              </div>
              <div className="mt-1.5 font-mono text-2xl font-semibold text-slate-800 tabular-nums">
                {l3.temporal_test_set.macro_f1.toFixed(4)}
              </div>
              <div className="text-xs text-slate-500 mt-1">
                ML gain: <strong className="text-[#2D5A3D]">+{l3.ml_minus_rule_macro_f1_test.toFixed(4)}</strong> Macro F1
              </div>
            </Card>
            <Card className="p-4">
              <div className="text-[11px] uppercase tracking-wider text-slate-500 font-semibold flex items-center gap-1">
                <ShieldCheck className="w-3.5 h-3.5 text-[#4A7C59]" /> Calibration (Brier)
              </div>
              <div className="mt-1.5 font-mono text-lg font-semibold text-slate-900 tabular-nums">
                {bestL1?.calibration?.brier_score_multiclass.toFixed(5)} → {bestCal?.calibration?.brier_score_multiclass.toFixed(5)}
              </div>
              <div className="text-xs text-slate-500 mt-1">
                ECE: {bestL1?.calibration?.ece_10bin.toFixed(5)} → {bestCal?.calibration?.ece_10bin.toFixed(5)}
              </div>
            </Card>
          </div>

          {/* 3-Level Comparison Table */}
          <Card>
            <CardHeader
              title="Three-Level Benchmark Comparison"
              subtitle={`Target: ${suite.target_column} · Split: ${data.split.train_rows.toLocaleString()} train / ${data.split.test_rows.toLocaleString()} test (${data.split.test_range[0]} to ${data.split.test_range[1]})`}
              action={<Badge tone="neutral"><FlaskConical className="w-3 h-3" /> {data.metric_label}</Badge>}
            />
            <div className="overflow-x-auto">
              <table className="w-full text-xs sm:text-sm text-left">
                <thead>
                  <tr className="bg-[#F7F6F2] text-[11px] uppercase tracking-wider text-slate-500 border-b border-[#E2DFD7]">
                    <th className="py-2.5 px-4 font-semibold">Evaluation Level</th>
                    <th className="py-2.5 px-3 font-semibold">Model</th>
                    <th className="py-2.5 px-3 font-semibold text-right">Accuracy</th>
                    <th className="py-2.5 px-3 font-semibold text-right">Macro F1</th>
                    <th className="py-2.5 px-3 font-semibold text-right">Brier</th>
                    <th className="py-2.5 px-3 font-semibold text-right">Log Loss</th>
                    <th className="py-2.5 px-3 font-semibold text-right">ECE (10-bin)</th>
                    <th className="py-2.5 px-3 font-semibold">Notes</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#EFEDE6]">
                  {comparisonRows.map((row, idx) => (
                    <tr
                      key={`${row.level}-${row.model}-${idx}`}
                      className={row.level.startsWith('L3') ? 'bg-[#FCFBF8]' : 'hover:bg-[#FAF9F5]'}
                    >
                      <td className="py-2.5 px-4 font-medium text-slate-700 whitespace-nowrap">{row.level}</td>
                      <td className="py-2.5 px-3 font-semibold text-slate-900 whitespace-nowrap">{row.model}</td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums">{row.accuracy.toFixed(4)}</td>
                      <td className="py-2.5 px-3 text-right font-mono font-semibold tabular-nums">{row.macroF1.toFixed(4)}</td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-600">
                        {row.brier !== undefined ? row.brier.toFixed(5) : '—'}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-600">
                        {row.logLoss !== undefined ? row.logLoss.toFixed(5) : '—'}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-600">
                        {row.ece !== undefined ? row.ece.toFixed(5) : '—'}
                      </td>
                      <td className="py-2.5 px-3 text-xs text-slate-500">{row.note}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="px-4 py-2.5 bg-[#FCFBF8] border-t border-[#EFEDE6] text-xs text-slate-600">
              <strong>L3 Rule Baseline:</strong> {l3.description}
            </div>
          </Card>

          {/* Recall Chart & Reliability Calibration Curve */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <Card>
              <CardHeader
                title="Per-Class Recall Comparison (%)"
                subtitle="L1 Temporal vs. L2 Spatial LODO vs. L3 Static Rule Baseline"
              />
              <div className="p-4 h-[290px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={recallChartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#ECE9E1" />
                    <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#334155' }} />
                    <YAxis domain={[0, 105]} tick={{ fontSize: 11, fill: '#64748B' }} unit="%" />
                    <Tooltip
                      formatter={(v) => `${Number(v).toFixed(1)}%`}
                      contentStyle={{ borderColor: '#E2DFD7', borderRadius: 10, fontSize: 12 }}
                    />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Bar dataKey="temporal" name="L1 Temporal" fill="#2D5A3D" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="spatial" name="L2 Spatial LODO" fill="#2C6E91" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="rule" name="L3 Rule Baseline" fill="#C26A1B" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <Card>
              <CardHeader
                title={`Calibration Reliability Check — ${bestName} (Sigmoid)`}
                subtitle={`Brier ${bestL1?.calibration?.brier_score_multiclass.toFixed(5)} → ${bestCal?.calibration?.brier_score_multiclass.toFixed(5)} | LogLoss ${bestL1?.calibration?.log_loss.toFixed(5)} → ${bestCal?.calibration?.log_loss.toFixed(5)}`}
              />
              <div className="p-4 h-[290px]">
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={reliabilityData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#ECE9E1" />
                    <XAxis dataKey="bin" tick={{ fontSize: 10, fill: '#64748B' }} />
                    <YAxis domain={[0, 105]} tick={{ fontSize: 11, fill: '#64748B' }} unit="%" />
                    <Tooltip
                      contentStyle={{ borderColor: '#E2DFD7', borderRadius: 10, fontSize: 12 }}
                    />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <ReferenceLine y={100} stroke="#E2DFD7" />
                    <Bar dataKey="empAcc" name="Empirical Accuracy (%)" fill="#4A7C59" fillOpacity={0.75} radius={[4, 4, 0, 0]} />
                    <Line dataKey="meanConf" name="Mean Predicted Conf. (%)" stroke="#B5452E" strokeWidth={2} />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
            </Card>
          </div>

          {/* Confusion Matrix + Per-District LODO Table */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
            <Card className="xl:col-span-5">
              <CardHeader
                title={`Confusion Matrix — ${bestName} (L1 Test)`}
                subtitle="Rows = Actual synthetic label · Columns = Predicted label"
              />
              <div className="p-4 overflow-x-auto">
                {bestL1 && (
                  <table className="w-full text-xs border-collapse">
                    <thead>
                      <tr>
                        <th className="p-2 text-left text-slate-500 font-medium">Actual \ Pred</th>
                        {bestL1.confusion_matrix.labels.map((lbl) => (
                          <th key={lbl} className="p-2 text-center font-semibold text-slate-700">
                            {lbl.split(' ')[0]}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {bestL1.confusion_matrix.matrix.map((rowVals, rIdx) => {
                        const rowSum = Math.max(1, rowVals.reduce((a, b) => a + b, 0));
                        return (
                          <tr key={bestL1.confusion_matrix.labels[rIdx]}>
                            <td className="p-2 font-medium text-slate-700 whitespace-nowrap">
                              {bestL1.confusion_matrix.labels[rIdx]}
                            </td>
                            {rowVals.map((count, cIdx) => {
                              const share = count / rowSum;
                              const isDiag = rIdx === cIdx;
                              const bg = isDiag
                                ? `rgba(45, 90, 61, ${0.14 + share * 0.72})`
                                : count > 0
                                  ? `rgba(181, 69, 46, ${0.12 + share * 0.6})`
                                  : '#FAF9F5';
                              return (
                                <td
                                  key={cIdx}
                                  style={{ backgroundColor: bg }}
                                  className={`p-2.5 text-center font-mono tabular-nums border border-white rounded ${
                                    isDiag && share > 0.5 ? 'text-white font-semibold' : 'text-slate-800'
                                  }`}
                                >
                                  {count}
                                </td>
                              );
                            })}
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                )}
              </div>
            </Card>

            <Card className="xl:col-span-7">
              <CardHeader
                title={`L2 Per-District Spatial Breakdown — ${bestSpatialName}`}
                subtitle="Exposes held-out crop × texture confounding (e.g., unique district pairings)"
              />
              <div className="overflow-x-auto">
                <table className="w-full text-xs sm:text-sm text-left">
                  <thead>
                    <tr className="bg-[#F7F6F2] text-[11px] uppercase tracking-wider text-slate-500 border-b border-[#E2DFD7]">
                      <th className="py-2 px-4 font-semibold">Held-Out District</th>
                      <th className="py-2 px-3 font-semibold">Texture</th>
                      <th className="py-2 px-3 font-semibold">Crop</th>
                      <th className="py-2 px-3 font-semibold text-right">Rows</th>
                      <th className="py-2 px-3 font-semibold text-right">Acc</th>
                      <th className="py-2 px-3 font-semibold text-right">F1 (present)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#EFEDE6]">
                    {(bestL2?.per_district_folds ?? []).map((fold) => (
                      <tr key={fold.held_out_district} className="hover:bg-[#FAF9F5]">
                        <td className="py-2 px-4 font-mono text-slate-800">{fold.held_out_district}</td>
                        <td className="py-2 px-3 capitalize text-slate-700">{fold.soil_texture}</td>
                        <td className="py-2 px-3 capitalize text-slate-700">{fold.crop_type}</td>
                        <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-600">{fold.n_rows}</td>
                        <td className="py-2 px-3 text-right font-mono tabular-nums">{fold.accuracy.toFixed(4)}</td>
                        <td className="py-2 px-3 text-right">
                          <Badge
                            tone={
                              fold.macro_f1_present_classes >= 0.85
                                ? 'forest'
                                : fold.macro_f1_present_classes >= 0.70
                                  ? 'amber'
                                  : 'terracotta'
                            }
                          >
                            {fold.macro_f1_present_classes.toFixed(4)}
                          </Badge>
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
