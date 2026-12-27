import { useCallback, useEffect, useState } from 'react';
import { CircleMarker, MapContainer, Popup, TileLayer, useMap } from 'react-leaflet';
import { ArrowRight, Layers, MapPin, Sprout } from 'lucide-react';
import { extractApiError, fetchOverview } from '../api/client';
import type { DistrictMeta, OverviewResponse, RegionMeta } from '../types/api';
import {
  Badge,
  Card,
  CardHeader,
  cgwbHex,
  cgwbTone,
  ErrorBanner,
  formatShortLabel,
  LoadingSkeleton,
  SectionHeading,
  statusTone,
} from '../components/ui';

function MapRecenter({ lat, lon }: { lat: number; lon: number }) {
  const map = useMap();
  useEffect(() => {
    map.setView([lat, lon], map.getZoom(), { animate: true });
  }, [lat, lon, map]);
  return null;
}

export default function RegionalExplorerPage({
  region,
  selectedDistrictId,
  onSelectDistrict,
  onNavigateToPredict,
}: {
  region: RegionMeta | null;
  selectedDistrictId: string;
  onSelectDistrict: (id: string) => void;
  onNavigateToPredict: (districtId: string) => void;
}) {
  const districts = region?.districts ?? [];
  const activeDistrict: DistrictMeta | null =
    districts.find((d) => d.id === selectedDistrictId) ?? districts[0] ?? null;

  const [overviewMap, setOverviewMap] = useState<Record<string, OverviewResponse>>({});
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const loadAllDistricts = useCallback(async () => {
    if (districts.length === 0) return;
    setLoading(true);
    setError(null);
    try {
      const results = await Promise.all(
        districts.map(async (d) => [d.id, await fetchOverview(d.id, 90)] as const),
      );
      setOverviewMap(Object.fromEntries(results));
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  }, [districts]);

  useEffect(() => {
    void loadAllDistricts();
  }, [loadAllDistricts]);

  const activeOverview = activeDistrict ? overviewMap[activeDistrict.id] : undefined;
  const activeTextureMeta = region?.soil_textures.find(
    (t) => t.id === activeDistrict?.soil_texture,
  );

  const centerLat = activeDistrict ? activeDistrict.lat : 28.8;
  const centerLon = activeDistrict ? activeDistrict.lon : 77.6;

  return (
    <div>
      <SectionHeading
        title="Regional Explorer & Spatial Map"
        description="Interactive Leaflet map of configured Western UP districts color-coded by CGWB groundwater extraction stress. Click any marker or table row to inspect soil texture hydraulics, dominant crops, and latest status."
      />

      {error && <ErrorBanner message={error} onRetry={loadAllDistricts} />}
      {loading && !error && <LoadingSkeleton rows={2} />}

      {!loading && !error && activeDistrict && (
        <div className="space-y-5">
          {/* Map + Inspector Grid */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <Card className="lg:col-span-7 overflow-hidden">
              <CardHeader
                title="District Monitoring Network"
                subtitle="Color-coded by CGWB groundwater status (amber = Critical, terracotta = Over-Exploited)"
                action={
                  <div className="flex items-center gap-3 text-[11px] text-slate-600">
                    <span className="inline-flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 rounded-full bg-[#C26A1B]" /> Critical
                    </span>
                    <span className="inline-flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 rounded-full bg-[#B5452E]" /> Over-Exploited
                    </span>
                  </div>
                }
              />
              <div className="h-[410px] w-full">
                <MapContainer
                  center={[centerLat, centerLon]}
                  zoom={8}
                  scrollWheelZoom={true}
                  className="h-full w-full"
                >
                  <TileLayer
                    attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
                    url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
                  />
                  <MapRecenter lat={centerLat} lon={centerLon} />
                  {districts.map((d) => {
                    const isSelected = d.id === activeDistrict.id;
                    const ov = overviewMap[d.id];
                    const color = cgwbHex(d.cgwb_status);
                    return (
                      <CircleMarker
                        key={d.id}
                        center={[d.lat, d.lon]}
                        radius={isSelected ? 13 : 9}
                        pathOptions={{
                          color: isSelected ? '#1E293B' : '#FFFFFF',
                          weight: isSelected ? 3 : 2,
                          fillColor: color,
                          fillOpacity: 0.88,
                        }}
                        eventHandlers={{
                          click: () => onSelectDistrict(d.id),
                        }}
                      >
                        <Popup>
                          <div className="text-xs space-y-1 min-w-[160px]">
                            <div className="font-semibold text-sm text-slate-900">{d.name}</div>
                            <div>CGWB: <strong>{d.cgwb_status}</strong> ({d.extraction_pct}%)</div>
                            <div>Soil texture: <strong className="capitalize">{d.soil_texture}</strong></div>
                            <div>Assigned crop: <strong className="capitalize">{d.assigned_crop}</strong></div>
                            {ov && (
                              <>
                                <div>Latest moisture: <strong>{ov.kpis.latest_soil_moisture_pct.toFixed(1)}%</strong></div>
                                <div>Status: <strong>{ov.kpis.latest_irrigation_status}</strong></div>
                              </>
                            )}
                          </div>
                        </Popup>
                      </CircleMarker>
                    );
                  })}
                </MapContainer>
              </div>
            </Card>

            {/* Inspector Panel */}
            <Card className="lg:col-span-5 flex flex-col">
              <CardHeader
                title={activeDistrict.name}
                subtitle={`${activeDistrict.lat.toFixed(4)}° N, ${activeDistrict.lon.toFixed(4)}° E`}
                action={
                  <Badge tone={cgwbTone(activeDistrict.cgwb_status)}>
                    {activeDistrict.cgwb_status}
                  </Badge>
                }
              />
              <div className="p-5 space-y-4 flex-1">
                <div className="grid grid-cols-2 gap-3 text-sm">
                  <div className="rounded-lg bg-[#F7F6F2] p-3 border border-[#EAE7DF]">
                    <div className="text-[11px] uppercase tracking-wider text-slate-500">Extraction</div>
                    <div className="font-mono text-lg font-semibold text-slate-900 mt-0.5">
                      {activeDistrict.extraction_pct?.toFixed(1) ?? 'N/A'}%
                    </div>
                  </div>
                  <div className="rounded-lg bg-[#F7F6F2] p-3 border border-[#EAE7DF]">
                    <div className="text-[11px] uppercase tracking-wider text-slate-500">Soil Texture</div>
                    <div className="text-lg font-semibold text-slate-900 capitalize mt-0.5 flex items-center gap-1.5">
                      <Layers className="w-4 h-4 text-[#4A7C59]" />
                      {activeDistrict.soil_texture}
                    </div>
                  </div>
                </div>

                {activeTextureMeta && (
                  <div className="rounded-lg border border-[#EAE7DF] p-3 text-xs space-y-2">
                    <p className="text-slate-600">{activeTextureMeta.description}</p>
                    <div className="grid grid-cols-3 gap-2 font-mono text-slate-700 pt-1">
                      <div>PWP: <strong>{activeTextureMeta.wilting_point_pct}%</strong></div>
                      <div>FC: <strong>{activeTextureMeta.field_capacity_pct}%</strong></div>
                      <div>SAT: <strong>{activeTextureMeta.saturation_pct}%</strong></div>
                      <div>Drain: <strong>{activeTextureMeta.drainage_coeff}</strong></div>
                      <div>Infil: <strong>{activeTextureMeta.infiltration_cap_mm}mm</strong></div>
                      <div>Runoff: <strong>{activeTextureMeta.runoff_coeff}</strong></div>
                    </div>
                  </div>
                )}

                <div>
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-1.5 flex items-center gap-1">
                    <Sprout className="w-3.5 h-3.5 text-[#4A7C59]" /> Dominant Crops
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {activeDistrict.dominant_crops.map((crop) => (
                      <Badge
                        key={crop}
                        tone={crop === activeDistrict.assigned_crop ? 'forest' : 'neutral'}
                      >
                        {crop}
                        {crop === activeDistrict.assigned_crop ? ' (simulated)' : ''}
                      </Badge>
                    ))}
                  </div>
                </div>

                {activeOverview && (
                  <div className="rounded-lg border border-[#E2DFD7] bg-[#FCFBF8] p-3.5 space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-semibold text-slate-700">
                        Latest State ({activeOverview.kpis.latest_date})
                      </span>
                      {activeOverview.kpis.latest_irrigation_status && (
                        <Badge tone={statusTone(activeOverview.kpis.latest_irrigation_status)}>
                          {activeOverview.kpis.latest_irrigation_status}
                        </Badge>
                      )}
                    </div>
                    <div className="grid grid-cols-3 gap-2 text-xs">
                      <div>
                        <span className="text-slate-500 block">Moisture</span>
                        <span className="font-mono font-semibold text-slate-900">
                          {activeOverview.kpis.latest_soil_moisture_pct.toFixed(1)}%
                        </span>
                      </div>
                      <div>
                        <span className="text-slate-500 block">90d Avg EC</span>
                        <span className="font-mono font-semibold text-slate-900">
                          {activeOverview.kpis.avg_soil_ec_ds_m.toFixed(2)} dS/m
                        </span>
                      </div>
                      <div>
                        <span className="text-slate-500 block">90d Rain</span>
                        <span className="font-mono font-semibold text-slate-900">
                          {activeOverview.kpis.total_rainfall_mm.toFixed(0)} mm
                        </span>
                      </div>
                    </div>
                    <div className="flex flex-wrap gap-1.5 pt-1">
                      {activeOverview.active_latest_flags.length > 0 ? (
                        activeOverview.active_latest_flags.map((f) => (
                          <Badge key={f} tone={f === 'groundwater_stress' ? 'terracotta' : 'amber'}>
                            {formatShortLabel(f)}
                          </Badge>
                        ))
                      ) : (
                        <Badge tone="forest">No active stress flags</Badge>
                      )}
                    </div>
                  </div>
                )}

                <button
                  type="button"
                  onClick={() => onNavigateToPredict(activeDistrict.id)}
                  className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-[#2D5A3D] hover:bg-[#21442D] text-white px-4 py-2.5 text-sm font-medium transition-colors cursor-pointer"
                >
                  <MapPin className="w-4 h-4" />
                  Run Risk &amp; Decision Advisory for {activeDistrict.name}
                  <ArrowRight className="w-4 h-4" />
                </button>
              </div>
            </Card>
          </div>

          {/* District Comparison Table */}
          <Card>
            <CardHeader
              title="District Comparison Matrix"
              subtitle="Click any row to highlight on map — trailing 90-day weather/soil averages alongside CGWB stress"
            />
            <div className="overflow-x-auto">
              <table className="w-full text-sm text-left">
                <thead>
                  <tr className="bg-[#F7F6F2] text-[11px] uppercase tracking-wider text-slate-500 border-b border-[#E2DFD7]">
                    <th className="py-2.5 px-4 font-semibold">District</th>
                    <th className="py-2.5 px-3 font-semibold">CGWB Status</th>
                    <th className="py-2.5 px-3 font-semibold text-right">Extraction</th>
                    <th className="py-2.5 px-3 font-semibold">Texture</th>
                    <th className="py-2.5 px-3 font-semibold">Crop</th>
                    <th className="py-2.5 px-3 font-semibold text-right">Moisture</th>
                    <th className="py-2.5 px-3 font-semibold text-right">Avg EC</th>
                    <th className="py-2.5 px-3 font-semibold">Latest Status</th>
                    <th className="py-2.5 px-3 font-semibold">Urgency</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#EFEDE6]">
                  {districts.map((d) => {
                    const ov = overviewMap[d.id];
                    const selected = d.id === activeDistrict.id;
                    return (
                      <tr
                        key={d.id}
                        onClick={() => onSelectDistrict(d.id)}
                        className={`cursor-pointer transition-colors ${
                          selected ? 'bg-[#E6EFE8]/55' : 'hover:bg-[#FAF9F5]'
                        }`}
                      >
                        <td className="py-2.5 px-4 font-medium text-slate-900">{d.name}</td>
                        <td className="py-2.5 px-3">
                          <Badge tone={cgwbTone(d.cgwb_status)}>{d.cgwb_status}</Badge>
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                          {d.extraction_pct?.toFixed(0)}%
                        </td>
                        <td className="py-2.5 px-3 capitalize text-slate-700">{d.soil_texture}</td>
                        <td className="py-2.5 px-3 capitalize text-slate-700">{d.assigned_crop}</td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-800">
                          {ov ? `${ov.kpis.latest_soil_moisture_pct.toFixed(1)}%` : '—'}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                          {ov ? ov.kpis.avg_soil_ec_ds_m.toFixed(2) : '—'}
                        </td>
                        <td className="py-2.5 px-3">
                          {ov?.kpis.latest_irrigation_status ? (
                            <Badge tone={statusTone(ov.kpis.latest_irrigation_status)}>
                              {ov.kpis.latest_irrigation_status}
                            </Badge>
                          ) : (
                            '—'
                          )}
                        </td>
                        <td className="py-2.5 px-3">
                          {ov?.kpis.latest_urgency ? (
                            <Badge
                              tone={
                                ov.kpis.latest_urgency === 'High'
                                  ? 'terracotta'
                                  : ov.kpis.latest_urgency === 'Medium'
                                    ? 'amber'
                                    : 'forest'
                              }
                            >
                              {ov.kpis.latest_urgency}
                            </Badge>
                          ) : (
                            '—'
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </Card>
        </div>
      )}
    </div>
  );
}
