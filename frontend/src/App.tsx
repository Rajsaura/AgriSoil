import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  BarChart3,
  FlaskConical,
  Info,
  LayoutDashboard,
  Map as MapIcon,
  Menu,
  SlidersHorizontal,
  Sprout,
  X,
} from 'lucide-react';
import { API_BASE_URL, extractApiError, fetchHealth, fetchRegions } from './api/client';
import type { HealthResponse, PageKey, RegionMeta } from './types/api';
import OverviewPage from './pages/OverviewPage';
import RegionalExplorerPage from './pages/RegionalExplorerPage';
import SoilAnalyticsPage from './pages/SoilAnalyticsPage';
import RiskPredictPage from './pages/RiskPredictPage';
import SimulatorPage from './pages/SimulatorPage';
import ModelLabPage from './pages/ModelLabPage';

const NAV_ITEMS: { key: PageKey; label: string; subtitle: string; icon: typeof LayoutDashboard }[] = [
  { key: 'overview', label: 'Overview', subtitle: 'KPIs & water balance', icon: LayoutDashboard },
  { key: 'explorer', label: 'Regional Explorer', subtitle: 'Leaflet district map', icon: MapIcon },
  { key: 'analytics', label: 'Soil Analytics', subtitle: 'EDA, lags & regimes', icon: BarChart3 },
  { key: 'predict', label: 'Risk & Advisory', subtitle: 'ML, SHAP & OOD', icon: Activity },
  { key: 'simulator', label: 'Irrigation Simulator', subtitle: 'What-if sandbox', icon: SlidersHorizontal },
  { key: 'model-lab', label: 'Model Lab', subtitle: '3-level validation', icon: FlaskConical },
];

export default function App() {
  const [activePage, setActivePage] = useState<PageKey>('overview');
  const [mobileMenuOpen, setMobileMenuOpen] = useState<boolean>(false);

  const [region, setRegion] = useState<RegionMeta | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [bootstrapError, setBootstrapError] = useState<string | null>(null);
  const [selectedDistrictId, setSelectedDistrictId] = useState<string>('');

  const bootstrap = useCallback(async () => {
    setBootstrapError(null);
    try {
      const [regionsResp, healthResp] = await Promise.all([fetchRegions(), fetchHealth()]);
      const active =
        regionsResp.regions.find((r) => r.id === regionsResp.active_region) ??
        regionsResp.regions[0] ??
        null;
      setRegion(active);
      setHealth(healthResp);
    } catch (err) {
      setBootstrapError(extractApiError(err));
    }
  }, []);

  useEffect(() => {
    void bootstrap();
  }, [bootstrap]);

  const navigate = (page: PageKey) => {
    setActivePage(page);
    setMobileMenuOpen(false);
  };

  const navigateToPredict = (districtId: string) => {
    setSelectedDistrictId(districtId);
    setActivePage('predict');
    setMobileMenuOpen(false);
  };

  return (
    <div className="min-h-screen flex bg-[#F7F6F2] text-slate-800">
      {/* Mobile Sidebar Backdrop */}
      {mobileMenuOpen && (
        <div
          className="fixed inset-0 z-30 bg-slate-900/30 lg:hidden"
          onClick={() => setMobileMenuOpen(false)}
        />
      )}

      {/* Responsive Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 w-[264px] bg-white border-r border-[#E2DFD7] flex flex-col transition-transform duration-200 lg:static lg:translate-x-0 ${
          mobileMenuOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="px-5 py-5 border-b border-[#EFEDE6] flex items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-lg bg-[#2D5A3D] text-white flex items-center justify-center shrink-0">
              <Sprout className="w-5 h-5" />
            </div>
            <div>
              <div className="font-serif font-semibold text-[15px] text-slate-900 leading-tight">
                AgriSoil Research
              </div>
              <div className="text-[11px] text-slate-500">Adaptive Irrigation Lab</div>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setMobileMenuOpen(false)}
            className="lg:hidden p-1 rounded text-slate-500 hover:bg-[#F0EEE8]"
            aria-label="Close navigation menu"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1 overflow-y-auto" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activePage === item.key;
            return (
              <button
                key={item.key}
                type="button"
                onClick={() => navigate(item.key)}
                className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-left transition-colors cursor-pointer ${
                  active
                    ? 'bg-[#E6EFE8] text-[#21442D]'
                    : 'text-slate-600 hover:bg-[#F7F6F2] hover:text-slate-900'
                }`}
              >
                <Icon className={`w-4 h-4 shrink-0 ${active ? 'text-[#2D5A3D]' : 'text-slate-400'}`} />
                <div className="min-w-0">
                  <div className={`text-sm leading-tight ${active ? 'font-semibold' : 'font-medium'}`}>
                    {item.label}
                  </div>
                  <div className="text-[11px] text-slate-500 truncate mt-0.5">{item.subtitle}</div>
                </div>
              </button>
            );
          })}
        </nav>

        {/* Backend Status Footer */}
        <div className="p-4 border-t border-[#EFEDE6] text-[11px] text-slate-500 space-y-1.5 bg-[#FCFBF8]">
          <div className="flex items-center gap-2 font-medium text-slate-700">
            <span
              className={`w-2 h-2 rounded-full ${
                health?.status === 'ok'
                  ? 'bg-[#2D5A3D]'
                  : bootstrapError
                    ? 'bg-[#B5452E]'
                    : 'bg-[#B45309]'
              }`}
            />
            {health?.status === 'ok'
              ? `API Connected (${health.dataset_rows.toLocaleString()} rows)`
              : bootstrapError
                ? 'API Offline'
                : 'Connecting…'}
          </div>
          {health && (
            <div className="font-mono text-[10px] text-slate-500">
              {health.districts_count} districts · {health.date_range[0]} → {health.date_range[1]}
            </div>
          )}
          <div className="font-mono text-[10px] text-slate-400 truncate" title={API_BASE_URL}>
            {API_BASE_URL}
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Persistent Research Prototype Disclaimer Header */}
        <header className="sticky top-0 z-20 bg-[#FCFBF8]/95 backdrop-blur border-b border-[#E2DFD7] px-4 sm:px-6 py-2.5 flex items-center justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-1.5 rounded-lg border border-[#E2DFD7] bg-white text-slate-700 hover:bg-[#F0EEE8]"
              aria-label="Open navigation menu"
            >
              <Menu className="w-4 h-4" />
            </button>
            <div className="flex items-center gap-2 text-xs text-slate-600 min-w-0">
              <Info className="w-3.5 h-3.5 text-[#4A7C59] shrink-0" />
              <span className="truncate">
                <strong className="text-slate-800">Research prototype:</strong> Weather data is real (Open-Meteo); soil observations &amp; risk labels are physically simulated.
              </span>
            </div>
          </div>
          {region && (
            <span className="hidden md:inline-flex items-center rounded-full bg-[#F0EEE8] border border-[#DFDCD3] px-2.5 py-0.5 text-[11px] font-medium text-slate-700 shrink-0">
              {region.name}
            </span>
          )}
        </header>

        <main className="flex-1 px-4 sm:px-6 lg:px-8 py-6 max-w-[1440px] w-full mx-auto">
          {bootstrapError && (
            <div className="mb-5 rounded-xl border border-[#EBC4BB] bg-[#FBEAE6] px-4 py-3 text-xs sm:text-sm text-[#7A2A1B] flex flex-wrap items-center justify-between gap-2">
              <span>{bootstrapError}</span>
              <button
                type="button"
                onClick={() => void bootstrap()}
                className="rounded-lg bg-white border border-[#E3B2A7] px-3 py-1 text-xs font-medium text-[#8F3220] hover:bg-[#FDF6F4] cursor-pointer"
              >
                Reconnect
              </button>
            </div>
          )}

          {activePage === 'overview' && (
            <OverviewPage
              region={region}
              selectedDistrictId={selectedDistrictId}
              onSelectDistrict={setSelectedDistrictId}
            />
          )}
          {activePage === 'explorer' && (
            <RegionalExplorerPage
              region={region}
              selectedDistrictId={selectedDistrictId}
              onSelectDistrict={setSelectedDistrictId}
              onNavigateToPredict={navigateToPredict}
            />
          )}
          {activePage === 'analytics' && (
            <SoilAnalyticsPage
              region={region}
              selectedDistrictId={selectedDistrictId}
              onSelectDistrict={setSelectedDistrictId}
            />
          )}
          {activePage === 'predict' && (
            <RiskPredictPage
              region={region}
              selectedDistrictId={selectedDistrictId}
              onSelectDistrict={setSelectedDistrictId}
            />
          )}
          {activePage === 'simulator' && (
            <SimulatorPage
              region={region}
              selectedDistrictId={selectedDistrictId}
              onSelectDistrict={setSelectedDistrictId}
            />
          )}
          {activePage === 'model-lab' && <ModelLabPage />}
        </main>
      </div>
    </div>
  );
}
