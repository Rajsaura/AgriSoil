import axios from 'axios';
import type {
  EdaResponse,
  FieldStateInput,
  HealthResponse,
  ModelLabResponse,
  OverviewResponse,
  PredictResponse,
  RegionsResponse,
  SimulateRequest,
  SimulateResponse,
} from '../types/api';

const BASE_URL = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/+$/, '') || 'http://localhost:8000';

export const API_BASE_URL = BASE_URL;

export const http = axios.create({
  baseURL: BASE_URL,
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json',
  },
});

export function extractApiError(err: unknown): string {
  if (axios.isAxiosError(err)) {
    if (!err.response) {
      return `Unable to reach the FastAPI backend at ${BASE_URL}. Start it with: python -m uvicorn api.main:app --reload --port 8000`;
    }
    const detail = (err.response.data as { detail?: unknown } | undefined)?.detail;
    if (typeof detail === 'string') return detail;
    if (Array.isArray(detail)) {
      return detail
        .map((d) => (typeof d === 'object' && d && 'msg' in d ? String((d as { msg: unknown }).msg) : JSON.stringify(d)))
        .join('; ');
    }
    return `API error (${err.response.status}): ${err.message}`;
  }
  return err instanceof Error ? err.message : 'Unexpected error occurred.';
}

export async function fetchHealth(): Promise<HealthResponse> {
  const { data } = await http.get<HealthResponse>('/api/health');
  return data;
}

export async function fetchRegions(): Promise<RegionsResponse> {
  const { data } = await http.get<RegionsResponse>('/api/regions');
  return data;
}

export async function fetchOverview(districtId?: string | null, days = 180): Promise<OverviewResponse> {
  const params: Record<string, string | number> = { days };
  if (districtId) params.district_id = districtId;
  const { data } = await http.get<OverviewResponse>('/api/overview', { params });
  return data;
}

export async function fetchEda(districtId?: string | null, decompDays = 365): Promise<EdaResponse> {
  const params: Record<string, string | number> = { decomp_days: decompDays };
  if (districtId) params.district_id = districtId;
  const { data } = await http.get<EdaResponse>('/api/eda', { params });
  return data;
}

export async function postPredict(payload: FieldStateInput): Promise<PredictResponse> {
  const { data } = await http.post<PredictResponse>('/api/predict', payload);
  return data;
}

export async function postSimulate(payload: SimulateRequest): Promise<SimulateResponse> {
  const { data } = await http.post<SimulateResponse>('/api/simulate', payload);
  return data;
}

export async function fetchModelLab(): Promise<ModelLabResponse> {
  const { data } = await http.get<ModelLabResponse>('/api/model-lab');
  return data;
}
