import type { ReactNode } from 'react';
import { AlertCircle, RefreshCw } from 'lucide-react';

export function Card({
  children,
  className = '',
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <div
      className={`bg-white border border-[#E2DFD7] rounded-xl shadow-[0_1px_2px_rgba(30,41,59,0.03)] ${className}`}
    >
      {children}
    </div>
  );
}

export function CardHeader({
  title,
  subtitle,
  action,
}: {
  title: string;
  subtitle?: string;
  action?: ReactNode;
}) {
  return (
    <div className="flex flex-wrap items-start justify-between gap-2 px-5 pt-4 pb-3 border-b border-[#EFEDE6]">
      <div>
        <h3 className="text-[15px] font-semibold text-slate-800 tracking-tight">{title}</h3>
        {subtitle && <p className="text-xs text-slate-500 mt-0.5">{subtitle}</p>}
      </div>
      {action}
    </div>
  );
}

export function SectionHeading({
  title,
  description,
  actions,
}: {
  title: string;
  description: string;
  actions?: ReactNode;
}) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-4 mb-5">
      <div>
        <h1 className="font-serif text-2xl sm:text-[26px] font-semibold text-slate-900 tracking-tight">
          {title}
        </h1>
        <p className="text-sm text-slate-600 mt-1 max-w-3xl">{description}</p>
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2.5">{actions}</div>}
    </div>
  );
}

export function KpiCard({
  label,
  value,
  subtext,
  icon,
  tone = 'default',
}: {
  label: string;
  value: string;
  subtext?: string;
  icon?: ReactNode;
  tone?: 'default' | 'forest' | 'water' | 'amber' | 'terracotta';
}) {
  const accentMap = {
    default: 'text-slate-600 bg-[#F0EEE8]',
    forest: 'text-[#2D5A3D] bg-[#E6EFE8]',
    water: 'text-[#2C6E91] bg-[#E6F2F7]',
    amber: 'text-[#B45309] bg-[#FEF3C7]',
    terracotta: 'text-[#B5452E] bg-[#FBEAE6]',
  };
  return (
    <Card className="p-4">
      <div className="flex items-start justify-between gap-2">
        <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-slate-500">
          {label}
        </span>
        {icon && <span className={`p-1.5 rounded-lg ${accentMap[tone]}`}>{icon}</span>}
      </div>
      <div className="mt-2 text-2xl font-semibold text-slate-900 tabular-nums font-mono leading-tight">
        {value}
      </div>
      {subtext && <p className="mt-1.5 text-xs text-slate-500">{subtext}</p>}
    </Card>
  );
}

export function Badge({
  children,
  tone = 'neutral',
  className = '',
}: {
  children: ReactNode;
  tone?: 'neutral' | 'forest' | 'sage' | 'water' | 'amber' | 'terracotta';
  className?: string;
}) {
  const styles = {
    neutral: 'bg-[#F0EEE8] text-slate-700 border-[#DFDCD3]',
    forest: 'bg-[#E6EFE8] text-[#21442D] border-[#C6DBC9]',
    sage: 'bg-[#EEF4EF] text-[#356145] border-[#D2E2D5]',
    water: 'bg-[#E6F2F7] text-[#1F536E] border-[#C4DEEA]',
    amber: 'bg-[#FEF3C7] text-[#92400E] border-[#F6D68B]',
    terracotta: 'bg-[#FBEAE6] text-[#8F3220] border-[#EBC4BB]',
  };
  return (
    <span
      className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-medium border ${styles[tone]} ${className}`}
    >
      {children}
    </span>
  );
}

export function LoadingSkeleton({ rows = 3 }: { rows?: number }) {
  return (
    <div className="space-y-4 animate-pulse" aria-label="Loading data">
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {Array.from({ length: 4 }).map((_, i) => (
          <div key={i} className="h-28 bg-[#EAE7DF] rounded-xl border border-[#E2DFD7]" />
        ))}
      </div>
      <div className={`grid grid-cols-1 lg:grid-cols-2 gap-4`}>
        {Array.from({ length: Math.min(rows, 2) }).map((_, i) => (
          <div key={i} className="h-72 bg-[#EAE7DF] rounded-xl border border-[#E2DFD7]" />
        ))}
      </div>
    </div>
  );
}

export function ErrorBanner({
  message,
  onRetry,
}: {
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div className="rounded-xl border border-[#EBC4BB] bg-[#FBEAE6] p-5 text-[#7A2A1B]">
      <div className="flex items-start gap-3">
        <AlertCircle className="w-5 h-5 mt-0.5 shrink-0 text-[#B5452E]" />
        <div className="flex-1 min-w-0">
          <h4 className="font-semibold text-sm">Could not load data from FastAPI backend</h4>
          <p className="text-xs sm:text-sm mt-1 text-[#8F3220] break-words">{message}</p>
          {onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="mt-3 inline-flex items-center gap-1.5 rounded-lg bg-white px-3 py-1.5 text-xs font-medium text-[#8F3220] border border-[#E3B2A7] hover:bg-[#FDF6F4] transition-colors cursor-pointer"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              Retry request
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

export function cgwbTone(status: string): 'forest' | 'amber' | 'terracotta' | 'neutral' {
  if (status === 'Safe') return 'forest';
  if (status === 'Semi-Critical') return 'amber';
  if (status === 'Critical') return 'amber';
  if (status === 'Over-Exploited') return 'terracotta';
  return 'neutral';
}

export function cgwbHex(status: string): string {
  if (status === 'Safe') return '#2D5A3D';
  if (status === 'Semi-Critical') return '#B45309';
  if (status === 'Critical') return '#C26A1B';
  if (status === 'Over-Exploited') return '#B5452E';
  return '#64748B';
}

export function statusTone(label: string): 'forest' | 'amber' | 'terracotta' | 'water' | 'neutral' {
  if (label === 'Optimal') return 'forest';
  if (label === 'Under-Irrigated' || label === 'Under-Irrigation') return 'terracotta';
  if (label === 'Over-Irrigated' || label === 'Over-Irrigation') return 'water';
  if (label === 'Salinity/Alkalinity') return 'amber';
  return 'neutral';
}

export function formatShortLabel(flag: string): string {
  return flag
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}
