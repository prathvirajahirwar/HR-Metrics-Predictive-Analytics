import React, { useMemo, useRef, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Download, RotateCcw, Search, Upload } from 'lucide-react';
import { Department, EdaSummary, EmployeeRecord } from '../types/hr';

interface OverviewAndEdaViewProps {
  records: EmployeeRecord[];
  eda: EdaSummary;
  isCustomDataset: boolean;
  csvError: string | null;
  onUploadCsv: (csvText: string) => void;
  onResetDataset: () => void;
  onDownloadCsv: () => void;
}

export const OverviewAndEdaView: React.FC<OverviewAndEdaViewProps> = ({
  records,
  eda,
  isCustomDataset,
  csvError,
  onUploadCsv,
  onResetDataset,
  onDownloadCsv,
}) => {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [deptFilter, setDeptFilter] = useState<'All' | Department>('All');
  const [attritionFilter, setAttritionFilter] = useState<'All' | 'Yes' | 'No'>('All');
  const [page, setPage] = useState(0);
  const pageSize = 12;

  const filteredRecords = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return records.filter((r) => {
      if (deptFilter !== 'All' && r.department !== deptFilter) return false;
      if (attritionFilter !== 'All' && r.attrition !== attritionFilter) return false;
      if (q) {
        return (
          r.employeeId.toLowerCase().includes(q) ||
          r.jobRole.toLowerCase().includes(q) ||
          r.department.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [records, searchQuery, deptFilter, attritionFilter]);

  const totalPages = Math.max(1, Math.ceil(filteredRecords.length / pageSize));
  const safePage = Math.min(page, totalPages - 1);
  const pageRows = filteredRecords.slice(safePage * pageSize, (safePage + 1) * pageSize);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        onUploadCsv(reader.result);
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const deptChartData = eda.byDepartment.map((d) => ({
    name: d.department === 'Research & Development' ? 'R&D' : d.department,
    fullName: d.department,
    rate: Number((d.rate * 100).toFixed(1)),
    attrition: d.attrition,
    total: d.total,
  }));

  const incomeChartData = eda.byIncomeBracket.map((b) => ({
    name: b.bracket,
    rate: Number((b.rate * 100).toFixed(1)),
    attrition: b.attrition,
    total: b.total,
  }));

  const satisfactionChartData = eda.bySatisfaction.map((s) => ({
    name: s.level,
    rate: Number((s.rate * 100).toFixed(1)),
    attrition: s.attrition,
    total: s.total,
  }));

  const overTimeYes = eda.byOverTime.find((o) => o.status.includes('Yes'));
  const overTimeNo = eda.byOverTime.find((o) => o.status.includes('No'));

  return (
    <div className="space-y-8">
      {/* Section Heading & Dataset Controls */}
      <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Exploratory HR Metrics & Dataset Audit
          </h1>
          <p className="mt-1 text-sm text-slate-600 max-w-3xl">
            Inspect workforce demographics, baseline attrition imbalance, and bivariate turnover drivers before predictive modeling.
            <span className="mx-2 text-slate-300" aria-hidden="true">·</span>
            <span className="font-mono text-xs text-slate-500 tabular-nums">
              {isCustomDataset ? 'Custom CSV Active' : 'Enterprise HRIS Benchmark (1,470 records, 15 predictors)'}
            </span>
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 shrink-0">
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,text/csv"
            onChange={handleFileChange}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Upload className="w-3.5 h-3.5" />
            Upload Custom CSV
          </button>
          {isCustomDataset && (
            <button
              type="button"
              onClick={onResetDataset}
              className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Restore Default Data
            </button>
          )}
          <button
            type="button"
            onClick={onDownloadCsv}
            className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-900 bg-slate-100 border border-slate-200 rounded-lg hover:bg-slate-200/70 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            Download CSV
          </button>
        </div>
      </div>

      {csvError && (
        <div className="p-4 text-sm text-red-800 bg-red-50 border border-red-200 rounded-xl">
          <span className="font-semibold">CSV Import Error: </span>
          {csvError}
        </div>
      )}

      {/* 4-Column KPI Strip — Single Flat Container with Hairline Dividers */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 bg-white border border-slate-200 rounded-xl divide-y sm:divide-y-0 sm:divide-x divide-slate-200">
        <div className="p-5">
          <div className="text-xs font-medium text-slate-500">Total Workforce</div>
          <div className="mt-2 text-2xl font-bold font-mono tabular-nums text-slate-900">
            {eda.totalEmployees.toLocaleString()}
          </div>
          <div className="mt-1 text-xs text-slate-500 tabular-nums">
            {eda.retainedCount.toLocaleString()} retained · {eda.attritionCount.toLocaleString()} exits
          </div>
        </div>
        <div className="p-5">
          <div className="text-xs font-medium text-slate-500">Baseline Attrition Rate</div>
          <div className="mt-2 text-2xl font-bold font-mono tabular-nums text-red-600">
            {(eda.attritionRate * 100).toFixed(1)}%
          </div>
          <div className="mt-1 text-xs text-slate-500">
            Imbalanced binary target (class weighting advised)
          </div>
        </div>
        <div className="p-5">
          <div className="text-xs font-medium text-slate-500">Overtime Attrition Gap</div>
          <div className="mt-2 text-2xl font-bold font-mono tabular-nums text-slate-900">
            {((overTimeYes?.rate ?? 0) * 100).toFixed(1)}%
            <span className="ml-2 text-sm font-normal text-slate-500">
              vs {((overTimeNo?.rate ?? 0) * 100).toFixed(1)}%
            </span>
          </div>
          <div className="mt-1 text-xs text-slate-500 tabular-nums">
            {(eda.overTimeRate * 100).toFixed(1)}% of employees work overtime
          </div>
        </div>
        <div className="p-5">
          <div className="text-xs font-medium text-slate-500">Mean Monthly Income</div>
          <div className="mt-2 text-2xl font-bold font-mono tabular-nums text-slate-900">
            ${Math.round(eda.avgMonthlyIncome).toLocaleString()}
          </div>
          <div className="mt-1 text-xs text-slate-500 tabular-nums">
            Avg age {eda.avgAge.toFixed(1)} yrs · Tenure {eda.avgYearsAtCompany.toFixed(1)} yrs
          </div>
        </div>
      </div>

      {/* Primary EDA Visualizations — 2-Column Analytical Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Chart 1: Attrition by Department & Income */}
        <div className="bg-white border border-slate-200 rounded-xl p-6">
          <div className="flex items-baseline justify-between gap-4 mb-5">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Attrition Rate by Monthly Income Bracket
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Lower compensation bands experience sharply higher voluntary turnover
              </p>
            </div>
            <span className="text-xs font-mono text-slate-500 tabular-nums shrink-0">
              % of bracket
            </span>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={incomeChartData} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis
                  dataKey="name"
                  tick={{ fill: '#475569', fontSize: 12 }}
                  axisLine={{ stroke: '#CBD5E1' }}
                  tickLine={false}
                />
                <YAxis
                  tick={{ fill: '#64748B', fontSize: 12 }}
                  axisLine={false}
                  tickLine={false}
                  unit="%"
                />
                <Tooltip
                  formatter={(value) => [`${value ?? 0}%`, 'Attrition Rate']}
                  contentStyle={{
                    backgroundColor: '#0F172A',
                    border: 'none',
                    borderRadius: '8px',
                    color: '#F8FAFC',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="rate" radius={[6, 6, 0, 0]} maxBarSize={54}>
                  {incomeChartData.map((entry, idx) => (
                    <Cell
                      key={entry.name}
                      fill={idx === 0 ? '#DC2626' : idx === 1 ? '#D97706' : '#2563EB'}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Chart 2: Feature Correlations with Attrition */}
        <div className="bg-white border border-slate-200 rounded-xl p-6">
          <div className="flex items-baseline justify-between gap-4 mb-5">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Pearson Correlation with Employee Attrition
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Positive values elevate exit risk · Negative values indicate retention protection
              </p>
            </div>
            <span className="text-xs font-mono text-slate-500 tabular-nums shrink-0">
              r ∈ [-1, +1]
            </span>
          </div>
          <div className="space-y-2.5">
            {eda.featureCorrelations.slice(0, 9).map((item) => {
              const r = item.correlationWithAttrition;
              const isPos = r >= 0;
              const widthPct = Math.min(100, Math.abs(r) * 260);
              return (
                <div key={item.feature} className="grid grid-cols-12 items-center gap-3 text-xs">
                  <div className="col-span-5 text-slate-700 font-medium truncate">
                    {item.feature}
                  </div>
                  <div className="col-span-5 flex items-center">
                    <div className="w-full h-2.5 bg-slate-100 rounded-full overflow-hidden">
                      <div
                        className={`h-full rounded-full ${isPos ? 'bg-red-600' : 'bg-blue-600'}`}
                        style={{ width: `${Math.max(4, widthPct)}%` }}
                      />
                    </div>
                  </div>
                  <div
                    className={`col-span-2 text-right font-mono tabular-nums font-medium ${
                      isPos ? 'text-red-700' : 'text-blue-700'
                    }`}
                  >
                    {isPos ? '+' : ''}
                    {r.toFixed(3)}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Secondary EDA Row: Department & Job Satisfaction */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-slate-200 rounded-xl p-6">
          <h2 className="text-base font-semibold text-slate-900">
            Attrition Rate by Department
          </h2>
          <p className="text-xs text-slate-500 mt-0.5 mb-5">
            Headcount distribution and departmental turnover exposure
          </p>
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={deptChartData} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis
                  dataKey="name"
                  tick={{ fill: '#475569', fontSize: 12 }}
                  axisLine={{ stroke: '#CBD5E1' }}
                  tickLine={false}
                />
                <YAxis
                  tick={{ fill: '#64748B', fontSize: 12 }}
                  axisLine={false}
                  tickLine={false}
                  unit="%"
                />
                <Tooltip
                  formatter={(value) => [`${value ?? 0}%`, 'Attrition Rate']}
                  contentStyle={{
                    backgroundColor: '#0F172A',
                    border: 'none',
                    borderRadius: '8px',
                    color: '#F8FAFC',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="rate" fill="#0F172A" radius={[6, 6, 0, 0]} maxBarSize={56} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-6">
          <h2 className="text-base font-semibold text-slate-900">
            Attrition Rate by Job Satisfaction Level
          </h2>
          <p className="text-xs text-slate-500 mt-0.5 mb-5">
            Inverse monotonic drop in exits as survey satisfaction increases from 1 to 4
          </p>
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={satisfactionChartData}
                margin={{ top: 8, right: 12, left: -12, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis
                  dataKey="name"
                  tick={{ fill: '#475569', fontSize: 12 }}
                  axisLine={{ stroke: '#CBD5E1' }}
                  tickLine={false}
                />
                <YAxis
                  tick={{ fill: '#64748B', fontSize: 12 }}
                  axisLine={false}
                  tickLine={false}
                  unit="%"
                />
                <Tooltip
                  formatter={(value) => [`${value ?? 0}%`, 'Attrition Rate']}
                  contentStyle={{
                    backgroundColor: '#0F172A',
                    border: 'none',
                    borderRadius: '8px',
                    color: '#F8FAFC',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="rate" fill="#2563EB" radius={[6, 6, 0, 0]} maxBarSize={52} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* High-Density Employee Dataset Explorer Table */}
      <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="p-5 border-b border-slate-200 flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Workforce Records Explorer
            </h2>
            <p className="text-xs text-slate-500 mt-0.5 tabular-nums">
              Showing {filteredRecords.length.toLocaleString()} of {records.length.toLocaleString()} employee rows
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => {
                  setSearchQuery(e.target.value);
                  setPage(0);
                }}
                placeholder="Search ID or role..."
                className="pl-8 pr-3 py-1.5 text-xs bg-slate-50 border border-slate-200 rounded-lg text-slate-800 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-blue-500/30 focus:border-blue-500"
              />
            </div>

            <select
              value={deptFilter}
              onChange={(e) => {
                setDeptFilter(e.target.value as 'All' | Department);
                setPage(0);
              }}
              aria-label="Filter by department"
              className="px-3 py-1.5 text-xs bg-slate-50 border border-slate-200 rounded-lg text-slate-700 focus:outline-none focus:ring-2 focus:ring-blue-500/30"
            >
              <option value="All">All Departments</option>
              <option value="Research & Development">Research & Development</option>
              <option value="Sales">Sales</option>
              <option value="Human Resources">Human Resources</option>
            </select>

            <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
              {(['All', 'Yes', 'No'] as const).map((status) => (
                <button
                  key={status}
                  type="button"
                  onClick={() => {
                    setAttritionFilter(status);
                    setPage(0);
                  }}
                  className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                    attritionFilter === status
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {status === 'All' ? 'All' : status === 'Yes' ? 'Attrition' : 'Retained'}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50/70 text-xs font-medium text-slate-500">
                <th className="py-2.5 px-4">ID</th>
                <th className="py-2.5 px-4">Department</th>
                <th className="py-2.5 px-4">Job Role</th>
                <th className="py-2.5 px-4 text-right">Age</th>
                <th className="py-2.5 px-4 text-right">Monthly Income</th>
                <th className="py-2.5 px-4 text-right">Tenure</th>
                <th className="py-2.5 px-4">OverTime</th>
                <th className="py-2.5 px-4 text-right">Job Sat.</th>
                <th className="py-2.5 px-4">Attrition</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-xs">
              {pageRows.length === 0 ? (
                <tr>
                  <td colSpan={9} className="py-10 text-center text-slate-500">
                    No employee records match your current search or filter criteria.
                  </td>
                </tr>
              ) : (
                pageRows.map((row) => (
                  <tr key={row.employeeId} className="hover:bg-slate-50/80 transition-colors">
                    <td className="py-2.5 px-4 font-mono tabular-nums text-slate-700">
                      {row.employeeId}
                    </td>
                    <td className="py-2.5 px-4 text-slate-700">{row.department}</td>
                    <td className="py-2.5 px-4 text-slate-600">{row.jobRole}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {row.age}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-900 font-medium">
                      ${row.monthlyIncome.toLocaleString()}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {row.yearsAtCompany} yrs
                    </td>
                    <td
                      className={`py-2.5 px-4 font-medium ${
                        row.overTime === 'Yes' ? 'text-amber-700' : 'text-slate-500'
                      }`}
                    >
                      {row.overTime}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {row.jobSatisfaction}/4
                    </td>
                    <td
                      className={`py-2.5 px-4 font-semibold ${
                        row.attrition === 'Yes' ? 'text-red-600' : 'text-emerald-700'
                      }`}
                    >
                      {row.attrition === 'Yes' ? 'Yes (Exit)' : 'No (Retained)'}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        <div className="px-5 py-3 border-t border-slate-200 flex items-center justify-between text-xs text-slate-600">
          <span className="font-mono tabular-nums">
            Page {safePage + 1} of {totalPages}
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={safePage === 0}
              onClick={() => setPage((p) => Math.max(0, p - 1))}
              className="px-3 py-1.5 rounded-md border border-slate-200 bg-white hover:bg-slate-50 disabled:opacity-40 cursor-pointer disabled:cursor-not-allowed"
            >
              Previous
            </button>
            <button
              type="button"
              disabled={safePage >= totalPages - 1}
              onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
              className="px-3 py-1.5 rounded-md border border-slate-200 bg-white hover:bg-slate-50 disabled:opacity-40 cursor-pointer disabled:cursor-not-allowed"
            >
              Next
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
