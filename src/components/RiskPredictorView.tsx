import React, { useMemo, useState } from 'react';
import { predictSingleEmployee } from '../ml/mlEngine';
import { Department, EmployeeProfileInput, PipelineResult } from '../types/hr';

interface RiskPredictorViewProps {
  pipeline: PipelineResult;
}

const PRESETS: { label: string; profile: EmployeeProfileInput }[] = [
  {
    label: 'High-Risk Sales Rep',
    profile: {
      age: 26,
      department: 'Sales',
      monthlyIncome: 3150,
      overTime: 'Yes',
      jobSatisfaction: 1,
      workLifeBalance: 2,
      environmentSatisfaction: 2,
      yearsAtCompany: 1,
      yearsSinceLastPromotion: 1,
      distanceFromHome: 21,
      numCompaniesWorked: 4,
      trainingTimesLastYear: 1,
      stockOptionLevel: 0,
    },
  },
  {
    label: 'Burned-Out R&D Engineer',
    profile: {
      age: 32,
      department: 'Research & Development',
      monthlyIncome: 5800,
      overTime: 'Yes',
      jobSatisfaction: 2,
      workLifeBalance: 1,
      environmentSatisfaction: 2,
      yearsAtCompany: 3,
      yearsSinceLastPromotion: 3,
      distanceFromHome: 15,
      numCompaniesWorked: 3,
      trainingTimesLastYear: 2,
      stockOptionLevel: 0,
    },
  },
  {
    label: 'Stable Senior Specialist',
    profile: {
      age: 43,
      department: 'Research & Development',
      monthlyIncome: 11400,
      overTime: 'No',
      jobSatisfaction: 4,
      workLifeBalance: 3,
      environmentSatisfaction: 4,
      yearsAtCompany: 11,
      yearsSinceLastPromotion: 2,
      distanceFromHome: 5,
      numCompaniesWorked: 1,
      trainingTimesLastYear: 3,
      stockOptionLevel: 2,
    },
  },
];

export const RiskPredictorView: React.FC<RiskPredictorViewProps> = ({ pipeline }) => {
  const [profile, setProfile] = useState<EmployeeProfileInput>(PRESETS[0].profile);

  const prediction = useMemo(
    () => predictSingleEmployee(profile, pipeline),
    [profile, pipeline]
  );

  const riskColorClass =
    prediction.riskTier === 'High Risk'
      ? 'text-red-600'
      : prediction.riskTier === 'Moderate Risk'
      ? 'text-amber-600'
      : 'text-emerald-700';

  const barColorClass =
    prediction.riskTier === 'High Risk'
      ? 'bg-red-600'
      : prediction.riskTier === 'Moderate Risk'
      ? 'bg-amber-500'
      : 'bg-emerald-600';

  return (
    <div className="space-y-8">
      <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Interactive Employee Attrition Risk Simulator
          </h1>
          <p className="mt-1 text-sm text-slate-600 max-w-2xl">
            Score any individual employee profile live across all three trained classifiers and translate model probabilities into actionable HR retention interventions.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 p-1 bg-slate-100 rounded-lg shrink-0">
          {PRESETS.map((preset) => (
            <button
              key={preset.label}
              type="button"
              onClick={() => setProfile(preset.profile)}
              className="px-3 py-1.5 text-xs font-medium text-slate-700 rounded-md hover:bg-white hover:text-slate-900 transition-colors whitespace-nowrap cursor-pointer"
            >
              {preset.label}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left: Input Profile Controls */}
        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-6 space-y-5">
          <h2 className="text-base font-semibold text-slate-900 border-b border-slate-100 pb-3">
            Employee HR Metrics Profile
          </h2>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-5 text-xs">
            <div>
              <label className="block font-medium text-slate-700 mb-1.5">Department</label>
              <select
                value={profile.department}
                onChange={(e) =>
                  setProfile({ ...profile, department: e.target.value as Department })
                }
                className="w-full px-3 py-2 bg-slate-50 border border-slate-200 rounded-lg text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-500/30"
              >
                <option value="Research & Development">Research & Development</option>
                <option value="Sales">Sales</option>
                <option value="Human Resources">Human Resources</option>
              </select>
            </div>

            <div>
              <label className="block font-medium text-slate-700 mb-1.5">OverTime Status</label>
              <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-lg">
                {(['Yes', 'No'] as const).map((opt) => (
                  <button
                    key={opt}
                    type="button"
                    onClick={() => setProfile({ ...profile, overTime: opt })}
                    className={`py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer ${
                      profile.overTime === opt
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {opt === 'Yes' ? 'Overtime: Yes' : 'Overtime: No'}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="flex justify-between font-medium text-slate-700 mb-1">
                <span>Monthly Income</span>
                <span className="font-mono tabular-nums text-slate-900">
                  ${profile.monthlyIncome.toLocaleString()}
                </span>
              </div>
              <input
                type="range"
                min={2200}
                max={18000}
                step={200}
                value={profile.monthlyIncome}
                onChange={(e) =>
                  setProfile({ ...profile, monthlyIncome: Number(e.target.value) })
                }
                className="w-full accent-blue-600"
              />
            </div>

            <div>
              <div className="flex justify-between font-medium text-slate-700 mb-1">
                <span>Age</span>
                <span className="font-mono tabular-nums text-slate-900">{profile.age} yrs</span>
              </div>
              <input
                type="range"
                min={21}
                max={60}
                step={1}
                value={profile.age}
                onChange={(e) => setProfile({ ...profile, age: Number(e.target.value) })}
                className="w-full accent-blue-600"
              />
            </div>

            <div>
              <div className="flex justify-between font-medium text-slate-700 mb-1">
                <span>Years at Company</span>
                <span className="font-mono tabular-nums text-slate-900">
                  {profile.yearsAtCompany} yrs
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={25}
                step={1}
                value={profile.yearsAtCompany}
                onChange={(e) =>
                  setProfile({ ...profile, yearsAtCompany: Number(e.target.value) })
                }
                className="w-full accent-blue-600"
              />
            </div>

            <div>
              <div className="flex justify-between font-medium text-slate-700 mb-1">
                <span>Distance From Home</span>
                <span className="font-mono tabular-nums text-slate-900">
                  {profile.distanceFromHome} miles
                </span>
              </div>
              <input
                type="range"
                min={1}
                max={29}
                step={1}
                value={profile.distanceFromHome}
                onChange={(e) =>
                  setProfile({ ...profile, distanceFromHome: Number(e.target.value) })
                }
                className="w-full accent-blue-600"
              />
            </div>

            <div>
              <div className="flex justify-between font-medium text-slate-700 mb-1">
                <span>Job Satisfaction (1–4)</span>
                <span className="font-mono tabular-nums text-slate-900">
                  {profile.jobSatisfaction} / 4
                </span>
              </div>
              <input
                type="range"
                min={1}
                max={4}
                step={1}
                value={profile.jobSatisfaction}
                onChange={(e) =>
                  setProfile({ ...profile, jobSatisfaction: Number(e.target.value) })
                }
                className="w-full accent-blue-600"
              />
            </div>

            <div>
              <div className="flex justify-between font-medium text-slate-700 mb-1">
                <span>Work-Life Balance (1–4)</span>
                <span className="font-mono tabular-nums text-slate-900">
                  {profile.workLifeBalance} / 4
                </span>
              </div>
              <input
                type="range"
                min={1}
                max={4}
                step={1}
                value={profile.workLifeBalance}
                onChange={(e) =>
                  setProfile({ ...profile, workLifeBalance: Number(e.target.value) })
                }
                className="w-full accent-blue-600"
              />
            </div>

            <div>
              <div className="flex justify-between font-medium text-slate-700 mb-1">
                <span>Environment Satisfaction (1–4)</span>
                <span className="font-mono tabular-nums text-slate-900">
                  {profile.environmentSatisfaction} / 4
                </span>
              </div>
              <input
                type="range"
                min={1}
                max={4}
                step={1}
                value={profile.environmentSatisfaction}
                onChange={(e) =>
                  setProfile({ ...profile, environmentSatisfaction: Number(e.target.value) })
                }
                className="w-full accent-blue-600"
              />
            </div>

            <div>
              <div className="flex justify-between font-medium text-slate-700 mb-1">
                <span>Stock Option Level (0–3)</span>
                <span className="font-mono tabular-nums text-slate-900">
                  Level {profile.stockOptionLevel}
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={3}
                step={1}
                value={profile.stockOptionLevel}
                onChange={(e) =>
                  setProfile({ ...profile, stockOptionLevel: Number(e.target.value) })
                }
                className="w-full accent-blue-600"
              />
            </div>

            <div>
              <div className="flex justify-between font-medium text-slate-700 mb-1">
                <span>Years Since Last Promotion</span>
                <span className="font-mono tabular-nums text-slate-900">
                  {profile.yearsSinceLastPromotion} yrs
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={12}
                step={1}
                value={profile.yearsSinceLastPromotion}
                onChange={(e) =>
                  setProfile({ ...profile, yearsSinceLastPromotion: Number(e.target.value) })
                }
                className="w-full accent-blue-600"
              />
            </div>

            <div>
              <div className="flex justify-between font-medium text-slate-700 mb-1">
                <span>Prior Companies Worked</span>
                <span className="font-mono tabular-nums text-slate-900">
                  {profile.numCompaniesWorked}
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={9}
                step={1}
                value={profile.numCompaniesWorked}
                onChange={(e) =>
                  setProfile({ ...profile, numCompaniesWorked: Number(e.target.value) })
                }
                className="w-full accent-blue-600"
              />
            </div>
          </div>
        </div>

        {/* Right: Live Multi-Model Inference & Retention Action Plan */}
        <div className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-6 space-y-6">
          <div>
            <div className="text-xs font-medium text-slate-500">
              Predicted Attrition Probability (Ensemble)
            </div>
            <div className="mt-2 flex items-baseline justify-between">
              <span className={`text-4xl font-bold font-mono tabular-nums ${riskColorClass}`}>
                {(prediction.ensembleProbability * 100).toFixed(1)}%
              </span>
              <span className={`text-sm font-semibold ${riskColorClass}`}>
                {prediction.riskTier}
              </span>
            </div>
            <div className="mt-3 w-full h-2.5 bg-slate-100 rounded-full overflow-hidden">
              <div
                className={`h-full rounded-full transition-all duration-200 ${barColorClass}`}
                style={{ width: `${Math.min(100, Math.max(3, prediction.ensembleProbability * 100))}%` }}
              />
            </div>
          </div>

          {/* Individual Model Probabilities */}
          <div className="pt-4 border-t border-slate-100 space-y-2.5">
            <div className="text-xs font-semibold text-slate-800">
              Individual Model Predictions
            </div>
            <div className="grid grid-cols-3 gap-3 text-center">
              <div className="py-2.5 px-2 bg-slate-50 rounded-lg border border-slate-100">
                <div className="text-[11px] text-slate-500">Logistic Reg.</div>
                <div className="text-sm font-bold font-mono tabular-nums text-slate-900 mt-0.5">
                  {(prediction.probabilities.logistic_regression * 100).toFixed(1)}%
                </div>
              </div>
              <div className="py-2.5 px-2 bg-slate-50 rounded-lg border border-slate-100">
                <div className="text-[11px] text-slate-500">Decision Tree</div>
                <div className="text-sm font-bold font-mono tabular-nums text-slate-900 mt-0.5">
                  {(prediction.probabilities.decision_tree * 100).toFixed(1)}%
                </div>
              </div>
              <div className="py-2.5 px-2 bg-slate-50 rounded-lg border border-slate-100">
                <div className="text-[11px] text-slate-500">Random Forest</div>
                <div className="text-sm font-bold font-mono tabular-nums text-slate-900 mt-0.5">
                  {(prediction.probabilities.random_forest * 100).toFixed(1)}%
                </div>
              </div>
            </div>
          </div>

          {/* Key Risk & Protective Factors */}
          <div className="pt-4 border-t border-slate-100 space-y-2.5">
            <div className="text-xs font-semibold text-slate-800">
              Key Signal Attribution
            </div>
            <ul className="space-y-2 text-xs">
              {prediction.riskDrivers.map((d, idx) => (
                <li key={idx} className="flex items-start justify-between gap-3">
                  <div>
                    <span className="font-medium text-slate-900">{d.label}</span>
                    <div className="text-slate-500">{d.impact}</div>
                  </div>
                  <span
                    className={`shrink-0 font-medium ${
                      d.severity === 'high'
                        ? 'text-red-600'
                        : d.severity === 'medium'
                        ? 'text-amber-600'
                        : 'text-emerald-700'
                    }`}
                  >
                    {d.severity === 'high'
                      ? 'High Risk'
                      : d.severity === 'medium'
                      ? 'Watch'
                      : 'Protective'}
                  </span>
                </li>
              ))}
            </ul>
          </div>

          {/* Recommended HR Actions */}
          <div className="pt-4 border-t border-slate-100 space-y-2">
            <div className="text-xs font-semibold text-slate-800">
              Recommended HR Interventions
            </div>
            <ul className="space-y-1.5 text-xs text-slate-600 list-disc pl-4 leading-relaxed">
              {prediction.recommendations.map((rec, idx) => (
                <li key={idx}>{rec}</li>
              ))}
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
};
