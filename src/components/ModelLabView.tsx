import React, { useMemo, useState } from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { RefreshCw, SlidersHorizontal } from 'lucide-react';
import { evaluateAtThreshold } from '../ml/mlEngine';
import { ModelKey, PipelineResult, TrainingConfig } from '../types/hr';

interface ModelLabViewProps {
  pipeline: PipelineResult;
  config: TrainingConfig;
  threshold: number;
  selectedModel: ModelKey;
  onSelectModel: (key: ModelKey) => void;
  onThresholdChange: (value: number) => void;
  onUpdateConfigAndRetrain: (next: TrainingConfig) => void;
}

const MODEL_KEYS: ModelKey[] = ['logistic_regression', 'decision_tree', 'random_forest'];

export const ModelLabView: React.FC<ModelLabViewProps> = ({
  pipeline,
  config,
  threshold,
  selectedModel,
  onSelectModel,
  onThresholdChange,
  onUpdateConfigAndRetrain,
}) => {
  const [draftConfig, setDraftConfig] = useState<TrainingConfig>(config);
  const [showTuning, setShowTuning] = useState(false);
  const [diagnosticTab, setDiagnosticTab] = useState<'pr_curve' | 'loss_or_rules'>('pr_curve');

  const metricsMap = useMemo(() => {
    return Object.fromEntries(
      MODEL_KEYS.map((k) => {
        const m = pipeline.models[k];
        return [
          k,
          evaluateAtThreshold(pipeline.yTest, m.testProbabilities, threshold, m.rocAuc, m.prAuc),
        ];
      })
    ) as Record<ModelKey, ReturnType<typeof evaluateAtThreshold>>;
  }, [pipeline, threshold]);

  const activeModel = pipeline.models[selectedModel];
  const activeMetrics = metricsMap[selectedModel];
  const cm = activeMetrics.confusionMatrix;

  // Interpolate ROC curves onto a common FPR grid [0, 0.02, ..., 1.0] for clean multi-series Recharts plotting
  const rocSeriesData = useMemo(() => {
    const interpY = (pts: { fpr: number; tpr: number }[], x: number): number => {
      if (pts.length === 0) return 0;
      if (x <= pts[0].fpr) return pts[0].tpr;
      for (let i = 1; i < pts.length; i++) {
        if (pts[i].fpr >= x) {
          const span = pts[i].fpr - pts[i - 1].fpr;
          if (span < 1e-9) return pts[i].tpr;
          const frac = (x - pts[i - 1].fpr) / span;
          return pts[i - 1].tpr + frac * (pts[i].tpr - pts[i - 1].tpr);
        }
      }
      return pts[pts.length - 1].tpr;
    };

    const grid: {
      fpr: number;
      lr: number;
      dt: number;
      rf: number;
      baseline: number;
    }[] = [];

    for (let step = 0; step <= 40; step++) {
      const x = Number((step / 40).toFixed(3));
      grid.push({
        fpr: x,
        lr: Number(interpY(pipeline.models.logistic_regression.rocCurve, x).toFixed(3)),
        dt: Number(interpY(pipeline.models.decision_tree.rocCurve, x).toFixed(3)),
        rf: Number(interpY(pipeline.models.random_forest.rocCurve, x).toFixed(3)),
        baseline: x,
      });
    }
    return grid;
  }, [pipeline]);

  // Interpolate Precision-Recall curves onto common Recall grid
  const prSeriesData = useMemo(() => {
    const interpP = (pts: { recall: number; precision: number }[], r: number): number => {
      if (pts.length === 0) return 0;
      if (r <= pts[0].recall) return pts[0].precision;
      for (let i = 1; i < pts.length; i++) {
        if (pts[i].recall >= r) {
          const span = pts[i].recall - pts[i - 1].recall;
          if (span < 1e-9) return pts[i].precision;
          const frac = (r - pts[i - 1].recall) / span;
          return pts[i - 1].precision + frac * (pts[i].precision - pts[i - 1].precision);
        }
      }
      return pts[pts.length - 1].precision;
    };

    const grid: { recall: number; lr: number; dt: number; rf: number }[] = [];
    for (let step = 0; step <= 35; step++) {
      const r = Number((step / 35).toFixed(3));
      grid.push({
        recall: r,
        lr: Number(interpP(pipeline.models.logistic_regression.prCurve, r).toFixed(3)),
        dt: Number(interpP(pipeline.models.decision_tree.prCurve, r).toFixed(3)),
        rf: Number(interpP(pipeline.models.random_forest.prCurve, r).toFixed(3)),
      });
    }
    return grid;
  }, [pipeline]);

  const handleRetrain = () => {
    onUpdateConfigAndRetrain(draftConfig);
  };

  const configDirty = JSON.stringify(draftConfig) !== JSON.stringify(config);

  return (
    <div className="space-y-8">
      {/* Header & Tuning Action */}
      <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Predictive Modeling, Tuning & Diagnostics
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Stratified {Math.round((1 - pipeline.config.testSplitRatio) * 100)}/{Math.round(pipeline.config.testSplitRatio * 100)} split
            <span className="mx-2 text-slate-300" aria-hidden="true">·</span>
            <span className="font-mono text-xs text-slate-600 tabular-nums">
              {pipeline.trainCount} train / {pipeline.testCount} test rows
            </span>
            <span className="mx-2 text-slate-300" aria-hidden="true">·</span>
            <span className="font-mono text-xs text-slate-600 tabular-nums">
              5-fold stratified CV
            </span>
            <span className="mx-2 text-slate-300" aria-hidden="true">·</span>
            <span className="font-mono text-xs text-slate-500 tabular-nums">
              Trained in {pipeline.trainingDurationMs}ms
            </span>
          </p>
        </div>

        <button
          type="button"
          onClick={() => setShowTuning((v) => !v)}
          className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-slate-800 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
        >
          <SlidersHorizontal className="w-3.5 h-3.5" />
          {showTuning ? 'Hide Hyperparameter Controls' : 'Tune Hyperparameters & Split'}
        </button>
      </div>

      {/* Expandable Hyperparameter Tuning Panel */}
      {showTuning && (
        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-5">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 border-b border-slate-100 pb-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Training Pipeline & Hyperparameter Configuration
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Adjust train/test split, class weighting, and algorithm regularization, then retrain all 3 models live.
              </p>
            </div>
            <button
              type="button"
              onClick={handleRetrain}
              className={`inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                configDirty
                  ? 'bg-blue-600 text-white hover:bg-blue-700'
                  : 'bg-slate-900 text-white hover:bg-slate-800'
              }`}
            >
              <RefreshCw className="w-3.5 h-3.5" />
              Retrain All Models
            </button>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-5 text-xs">
            <div className="space-y-2">
              <label className="block font-medium text-slate-700">
                Holdout Test Ratio: <span className="font-mono tabular-nums">{Math.round(draftConfig.testSplitRatio * 100)}%</span>
              </label>
              <input
                type="range"
                min={0.15}
                max={0.35}
                step={0.05}
                value={draftConfig.testSplitRatio}
                onChange={(e) =>
                  setDraftConfig({ ...draftConfig, testSplitRatio: Number(e.target.value) })
                }
                className="w-full accent-blue-600"
              />
              <div className="flex items-center justify-between pt-2">
                <span className="text-slate-600 font-medium">Balanced Class Weights</span>
                <button
                  type="button"
                  onClick={() =>
                    setDraftConfig({
                      ...draftConfig,
                      balancedClassWeights: !draftConfig.balancedClassWeights,
                    })
                  }
                  className={`px-2.5 py-1 rounded-md font-medium cursor-pointer transition-colors ${
                    draftConfig.balancedClassWeights
                      ? 'bg-blue-600 text-white'
                      : 'bg-slate-100 text-slate-600'
                  }`}
                >
                  {draftConfig.balancedClassWeights ? 'Enabled' : 'Disabled'}
                </button>
              </div>
            </div>

            <div className="space-y-2">
              <label className="block font-medium text-slate-700">
                Logistic Reg. L2 Penalty (λ): <span className="font-mono tabular-nums">{draftConfig.lrL2Penalty.toFixed(3)}</span>
              </label>
              <input
                type="range"
                min={0.001}
                max={0.1}
                step={0.005}
                value={draftConfig.lrL2Penalty}
                onChange={(e) =>
                  setDraftConfig({ ...draftConfig, lrL2Penalty: Number(e.target.value) })
                }
                className="w-full accent-blue-600"
              />
              <label className="block font-medium text-slate-700 pt-1">
                LR Iterations: <span className="font-mono tabular-nums">{draftConfig.lrIterations}</span>
              </label>
              <input
                type="range"
                min={150}
                max={600}
                step={50}
                value={draftConfig.lrIterations}
                onChange={(e) =>
                  setDraftConfig({ ...draftConfig, lrIterations: Number(e.target.value) })
                }
                className="w-full accent-blue-600"
              />
            </div>

            <div className="space-y-2">
              <label className="block font-medium text-slate-700">
                Decision Tree Max Depth: <span className="font-mono tabular-nums">{draftConfig.dtMaxDepth}</span>
              </label>
              <input
                type="range"
                min={2}
                max={7}
                step={1}
                value={draftConfig.dtMaxDepth}
                onChange={(e) =>
                  setDraftConfig({ ...draftConfig, dtMaxDepth: Number(e.target.value) })
                }
                className="w-full accent-blue-600"
              />
              <label className="block font-medium text-slate-700 pt-1">
                Min Samples Split: <span className="font-mono tabular-nums">{draftConfig.dtMinSamplesSplit}</span>
              </label>
              <input
                type="range"
                min={8}
                max={40}
                step={2}
                value={draftConfig.dtMinSamplesSplit}
                onChange={(e) =>
                  setDraftConfig({ ...draftConfig, dtMinSamplesSplit: Number(e.target.value) })
                }
                className="w-full accent-blue-600"
              />
            </div>

            <div className="space-y-2">
              <label className="block font-medium text-slate-700">
                Random Forest Trees: <span className="font-mono tabular-nums">{draftConfig.rfNumTrees}</span>
              </label>
              <input
                type="range"
                min={12}
                max={52}
                step={4}
                value={draftConfig.rfNumTrees}
                onChange={(e) =>
                  setDraftConfig({ ...draftConfig, rfNumTrees: Number(e.target.value) })
                }
                className="w-full accent-blue-600"
              />
              <label className="block font-medium text-slate-700 pt-1">
                RF Max Depth: <span className="font-mono tabular-nums">{draftConfig.rfMaxDepth}</span>
              </label>
              <input
                type="range"
                min={3}
                max={7}
                step={1}
                value={draftConfig.rfMaxDepth}
                onChange={(e) =>
                  setDraftConfig({ ...draftConfig, rfMaxDepth: Number(e.target.value) })
                }
                className="w-full accent-blue-600"
              />
            </div>
          </div>
        </div>
      )}

      {/* Model Comparison Benchmark Table */}
      <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Model Benchmark Comparison
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Click any model row to inspect its confusion matrix, feature importances, and rules below
            </p>
          </div>

          <div className="flex items-center gap-3 text-xs">
            <label htmlFor="threshold-slider" className="font-medium text-slate-700 whitespace-nowrap">
              Decision Threshold (τ):
            </label>
            <input
              id="threshold-slider"
              type="range"
              min={0.15}
              max={0.85}
              step={0.05}
              value={threshold}
              onChange={(e) => onThresholdChange(Number(e.target.value))}
              className="w-28 accent-blue-600"
            />
            <span className="font-mono tabular-nums font-semibold text-slate-900 w-10 text-right">
              {threshold.toFixed(2)}
            </span>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50/70 text-xs font-medium text-slate-500">
                <th className="py-3 px-6">Algorithm</th>
                <th className="py-3 px-4 text-right">Holdout ROC-AUC</th>
                <th className="py-3 px-4 text-right">5-Fold CV AUC</th>
                <th className="py-3 px-4 text-right">PR-AUC</th>
                <th className="py-3 px-4 text-right">Accuracy</th>
                <th className="py-3 px-4 text-right">Precision</th>
                <th className="py-3 px-4 text-right">Recall</th>
                <th className="py-3 px-6 text-right">F1-Score</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-sm">
              {MODEL_KEYS.map((key) => {
                const m = pipeline.models[key];
                const met = metricsMap[key];
                const isSelected = key === selectedModel;
                const isBest = key === pipeline.bestModelKey;

                return (
                  <tr
                    key={key}
                    onClick={() => onSelectModel(key)}
                    className={`cursor-pointer transition-colors ${
                      isSelected ? 'bg-blue-50/60' : 'hover:bg-slate-50'
                    }`}
                  >
                    <td className="py-3.5 px-6">
                      <div className="font-semibold text-slate-900 flex items-center gap-2">
                        <span>{m.name}</span>
                        {isBest && (
                          <span className="text-xs font-medium text-blue-700">
                            · Top ROC-AUC
                          </span>
                        )}
                      </div>
                      <div className="text-xs text-slate-500 mt-0.5 max-w-md truncate">
                        {m.description}
                      </div>
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums font-semibold text-slate-900">
                      {m.rocAuc.toFixed(3)}
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {m.cv.meanAuc.toFixed(3)} <span className="text-slate-400">±{m.cv.stdAuc.toFixed(3)}</span>
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {m.prAuc.toFixed(3)}
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {(met.accuracy * 100).toFixed(1)}%
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {(met.precision * 100).toFixed(1)}%
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {(met.recall * 100).toFixed(1)}%
                    </td>
                    <td className="py-3.5 px-6 text-right font-mono tabular-nums font-semibold text-blue-700">
                      {met.f1Score.toFixed(3)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Primary Visual Diagnostics Row: ROC Curves & Confusion Matrix */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-stretch">
        {/* ROC Curve Comparison */}
        <div className="bg-white border border-slate-200 rounded-xl p-6 flex flex-col">
          <div className="mb-4">
            <h2 className="text-base font-semibold text-slate-900">
              ROC Curve Comparison (Holdout Test Set)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              True Positive Rate vs. False Positive Rate across all classification thresholds
            </p>
          </div>
          <div className="h-72 w-full flex-1">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={rocSeriesData} margin={{ top: 8, right: 16, left: -12, bottom: 14 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis
                  dataKey="fpr"
                  type="number"
                  domain={[0, 1]}
                  tick={{ fill: '#64748B', fontSize: 11 }}
                  label={{
                    value: 'False Positive Rate',
                    position: 'insideBottom',
                    offset: -8,
                    fill: '#64748B',
                    fontSize: 11,
                  }}
                />
                <YAxis
                  type="number"
                  domain={[0, 1]}
                  tick={{ fill: '#64748B', fontSize: 11 }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0F172A',
                    border: 'none',
                    borderRadius: '8px',
                    color: '#F8FAFC',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '10px' }} />
                <Line
                  type="monotone"
                  dataKey="lr"
                  name={`Logistic Reg. (AUC ${pipeline.models.logistic_regression.rocAuc.toFixed(3)})`}
                  stroke="#2563EB"
                  strokeWidth={2.5}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="rf"
                  name={`Random Forest (AUC ${pipeline.models.random_forest.rocAuc.toFixed(3)})`}
                  stroke="#0F172A"
                  strokeWidth={2.2}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="dt"
                  name={`Decision Tree (AUC ${pipeline.models.decision_tree.rocAuc.toFixed(3)})`}
                  stroke="#D97706"
                  strokeWidth={2}
                  dot={false}
                />
                <Line
                  type="linear"
                  dataKey="baseline"
                  name="Random Baseline (0.500)"
                  stroke="#94A3B8"
                  strokeDasharray="4 4"
                  strokeWidth={1.5}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Confusion Matrix */}
        <div className="bg-white border border-slate-200 rounded-xl p-6 flex flex-col justify-between">
          <div>
            <div className="flex items-baseline justify-between gap-2 mb-4">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Confusion Matrix — {activeModel.name}
                </h2>
                <p className="text-xs text-slate-500 mt-0.5 tabular-nums">
                  Evaluated on n = {pipeline.testCount} unseen employees at threshold τ = {threshold.toFixed(2)}
                </p>
              </div>
            </div>

            {/* 2x2 Matrix Grid */}
            <div className="mt-4">
              <div className="grid grid-cols-12 gap-2 text-xs text-slate-500 mb-2">
                <div className="col-span-4" />
                <div className="col-span-4 text-center font-medium text-slate-700">
                  Predicted: Retained (0)
                </div>
                <div className="col-span-4 text-center font-medium text-slate-700">
                  Predicted: Attrition (1)
                </div>
              </div>

              {/* Row 1: Actual Retained */}
              <div className="grid grid-cols-12 gap-2 items-center mb-2">
                <div className="col-span-4 text-xs font-medium text-slate-700 pr-2 text-right">
                  Actual: Retained (0)
                </div>
                <div className="col-span-4 p-4 rounded-lg bg-slate-50 border border-slate-200 text-center">
                  <div className="text-2xl font-bold font-mono tabular-nums text-slate-900">
                    {cm.tn}
                  </div>
                  <div className="text-xs text-slate-500 mt-0.5">True Negative</div>
                </div>
                <div className="col-span-4 p-4 rounded-lg bg-amber-50/70 border border-amber-200/80 text-center">
                  <div className="text-2xl font-bold font-mono tabular-nums text-amber-800">
                    {cm.fp}
                  </div>
                  <div className="text-xs text-amber-700 mt-0.5">False Positive</div>
                </div>
              </div>

              {/* Row 2: Actual Attrition */}
              <div className="grid grid-cols-12 gap-2 items-center">
                <div className="col-span-4 text-xs font-medium text-slate-700 pr-2 text-right">
                  Actual: Attrition (1)
                </div>
                <div className="col-span-4 p-4 rounded-lg bg-red-50/70 border border-red-200/80 text-center">
                  <div className="text-2xl font-bold font-mono tabular-nums text-red-700">
                    {cm.fn}
                  </div>
                  <div className="text-xs text-red-700 mt-0.5">False Negative (Missed)</div>
                </div>
                <div className="col-span-4 p-4 rounded-lg bg-blue-50/80 border border-blue-200 text-center">
                  <div className="text-2xl font-bold font-mono tabular-nums text-blue-800">
                    {cm.tp}
                  </div>
                  <div className="text-xs text-blue-700 mt-0.5">True Positive (Caught)</div>
                </div>
              </div>
            </div>
          </div>

          {/* Metrics Footer Strip */}
          <div className="mt-6 pt-4 border-t border-slate-100 grid grid-cols-4 gap-3 text-center">
            <div>
              <div className="text-xs text-slate-500">Recall</div>
              <div className="text-sm font-bold font-mono tabular-nums text-slate-900 mt-0.5">
                {(activeMetrics.recall * 100).toFixed(1)}%
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Specificity</div>
              <div className="text-sm font-bold font-mono tabular-nums text-slate-900 mt-0.5">
                {(activeMetrics.specificity * 100).toFixed(1)}%
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Balanced Acc.</div>
              <div className="text-sm font-bold font-mono tabular-nums text-slate-900 mt-0.5">
                {(activeMetrics.balancedAccuracy * 100).toFixed(1)}%
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Log Loss</div>
              <div className="text-sm font-bold font-mono tabular-nums text-slate-900 mt-0.5">
                {activeMetrics.logLoss.toFixed(3)}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Secondary Row: Feature Importance & Precision-Recall / Rules */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Feature Importances */}
        <div className="bg-white border border-slate-200 rounded-xl p-6">
          <div className="mb-5">
            <h2 className="text-base font-semibold text-slate-900">
              Top Feature Drivers — {activeModel.name}
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              {selectedModel === 'logistic_regression'
                ? 'Relative share of |standardized log-odds coefficient| with risk direction'
                : 'Normalized Gini impurity reduction across split nodes'}
            </p>
          </div>
          <div className="space-y-3">
            {activeModel.featureImportances.slice(0, 9).map((f) => {
              const barPct = Math.min(100, f.importance * 360);
              const isRisk = f.direction === 'increases_risk';
              const isProtective = f.direction === 'reduces_risk';
              return (
                <div key={f.feature} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-slate-800">{f.feature}</span>
                    <span className="font-mono tabular-nums text-slate-600">
                      {(f.importance * 100).toFixed(1)}%
                      {isRisk && <span className="ml-1.5 text-red-600 font-sans">· Raises risk</span>}
                      {isProtective && (
                        <span className="ml-1.5 text-blue-700 font-sans">· Protective</span>
                      )}
                    </span>
                  </div>
                  <div className="w-full h-2 bg-slate-100 rounded-full overflow-hidden">
                    <div
                      className={`h-full rounded-full ${
                        isRisk ? 'bg-red-600' : isProtective ? 'bg-blue-600' : 'bg-slate-800'
                      }`}
                      style={{ width: `${Math.max(3, barPct)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Right Card: Switchable PR Curve vs Training Loss / Decision Rules */}
        <div className="bg-white border border-slate-200 rounded-xl p-6 flex flex-col">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 mb-5">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                {diagnosticTab === 'pr_curve'
                  ? 'Precision-Recall Curve'
                  : 'Model Interpretability & Convergence'}
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                {diagnosticTab === 'pr_curve'
                  ? 'Essential diagnostic for class-imbalanced attrition prediction'
                  : 'Extracted CART policy rules and Logistic Regression loss convergence'}
              </p>
            </div>
            <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg shrink-0">
              <button
                type="button"
                onClick={() => setDiagnosticTab('pr_curve')}
                className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                  diagnosticTab === 'pr_curve'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                PR Curve
              </button>
              <button
                type="button"
                onClick={() => setDiagnosticTab('loss_or_rules')}
                className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                  diagnosticTab === 'loss_or_rules'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Rules & Loss
              </button>
            </div>
          </div>

          {diagnosticTab === 'pr_curve' ? (
            <div className="h-64 w-full flex-1">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={prSeriesData} margin={{ top: 8, right: 16, left: -12, bottom: 14 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis
                    dataKey="recall"
                    type="number"
                    domain={[0, 1]}
                    tick={{ fill: '#64748B', fontSize: 11 }}
                    label={{
                      value: 'Recall',
                      position: 'insideBottom',
                      offset: -8,
                      fill: '#64748B',
                      fontSize: 11,
                    }}
                  />
                  <YAxis
                    type="number"
                    domain={[0, 1]}
                    tick={{ fill: '#64748B', fontSize: 11 }}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0F172A',
                      border: 'none',
                      borderRadius: '8px',
                      color: '#F8FAFC',
                      fontSize: '12px',
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '10px' }} />
                  <Line
                    type="monotone"
                    dataKey="lr"
                    name={`Logistic Reg. (AP ${pipeline.models.logistic_regression.prAuc.toFixed(3)})`}
                    stroke="#2563EB"
                    strokeWidth={2.3}
                    dot={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="rf"
                    name={`Random Forest (AP ${pipeline.models.random_forest.prAuc.toFixed(3)})`}
                    stroke="#0F172A"
                    strokeWidth={2.1}
                    dot={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="dt"
                    name={`Decision Tree (AP ${pipeline.models.decision_tree.prAuc.toFixed(3)})`}
                    stroke="#D97706"
                    strokeWidth={1.9}
                    dot={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="space-y-4">
              <div className="text-xs font-semibold text-slate-700">
                Top CART Decision Tree Risk Segments
              </div>
              <div className="divide-y divide-slate-100 border border-slate-200 rounded-lg overflow-hidden">
                {(pipeline.models.decision_tree.topRules ?? []).slice(0, 5).map((rule, idx) => (
                  <div
                    key={idx}
                    className="p-3 bg-white flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 text-xs"
                  >
                    <div className="font-mono text-slate-700 leading-relaxed">
                      IF {rule.condition}
                    </div>
                    <div className="shrink-0 font-mono tabular-nums text-right">
                      <span
                        className={`font-semibold ${
                          rule.prediction === 'Attrition' ? 'text-red-600' : 'text-emerald-700'
                        }`}
                      >
                        {(rule.attritionRate * 100).toFixed(0)}% risk
                      </span>
                      <span className="text-slate-400 ml-1.5">n={rule.sampleCount}</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
