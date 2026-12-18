/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useMemo, useState } from 'react';
import {
  Activity,
  BarChart3,
  Download,
  FileCheck2,
  Menu,
  Sliders,
  X,
} from 'lucide-react';
import {
  computeEdaSummary,
  exportDatasetToCsv,
  generateHrDataset,
  parseHrCsv,
} from './data/hrDataset';
import {
  DEFAULT_TRAINING_CONFIG,
  runPredictivePipeline,
} from './ml/mlEngine';
import { generateWordReportBlob } from './exporters/wordReportExporter';
import { triggerFileDownload } from './exporters/codeAndNotebookExporter';
import { OverviewAndEdaView } from './components/OverviewAndEdaView';
import { ModelLabView } from './components/ModelLabView';
import { RiskPredictorView } from './components/RiskPredictorView';
import { DeliverablesView } from './components/DeliverablesView';
import {
  EmployeeRecord,
  ModelKey,
  SubmissionMetadata,
  TrainingConfig,
} from './types/hr';

type WorkspaceSection = 'modeling' | 'eda' | 'simulator' | 'deliverables';

const NAV_ITEMS: {
  id: WorkspaceSection;
  label: string;
  breadcrumb: string;
  icon: React.ComponentType<{ className?: string }>;
}[] = [
  {
    id: 'modeling',
    label: 'Modeling & Evaluation',
    breadcrumb: 'Modeling & Evaluation',
    icon: Activity,
  },
  {
    id: 'eda',
    label: 'Dataset & EDA',
    breadcrumb: 'Dataset & EDA',
    icon: BarChart3,
  },
  {
    id: 'simulator',
    label: 'Risk Simulator',
    breadcrumb: 'Risk Simulator',
    icon: Sliders,
  },
  {
    id: 'deliverables',
    label: 'Submission Package',
    breadcrumb: 'Submission Package',
    icon: FileCheck2,
  },
];

const INITIAL_DATASET = generateHrDataset(1470, 202604);

export default function App() {
  const [activeSection, setActiveSection] = useState<WorkspaceSection>('modeling');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  const [records, setRecords] = useState<EmployeeRecord[]>(INITIAL_DATASET);
  const [isCustomDataset, setIsCustomDataset] = useState(false);
  const [csvError, setCsvError] = useState<string | null>(null);

  const [trainingConfig, setTrainingConfig] = useState<TrainingConfig>(
    DEFAULT_TRAINING_CONFIG
  );
  const [threshold, setThreshold] = useState<number>(0.5);
  const [selectedModel, setSelectedModel] = useState<ModelKey>('logistic_regression');

  const [metadata, setMetadata] = useState<SubmissionMetadata>({
    studentName: '',
    organization: 'HR Data Analytics Internship',
    githubUrl: '',
    reportTitle: 'HR Metrics & Predictive Analytics: Employee Attrition Modeling',
  });

  const [isGeneratingDocx, setIsGeneratingDocx] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);

  const eda = useMemo(() => computeEdaSummary(records), [records]);

  const pipeline = useMemo(
    () => runPredictivePipeline(records, trainingConfig),
    [records, trainingConfig]
  );

  const showNotice = (msg: string) => {
    setNotice(msg);
    window.setTimeout(() => {
      setNotice((prev) => (prev === msg ? null : prev));
    }, 3500);
  };

  const handleUploadCsv = (csvText: string) => {
    const parsed = parseHrCsv(csvText);
    if (parsed.error) {
      setCsvError(parsed.error);
      return;
    }
    setCsvError(null);
    setRecords(parsed.records);
    setIsCustomDataset(true);
    showNotice(`Loaded ${parsed.records.length.toLocaleString()} records and retrained all models.`);
  };

  const handleResetDataset = () => {
    setCsvError(null);
    setRecords(INITIAL_DATASET);
    setIsCustomDataset(false);
    showNotice('Restored default 1,470-record HR dataset.');
  };

  const handleDownloadCsv = () => {
    const csv = exportDatasetToCsv(records);
    triggerFileDownload(csv, 'hr_attrition_dataset.csv', 'text/csv;charset=utf-8');
    showNotice('Downloaded hr_attrition_dataset.csv');
  };

  const handleDownloadWordReport = async () => {
    setIsGeneratingDocx(true);
    try {
      const blob = await generateWordReportBlob(pipeline, eda, threshold, metadata);
      triggerFileDownload(
        blob,
        'HR_Predictive_Analytics_Report.docx',
        'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
      );
      showNotice('Downloaded HR_Predictive_Analytics_Report.docx');
    } catch {
      showNotice('Could not generate Word document. Please retry.');
    } finally {
      setIsGeneratingDocx(false);
    }
  };

  const activeNav = NAV_ITEMS.find((item) => item.id === activeSection) ?? NAV_ITEMS[0];
  const bestModel = pipeline.models[pipeline.bestModelKey];

  const handleSelectNav = (id: WorkspaceSection) => {
    setActiveSection(id);
    setMobileNavOpen(false);
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:flex-col lg:w-64 lg:fixed lg:inset-y-0 bg-white border-r border-slate-200 z-30">
        <div className="h-16 px-6 flex items-center border-b border-slate-200">
          <span className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap">
            PeoplePulse
          </span>
        </div>

        <nav className="flex-1 px-3 py-5 space-y-1" aria-label="Workspace navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activeSection === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleSelectNav(item.id)}
                className={`w-full flex items-center gap-3 px-3 py-2.5 text-sm font-medium rounded-lg transition-colors whitespace-nowrap cursor-pointer ${
                  isActive
                    ? 'bg-slate-900 text-white'
                    : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-5 border-t border-slate-200 space-y-2 text-xs">
          <div className="font-semibold text-slate-900">Active Benchmark</div>
          <div className="text-slate-600 leading-relaxed tabular-nums">
            <div>{bestModel.shortName} · ROC-AUC {bestModel.rocAuc.toFixed(3)}</div>
            <div className="text-slate-500 mt-0.5">
              {records.length.toLocaleString()} rows · {(eda.attritionRate * 100).toFixed(1)}% attrition
            </div>
          </div>
        </div>
      </aside>

      {/* Mobile Sidebar Overlay */}
      {mobileNavOpen && (
        <div className="fixed inset-0 z-40 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-900/40"
            onClick={() => setMobileNavOpen(false)}
          />
          <div className="relative w-64 max-w-full bg-white h-full flex flex-col border-r border-slate-200 z-50">
            <div className="h-16 px-5 flex items-center justify-between border-b border-slate-200">
              <span className="text-lg font-bold tracking-tight text-slate-900">
                PeoplePulse
              </span>
              <button
                type="button"
                onClick={() => setMobileNavOpen(false)}
                aria-label="Close navigation"
                className="p-2 text-slate-500 hover:text-slate-900 cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <nav className="flex-1 px-3 py-4 space-y-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const isActive = activeSection === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleSelectNav(item.id)}
                    className={`w-full flex items-center gap-3 px-3 py-2.5 text-sm font-medium rounded-lg transition-colors whitespace-nowrap cursor-pointer ${
                      isActive
                        ? 'bg-slate-900 text-white'
                        : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </nav>
          </div>
        </div>
      )}

      {/* Main Content Column */}
      <div className="flex-1 lg:pl-64 flex flex-col min-w-0">
        {/* Top Bar Contract: Breadcrumb Left — Single Primary CTA Right */}
        <header className="sticky top-0 z-20 h-16 bg-white/95 backdrop-blur-xs border-b border-slate-200 px-4 sm:px-8 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileNavOpen(true)}
              aria-label="Open navigation"
              className="lg:hidden p-2 -ml-2 text-slate-600 hover:text-slate-900 cursor-pointer"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="flex items-center gap-2 text-sm text-slate-500 truncate">
              <span className="hidden sm:inline whitespace-nowrap">Week 4 Task</span>
              <span className="hidden sm:inline text-slate-300" aria-hidden="true">/</span>
              <span className="hidden md:inline whitespace-nowrap">HR Predictive Analytics</span>
              <span className="hidden md:inline text-slate-300" aria-hidden="true">/</span>
              <span className="font-semibold text-slate-900 truncate">
                {activeNav.breadcrumb}
              </span>
            </div>
          </div>

          <button
            type="button"
            disabled={isGeneratingDocx}
            onClick={handleDownloadWordReport}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-slate-900 rounded-lg hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-60"
          >
            <Download className="w-3.5 h-3.5" />
            {isGeneratingDocx ? 'Building Report...' : 'Download Word Report (.docx)'}
          </button>
        </header>

        {/* Inline Feedback Toast */}
        {notice && (
          <div className="fixed bottom-5 right-5 z-50 px-4 py-2.5 text-xs font-medium text-white bg-slate-900 rounded-lg shadow-lg">
            {notice}
          </div>
        )}

        {/* Active Viewport */}
        <main className="flex-1 w-full max-w-[1280px] mx-auto px-4 sm:px-8 py-8">
          {activeSection === 'modeling' && (
            <ModelLabView
              pipeline={pipeline}
              config={trainingConfig}
              threshold={threshold}
              selectedModel={selectedModel}
              onSelectModel={setSelectedModel}
              onThresholdChange={setThreshold}
              onUpdateConfigAndRetrain={(next) => {
                setTrainingConfig(next);
                showNotice('Retrained Logistic Regression, Decision Tree, and Random Forest.');
              }}
            />
          )}

          {activeSection === 'eda' && (
            <OverviewAndEdaView
              records={records}
              eda={eda}
              isCustomDataset={isCustomDataset}
              csvError={csvError}
              onUploadCsv={handleUploadCsv}
              onResetDataset={handleResetDataset}
              onDownloadCsv={handleDownloadCsv}
            />
          )}

          {activeSection === 'simulator' && (
            <RiskPredictorView pipeline={pipeline} />
          )}

          {activeSection === 'deliverables' && (
            <DeliverablesView
              pipeline={pipeline}
              eda={eda}
              threshold={threshold}
              metadata={metadata}
              onMetadataChange={setMetadata}
              onDownloadWordReport={handleDownloadWordReport}
              onDownloadCsv={handleDownloadCsv}
              isGeneratingDocx={isGeneratingDocx}
            />
          )}
        </main>
      </div>
    </div>
  );
}
