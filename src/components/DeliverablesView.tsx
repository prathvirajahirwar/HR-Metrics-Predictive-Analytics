import React, { useMemo, useState } from 'react';
import {
  Check,
  Code2,
  Copy,
  Database,
  Download,
  FileCode,
  FileText,
  BookOpen,
} from 'lucide-react';
import {
  generateGithubReadme,
  generateJupyterNotebook,
  generatePythonScript,
  generateRequirementsTxt,
  generateSubmissionDescription,
  triggerFileDownload,
} from '../exporters/codeAndNotebookExporter';
import { EdaSummary, PipelineResult, SubmissionMetadata } from '../types/hr';

interface DeliverablesViewProps {
  pipeline: PipelineResult;
  eda: EdaSummary;
  threshold: number;
  metadata: SubmissionMetadata;
  onMetadataChange: (next: SubmissionMetadata) => void;
  onDownloadWordReport: () => Promise<void>;
  onDownloadCsv: () => void;
  isGeneratingDocx: boolean;
}

export const DeliverablesView: React.FC<DeliverablesViewProps> = ({
  pipeline,
  eda,
  threshold,
  metadata,
  onMetadataChange,
  onDownloadWordReport,
  onDownloadCsv,
  isGeneratingDocx,
}) => {
  const [copiedDesc, setCopiedDesc] = useState(false);
  const [copiedCode, setCopiedCode] = useState(false);
  const [previewTab, setPreviewTab] = useState<'python' | 'notebook' | 'readme'>('python');

  const pythonScript = useMemo(
    () => generatePythonScript(pipeline, threshold),
    [pipeline, threshold]
  );

  const jupyterNotebook = useMemo(
    () => generateJupyterNotebook(pipeline, eda, threshold, metadata),
    [pipeline, eda, threshold, metadata]
  );

  const readmeContent = useMemo(
    () => generateGithubReadme(pipeline, eda, threshold, metadata),
    [pipeline, eda, threshold, metadata]
  );

  const defaultDescription = useMemo(
    () => generateSubmissionDescription(pipeline, eda, threshold, metadata),
    [pipeline, eda, threshold, metadata]
  );

  const [customDescription, setCustomDescription] = useState<string | null>(null);
  const activeDescription = customDescription ?? defaultDescription;
  const wordCount = activeDescription
    .trim()
    .split(/\s+/)
    .filter(Boolean).length;

  const handleCopyDescription = async () => {
    try {
      await navigator.clipboard.writeText(activeDescription);
      setCopiedDesc(true);
      setTimeout(() => setCopiedDesc(false), 2000);
    } catch {
      // Fallback
    }
  };

  const activePreviewText =
    previewTab === 'python'
      ? pythonScript
      : previewTab === 'notebook'
      ? jupyterNotebook
      : readmeContent;

  const handleCopyCode = async () => {
    try {
      await navigator.clipboard.writeText(activePreviewText);
      setCopiedCode(true);
      setTimeout(() => setCopiedCode(false), 2000);
    } catch {
      // Fallback
    }
  };

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">
          Week 4 Deliverables & Submission Package
        </h1>
        <p className="mt-1 text-sm text-slate-600 max-w-3xl">
          Every required artifact is dynamically synced with your live trained models and ready for direct upload to your internship portal and GitHub repository.
        </p>
      </div>

      {/* Author & Submission Metadata */}
      <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Personalize Report & Repository Metadata
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Updates automatically flow into your downloadable Word report (.docx), Jupyter Notebook, README.md, and submission description.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
          <div>
            <label className="block font-medium text-slate-700 mb-1.5">Your Full Name</label>
            <input
              type="text"
              value={metadata.studentName}
              onChange={(e) =>
                onMetadataChange({ ...metadata, studentName: e.target.value })
              }
              placeholder="e.g. Prathvi Sharma"
              className="w-full px-3 py-2 bg-slate-50 border border-slate-200 rounded-lg text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-500/30"
            />
          </div>
          <div>
            <label className="block font-medium text-slate-700 mb-1.5">
              Internship / Program Name
            </label>
            <input
              type="text"
              value={metadata.organization}
              onChange={(e) =>
                onMetadataChange({ ...metadata, organization: e.target.value })
              }
              placeholder="HR Data Analytics Internship"
              className="w-full px-3 py-2 bg-slate-50 border border-slate-200 rounded-lg text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-500/30"
            />
          </div>
          <div>
            <label className="block font-medium text-slate-700 mb-1.5">Report Title</label>
            <input
              type="text"
              value={metadata.reportTitle}
              onChange={(e) =>
                onMetadataChange({ ...metadata, reportTitle: e.target.value })
              }
              className="w-full px-3 py-2 bg-slate-50 border border-slate-200 rounded-lg text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-500/30"
            />
          </div>
          <div>
            <label className="block font-medium text-slate-700 mb-1.5">
              GitHub Project URL
            </label>
            <input
              type="url"
              value={metadata.githubUrl}
              onChange={(e) =>
                onMetadataChange({ ...metadata, githubUrl: e.target.value })
              }
              placeholder="https://github.com/username/hr-attrition-ml"
              className="w-full px-3 py-2 bg-slate-50 border border-slate-200 rounded-lg text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-500/30"
            />
          </div>
        </div>
      </div>

      {/* Downloadable Deliverables Grid */}
      <div className="bg-white border border-slate-200 rounded-xl divide-y divide-slate-200">
        <div className="p-6 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
          <div className="flex items-start gap-3.5">
            <div className="p-2.5 bg-blue-50 text-blue-700 rounded-lg shrink-0">
              <FileText className="w-5 h-5" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                1. Comprehensive Word Report (.docx)
              </h3>
              <p className="text-xs text-slate-600 mt-1 max-w-2xl">
                Matches the portal requirement (<span className="font-medium">Word document only — .doc or .docx</span>). Includes Executive Summary, EDA tables, Preprocessing justification, 3-model comparison table, Confusion Matrix analysis, Feature Importance, and HR Recommendations.
              </p>
            </div>
          </div>
          <button
            type="button"
            disabled={isGeneratingDocx}
            onClick={onDownloadWordReport}
            className="inline-flex items-center justify-center gap-2 px-4 py-2.5 text-xs font-semibold text-white bg-blue-600 rounded-lg hover:bg-blue-700 transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-60"
          >
            <Download className="w-4 h-4" />
            {isGeneratingDocx ? 'Generating .docx...' : 'Download Word Report (.docx)'}
          </button>
        </div>

        <div className="p-6 grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="flex flex-col justify-between gap-3">
            <div>
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                <FileCode className="w-4 h-4 text-slate-600" />
                Python ML Script
              </div>
              <p className="text-xs text-slate-500 mt-1">
                Complete scikit-learn pipeline that outputs ROC/PR plots, confusion matrix PNG, and `.joblib` model file.
              </p>
            </div>
            <button
              type="button"
              onClick={() =>
                triggerFileDownload(
                  pythonScript,
                  'hr_attrition_predictive_model.py',
                  'text/x-python;charset=utf-8'
                )
              }
              className="inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium text-slate-800 bg-slate-50 border border-slate-200 rounded-lg hover:bg-slate-100 transition-colors whitespace-nowrap cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              Download .py Script
            </button>
          </div>

          <div className="flex flex-col justify-between gap-3">
            <div>
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                <BookOpen className="w-4 h-4 text-slate-600" />
                Jupyter Notebook
              </div>
              <p className="text-xs text-slate-500 mt-1">
                Valid `.ipynb` notebook with structured Markdown narrative and runnable cells for Colab or GitHub.
              </p>
            </div>
            <button
              type="button"
              onClick={() =>
                triggerFileDownload(
                  jupyterNotebook,
                  'HR_Attrition_Predictive_Analytics.ipynb',
                  'application/x-ipynb+json;charset=utf-8'
                )
              }
              className="inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium text-slate-800 bg-slate-50 border border-slate-200 rounded-lg hover:bg-slate-100 transition-colors whitespace-nowrap cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              Download .ipynb
            </button>
          </div>

          <div className="flex flex-col justify-between gap-3">
            <div>
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                <Database className="w-4 h-4 text-slate-600" />
                HR Dataset CSV
              </div>
              <p className="text-xs text-slate-500 mt-1">
                Exact {eda.totalEmployees.toLocaleString()}-row dataset used in modeling so your GitHub repo runs reproducibly.
              </p>
            </div>
            <button
              type="button"
              onClick={onDownloadCsv}
              className="inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium text-slate-800 bg-slate-50 border border-slate-200 rounded-lg hover:bg-slate-100 transition-colors whitespace-nowrap cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              Download .csv
            </button>
          </div>

          <div className="flex flex-col justify-between gap-3">
            <div>
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                <Code2 className="w-4 h-4 text-slate-600" />
                GitHub Repo Files
              </div>
              <p className="text-xs text-slate-500 mt-1">
                Professional `README.md` with live metrics table plus `requirements.txt` for your compulsory repo.
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() =>
                  triggerFileDownload(readmeContent, 'README.md', 'text/markdown;charset=utf-8')
                }
                className="flex-1 inline-flex items-center justify-center gap-1.5 px-2.5 py-2 text-xs font-medium text-slate-800 bg-slate-50 border border-slate-200 rounded-lg hover:bg-slate-100 transition-colors whitespace-nowrap cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                README
              </button>
              <button
                type="button"
                onClick={() =>
                  triggerFileDownload(
                    generateRequirementsTxt(),
                    'requirements.txt',
                    'text/plain;charset=utf-8'
                  )
                }
                className="flex-1 inline-flex items-center justify-center gap-1.5 px-2.5 py-2 text-xs font-medium text-slate-800 bg-slate-50 border border-slate-200 rounded-lg hover:bg-slate-100 transition-colors whitespace-nowrap cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                Reqs
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Ready-to-Paste 200+ Word Portal Submission Description */}
      <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Portal Submission Description (Minimum 200 Words)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5 tabular-nums">
              <span className={wordCount >= 200 ? 'text-emerald-700 font-medium' : 'text-red-600 font-medium'}>
                {wordCount} words {wordCount >= 200 ? '· Meets 200-word requirement' : '· Below 200-word minimum'}
              </span>
              <span className="mx-2 text-slate-300" aria-hidden="true">·</span>
              Copy and paste directly into the portal text box
            </p>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {customDescription !== null && (
              <button
                type="button"
                onClick={() => setCustomDescription(null)}
                className="px-3 py-1.5 text-xs font-medium text-slate-600 hover:text-slate-900 cursor-pointer"
              >
                Reset Auto-Text
              </button>
            )}
            <button
              type="button"
              onClick={handleCopyDescription}
              className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-semibold text-white bg-slate-900 rounded-lg hover:bg-slate-800 transition-colors whitespace-nowrap cursor-pointer"
            >
              {copiedDesc ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
              {copiedDesc ? 'Copied to Clipboard' : 'Copy Description'}
            </button>
          </div>
        </div>

        <textarea
          rows={9}
          value={activeDescription}
          onChange={(e) => setCustomDescription(e.target.value)}
          className="w-full p-4 text-sm text-slate-800 leading-relaxed bg-slate-50 border border-slate-200 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500/30"
        />
      </div>

      {/* Live Code / Artifact Preview */}
      <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
            {(
              [
                { id: 'python', label: 'hr_attrition_predictive_model.py' },
                { id: 'readme', label: 'README.md' },
                { id: 'notebook', label: 'Jupyter .ipynb JSON' },
              ] as const
            ).map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setPreviewTab(t.id)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                  previewTab === t.id
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={handleCopyCode}
            className="inline-flex items-center gap-2 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            {copiedCode ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
            {copiedCode ? 'Copied' : 'Copy Source'}
          </button>
        </div>

        <pre className="p-5 text-xs font-mono text-slate-200 bg-slate-950 overflow-x-auto max-h-96 leading-relaxed">
          <code>{activePreviewText}</code>
        </pre>
      </div>
    </div>
  );
};
