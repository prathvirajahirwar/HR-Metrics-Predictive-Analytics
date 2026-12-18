import {
  AlignmentType,
  BorderStyle,
  Document,
  HeadingLevel,
  Packer,
  Paragraph,
  ShadingType,
  Table,
  TableCell,
  TableRow,
  TextRun,
  WidthType,
} from 'docx';
import { evaluateAtThreshold } from '../ml/mlEngine';
import { EdaSummary, ModelKey, PipelineResult, SubmissionMetadata } from '../types/hr';

function pct(val: number): string {
  return `${(val * 100).toFixed(1)}%`;
}

function fmt(val: number, digits = 3): string {
  return val.toFixed(digits);
}

function createStyledTable(headers: string[], rows: string[][]): Table {
  const borderSpec = {
    style: BorderStyle.SINGLE,
    size: 4,
    color: 'CBD5E1',
  };

  const headerRow = new TableRow({
    tableHeader: true,
    children: headers.map(
      (h) =>
        new TableCell({
          shading: { fill: '0F172A', type: ShadingType.CLEAR, color: 'auto' },
          margins: { top: 100, bottom: 100, left: 120, right: 120 },
          borders: {
            top: borderSpec,
            bottom: borderSpec,
            left: borderSpec,
            right: borderSpec,
          },
          children: [
            new Paragraph({
              children: [
                new TextRun({
                  text: h,
                  bold: true,
                  color: 'FFFFFF',
                  size: 19,
                  font: 'Calibri',
                }),
              ],
            }),
          ],
        })
    ),
  });

  const dataRows = rows.map(
    (row, rIdx) =>
      new TableRow({
        children: row.map(
          (cell) =>
            new TableCell({
              shading: {
                fill: rIdx % 2 === 1 ? 'F8FAFC' : 'FFFFFF',
                type: ShadingType.CLEAR,
                color: 'auto',
              },
              margins: { top: 80, bottom: 80, left: 120, right: 120 },
              borders: {
                top: borderSpec,
                bottom: borderSpec,
                left: borderSpec,
                right: borderSpec,
              },
              children: [
                new Paragraph({
                  children: [
                    new TextRun({
                      text: cell,
                      size: 19,
                      color: '1E293B',
                      font: 'Calibri',
                    }),
                  ],
                }),
              ],
            })
        ),
      })
  );

  return new Table({
    width: { size: 100, type: WidthType.PERCENTAGE },
    rows: [headerRow, ...dataRows],
  });
}

function heading(text: string, level: (typeof HeadingLevel)[keyof typeof HeadingLevel] = HeadingLevel.HEADING_1): Paragraph {
  return new Paragraph({
    text,
    heading: level,
    spacing: { before: 280, after: 120 },
  });
}

function bodyPara(text: string, boldPrefix?: string): Paragraph {
  const children: TextRun[] = [];
  if (boldPrefix) {
    children.push(
      new TextRun({
        text: boldPrefix,
        bold: true,
        size: 21,
        color: '0F172A',
        font: 'Calibri',
      })
    );
  }
  children.push(
    new TextRun({
      text,
      size: 21,
      color: '334155',
      font: 'Calibri',
    })
  );
  return new Paragraph({
    children,
    spacing: { after: 120, line: 276 },
  });
}

function bulletPara(text: string, boldPrefix?: string): Paragraph {
  const children: TextRun[] = [];
  if (boldPrefix) {
    children.push(
      new TextRun({
        text: boldPrefix,
        bold: true,
        size: 21,
        color: '0F172A',
        font: 'Calibri',
      })
    );
  }
  children.push(
    new TextRun({
      text,
      size: 21,
      color: '334155',
      font: 'Calibri',
    })
  );
  return new Paragraph({
    bullet: { level: 0 },
    children,
    spacing: { after: 80, line: 264 },
  });
}

export async function generateWordReportBlob(
  pipeline: PipelineResult,
  eda: EdaSummary,
  threshold: number,
  meta: SubmissionMetadata
): Promise<Blob> {
  const modelKeys: ModelKey[] = ['logistic_regression', 'decision_tree', 'random_forest'];
  const metricsByModel = Object.fromEntries(
    modelKeys.map((k) => {
      const m = pipeline.models[k];
      return [k, evaluateAtThreshold(pipeline.yTest, m.testProbabilities, threshold, m.rocAuc, m.prAuc)];
    })
  ) as Record<ModelKey, ReturnType<typeof evaluateAtThreshold>>;

  const bestModel = pipeline.models[pipeline.bestModelKey];
  const bestMetrics = metricsByModel[pipeline.bestModelKey];
  const cm = bestMetrics.confusionMatrix;

  const overTimeYes = eda.byOverTime.find((o) => o.status.includes('Yes'));
  const overTimeNo = eda.byOverTime.find((o) => o.status.includes('No'));
  const topDrivers = bestModel.featureImportances.slice(0, 8);
  const dateStr = new Date().toLocaleDateString('en-US', {
    year: 'numeric',
    month: 'long',
    day: 'numeric',
  });

  const doc = new Document({
    styles: {
      default: {
        heading1: {
          run: {
            size: 30,
            bold: true,
            color: '0F172A',
            font: 'Calibri',
          },
          paragraph: {
            spacing: { before: 320, after: 140 },
          },
        },
        heading2: {
          run: {
            size: 24,
            bold: true,
            color: '1E3A8A',
            font: 'Calibri',
          },
          paragraph: {
            spacing: { before: 220, after: 100 },
          },
        },
      },
    },
    sections: [
      {
        properties: {
          page: {
            margin: { top: 1080, right: 1080, bottom: 1080, left: 1080 },
          },
        },
        children: [
          // Title Block
          new Paragraph({
            alignment: AlignmentType.LEFT,
            spacing: { after: 80 },
            children: [
              new TextRun({
                text: 'WEEK 4 TECHNICAL REPORT  |  HR DATA ANALYTICS',
                size: 19,
                bold: true,
                color: '2563EB',
                font: 'Calibri',
              }),
            ],
          }),
          new Paragraph({
            alignment: AlignmentType.LEFT,
            spacing: { after: 160 },
            children: [
              new TextRun({
                text: meta.reportTitle || 'HR Metrics & Predictive Analytics: Employee Attrition Modeling',
                size: 40,
                bold: true,
                color: '0F172A',
                font: 'Calibri',
              }),
            ],
          }),
          createStyledTable(
            ['Prepared By', 'Program / Organization', 'Date', 'GitHub Repository'],
            [
              [
                meta.studentName || 'HR Data Analytics Intern',
                meta.organization || 'HR Data Analytics Internship',
                dateStr,
                meta.githubUrl || 'Included in accompanying repository',
              ],
            ]
          ),

          // Executive Summary
          heading('1. Executive Summary'),
          bodyPara(
            `Voluntary employee attrition represents one of the highest controllable operational costs for modern enterprises, typically ranging from 1.0x to 1.5x an employee's annual compensation when factoring in recruitment, onboarding, and lost productivity. This project applies end-to-end machine learning to ${eda.totalEmployees.toLocaleString()} employee records across ${eda.byDepartment.length} corporate departments to predict attrition risk and surface actionable retention levers.`
          ),
          bodyPara(
            `Three supervised classification algorithms were developed, tuned, and benchmarked using a leakage-free stratified train/test split (${Math.round((1 - pipeline.config.testSplitRatio) * 100)}/${Math.round(pipeline.config.testSplitRatio * 100)}) and 5-fold stratified cross-validation: L2-Regularized Logistic Regression, CART Decision Tree, and Random Forest Ensemble. The top-performing classifier—${bestModel.name}—achieved a holdout ROC-AUC of ${fmt(bestModel.rocAuc)}, 5-fold cross-validated ROC-AUC of ${fmt(bestModel.cv.meanAuc)} (±${fmt(bestModel.cv.stdAuc)}), F1-score of ${fmt(bestMetrics.f1Score)}, Recall of ${pct(bestMetrics.recall)}, and Accuracy of ${pct(bestMetrics.accuracy)} at a decision threshold of ${threshold.toFixed(2)}.`
          ),

          // Problem Statement
          heading('2. Business Problem & Analytical Objective'),
          bodyPara(
            'Reactive HR exit interviews only document turnover after talent has already departed. The primary objective of this study is to establish a proactive predictive modeling workflow that answers two operational HR questions:'
          ),
          bulletPara(
            'Which current employees carry an elevated probability of voluntary attrition over the next review cycle, allowing HR Business Partners to prioritize retention interventions?',
            'Predictive Classification: '
          ),
          bulletPara(
            'Which quantifiable HR metrics (compensation, overtime workload, satisfaction scores, equity grants, tenure, and commute burden) exert the strongest statistical influence on employee exits?',
            'Driver Attribution: '
          ),

          // Dataset & EDA
          heading('3. Dataset Overview & Exploratory Data Analysis'),
          bodyPara(
            `The analytical dataset comprises ${eda.totalEmployees.toLocaleString()} employee profiles structured around standard enterprise HRIS metrics (IBM HR Analytics schema) with 15 predictor attributes and a binary target variable (Attrition: Yes/No). Overall baseline attrition is ${pct(eda.attritionRate)} (${eda.attritionCount} departures vs. ${eda.retainedCount} retained employees), confirming moderate class imbalance typical of real-world workforce datasets.`
          ),
          createStyledTable(
            ['Workforce Metric', 'Observed Value', 'Analytical Relevance'],
            [
              ['Total Workforce Records', eda.totalEmployees.toLocaleString(), 'Sufficient statistical power for stratified modeling & 5-fold CV'],
              ['Observed Attrition Rate', `${pct(eda.attritionRate)} (${eda.attritionCount} exits)`, 'Imbalanced binary target; motivates ROC-AUC, PR-AUC & class weighting'],
              ['Mean Employee Age', `${eda.avgAge.toFixed(1)} years`, 'Early-career cohorts show elevated voluntary mobility'],
              ['Mean Monthly Income', `$${Math.round(eda.avgMonthlyIncome).toLocaleString()}`, 'Strong inverse correlation with turnover in lower pay bands'],
              ['Mean Company Tenure', `${eda.avgYearsAtCompany.toFixed(1)} years`, 'Highest attrition hazard occurs within first 24 months'],
              ['Overtime Prevalence', pct(eda.overTimeRate), `Overtime staff exit at ${pct(overTimeYes?.rate ?? 0)} vs ${pct(overTimeNo?.rate ?? 0)} for non-overtime`],
            ]
          ),
          heading('3.1 Departmental Attrition Breakdown', HeadingLevel.HEADING_2),
          createStyledTable(
            ['Department', 'Headcount', 'Attrition Count', 'Attrition Rate', 'Avg Monthly Income'],
            eda.byDepartment.map((d) => [
              d.department,
              d.total.toLocaleString(),
              d.attrition.toString(),
              pct(d.rate),
              `$${d.avgIncome.toLocaleString()}`,
            ])
          ),
          bodyPara(
            `Key EDA findings confirm that workload intensity and compensation equity dominate exit behavior. Employees logging regular overtime exhibit a ${pct(overTimeYes?.rate ?? 0)} attrition rate compared to ${pct(overTimeNo?.rate ?? 0)} among non-overtime peers. Similarly, lower Job Satisfaction (Score 1) and entry-level compensation brackets (< $4,000/month) display pronounced turnover spikes.`
          ),

          // Data Preparation
          heading('4. Data Preparation, Preprocessing & Feature Engineering'),
          bodyPara(
            'To ensure valid generalization and prevent data leakage, all preprocessing transformations were implemented inside a strictly ordered training pipeline:'
          ),
          bulletPara(
            'Verified schema integrity across all 15 HR attributes with zero unencoded nulls; numeric types and ordinal survey scales (1–4) were validated against domain bounds.',
            'Data Quality & Auditing: '
          ),
          bulletPara(
            'Created a composite SatisfactionIndex feature combining JobSatisfaction, WorkLifeBalance, and EnvironmentSatisfaction to capture holistic employee sentiment alongside individual subscales.',
            'Feature Engineering: '
          ),
          bulletPara(
            'Binary-encoded OverTime (Yes = 1, No = 0) and one-hot encoded departmental indicator (Dept: Sales) to isolate commercial-team turnover dynamics without introducing multicollinearity.',
            'Categorical Encoding: '
          ),
          bulletPara(
            `Partitioned the dataset using stratified sampling (${Math.round((1 - pipeline.config.testSplitRatio) * 100)}% training = ${pipeline.trainCount} rows; ${Math.round(pipeline.config.testSplitRatio * 100)}% holdout test = ${pipeline.testCount} rows, seed = ${pipeline.config.randomSeed}), maintaining nearly identical class balance (${pct(pipeline.trainAttritionRate)} train vs. ${pct(pipeline.testAttritionRate)} test).`,
            'Stratified Train/Test Split: '
          ),
          bulletPara(
            'Applied Z-score standardization (zero mean, unit variance) fitted strictly on the training fold and projected onto the test set, ensuring distance/gradient algorithms remain scale-invariant without test leakage.',
            'Zero-Leakage Scaling: '
          ),
          bulletPara(
            pipeline.config.balancedClassWeights
              ? 'Enabled inverse-frequency balanced class weighting so minority Attrition="Yes" errors receive proportionally higher gradient/Gini penalty during optimization, significantly improving recall of at-risk talent.'
              : 'Evaluated standard unweighted class priors to optimize raw calibration and overall accuracy.',
            'Class Imbalance Handling: '
          ),

          // Modeling & Tuning
          heading('5. Model Selection, Architecture & Hyperparameter Tuning'),
          bodyPara(
            'Rather than relying on a single classifier, three complementary algorithms spanning linear, rule-based, and ensemble paradigms were trained and tuned:'
          ),
          bulletPara(
            `L2-regularized gradient descent (learning rate = ${pipeline.config.lrLearningRate}, L2 penalty λ = ${pipeline.config.lrL2Penalty}, iterations = ${pipeline.config.lrIterations}). Chosen as an interpretable baseline whose standardized coefficients directly quantify each HR metric's directional effect on log-odds of attrition.`,
            'Logistic Regression (L2 Ridge): '
          ),
          bulletPara(
            `Gini-impurity recursive partitioning constrained to max_depth = ${pipeline.config.dtMaxDepth} and min_samples_split = ${pipeline.config.dtMinSamplesSplit}. Pruned depth prevents leaf overfitting while surfacing transparent IF-THEN risk segments for HR managers.`,
            'CART Decision Tree: '
          ),
          bulletPara(
            `Bagged ensemble of ${pipeline.config.rfNumTrees} bootstrapped CART trees with random feature subsampling (√p features per split) and max_depth = ${pipeline.config.rfMaxDepth}. Reduces single-tree variance while capturing non-linear interactions between overtime, income, and tenure.`,
            'Random Forest Ensemble: '
          ),

          // Model Evaluation
          heading('6. Model Evaluation, Cross-Validation & Diagnostics'),
          bodyPara(
            `All models were evaluated on the unseen holdout test set (n = ${pipeline.testCount}) at decision threshold τ = ${threshold.toFixed(2)}, supplemented by 5-fold stratified cross-validation on the training set to confirm stability across data partitions.`
          ),
          createStyledTable(
            ['Model', 'Holdout ROC-AUC', '5-Fold CV AUC', 'PR-AUC', 'Accuracy', 'Precision', 'Recall', 'F1-Score'],
            modelKeys.map((k) => {
              const m = pipeline.models[k];
              const met = metricsByModel[k];
              return [
                m.name,
                fmt(m.rocAuc),
                `${fmt(m.cv.meanAuc)} ± ${fmt(m.cv.stdAuc)}`,
                fmt(m.prAuc),
                pct(met.accuracy),
                pct(met.precision),
                pct(met.recall),
                fmt(met.f1Score),
              ];
            })
          ),
          heading(`6.1 Confusion Matrix Analysis — ${bestModel.name} (τ = ${threshold.toFixed(2)})`, HeadingLevel.HEADING_2),
          createStyledTable(
            ['Actual \\ Predicted', 'Predicted: Retained (0)', 'Predicted: Attrition (1)', 'Row Total'],
            [
              ['Actual: Retained (0)', `${cm.tn} (True Negative)`, `${cm.fp} (False Positive)`, `${cm.tn + cm.fp}`],
              ['Actual: Attrition (1)', `${cm.fn} (False Negative)`, `${cm.tp} (True Positive)`, `${cm.fn + cm.tp}`],
              ['Column Total', `${cm.tn + cm.fn}`, `${cm.fp + cm.tp}`, `${pipeline.testCount}`],
            ]
          ),
          bodyPara(
            `In HR attrition management, False Negatives (${cm.fn} missed departures) carry substantially higher replacement costs than False Positives (${cm.fp} proactive check-ins with retained employees). Tuning the classification threshold to ${threshold.toFixed(2)} captures ${pct(bestMetrics.recall)} of actual departing employees while maintaining ${pct(bestMetrics.specificity)} specificity and a balanced accuracy of ${pct(bestMetrics.balancedAccuracy)}.`
          ),

          // Feature Importance
          heading('7. Feature Importance & Key Attrition Drivers'),
          bodyPara(
            `Relative feature contribution rankings from ${bestModel.name} confirm clear, actionable workforce patterns:`
          ),
          createStyledTable(
            ['Rank', 'HR Metric / Feature', 'Relative Importance', 'Effect Direction'],
            topDrivers.map((d, idx) => [
              `#${idx + 1}`,
              d.feature,
              pct(d.importance),
              d.direction === 'increases_risk'
                ? 'Increases Attrition Risk'
                : d.direction === 'reduces_risk'
                ? 'Protective (Reduces Risk)'
                : 'Non-linear Split Importance',
            ])
          ),

          // Recommendations
          heading('8. Strategic HR Recommendations & Business Impact'),
          bulletPara(
            'Implement automated overtime alerts when individual staff exceed 45 hours/week for three consecutive weeks. Reallocating chronic overtime in Sales and R&D addresses the single highest risk driver identified across all models.',
            '1. Overtime Workload Governance: '
          ),
          bulletPara(
            'Prioritize salary band audits for employees below $4,500/month with 1–3 years of tenure and strong performance ratings, where targeted market adjustments cost a fraction of external backfill.',
            '2. Targeted Compensation & Equity Calibration: '
          ),
          bulletPara(
            'Deploy quarterly pulse surveys tracking the composite SatisfactionIndex (Job Satisfaction, Work-Life Balance, Environment) and trigger structured manager stay interviews whenever scores drop below 2.5.',
            '3. Early-Warning Engagement Cadence: '
          ),
          bulletPara(
            'Expand hybrid/remote work options for employees commuting >15 miles and strengthen structured 90-day / 180-day career pathing for hires within their first 24 months.',
            '4. Onboarding & Flexibility Interventions: '
          ),

          // Conclusion
          heading('9. Validation Integrity, Limitations & Conclusion'),
          bodyPara(
            'By combining leakage-free preprocessing, stratified cross-validation, multi-model benchmarking, and threshold-aware confusion matrix analysis, this pipeline establishes a reproducible foundation for HR predictive analytics. Future iterations can incorporate longitudinal promotion velocity, manager span-of-control metrics, and real-time HRIS integration to refresh employee risk scores on a quarterly cadence.'
          ),
        ],
      },
    ],
  });

  return Packer.toBlob(doc);
}
