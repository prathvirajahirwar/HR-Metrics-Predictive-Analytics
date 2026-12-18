export type Department = 'Research & Development' | 'Sales' | 'Human Resources';

export interface EmployeeRecord {
  employeeId: string;
  age: number;
  department: Department;
  jobRole: string;
  monthlyIncome: number;
  overTime: 'Yes' | 'No';
  jobSatisfaction: number; // 1 - 4
  workLifeBalance: number; // 1 - 4
  environmentSatisfaction: number; // 1 - 4
  yearsAtCompany: number;
  yearsSinceLastPromotion: number;
  distanceFromHome: number;
  numCompaniesWorked: number;
  trainingTimesLastYear: number;
  performanceRating: number; // 3 - 4
  stockOptionLevel: number; // 0 - 3
  attrition: 'Yes' | 'No';
}

export type ModelKey = 'logistic_regression' | 'decision_tree' | 'random_forest';

export interface TrainingConfig {
  testSplitRatio: number; // 0.15 - 0.35
  randomSeed: number;
  balancedClassWeights: boolean;
  // Logistic Regression
  lrLearningRate: number;
  lrL2Penalty: number;
  lrIterations: number;
  // Decision Tree
  dtMaxDepth: number;
  dtMinSamplesSplit: number;
  // Random Forest
  rfNumTrees: number;
  rfMaxDepth: number;
}

export interface ConfusionMatrix {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
}

export interface RocPoint {
  fpr: number;
  tpr: number;
  threshold: number;
}

export interface PrPoint {
  recall: number;
  precision: number;
  threshold: number;
}

export interface FeatureImportanceItem {
  feature: string;
  importance: number; // normalized 0..1
  signedWeight?: number; // present for logistic regression
  direction?: 'increases_risk' | 'reduces_risk';
}

export interface CrossValidationResult {
  folds: number;
  meanAuc: number;
  stdAuc: number;
  meanF1: number;
  meanAccuracy: number;
}

export interface ModelMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  specificity: number;
  f1Score: number;
  balancedAccuracy: number;
  rocAuc: number;
  prAuc: number;
  logLoss: number;
  confusionMatrix: ConfusionMatrix;
}

export interface DecisionRuleSummary {
  condition: string;
  attritionRate: number;
  sampleCount: number;
  prediction: 'Attrition' | 'Retained';
}

export interface TrainedModelResult {
  key: ModelKey;
  name: string;
  shortName: string;
  description: string;
  testProbabilities: number[];
  rocCurve: RocPoint[];
  prCurve: PrPoint[];
  rocAuc: number;
  prAuc: number;
  featureImportances: FeatureImportanceItem[];
  cv: CrossValidationResult;
  trainingLossHistory?: { epoch: number; loss: number }[];
  topRules?: DecisionRuleSummary[];
  predictOne: (rawScaledFeatures: number[]) => number;
}

export interface FeatureScaler {
  featureNames: string[];
  means: number[];
  stds: number[];
}

export interface PipelineResult {
  config: TrainingConfig;
  totalRecords: number;
  trainCount: number;
  testCount: number;
  trainAttritionRate: number;
  testAttritionRate: number;
  yTest: number[];
  scaler: FeatureScaler;
  models: Record<ModelKey, TrainedModelResult>;
  bestModelKey: ModelKey;
  trainingDurationMs: number;
}

export interface EmployeeProfileInput {
  age: number;
  department: Department;
  monthlyIncome: number;
  overTime: 'Yes' | 'No';
  jobSatisfaction: number;
  workLifeBalance: number;
  environmentSatisfaction: number;
  yearsAtCompany: number;
  yearsSinceLastPromotion: number;
  distanceFromHome: number;
  numCompaniesWorked: number;
  trainingTimesLastYear: number;
  stockOptionLevel: number;
}

export interface EdaSummary {
  totalEmployees: number;
  attritionCount: number;
  retainedCount: number;
  attritionRate: number;
  avgAge: number;
  avgMonthlyIncome: number;
  avgYearsAtCompany: number;
  overTimeRate: number;
  byDepartment: {
    department: Department;
    total: number;
    attrition: number;
    rate: number;
    avgIncome: number;
  }[];
  byOverTime: {
    status: string;
    total: number;
    attrition: number;
    rate: number;
  }[];
  bySatisfaction: {
    level: string;
    score: number;
    total: number;
    attrition: number;
    rate: number;
  }[];
  byIncomeBracket: {
    bracket: string;
    total: number;
    attrition: number;
    rate: number;
  }[];
  byTenureBracket: {
    bracket: string;
    total: number;
    attrition: number;
    rate: number;
  }[];
  featureCorrelations: {
    feature: string;
    correlationWithAttrition: number;
  }[];
}

export interface SubmissionMetadata {
  studentName: string;
  organization: string;
  githubUrl: string;
  reportTitle: string;
}
