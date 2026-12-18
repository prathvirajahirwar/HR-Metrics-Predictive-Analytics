import {
  ConfusionMatrix,
  CrossValidationResult,
  DecisionRuleSummary,
  EmployeeProfileInput,
  EmployeeRecord,
  FeatureImportanceItem,
  FeatureScaler,
  ModelKey,
  ModelMetrics,
  PipelineResult,
  PrPoint,
  RocPoint,
  TrainedModelResult,
  TrainingConfig,
} from '../types/hr';

export const FEATURE_NAMES: string[] = [
  'Age',
  'MonthlyIncome',
  'OverTime (Yes=1)',
  'JobSatisfaction',
  'WorkLifeBalance',
  'EnvironmentSatisfaction',
  'YearsAtCompany',
  'YearsSinceLastPromotion',
  'DistanceFromHome',
  'NumCompaniesWorked',
  'TrainingTimesLastYear',
  'StockOptionLevel',
  'Dept: Sales',
  'SatisfactionIndex',
];

export const DEFAULT_TRAINING_CONFIG: TrainingConfig = {
  testSplitRatio: 0.2,
  randomSeed: 42,
  balancedClassWeights: true,
  lrLearningRate: 0.12,
  lrL2Penalty: 0.015,
  lrIterations: 350,
  dtMaxDepth: 4,
  dtMinSamplesSplit: 18,
  rfNumTrees: 32,
  rfMaxDepth: 5,
};

function createRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffleWithRng<T>(arr: T[], rng: () => number): T[] {
  const copy = [...arr];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = copy[i];
    copy[i] = copy[j];
    copy[j] = tmp;
  }
  return copy;
}

export function extractRawFeatures(r: EmployeeRecord | EmployeeProfileInput): number[] {
  const satisfactionIndex =
    (r.jobSatisfaction + r.workLifeBalance + r.environmentSatisfaction) / 3;
  return [
    r.age,
    r.monthlyIncome,
    r.overTime === 'Yes' ? 1 : 0,
    r.jobSatisfaction,
    r.workLifeBalance,
    r.environmentSatisfaction,
    r.yearsAtCompany,
    r.yearsSinceLastPromotion,
    r.distanceFromHome,
    r.numCompaniesWorked,
    r.trainingTimesLastYear,
    r.stockOptionLevel,
    r.department === 'Sales' ? 1 : 0,
    satisfactionIndex,
  ];
}

export function fitScaler(X: number[][]): FeatureScaler {
  const p = FEATURE_NAMES.length;
  const n = X.length;
  const means = new Array<number>(p).fill(0);
  const stds = new Array<number>(p).fill(1);

  for (let j = 0; j < p; j++) {
    let sum = 0;
    for (let i = 0; i < n; i++) sum += X[i][j];
    means[j] = sum / Math.max(1, n);

    let varSum = 0;
    for (let i = 0; i < n; i++) {
      const d = X[i][j] - means[j];
      varSum += d * d;
    }
    const sd = Math.sqrt(varSum / Math.max(1, n));
    stds[j] = sd > 1e-8 ? sd : 1;
  }

  return { featureNames: FEATURE_NAMES, means, stds };
}

export function transformFeatures(X: number[][], scaler: FeatureScaler): number[][] {
  return X.map((row) =>
    row.map((val, j) => (val - scaler.means[j]) / scaler.stds[j])
  );
}

export function transformSingle(raw: number[], scaler: FeatureScaler): number[] {
  return raw.map((val, j) => (val - scaler.means[j]) / scaler.stds[j]);
}

function stratifiedSplitIndices(
  y: number[],
  testRatio: number,
  seed: number
): { trainIdx: number[]; testIdx: number[] } {
  const rng = createRng(seed);
  const posIdx: number[] = [];
  const negIdx: number[] = [];
  for (let i = 0; i < y.length; i++) {
    if (y[i] === 1) posIdx.push(i);
    else negIdx.push(i);
  }
  const shufPos = shuffleWithRng(posIdx, rng);
  const shufNeg = shuffleWithRng(negIdx, rng);

  const posTestCount = Math.max(1, Math.round(shufPos.length * testRatio));
  const negTestCount = Math.max(1, Math.round(shufNeg.length * testRatio));

  const testIdx = shuffleWithRng(
    [...shufPos.slice(0, posTestCount), ...shufNeg.slice(0, negTestCount)],
    rng
  );
  const trainIdx = shuffleWithRng(
    [...shufPos.slice(posTestCount), ...shufNeg.slice(negTestCount)],
    rng
  );

  return { trainIdx, testIdx };
}

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

// ============================================================================
// 1. LOGISTIC REGRESSION (L2-regularized gradient descent with class weights)
// ============================================================================
interface TrainedLogistic {
  weights: number[];
  bias: number;
  lossHistory: { epoch: number; loss: number }[];
  predictOne: (x: number[]) => number;
}

function fitLogisticRegression(
  X: number[][],
  y: number[],
  config: TrainingConfig
): TrainedLogistic {
  const n = X.length;
  const p = X[0].length;
  const weights = new Array<number>(p).fill(0);
  let bias = 0;

  const posCount = y.reduce((s, v) => s + v, 0);
  const negCount = n - posCount;
  const wPos = config.balancedClassWeights ? n / (2 * Math.max(1, posCount)) : 1;
  const wNeg = config.balancedClassWeights ? n / (2 * Math.max(1, negCount)) : 1;
  const totalWeight = posCount * wPos + negCount * wNeg;

  const lossHistory: { epoch: number; loss: number }[] = [];
  const stepRecord = Math.max(1, Math.floor(config.lrIterations / 20));

  for (let iter = 0; iter < config.lrIterations; iter++) {
    const gradW = new Array<number>(p).fill(0);
    let gradB = 0;
    let lossSum = 0;

    for (let i = 0; i < n; i++) {
      let z = bias;
      const row = X[i];
      for (let j = 0; j < p; j++) z += weights[j] * row[j];
      const pred = sigmoid(z);
      const sw = y[i] === 1 ? wPos : wNeg;
      const err = (pred - y[i]) * sw;
      gradB += err;
      for (let j = 0; j < p; j++) gradW[j] += err * row[j];

      if (iter % stepRecord === 0 || iter === config.lrIterations - 1) {
        const clipped = Math.min(1 - 1e-7, Math.max(1e-7, pred));
        lossSum +=
          -sw * (y[i] * Math.log(clipped) + (1 - y[i]) * Math.log(1 - clipped));
      }
    }

    const invW = 1 / Math.max(1, totalWeight);
    bias -= config.lrLearningRate * (gradB * invW);
    for (let j = 0; j < p; j++) {
      const reg = config.lrL2Penalty * weights[j];
      weights[j] -= config.lrLearningRate * (gradW[j] * invW + reg);
    }

    if (iter % stepRecord === 0 || iter === config.lrIterations - 1) {
      let l2Norm = 0;
      for (let j = 0; j < p; j++) l2Norm += weights[j] * weights[j];
      lossHistory.push({
        epoch: iter + 1,
        loss: Number((lossSum * invW + 0.5 * config.lrL2Penalty * l2Norm).toFixed(4)),
      });
    }
  }

  const predictOne = (x: number[]): number => {
    let z = bias;
    for (let j = 0; j < p; j++) z += weights[j] * x[j];
    return sigmoid(z);
  };

  return { weights, bias, lossHistory, predictOne };
}

// ============================================================================
// 2. CART DECISION TREE (Gini Impurity with interpretable rules)
// ============================================================================
interface TreeNode {
  isLeaf: boolean;
  prob: number;
  sampleCount: number;
  featureIdx?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
}

interface TrainedTree {
  root: TreeNode;
  featureGains: number[];
  predictOne: (x: number[]) => number;
}

function fitDecisionTree(
  X: number[][],
  y: number[],
  maxDepth: number,
  minSamplesSplit: number,
  balanced: boolean,
  featureSubsampleCount: number | null,
  rng: () => number
): TrainedTree {
  const n = X.length;
  const p = X[0].length;
  const posTotal = y.reduce((s, v) => s + v, 0);
  const negTotal = n - posTotal;
  const wPos = balanced ? n / (2 * Math.max(1, posTotal)) : 1;
  const wNeg = balanced ? n / (2 * Math.max(1, negTotal)) : 1;
  const featureGains = new Array<number>(p).fill(0);

  const giniFromWeighted = (wp: number, wn: number): number => {
    const tot = wp + wn;
    if (tot <= 1e-12) return 0;
    const p1 = wp / tot;
    return 1 - p1 * p1 - (1 - p1) * (1 - p1);
  };

  const buildNode = (indices: number[], depth: number): TreeNode => {
    let wp = 0;
    let wn = 0;
    let rawPos = 0;
    for (let k = 0; k < indices.length; k++) {
      const lbl = y[indices[k]];
      if (lbl === 1) {
        wp += wPos;
        rawPos++;
      } else {
        wn += wNeg;
      }
    }
    const prob = (wp + 0.001) / (wp + wn + 0.002);
    const parentGini = giniFromWeighted(wp, wn);

    if (
      depth >= maxDepth ||
      indices.length < minSamplesSplit ||
      rawPos === 0 ||
      rawPos === indices.length
    ) {
      return { isLeaf: true, prob, sampleCount: indices.length };
    }

    // Determine candidate feature indices
    let candidateFeatures: number[];
    if (featureSubsampleCount && featureSubsampleCount < p) {
      const all = Array.from({ length: p }, (_, i) => i);
      candidateFeatures = shuffleWithRng(all, rng).slice(0, featureSubsampleCount);
    } else {
      candidateFeatures = Array.from({ length: p }, (_, i) => i);
    }

    let bestGain = 1e-6;
    let bestFeature = -1;
    let bestThreshold = 0;

    for (let cf = 0; cf < candidateFeatures.length; cf++) {
      const fIdx = candidateFeatures[cf];
      // Extract unique sorted quantile thresholds (up to 16 candidates for speed & generalization)
      const vals = indices.map((idx) => X[idx][fIdx]).sort((a, b) => a - b);
      const minVal = vals[0];
      const maxVal = vals[vals.length - 1];
      if (maxVal - minVal < 1e-7) continue;

      const thresholds: number[] = [];
      const steps = Math.min(14, vals.length - 1);
      for (let s = 1; s <= steps; s++) {
        const pos = Math.floor((s * vals.length) / (steps + 1));
        const th = vals[pos];
        if (thresholds.length === 0 || th > thresholds[thresholds.length - 1] + 1e-7) {
          thresholds.push(th);
        }
      }

      for (let t = 0; t < thresholds.length; t++) {
        const th = thresholds[t];
        let lWp = 0;
        let lWn = 0;
        let rWp = 0;
        let rWn = 0;
        let lCount = 0;

        for (let k = 0; k < indices.length; k++) {
          const idx = indices[k];
          const isPos = y[idx] === 1;
          if (X[idx][fIdx] <= th) {
            lCount++;
            if (isPos) lWp += wPos;
            else lWn += wNeg;
          } else {
            if (isPos) rWp += wPos;
            else rWn += wNeg;
          }
        }

        const rCount = indices.length - lCount;
        if (lCount < 4 || rCount < 4) continue;

        const lTot = lWp + lWn;
        const rTot = rWp + rWn;
        const tot = lTot + rTot;
        const weightedGini =
          (lTot / tot) * giniFromWeighted(lWp, lWn) +
          (rTot / tot) * giniFromWeighted(rWp, rWn);
        const gain = (parentGini - weightedGini) * tot;

        if (gain > bestGain) {
          bestGain = gain;
          bestFeature = fIdx;
          bestThreshold = th;
        }
      }
    }

    if (bestFeature === -1) {
      return { isLeaf: true, prob, sampleCount: indices.length };
    }

    featureGains[bestFeature] += bestGain;

    const leftIdx: number[] = [];
    const rightIdx: number[] = [];
    for (let k = 0; k < indices.length; k++) {
      const idx = indices[k];
      if (X[idx][bestFeature] <= bestThreshold) leftIdx.push(idx);
      else rightIdx.push(idx);
    }

    return {
      isLeaf: false,
      prob,
      sampleCount: indices.length,
      featureIdx: bestFeature,
      threshold: bestThreshold,
      left: buildNode(leftIdx, depth + 1),
      right: buildNode(rightIdx, depth + 1),
    };
  };

  const allIdx = Array.from({ length: n }, (_, i) => i);
  const root = buildNode(allIdx, 0);

  const predictOne = (x: number[]): number => {
    let node = root;
    while (!node.isLeaf && node.featureIdx !== undefined && node.threshold !== undefined) {
      node = x[node.featureIdx] <= node.threshold ? node.left! : node.right!;
    }
    return node.prob;
  };

  return { root, featureGains, predictOne };
}

function extractTopTreeRules(
  root: TreeNode,
  scaler: FeatureScaler
): DecisionRuleSummary[] {
  const leaves: { path: string[]; prob: number; count: number }[] = [];

  const traverse = (node: TreeNode, path: string[]) => {
    if (node.isLeaf || node.featureIdx === undefined || node.threshold === undefined) {
      leaves.push({ path, prob: node.prob, count: node.sampleCount });
      return;
    }
    const fName = scaler.featureNames[node.featureIdx];
    const unscaled =
      node.threshold * scaler.stds[node.featureIdx] + scaler.means[node.featureIdx];

    let formattedVal = unscaled.toFixed(1);
    if (fName === 'MonthlyIncome') formattedVal = `$${Math.round(unscaled).toLocaleString()}`;
    else if (fName.includes('Yes=1') || fName.startsWith('Dept:')) {
      const leftLabel = `${fName.replace(' (Yes=1)', '')} = No`;
      const rightLabel = `${fName.replace(' (Yes=1)', '')} = Yes`;
      traverse(node.left!, [...path, leftLabel]);
      traverse(node.right!, [...path, rightLabel]);
      return;
    }

    traverse(node.left!, [...path, `${fName} ≤ ${formattedVal}`]);
    traverse(node.right!, [...path, `${fName} > ${formattedVal}`]);
  };

  traverse(root, []);

  // Sort by highest-confidence extreme risk and safest retention segments
  return leaves
    .filter((l) => l.count >= 8)
    .sort((a, b) => Math.abs(b.prob - 0.5) * Math.log(b.count + 1) - Math.abs(a.prob - 0.5) * Math.log(a.count + 1))
    .slice(0, 6)
    .map((l) => ({
      condition: l.path.join('  AND  '),
      attritionRate: l.prob,
      sampleCount: l.count,
      prediction: l.prob >= 0.5 ? 'Attrition' : 'Retained',
    }));
}

// ============================================================================
// 3. RANDOM FOREST ENSEMBLE (Bootstrapped CART + feature subsampling)
// ============================================================================
interface TrainedForest {
  trees: TrainedTree[];
  featureGains: number[];
  predictOne: (x: number[]) => number;
}

function fitRandomForest(
  X: number[][],
  y: number[],
  config: TrainingConfig,
  seed: number
): TrainedForest {
  const n = X.length;
  const p = X[0].length;
  const rng = createRng(seed);
  const subFeatures = Math.max(3, Math.round(Math.sqrt(p)));
  const trees: TrainedTree[] = [];
  const totalGains = new Array<number>(p).fill(0);

  for (let t = 0; t < config.rfNumTrees; t++) {
    const bootX: number[][] = new Array(n);
    const bootY: number[] = new Array(n);
    for (let i = 0; i < n; i++) {
      const idx = Math.floor(rng() * n);
      bootX[i] = X[idx];
      bootY[i] = y[idx];
    }
    const tree = fitDecisionTree(
      bootX,
      bootY,
      config.rfMaxDepth,
      Math.max(8, Math.floor(config.dtMinSamplesSplit * 0.65)),
      config.balancedClassWeights,
      subFeatures,
      rng
    );
    trees.push(tree);
    for (let j = 0; j < p; j++) totalGains[j] += tree.featureGains[j];
  }

  const predictOne = (x: number[]): number => {
    let sum = 0;
    for (let t = 0; t < trees.length; t++) sum += trees[t].predictOne(x);
    return sum / trees.length;
  };

  return { trees, featureGains: totalGains, predictOne };
}

// ============================================================================
// 4. METRICS, ROC CURVE, PRECISION-RECALL CURVE & 5-FOLD STRATIFIED CV
// ============================================================================
export function computeRocAndPr(
  yTrue: number[],
  yProb: number[]
): { rocCurve: RocPoint[]; rocAuc: number; prCurve: PrPoint[]; prAuc: number } {
  const n = yTrue.length;
  const pairs = yTrue
    .map((y, i) => ({ y, p: yProb[i] }))
    .sort((a, b) => b.p - a.p);

  const totalPos = yTrue.reduce((s, v) => s + v, 0);
  const totalNeg = n - totalPos;

  const rocFull: RocPoint[] = [{ fpr: 0, tpr: 0, threshold: 1 }];
  const prFull: PrPoint[] = [{ recall: 0, precision: 1, threshold: 1 }];

  let tp = 0;
  let fp = 0;
  for (let i = 0; i < pairs.length; i++) {
    if (pairs[i].y === 1) tp++;
    else fp++;

    const nextSame = i < pairs.length - 1 && Math.abs(pairs[i + 1].p - pairs[i].p) < 1e-9;
    if (!nextSame) {
      const tpr = totalPos > 0 ? tp / totalPos : 0;
      const fpr = totalNeg > 0 ? fp / totalNeg : 0;
      const prec = tp + fp > 0 ? tp / (tp + fp) : 1;
      rocFull.push({ fpr, tpr, threshold: pairs[i].p });
      prFull.push({ recall: tpr, precision: prec, threshold: pairs[i].p });
    }
  }

  // Trapezoidal AUC for ROC
  let rocAuc = 0;
  for (let i = 1; i < rocFull.length; i++) {
    const dx = rocFull[i].fpr - rocFull[i - 1].fpr;
    const avgY = (rocFull[i].tpr + rocFull[i - 1].tpr) / 2;
    rocAuc += dx * avgY;
  }

  // Area under Precision-Recall curve
  let prAuc = 0;
  for (let i = 1; i < prFull.length; i++) {
    const dr = prFull[i].recall - prFull[i - 1].recall;
    const avgP = (prFull[i].precision + prFull[i - 1].precision) / 2;
    prAuc += dr * avgP;
  }

  // Downsample curves cleanly to ~45 evenly distributed points for smooth SVG plotting
  const downsample = <T>(arr: T[], maxPts: number): T[] => {
    if (arr.length <= maxPts) return arr;
    const res: T[] = [arr[0]];
    const step = (arr.length - 1) / (maxPts - 1);
    for (let k = 1; k < maxPts - 1; k++) {
      res.push(arr[Math.round(k * step)]);
    }
    res.push(arr[arr.length - 1]);
    return res;
  };

  return {
    rocCurve: downsample(rocFull, 48),
    rocAuc,
    prCurve: downsample(prFull, 48),
    prAuc,
  };
}

export function evaluateAtThreshold(
  yTrue: number[],
  yProb: number[],
  threshold: number,
  rocAuc: number,
  prAuc: number
): ModelMetrics {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  let logLossSum = 0;

  for (let i = 0; i < yTrue.length; i++) {
    const actual = yTrue[i];
    const p = yProb[i];
    const pred = p >= threshold ? 1 : 0;

    if (actual === 1 && pred === 1) tp++;
    else if (actual === 0 && pred === 1) fp++;
    else if (actual === 0 && pred === 0) tn++;
    else fn++;

    const clipped = Math.min(1 - 1e-7, Math.max(1e-7, p));
    logLossSum += -(actual * Math.log(clipped) + (1 - actual) * Math.log(1 - clipped));
  }

  const total = Math.max(1, yTrue.length);
  const accuracy = (tp + tn) / total;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const specificity = tn + fp > 0 ? tn / (tn + fp) : 0;
  const f1Score = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const balancedAccuracy = (recall + specificity) / 2;
  const logLoss = logLossSum / total;

  const confusionMatrix: ConfusionMatrix = { tp, fp, tn, fn };

  return {
    accuracy,
    precision,
    recall,
    specificity,
    f1Score,
    balancedAccuracy,
    rocAuc,
    prAuc,
    logLoss,
    confusionMatrix,
  };
}

function runStratifiedKFoldCV(
  rawX: number[][],
  y: number[],
  config: TrainingConfig,
  modelKey: ModelKey,
  folds = 5
): CrossValidationResult {
  const rng = createRng(config.randomSeed + 99);
  const posIdx = shuffleWithRng(
    y.map((v, i) => (v === 1 ? i : -1)).filter((i) => i !== -1),
    rng
  );
  const negIdx = shuffleWithRng(
    y.map((v, i) => (v === 0 ? i : -1)).filter((i) => i !== -1),
    rng
  );

  const foldBuckets: number[][] = Array.from({ length: folds }, () => []);
  posIdx.forEach((idx, k) => foldBuckets[k % folds].push(idx));
  negIdx.forEach((idx, k) => foldBuckets[k % folds].push(idx));

  const aucs: number[] = [];
  const f1s: number[] = [];
  const accs: number[] = [];

  for (let f = 0; f < folds; f++) {
    const valIdx = foldBuckets[f];
    const valSet = new Set(valIdx);
    const trXRaw: number[][] = [];
    const trY: number[] = [];
    const vaXRaw: number[][] = [];
    const vaY: number[] = [];

    for (let i = 0; i < rawX.length; i++) {
      if (valSet.has(i)) {
        vaXRaw.push(rawX[i]);
        vaY.push(y[i]);
      } else {
        trXRaw.push(rawX[i]);
        trY.push(y[i]);
      }
    }

    const foldScaler = fitScaler(trXRaw);
    const trX = transformFeatures(trXRaw, foldScaler);
    const vaX = transformFeatures(vaXRaw, foldScaler);

    let predictFn: (x: number[]) => number;
    if (modelKey === 'logistic_regression') {
      const m = fitLogisticRegression(trX, trY, {
        ...config,
        lrIterations: Math.min(220, config.lrIterations),
      });
      predictFn = m.predictOne;
    } else if (modelKey === 'decision_tree') {
      const m = fitDecisionTree(
        trX,
        trY,
        config.dtMaxDepth,
        config.dtMinSamplesSplit,
        config.balancedClassWeights,
        null,
        createRng(config.randomSeed + f)
      );
      predictFn = m.predictOne;
    } else {
      const m = fitRandomForest(
        trX,
        trY,
        { ...config, rfNumTrees: Math.min(18, config.rfNumTrees) },
        config.randomSeed + 100 + f
      );
      predictFn = m.predictOne;
    }

    const probs = vaX.map(predictFn);
    const { rocAuc, prAuc } = computeRocAndPr(vaY, probs);
    const metrics = evaluateAtThreshold(vaY, probs, 0.5, rocAuc, prAuc);
    aucs.push(rocAuc);
    f1s.push(metrics.f1Score);
    accs.push(metrics.accuracy);
  }

  const mean = (arr: number[]) => arr.reduce((s, v) => s + v, 0) / arr.length;
  const meanAuc = mean(aucs);
  const stdAuc = Math.sqrt(
    aucs.reduce((s, v) => s + (v - meanAuc) * (v - meanAuc), 0) / aucs.length
  );

  return {
    folds,
    meanAuc,
    stdAuc,
    meanF1: mean(f1s),
    meanAccuracy: mean(accs),
  };
}

function normalizeGains(gains: number[]): FeatureImportanceItem[] {
  const total = gains.reduce((s, v) => s + v, 0) || 1;
  return FEATURE_NAMES.map((feature, idx) => ({
    feature,
    importance: gains[idx] / total,
  })).sort((a, b) => b.importance - a.importance);
}

// ============================================================================
// 5. MAIN END-TO-END PIPELINE RUNNER
// ============================================================================
export function runPredictivePipeline(
  records: EmployeeRecord[],
  config: TrainingConfig
): PipelineResult {
  const t0 = performance.now();

  const rawXAll = records.map(extractRawFeatures);
  const yAll: number[] = records.map((r) => (r.attrition === 'Yes' ? 1 : 0));

  const { trainIdx, testIdx } = stratifiedSplitIndices(
    yAll,
    config.testSplitRatio,
    config.randomSeed
  );

  const rawXTrain = trainIdx.map((i) => rawXAll[i]);
  const yTrain = trainIdx.map((i) => yAll[i]);
  const rawXTest = testIdx.map((i) => rawXAll[i]);
  const yTest = testIdx.map((i) => yAll[i]);

  // Fit Z-score standardization strictly on training fold to prevent leakage
  const scaler = fitScaler(rawXTrain);
  const XTrain = transformFeatures(rawXTrain, scaler);
  const XTest = transformFeatures(rawXTest, scaler);

  // Model 1: Logistic Regression
  const lr = fitLogisticRegression(XTrain, yTrain, config);
  const lrProbs = XTest.map(lr.predictOne);
  const lrCurves = computeRocAndPr(yTest, lrProbs);
  const lrAbsSum = lr.weights.reduce((s, w) => s + Math.abs(w), 0) || 1;
  const lrImportances: FeatureImportanceItem[] = FEATURE_NAMES.map((feature, idx) => ({
    feature,
    importance: Math.abs(lr.weights[idx]) / lrAbsSum,
    signedWeight: lr.weights[idx],
    direction: (lr.weights[idx] >= 0 ? 'increases_risk' : 'reduces_risk') as
      | 'increases_risk'
      | 'reduces_risk',
  })).sort((a, b) => b.importance - a.importance);

  const lrCv = runStratifiedKFoldCV(rawXTrain, yTrain, config, 'logistic_regression', 5);

  // Model 2: CART Decision Tree
  const dt = fitDecisionTree(
    XTrain,
    yTrain,
    config.dtMaxDepth,
    config.dtMinSamplesSplit,
    config.balancedClassWeights,
    null,
    createRng(config.randomSeed + 7)
  );
  const dtProbs = XTest.map(dt.predictOne);
  const dtCurves = computeRocAndPr(yTest, dtProbs);
  const dtImportances = normalizeGains(dt.featureGains);
  const dtTopRules = extractTopTreeRules(dt.root, scaler);
  const dtCv = runStratifiedKFoldCV(rawXTrain, yTrain, config, 'decision_tree', 5);

  // Model 3: Random Forest
  const rf = fitRandomForest(XTrain, yTrain, config, config.randomSeed + 21);
  const rfProbs = XTest.map(rf.predictOne);
  const rfCurves = computeRocAndPr(yTest, rfProbs);
  const rfImportances = normalizeGains(rf.featureGains);
  const rfCv = runStratifiedKFoldCV(rawXTrain, yTrain, config, 'random_forest', 5);

  const models: Record<ModelKey, TrainedModelResult> = {
    logistic_regression: {
      key: 'logistic_regression',
      name: 'Logistic Regression (L2)',
      shortName: 'Logistic Reg.',
      description:
        'Linear probabilistic classifier with L2 ridge penalty and standardized HR features. Provides direct directional odds ratios for executive HR decision-making.',
      testProbabilities: lrProbs,
      rocCurve: lrCurves.rocCurve,
      prCurve: lrCurves.prCurve,
      rocAuc: lrCurves.rocAuc,
      prAuc: lrCurves.prAuc,
      featureImportances: lrImportances,
      cv: lrCv,
      trainingLossHistory: lr.lossHistory,
      predictOne: lr.predictOne,
    },
    decision_tree: {
      key: 'decision_tree',
      name: 'CART Decision Tree',
      shortName: 'Decision Tree',
      description:
        'Non-linear Gini-impurity tree classifier capturing threshold interactions (e.g., OverTime combined with low income) with transparent IF-THEN policy rules.',
      testProbabilities: dtProbs,
      rocCurve: dtCurves.rocCurve,
      prCurve: dtCurves.prCurve,
      rocAuc: dtCurves.rocAuc,
      prAuc: dtCurves.prAuc,
      featureImportances: dtImportances,
      cv: dtCv,
      topRules: dtTopRules,
      predictOne: dt.predictOne,
    },
    random_forest: {
      key: 'random_forest',
      name: 'Random Forest Ensemble',
      shortName: 'Random Forest',
      description:
        'Bagged ensemble of bootstrapped CART trees with random feature subsampling to reduce variance while preserving non-linear HR interaction effects.',
      testProbabilities: rfProbs,
      rocCurve: rfCurves.rocCurve,
      prCurve: rfCurves.prCurve,
      rocAuc: rfCurves.rocAuc,
      prAuc: rfCurves.prAuc,
      featureImportances: rfImportances,
      cv: rfCv,
      predictOne: rf.predictOne,
    },
  };

  const keys: ModelKey[] = ['logistic_regression', 'decision_tree', 'random_forest'];
  const bestModelKey = keys.reduce((best, curr) =>
    models[curr].rocAuc > models[best].rocAuc ? curr : best
  );

  const trainAttritionRate = yTrain.reduce((s, v) => s + v, 0) / Math.max(1, yTrain.length);
  const testAttritionRate = yTest.reduce((s, v) => s + v, 0) / Math.max(1, yTest.length);

  return {
    config,
    totalRecords: records.length,
    trainCount: trainIdx.length,
    testCount: testIdx.length,
    trainAttritionRate,
    testAttritionRate,
    yTest,
    scaler,
    models,
    bestModelKey,
    trainingDurationMs: Math.max(1, Math.round(performance.now() - t0)),
  };
}

export function predictSingleEmployee(
  profile: EmployeeProfileInput,
  pipeline: PipelineResult
): {
  probabilities: Record<ModelKey, number>;
  ensembleProbability: number;
  riskTier: 'Low Risk' | 'Moderate Risk' | 'High Risk';
  riskDrivers: { label: string; impact: string; severity: 'high' | 'medium' | 'positive' }[];
  recommendations: string[];
} {
  const raw = extractRawFeatures(profile);
  const scaled = transformSingle(raw, pipeline.scaler);

  const probabilities: Record<ModelKey, number> = {
    logistic_regression: pipeline.models.logistic_regression.predictOne(scaled),
    decision_tree: pipeline.models.decision_tree.predictOne(scaled),
    random_forest: pipeline.models.random_forest.predictOne(scaled),
  };

  const bestProb = probabilities[pipeline.bestModelKey];
  const ensembleProbability =
    (probabilities.logistic_regression * 0.45 +
      probabilities.random_forest * 0.4 +
      probabilities.decision_tree * 0.15);

  const score = 0.5 * bestProb + 0.5 * ensembleProbability;
  const riskTier: 'Low Risk' | 'Moderate Risk' | 'High Risk' =
    score >= 0.62 ? 'High Risk' : score >= 0.35 ? 'Moderate Risk' : 'Low Risk';

  const riskDrivers: { label: string; impact: string; severity: 'high' | 'medium' | 'positive' }[] = [];
  const recommendations: string[] = [];

  if (profile.overTime === 'Yes') {
    riskDrivers.push({
      label: 'Overtime Workload',
      impact: 'Strongest upward attrition risk factor in trained models',
      severity: 'high',
    });
    recommendations.push(
      'Audit weekly overtime allocation and redistribute sprint/shift load or add comp-time flexibility.'
    );
  } else {
    riskDrivers.push({
      label: 'Standard Work Hours',
      impact: 'Protective factor — no chronic overtime logged',
      severity: 'positive',
    });
  }

  if (profile.monthlyIncome < 4800) {
    riskDrivers.push({
      label: `Below-Median Compensation ($${profile.monthlyIncome.toLocaleString()}/mo)`,
      impact: 'Lower income brackets exhibit elevated voluntary turnover',
      severity: 'high',
    });
    recommendations.push(
      'Conduct compensation benchmarking against market P50 and review eligibility for retention adjustment.'
    );
  } else if (profile.monthlyIncome >= 8500) {
    riskDrivers.push({
      label: `Competitive Compensation ($${profile.monthlyIncome.toLocaleString()}/mo)`,
      impact: 'Reduces compensation-driven exit probability',
      severity: 'positive',
    });
  }

  if (profile.jobSatisfaction <= 2 || profile.workLifeBalance <= 2) {
    riskDrivers.push({
      label: `Low Engagement Scores (Satisfaction ${profile.jobSatisfaction}/4, WLB ${profile.workLifeBalance}/4)`,
      impact: 'Signals disengagement and burnout risk',
      severity: 'high',
    });
    recommendations.push(
      'Schedule a structured stay interview within 14 days to address role clarity, manager support, and flexibility.'
    );
  }

  if (profile.yearsAtCompany <= 2) {
    riskDrivers.push({
      label: `Early Tenure (${profile.yearsAtCompany} yrs)`,
      impact: 'Employees within first 24 months carry higher onboarding attrition hazard',
      severity: 'medium',
    });
    recommendations.push(
      'Assign a peer mentor and define a 6-month milestone progression plan.'
    );
  }

  if (profile.stockOptionLevel === 0) {
    riskDrivers.push({
      label: 'No Equity / Stock Grant (Level 0)',
      impact: 'Lower long-term financial retention anchor',
      severity: 'medium',
    });
    recommendations.push(
      'Evaluate inclusion in annual equity refresh or performance-linked retention bonus tiers.'
    );
  }

  if (profile.distanceFromHome >= 16) {
    riskDrivers.push({
      label: `Long Commute (${profile.distanceFromHome} miles)`,
      impact: 'Elevated daily commute burden correlates with turnover',
      severity: 'medium',
    });
    recommendations.push(
      'Offer hybrid or remote work scheduling 2–3 days per week to offset commute fatigue.'
    );
  }

  if (recommendations.length === 0) {
    recommendations.push(
      'Profile indicates stable retention posture — maintain quarterly career growth check-ins and recognition cadence.'
    );
  }

  return {
    probabilities,
    ensembleProbability: score,
    riskTier,
    riskDrivers,
    recommendations,
  };
}
