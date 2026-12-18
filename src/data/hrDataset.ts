import { Department, EdaSummary, EmployeeRecord } from '../types/hr';

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

function normalApprox(rng: () => number): number {
  // Box-Muller transform
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

const ROLES_BY_DEPT: Record<Department, string[]> = {
  'Research & Development': [
    'Research Scientist',
    'Software Engineer',
    'Laboratory Technician',
    'Data Analyst',
    'Engineering Manager',
  ],
  Sales: [
    'Sales Executive',
    'Account Representative',
    'Regional Sales Manager',
  ],
  'Human Resources': [
    'HR Specialist',
    'Talent Acquisition Partner',
    'People Operations Manager',
  ],
};

/**
 * Generates a realistic, deterministic 1,470-employee HR Analytics dataset
 * structured after enterprise HR attrition benchmarks (IBM HR Analytics schema).
 */
export function generateHrDataset(count = 1470, seed = 202604): EmployeeRecord[] {
  const rng = mulberry32(seed);
  const records: EmployeeRecord[] = [];

  for (let i = 0; i < count; i++) {
    const deptRoll = rng();
    const department: Department =
      deptRoll < 0.62
        ? 'Research & Development'
        : deptRoll < 0.93
        ? 'Sales'
        : 'Human Resources';

    const roles = ROLES_BY_DEPT[department];
    const jobRole = roles[Math.floor(rng() * roles.length)];

    const age = Math.round(clamp(36.5 + normalApprox(rng) * 9.2, 21, 60));
    const maxPossibleTenure = Math.max(1, age - 20);
    const rawTenure = Math.exp(1.65 + normalApprox(rng) * 0.72) - 1;
    const yearsAtCompany = Math.round(clamp(rawTenure, 0, Math.min(28, maxPossibleTenure)));

    const yearsSinceLastPromotion = Math.round(
      clamp(rng() * Math.min(11, yearsAtCompany + 0.4), 0, yearsAtCompany)
    );

    const baseIncomeByDept =
      department === 'Sales' ? 6200 : department === 'Research & Development' ? 6600 : 5600;
    const managerBoost = jobRole.includes('Manager') ? 4200 : 0;
    const tenureBoost = yearsAtCompany * 280 + (age - 22) * 95;
    const incomeNoise = normalApprox(rng) * 1450;
    const monthlyIncome = Math.round(
      clamp(baseIncomeByDept + managerBoost + tenureBoost + incomeNoise - 1800, 2150, 19400)
    );

    const overTimeProb = department === 'Sales' ? 0.33 : 0.26;
    const overTime: 'Yes' | 'No' = rng() < overTimeProb ? 'Yes' : 'No';

    const jobSatisfaction = clamp(Math.floor(1 + Math.pow(rng(), 0.85) * 4), 1, 4);
    const workLifeBalance = clamp(
      Math.round(2.75 + normalApprox(rng) * 0.72),
      1,
      4
    );
    const environmentSatisfaction = clamp(Math.floor(1 + Math.pow(rng(), 0.9) * 4), 1, 4);

    const distanceFromHome = Math.round(
      clamp(Math.pow(rng(), 1.35) * 29 + 1, 1, 29)
    );
    const numCompaniesWorked = Math.round(
      clamp(Math.pow(rng(), 1.25) * 9, 0, 9)
    );
    const trainingTimesLastYear = clamp(
      Math.round(2.7 + normalApprox(rng) * 1.25),
      0,
      6
    );
    const performanceRating = rng() < 0.84 ? 3 : 4;
    const stockOptionLevel =
      rng() < 0.42 ? 0 : rng() < 0.78 ? 1 : rng() < 0.93 ? 2 : 3;

    // Ground-truth structural log-odds model for employee attrition with realistic stochasticity
    const logit =
      -1.15 +
      (overTime === 'Yes' ? 1.58 : -0.32) +
      (department === 'Sales' ? 0.56 : department === 'Human Resources' ? 0.22 : -0.18) -
      ((monthlyIncome - 6500) / 3800) * 0.82 -
      (jobSatisfaction - 2.5) * 0.62 -
      (workLifeBalance - 2.5) * 0.46 -
      (environmentSatisfaction - 2.5) * 0.42 -
      (yearsAtCompany / 7.5) * 0.68 +
      (yearsSinceLastPromotion / 5.0) * 0.38 +
      ((distanceFromHome - 9) / 10) * 0.44 +
      ((numCompaniesWorked - 2.5) / 3.0) * 0.34 -
      stockOptionLevel * 0.54 -
      ((age - 35) / 12) * 0.38 -
      ((trainingTimesLastYear - 2.5) / 2.0) * 0.16 +
      normalApprox(rng) * 0.55;

    const prob = 1 / (1 + Math.exp(-logit));
    const attrition: 'Yes' | 'No' = rng() < prob ? 'Yes' : 'No';

    records.push({
      employeeId: `EMP-${1001 + i}`,
      age,
      department,
      jobRole,
      monthlyIncome,
      overTime,
      jobSatisfaction,
      workLifeBalance,
      environmentSatisfaction,
      yearsAtCompany,
      yearsSinceLastPromotion,
      distanceFromHome,
      numCompaniesWorked,
      trainingTimesLastYear,
      performanceRating,
      stockOptionLevel,
      attrition,
    });
  }

  return records;
}

function pearsonCorrelation(xs: number[], ys: number[]): number {
  const n = xs.length;
  if (n === 0) return 0;
  let sumX = 0;
  let sumY = 0;
  for (let i = 0; i < n; i++) {
    sumX += xs[i];
    sumY += ys[i];
  }
  const meanX = sumX / n;
  const meanY = sumY / n;
  let num = 0;
  let denX = 0;
  let denY = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - meanX;
    const dy = ys[i] - meanY;
    num += dx * dy;
    denX += dx * dx;
    denY += dy * dy;
  }
  const den = Math.sqrt(denX * denY);
  return den === 0 ? 0 : num / den;
}

export function computeEdaSummary(records: EmployeeRecord[]): EdaSummary {
  const total = records.length;
  const attritionCount = records.filter((r) => r.attrition === 'Yes').length;
  const retainedCount = total - attritionCount;
  const attritionRate = total > 0 ? attritionCount / total : 0;

  const avgAge = total > 0 ? records.reduce((s, r) => s + r.age, 0) / total : 0;
  const avgMonthlyIncome =
    total > 0 ? records.reduce((s, r) => s + r.monthlyIncome, 0) / total : 0;
  const avgYearsAtCompany =
    total > 0 ? records.reduce((s, r) => s + r.yearsAtCompany, 0) / total : 0;
  const overTimeRate =
    total > 0 ? records.filter((r) => r.overTime === 'Yes').length / total : 0;

  const departments: Department[] = ['Research & Development', 'Sales', 'Human Resources'];
  const byDepartment = departments.map((dept) => {
    const subset = records.filter((r) => r.department === dept);
    const att = subset.filter((r) => r.attrition === 'Yes').length;
    const avgInc =
      subset.length > 0
        ? subset.reduce((s, r) => s + r.monthlyIncome, 0) / subset.length
        : 0;
    return {
      department: dept,
      total: subset.length,
      attrition: att,
      rate: subset.length > 0 ? att / subset.length : 0,
      avgIncome: Math.round(avgInc),
    };
  });

  const byOverTime = (['Yes', 'No'] as const).map((status) => {
    const subset = records.filter((r) => r.overTime === status);
    const att = subset.filter((r) => r.attrition === 'Yes').length;
    return {
      status: status === 'Yes' ? 'OverTime: Yes' : 'OverTime: No',
      total: subset.length,
      attrition: att,
      rate: subset.length > 0 ? att / subset.length : 0,
    };
  });

  const satisfactionLabels = ['1 - Low', '2 - Medium', '3 - High', '4 - Very High'];
  const bySatisfaction = [1, 2, 3, 4].map((score, idx) => {
    const subset = records.filter((r) => r.jobSatisfaction === score);
    const att = subset.filter((r) => r.attrition === 'Yes').length;
    return {
      level: satisfactionLabels[idx],
      score,
      total: subset.length,
      attrition: att,
      rate: subset.length > 0 ? att / subset.length : 0,
    };
  });

  const incomeBrackets = [
    { label: '< $4,000', min: 0, max: 3999 },
    { label: '$4k – $6.5k', min: 4000, max: 6499 },
    { label: '$6.5k – $10k', min: 6500, max: 9999 },
    { label: '$10k+', min: 10000, max: Infinity },
  ];
  const byIncomeBracket = incomeBrackets.map((b) => {
    const subset = records.filter(
      (r) => r.monthlyIncome >= b.min && r.monthlyIncome <= b.max
    );
    const att = subset.filter((r) => r.attrition === 'Yes').length;
    return {
      bracket: b.label,
      total: subset.length,
      attrition: att,
      rate: subset.length > 0 ? att / subset.length : 0,
    };
  });

  const tenureBrackets = [
    { label: '0 – 2 yrs', min: 0, max: 2 },
    { label: '3 – 5 yrs', min: 3, max: 5 },
    { label: '6 – 10 yrs', min: 6, max: 10 },
    { label: '11+ yrs', min: 11, max: Infinity },
  ];
  const byTenureBracket = tenureBrackets.map((b) => {
    const subset = records.filter(
      (r) => r.yearsAtCompany >= b.min && r.yearsAtCompany <= b.max
    );
    const att = subset.filter((r) => r.attrition === 'Yes').length;
    return {
      bracket: b.label,
      total: subset.length,
      attrition: att,
      rate: subset.length > 0 ? att / subset.length : 0,
    };
  });

  const y = records.map((r) => (r.attrition === 'Yes' ? 1 : 0));
  const correlationPairs: { feature: string; extractor: (r: EmployeeRecord) => number }[] = [
    { feature: 'OverTime (Yes=1)', extractor: (r) => (r.overTime === 'Yes' ? 1 : 0) },
    { feature: 'MonthlyIncome', extractor: (r) => r.monthlyIncome },
    { feature: 'YearsAtCompany', extractor: (r) => r.yearsAtCompany },
    { feature: 'JobSatisfaction', extractor: (r) => r.jobSatisfaction },
    { feature: 'StockOptionLevel', extractor: (r) => r.stockOptionLevel },
    { feature: 'Age', extractor: (r) => r.age },
    { feature: 'WorkLifeBalance', extractor: (r) => r.workLifeBalance },
    { feature: 'EnvironmentSatisfaction', extractor: (r) => r.environmentSatisfaction },
    { feature: 'DistanceFromHome', extractor: (r) => r.distanceFromHome },
    { feature: 'NumCompaniesWorked', extractor: (r) => r.numCompaniesWorked },
    { feature: 'YearsSinceLastPromotion', extractor: (r) => r.yearsSinceLastPromotion },
    { feature: 'Dept: Sales', extractor: (r) => (r.department === 'Sales' ? 1 : 0) },
  ];

  const featureCorrelations = correlationPairs
    .map((p) => ({
      feature: p.feature,
      correlationWithAttrition: pearsonCorrelation(records.map(p.extractor), y),
    }))
    .sort((a, b) => Math.abs(b.correlationWithAttrition) - Math.abs(a.correlationWithAttrition));

  return {
    totalEmployees: total,
    attritionCount,
    retainedCount,
    attritionRate,
    avgAge,
    avgMonthlyIncome,
    avgYearsAtCompany,
    overTimeRate,
    byDepartment,
    byOverTime,
    bySatisfaction,
    byIncomeBracket,
    byTenureBracket,
    featureCorrelations,
  };
}

export function exportDatasetToCsv(records: EmployeeRecord[]): string {
  const headers = [
    'EmployeeID',
    'Age',
    'Department',
    'JobRole',
    'MonthlyIncome',
    'OverTime',
    'JobSatisfaction',
    'WorkLifeBalance',
    'EnvironmentSatisfaction',
    'YearsAtCompany',
    'YearsSinceLastPromotion',
    'DistanceFromHome',
    'NumCompaniesWorked',
    'TrainingTimesLastYear',
    'PerformanceRating',
    'StockOptionLevel',
    'Attrition',
  ];

  const rows = records.map((r) =>
    [
      r.employeeId,
      r.age,
      `"${r.department}"`,
      `"${r.jobRole}"`,
      r.monthlyIncome,
      r.overTime,
      r.jobSatisfaction,
      r.workLifeBalance,
      r.environmentSatisfaction,
      r.yearsAtCompany,
      r.yearsSinceLastPromotion,
      r.distanceFromHome,
      r.numCompaniesWorked,
      r.trainingTimesLastYear,
      r.performanceRating,
      r.stockOptionLevel,
      r.attrition,
    ].join(',')
  );

  return [headers.join(','), ...rows].join('\n');
}

export function parseHrCsv(csvText: string): { records: EmployeeRecord[]; error?: string } {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);
  if (lines.length < 30) {
    return { records: [], error: 'CSV must contain a header row and at least 30 employee records.' };
  }

  const splitCsvLine = (line: string): string[] => {
    const out: string[] = [];
    let current = '';
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        inQuotes = !inQuotes;
      } else if (ch === ',' && !inQuotes) {
        out.push(current.trim());
        current = '';
      } else {
        current += ch;
      }
    }
    out.push(current.trim());
    return out;
  };

  const rawHeaders = splitCsvLine(lines[0]).map((h) => h.toLowerCase().replace(/[^a-z0-9]/g, ''));
  const findCol = (aliases: string[]): number =>
    rawHeaders.findIndex((h) => aliases.includes(h));

  const idxAttr = findCol(['attrition', 'left', 'turnover', 'churn']);
  if (idxAttr === -1) {
    return {
      records: [],
      error: 'Could not locate target column "Attrition" (or "Left"/"Turnover") in uploaded CSV.',
    };
  }

  const idxId = findCol(['employeeid', 'employeenumber', 'id']);
  const idxAge = findCol(['age']);
  const idxDept = findCol(['department', 'dept']);
  const idxRole = findCol(['jobrole', 'role', 'title']);
  const idxIncome = findCol(['monthlyincome', 'salary', 'income']);
  const idxOt = findCol(['overtime']);
  const idxJs = findCol(['jobsatisfaction', 'satisfaction']);
  const idxWlb = findCol(['worklifebalance']);
  const idxEnv = findCol(['environmentsatisfaction']);
  const idxYac = findCol(['yearsatcompany', 'tenure']);
  const idxPromo = findCol(['yearssincelastpromotion']);
  const idxDist = findCol(['distancefromhome', 'distance']);
  const idxComp = findCol(['numcompaniesworked']);
  const idxTrain = findCol(['trainingtimeslastyear']);
  const idxPerf = findCol(['performancerating']);
  const idxStock = findCol(['stockoptionlevel']);

  const numOr = (cols: string[], idx: number, fallback: number): number => {
    if (idx === -1 || cols[idx] === undefined || cols[idx] === '') return fallback;
    const n = Number(cols[idx]);
    return Number.isFinite(n) ? n : fallback;
  };

  const normalizeDept = (raw?: string): Department => {
    const s = (raw || '').toLowerCase();
    if (s.includes('sales')) return 'Sales';
    if (s.includes('human') || s.includes('hr')) return 'Human Resources';
    return 'Research & Development';
  };

  const normalizeYesNo = (raw?: string): 'Yes' | 'No' => {
    const s = (raw || '').toLowerCase().trim();
    return s === 'yes' || s === '1' || s === 'true' ? 'Yes' : 'No';
  };

  const parsed: EmployeeRecord[] = [];
  for (let i = 1; i < lines.length; i++) {
    const cols = splitCsvLine(lines[i]);
    if (cols.length < 2) continue;
    parsed.push({
      employeeId: idxId !== -1 && cols[idxId] ? cols[idxId] : `ROW-${1000 + i}`,
      age: Math.round(clamp(numOr(cols, idxAge, 34), 18, 70)),
      department: normalizeDept(idxDept !== -1 ? cols[idxDept] : undefined),
      jobRole: idxRole !== -1 && cols[idxRole] ? cols[idxRole] : 'Analyst',
      monthlyIncome: Math.round(clamp(numOr(cols, idxIncome, 6000), 1000, 50000)),
      overTime: normalizeYesNo(idxOt !== -1 ? cols[idxOt] : 'No'),
      jobSatisfaction: Math.round(clamp(numOr(cols, idxJs, 3), 1, 4)),
      workLifeBalance: Math.round(clamp(numOr(cols, idxWlb, 3), 1, 4)),
      environmentSatisfaction: Math.round(clamp(numOr(cols, idxEnv, 3), 1, 4)),
      yearsAtCompany: Math.round(clamp(numOr(cols, idxYac, 4), 0, 40)),
      yearsSinceLastPromotion: Math.round(clamp(numOr(cols, idxPromo, 1), 0, 20)),
      distanceFromHome: Math.round(clamp(numOr(cols, idxDist, 8), 1, 50)),
      numCompaniesWorked: Math.round(clamp(numOr(cols, idxComp, 2), 0, 15)),
      trainingTimesLastYear: Math.round(clamp(numOr(cols, idxTrain, 2), 0, 10)),
      performanceRating: Math.round(clamp(numOr(cols, idxPerf, 3), 1, 4)),
      stockOptionLevel: Math.round(clamp(numOr(cols, idxStock, 1), 0, 3)),
      attrition: normalizeYesNo(cols[idxAttr]),
    });
  }

  const posCount = parsed.filter((r) => r.attrition === 'Yes').length;
  if (posCount < 5 || posCount > parsed.length - 5) {
    return {
      records: [],
      error: 'Uploaded dataset must contain both Attrition="Yes" and Attrition="No" classes (at least 5 each).',
    };
  }

  return { records: parsed };
}
