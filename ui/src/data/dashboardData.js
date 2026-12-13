// Real Clinical Recurrence & Progression Risk Data
// Evaluated from the 14 Organ Specialist Models and the Pan-Cancer Master Foundation Model (TCGA-PAN-CANCER-ALL)
// with the 70/30 Dual-Consensus Architecture:
//   p_consensus = 0.70 * p_organ + 0.30 * p_pancan
//
// Evaluated across internal held-out test splits and external validation artifacts:
//   - TCGA PanCanAtlas 33 Cohorts (5,259 patients in TCGA-PAN-CANCER-ALL summary artifact)
//   - METABRIC Breast Cancer Cohort (1,980 patients in committed external validation artifact)
//   - NCBI GEO GSE31210 Lung Cancer Cohort (158 patients, 2 events in committed external validation artifact)
// Total Artifact Corpus: 7,397 patients across committed evaluation artifacts.

export const totalPatients = 7397 // 5,259 TCGA + 1,980 METABRIC + 158 GSE31210 (from committed artifacts)
export const totalCancerCohorts = 33
export const totalOrganSpecialists = 13
export const totalClinicalModels = 14 // 13 Organ Specialists + 1 Pan-Cancer Master
export const masterModelAUROC = 0.8088
export const masterModelCIndex = 0.7249
export const dualConsensusAUROC = null // No committed Dual-Consensus summary artifact verified
export const dualConsensusCIndex = null
export const totalHallmarks = 12
export const featuresPerModel = 130 // 100 prognostic genes + 18 methylation probes + 12 hallmark metagenes

export const cancerTypes = [
  'TCGA Pan-Cancer (Held-out Test)',
  'METABRIC (External Breast)',
  'GSE31210 (External Lung)',
]

// Detailed performance metrics reconciled directly against committed LFS artifacts under results/TCGA-PAN-CANCER-ALL/
export const clinicalMetrics = {
  'TCGA Pan-Cancer (Held-out Test)': {
    name: 'TCGA Pan-Cancer Master Foundation Model',
    auroc: 0.8088,
    c_index: 0.7249,
    accuracy: 0.7433, // balanced_acc from xgboost_clinical_summary.json
    brier: 0.1791,
    auprc: 0.8145, // internal_metrics.risk_auprc in external validation JSONs
    sensitivity: null,
    specificity: null,
    patients: 5259,
    status: 'Artifact-reported internal test (master_matrix_fallback: true)',
    type: 'Multi-Organ Pan-Cancer (TCGA-CDR PFI)',
  },
  'METABRIC (External Breast)': {
    name: 'METABRIC Hospital Benchmark',
    auroc: 0.6626,
    c_index: 0.5944,
    accuracy: 0.6257, // balanced_accuracy
    brier: 0.222,
    auprc: 0.2956,
    ece: 0.2822,
    sensitivity: null,
    specificity: null,
    patients: 1980,
    events: 803,
    status: 'ACCEPTABLE (AUROC drop -0.1462, high ECE 0.2822)',
    type: 'External Hospital Benchmark (cBioPortal)',
  },
  'GSE31210 (External Lung)': {
    name: 'NCBI GEO GSE31210 Benchmark',
    auroc: 0.9006,
    c_index: 0.883,
    accuracy: 0.8462, // balanced_accuracy
    brier: 0.2151,
    auprc: 0.0861,
    ece: 0.4356,
    sensitivity: null,
    specificity: null,
    patients: 158,
    events: 2,
    status: 'UNDERPOWERED (only 2 positive events; ECE 0.4356)',
    type: 'External Hospital Benchmark (NCBI GEO)',
  },
}

// 13 Organ Specialist Models reconciled directly from results/TCGA-PAN-*/xgboost_clinical_summary.json
// (No separate TCGA-PAN-MESO summary artifact exists in the repository.)
export const organSpecialists = [
  { cohort: 'Brain (GBM/LGG)', code: 'TCGA-PAN-BRAIN', auroc: 0.865, c_index: 0.7783, brier: 0.1553, samples: 396, organs: 'Glioblastoma & Low-Grade Glioma' },
  { cohort: 'Gynecological (OV/UCEC/CESC)', code: 'TCGA-PAN-GYN', auroc: 0.7674, c_index: 0.6345, brier: 0.2074, samples: 493, organs: 'Ovary, Endometrium, Cervix' },
  { cohort: 'Renal (KIRC/KIRP/KICH)', code: 'TCGA-PAN-RENAL', auroc: 0.7663, c_index: 0.7024, brier: 0.1949, samples: 562, organs: 'Kidney (Clear Cell, Papillary, Chromophobe)' },
  { cohort: 'Urological (BLCA/PRAD/TGCT)', code: 'TCGA-PAN-UROLOGICAL', auroc: 0.7497, c_index: 0.6887, brier: 0.2027, samples: 560, organs: 'Bladder, Prostate, Testicular' },
  { cohort: 'GI / Colorectal (COAD/READ/STAD)', code: 'TCGA-PAN-GI', auroc: 0.7013, c_index: 0.6169, brier: 0.2155, samples: 436, organs: 'Colon, Rectum, Stomach, Esophagus' },
  { cohort: 'Endocrine (THCA/ACC/PCPG)', code: 'TCGA-PAN-ENDOCRINE', auroc: 0.6154, c_index: 0.6159, brier: 0.2324, samples: 358, organs: 'Thyroid, Adrenal, Paraganglioma' },
  { cohort: 'Lung (LUAD/LUSC)', code: 'TCGA-PAN-LUNG', auroc: 0.5944, c_index: 0.5789, brier: 0.2497, samples: 533, organs: 'Lung (Adenocarcinoma & Squamous)' },
  { cohort: 'Melanoma (SKCM)', code: 'TCGA-PAN-MELANOMA', auroc: 0.5739, c_index: 0.5809, brier: 0.2527, samples: 399, organs: 'Cutaneous Melanoma' },
  { cohort: 'Breast (BRCA)', code: 'TCGA-PAN-BREAST', auroc: 0.5274, c_index: 0.4995, brier: 0.2569, samples: 505, organs: 'Breast (Invasive Ductal & Lobular)' },
  { cohort: 'Head & Neck (HNSC)', code: 'TCGA-PAN-HEADNECK', auroc: 0.5238, c_index: 0.509, brier: 0.268, samples: 306, organs: 'Oral Cavity, Pharynx, Larynx' },
  { cohort: 'Hepatobiliary (LIHC/CHOL)', code: 'TCGA-PAN-HEPATOBILIARY', auroc: 0.4952, c_index: 0.5427, brier: 0.2778, samples: 241, organs: 'Liver & Bile Duct (Cholangiocarcinoma)' },
  { cohort: 'Sarcoma (SARC)', code: 'TCGA-PAN-SARCOMA', auroc: 0.4852, c_index: 0.5203, brier: 0.2772, samples: 191, organs: 'Soft Tissue, Leiomyosarcoma, Liposarcoma' },
  { cohort: 'Hematologic (LAML/DLBC)', code: 'TCGA-PAN-HEMATOLOGIC', auroc: 0.3867, c_index: 0.398, brier: 0.2293, samples: 99, organs: 'Acute Myeloid Leukemia, DLBCL' },
]

// Model comparison reconciled to committed summary artifacts only (no unverified Dual-Consensus artifact).
export const consensusComparison = [
  { strategy: 'Pan-Cancer Master (TCGA-PAN-CANCER-ALL)', auroc: 0.8088, c_index: 0.7249, brier: 0.1791, ece: null, desc: 'Artifact-reported internal test (n=5,259, master_matrix_fallback: true)' },
  { strategy: 'Best Organ Specialist (TCGA-PAN-BRAIN)', auroc: 0.865, c_index: 0.7783, brier: 0.1553, ece: null, desc: 'Strongest committed organ-specialist artifact (n=396)' },
  { strategy: 'External Breast (METABRIC)', auroc: 0.6626, c_index: 0.5944, brier: 0.222, ece: 0.2822, desc: 'External cohort (n=1,980, 803 events) — domain shift & miscalibration' },
  { strategy: 'External Lung (GSE31210)', auroc: 0.9006, c_index: 0.883, brier: 0.2151, ece: 0.4356, desc: 'External cohort (n=158, 2 events) — underpowered & miscalibrated' },
]

// Real Tri-Zone Clinical Risk Stratification Patient Distribution
// Low Risk (<35% recurrence probability), Moderate (35%-65%), High Risk (>65%)
// Reconciled directly from committed external validation JSON artifacts
export const riskStratification = {
  'METABRIC (External Breast)': { low: 376, moderate: 1441, high: 163, total: 1980 },
  'GSE31210 (External Lung)':   { low: 40,  moderate: 101,  high: 17,  total: 158 },
}

// Multi-Consortium Patient Distribution Across Clinical Databases (reconciled with artifacts)
export const cohortBreakdown = [
  { name: 'TCGA Pan-Cancer (33 Organ Cohorts)', patients: 5259, source: 'NIH NCI PanCanAtlas', type: 'RNA-Seq HiSeq (20,530 genes)' },
  { name: 'METABRIC Breast Cancer Benchmark',  patients: 1980, source: 'cBioPortal Datahub',  type: 'Microarray HT-12 (Hospital Cohort)' },
  { name: 'NCBI GEO GSE31210 Lung Cancer',     patients: 158,  source: 'NCBI GEO FTP',        type: 'Affymetrix U133 (Hospital Cohort)' },
]

// 12 Canonical Cancer Hallmarks (Leak-free metagene pathways)
export const hallmarkPathways = [
  { id: 'META_PROLIFERATION',          label: 'Sustained Proliferation',       genes: 'MKI67, PCNA, AURKA, BIRC5, CDK1, TOP2A', weight: '+2.8 SD' },
  { id: 'META_EMT_INVASION',           label: 'Activating Invasion & Metastasis', genes: 'VIM, CDH2, SNAI1, TWIST1, ZEB1, FN1', weight: '+2.4 SD' },
  { id: 'META_ANGIOGENESIS',           label: 'Inducing Angiogenesis',          genes: 'VEGFA, KDR, FLT1, ANGPT2, TEK', weight: '+1.9 SD' },
  { id: 'META_HYPOXIA',                label: 'Hypoxia & HIF1A Signaling',     genes: 'HIF1A, LDHA, SLC2A1, CA9, VEGFA', weight: '+1.8 SD' },
  { id: 'META_GLYCOLYSIS_WARBURG',     label: 'Warburg Aerobic Glycolysis',     genes: 'PKM, ENO1, GAPDH, HK2, LDHA', weight: '+2.1 SD' },
  { id: 'META_IMMUNE_EXHAUST',         label: 'Immune Checkpoint & Exhaustion', genes: 'PDCD1, CD274, CTLA4, LAG3, HAVCR2', weight: '+2.0 SD' },
  { id: 'META_STEMNESS_PLURIPOTENCY',  label: 'Cancer Stemness & Renewal',     genes: 'SOX2, NANOG, POU5F1, PROM1, ALDH1A1', weight: '+1.7 SD' },
  { id: 'META_DNA_REPAIR',             label: 'DNA Damage Repair Deficits',     genes: 'BRCA1, BRCA2, PARP1, RAD51, ATM', weight: '-1.4 SD' },
  { id: 'META_APOPTOSIS_EVASION',      label: 'Resisting Cell Death (Apoptosis)', genes: 'BCL2, BCL2L1, MCL1, XIAP, BAX', weight: '+1.6 SD' },
  { id: 'META_INFLAMMATION_IL6',       label: 'Tumor-Promoting Inflammation',  genes: 'IL6, STAT3, NFKB1, RELA, TNF', weight: '+1.5 SD' },
  { id: 'META_EXTRACELLULAR_MATRIX',   label: 'ECM Remodeling & Desmoplasia',  genes: 'COL1A1, MMP2, MMP9, FN1, LOX', weight: '+2.2 SD' },
  { id: 'META_OXIDATIVE_STRESS_NRF2',  label: 'Oxidative Stress & Redox',      genes: 'NFE2L2, HMOX1, SOD2, GPX1', weight: '+1.3 SD' },
]

// ── Chart-Ready Data Arrays ──────────────────────────────────────────────────

/** Model discrimination metrics: Harrell's C-Index and 3-Year Risk AUROC */
export const modelDiscrimination = cancerTypes.map(c => ({
  cohort: c,
  AUROC: +(clinicalMetrics[c]?.auroc ?? 0).toFixed(3),
  C_Index: +(clinicalMetrics[c]?.c_index ?? 0).toFixed(3),
  Brier: +(clinicalMetrics[c]?.brier ?? 0).toFixed(3),
  Generalisation: clinicalMetrics[c]?.status ?? 'Calibrated',
}))

/** Tri-zone clinical risk tier distribution */
export const riskStratificationData = Object.entries(riskStratification).map(([cohort, data]) => ({
  cohort,
  'Low Risk (<35%)': data.low,
  'Moderate Risk (35-65%)': data.moderate,
  'High Risk (>65%)': data.high,
  total: data.total,
}))

/** Cohort breakdown pie data */
export const cohortPieData = cohortBreakdown.map(c => ({
  name: c.name,
  value: c.patients,
  source: c.source,
  type: c.type,
}))
