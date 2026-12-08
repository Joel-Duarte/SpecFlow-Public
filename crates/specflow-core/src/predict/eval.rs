use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::time::Instant;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::canonicalize::canonicalize_tool_args;
use crate::clock::MonoTime;
use crate::config::PredictionConfig;
use crate::predict::l0::{build_generic_args_with_text, is_l0_known_tool, predict_l0};
use crate::predict::l1::{MicroPredictor, NO_TOOL_CLASS};
use crate::predict::retriever::SchemaRetriever;
use crate::predict::slots::{extract_slots, normalize_for_match, tokenize_words};
use crate::predict::trainer::{
    CalibrationMetrics, TrainConfig, TrainingUtterance, train_l1_model_on_splits,
};
use crate::traits::{PredictionInput, Predictor};
use crate::types::{
    AuthContext, Candidate, CanonicalArgs, PolicyEpoch, PrincipalId, SchemaVersion, SessionId,
    TenantId, ToolId, ToolSchema, ToolSpec, TranscriptDelta, TurnRef, UpstreamId,
};

pub const DEFAULT_REFERENCE_WALL_TS: i64 = 1_764_842_400;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalSplit {
    Train,
    Val,
    HeldOutTest,
    UnseenTools,
}

impl EvalSplit {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Val => "val",
            Self::HeldOutTest => "held_out_test",
            Self::UnseenTools => "unseen_tools",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PredictorKind {
    Bm25RetrieverOnly,
    L0RulesOnly,
    MicroPredictor,
    Oracle,
}

impl PredictorKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bm25RetrieverOnly => "bm25_retriever_only",
            Self::L0RulesOnly => "l0_rules_only",
            Self::MicroPredictor => "micro_predictor",
            Self::Oracle => "oracle",
        }
    }
}

fn default_args_ready_ratio() -> f32 {
    0.75
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalExample {
    pub id: String,
    pub split: EvalSplit,
    pub template_id: String,
    pub family_id: String,
    pub language: String,
    pub text: String,
    pub expected_tool: Option<String>,
    pub expected_args: Value,
    #[serde(default)]
    pub has_correction: bool,
    #[serde(default)]
    pub is_negated: bool,
    #[serde(default = "default_args_ready_ratio")]
    pub args_ready_at_ratio: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalDataset {
    pub catalog: Vec<ToolSpec>,
    pub seen_tools: Vec<String>,
    pub unseen_tools: Vec<String>,
    pub examples: Vec<EvalExample>,
}

impl EvalDataset {
    pub fn from_json_str(raw: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(raw)
    }

    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalConfig {
    pub train_config: TrainConfig,
    pub speculation_threshold: f32,
    pub prefix_fractions: Vec<f32>,
    pub reference_wall_timestamp: i64,
}

impl Default for EvalConfig {
    fn default() -> Self {
        Self {
            train_config: TrainConfig::default(),
            speculation_threshold: 0.45,
            prefix_fractions: vec![0.25, 0.50, 0.75, 1.0],
            reference_wall_timestamp: DEFAULT_REFERENCE_WALL_TS,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitCounts {
    pub train: usize,
    pub val: usize,
    pub held_out_test: usize,
    pub unseen_tools: usize,
    pub seen_tool_count: usize,
    pub unseen_tool_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrefixMetrics {
    pub prefix_fraction: f32,
    pub total_examples: usize,
    pub tool_examples: usize,
    pub no_tool_examples: usize,
    pub tool_precision: Option<f64>,
    pub tool_recall: Option<f64>,
    pub tool_f1: Option<f64>,
    pub full_arg_accuracy: Option<f64>,
    pub arg_readiness_rate: Option<f64>,
    pub ece: f64,
    pub brier_score: f64,
    pub no_tool_false_positive_rate: Option<f64>,
    pub inference_latency_ms: LatencyMetrics,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LatencyMetrics {
    pub count: usize,
    pub p50_ms: Option<f64>,
    pub p95_ms: Option<f64>,
    pub p99_ms: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictorSplitResult {
    pub predictor: PredictorKind,
    pub split: EvalSplit,
    pub utterance_count: usize,
    pub tool_utterance_count: usize,
    pub no_tool_utterance_count: usize,
    pub final_tool_precision: Option<f64>,
    pub final_tool_recall: Option<f64>,
    pub final_tool_f1: Option<f64>,
    pub final_full_arg_accuracy: Option<f64>,
    pub arg_readiness_rate: Option<f64>,
    pub ece: f64,
    pub brier_score: f64,
    pub speculative_coverage: Option<f64>,
    pub end_to_end_coverage: Option<f64>,
    pub mean_lead_time_fraction: Option<f64>,
    pub wasted_calls: usize,
    pub total_speculative_dispatches: usize,
    pub corrected_or_cancelled: usize,
    pub no_tool_false_positive_rate: Option<f64>,
    pub inference_latency_ms: LatencyMetrics,
    pub by_prefix: Vec<PrefixMetrics>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictorEvalReport {
    pub seed: u64,
    pub speculation_threshold: f32,
    pub prefix_fractions: Vec<f32>,
    pub split_counts: SplitCounts,
    pub leakage_verified: bool,
    pub l1_train_metrics: CalibrationMetrics,
    pub results: Vec<PredictorSplitResult>,
}

impl PredictorEvalReport {
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "# Predictor Generalization Evaluation Report");
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "- Seed: `{}` | Speculation threshold: `{:.2}` | Leakage check: `{}`",
            self.seed,
            self.speculation_threshold,
            if self.leakage_verified {
                "PASS"
            } else {
                "FAIL"
            }
        );
        let _ = writeln!(
            out,
            "- Splits: `train={}`, `val={}`, `held_out_test={}`, `unseen_tools={}` (`seen_tools={}`, `unseen_tools={}`)",
            self.split_counts.train,
            self.split_counts.val,
            self.split_counts.held_out_test,
            self.split_counts.unseen_tools,
            self.split_counts.seen_tool_count,
            self.split_counts.unseen_tool_count
        );
        let _ = writeln!(
            out,
            "- L1 calibration (`val` split): top1={:.3}, top2={:.3}, Brier={:.3}, ECE={:.3}, T={:.2} (NLL {:.3} -> {:.3})",
            self.l1_train_metrics.top1_accuracy,
            self.l1_train_metrics.top2_recall,
            self.l1_train_metrics.brier_score,
            self.l1_train_metrics.ece,
            self.l1_train_metrics.temperature,
            self.l1_train_metrics.nll_before_cal,
            self.l1_train_metrics.nll_after_cal
        );
        let _ = writeln!(out);

        for split in [EvalSplit::HeldOutTest, EvalSplit::UnseenTools] {
            let _ = writeln!(out, "## Split: `{}`", split.as_str());
            let _ = writeln!(out);
            let _ = writeln!(
                out,
                "| Predictor | Tool P | Tool R | Full Arg Acc | Arg Ready | Spec Cov | Lead Time | Wasted | Corr/Canc | No-Tool FP | Infer p50/p95/p99 (ms) | ECE | Brier |"
            );
            let _ = writeln!(
                out,
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
            );
            for res in self.results.iter().filter(|r| r.split == split) {
                let _ = writeln!(
                    out,
                    "| `{}` | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {:.3} | {:.3} |",
                    res.predictor.as_str(),
                    fmt_opt_pct(res.final_tool_precision),
                    fmt_opt_pct(res.final_tool_recall),
                    fmt_opt_pct(res.final_full_arg_accuracy),
                    fmt_opt_pct(res.arg_readiness_rate),
                    fmt_opt_pct(res.speculative_coverage),
                    fmt_opt_pct(res.mean_lead_time_fraction),
                    res.wasted_calls,
                    res.corrected_or_cancelled,
                    fmt_opt_pct(res.no_tool_false_positive_rate),
                    fmt_latency(&res.inference_latency_ms),
                    res.ece,
                    res.brier_score,
                );
            }
            let _ = writeln!(out);

            let _ = writeln!(out, "### Prefix Progression (`{}`)", split.as_str());
            let _ = writeln!(out);
            let _ = writeln!(
                out,
                "| Predictor | Prefix | Tool P | Tool R | Full Arg Acc | Arg Ready | No-Tool FP | Infer p50/p95/p99 (ms) | ECE | Brier |"
            );
            let _ = writeln!(out, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
            for res in self.results.iter().filter(|r| r.split == split) {
                for pm in &res.by_prefix {
                    let _ = writeln!(
                        out,
                        "| `{}` | {:.0}% | {} | {} | {} | {} | {} | {} | {:.3} | {:.3} |",
                        res.predictor.as_str(),
                        pm.prefix_fraction * 100.0,
                        fmt_opt_pct(pm.tool_precision),
                        fmt_opt_pct(pm.tool_recall),
                        fmt_opt_pct(pm.full_arg_accuracy),
                        fmt_opt_pct(pm.arg_readiness_rate),
                        fmt_opt_pct(pm.no_tool_false_positive_rate),
                        fmt_latency(&pm.inference_latency_ms),
                        pm.ece,
                        pm.brier_score,
                    );
                }
            }
            let _ = writeln!(out);
        }

        out
    }
}

fn fmt_opt_pct(val: Option<f64>) -> String {
    match val {
        Some(v) => format!("{:.1}%", v * 100.0),
        None => "N/A".to_owned(),
    }
}

fn fmt_latency(metrics: &LatencyMetrics) -> String {
    match (metrics.p50_ms, metrics.p95_ms, metrics.p99_ms) {
        (Some(p50), Some(p95), Some(p99)) => format!("{p50:.3}/{p95:.3}/{p99:.3}"),
        _ => "N/A".to_owned(),
    }
}

fn summarize_latencies(mut samples: Vec<f64>) -> LatencyMetrics {
    if samples.is_empty() {
        return LatencyMetrics::default();
    }
    samples.sort_by(f64::total_cmp);
    let percentile = |p: f64| {
        let index = (samples.len() - 1) as f64 * p;
        let lower = index.floor() as usize;
        let upper = index.ceil() as usize;
        let weight = index - lower as f64;
        samples[lower] * (1.0 - weight) + samples[upper] * weight
    };
    LatencyMetrics {
        count: samples.len(),
        p50_ms: Some(percentile(0.50)),
        p95_ms: Some(percentile(0.95)),
        p99_ms: Some(percentile(0.99)),
    }
}

pub fn verify_zero_leakage(dataset: &EvalDataset) -> Result<(), String> {
    if dataset.unseen_tools.len() < 2 {
        return Err(format!(
            "unseen_tools must contain at least 2 tools, found {}",
            dataset.unseen_tools.len()
        ));
    }

    let unseen_set: HashSet<&str> = dataset.unseen_tools.iter().map(String::as_str).collect();
    for spec in &dataset.catalog {
        if unseen_set.contains(spec.id.as_str()) && is_l0_known_tool(spec) {
            return Err(format!(
                "unseen tool '{}' is hardcoded in L0 rules",
                spec.id.as_str()
            ));
        }
    }

    let mut by_split: BTreeMap<EvalSplit, Vec<&EvalExample>> = BTreeMap::new();
    for ex in &dataset.examples {
        by_split.entry(ex.split).or_default().push(ex);
    }

    for required_split in [
        EvalSplit::Train,
        EvalSplit::Val,
        EvalSplit::HeldOutTest,
        EvalSplit::UnseenTools,
    ] {
        if by_split.get(&required_split).is_none_or(|v| v.is_empty()) {
            return Err(format!(
                "split '{}' must be non-empty",
                required_split.as_str()
            ));
        }
    }

    let mut seen_templates: HashMap<&str, EvalSplit> = HashMap::new();
    let mut seen_families: HashMap<&str, EvalSplit> = HashMap::new();
    let mut seen_texts: HashMap<String, EvalSplit> = HashMap::new();

    for ex in &dataset.examples {
        if let Some(&prev_split) = seen_templates.get(ex.template_id.as_str()) {
            if prev_split != ex.split {
                return Err(format!(
                    "template_id '{}' leaks across {} and {}",
                    ex.template_id,
                    prev_split.as_str(),
                    ex.split.as_str()
                ));
            }
        } else {
            seen_templates.insert(ex.template_id.as_str(), ex.split);
        }

        if let Some(&prev_split) = seen_families.get(ex.family_id.as_str()) {
            if prev_split != ex.split {
                return Err(format!(
                    "family_id '{}' leaks across {} and {}",
                    ex.family_id,
                    prev_split.as_str(),
                    ex.split.as_str()
                ));
            }
        } else {
            seen_families.insert(ex.family_id.as_str(), ex.split);
        }

        let norm = normalize_for_match(&ex.text);
        if let Some(&prev_split) = seen_texts.get(&norm) {
            if prev_split != ex.split {
                return Err(format!(
                    "normalized utterance '{}' leaks across {} and {}",
                    norm,
                    prev_split.as_str(),
                    ex.split.as_str()
                ));
            }
        } else {
            seen_texts.insert(norm, ex.split);
        }

        match ex.split {
            EvalSplit::Train | EvalSplit::Val | EvalSplit::HeldOutTest => {
                if let Some(tool) = ex.expected_tool.as_deref()
                    && unseen_set.contains(tool)
                {
                    return Err(format!(
                        "unseen tool '{}' leaked into {} split (example '{}')",
                        tool,
                        ex.split.as_str(),
                        ex.id
                    ));
                }
            }
            EvalSplit::UnseenTools => {
                if let Some(tool) = ex.expected_tool.as_deref()
                    && !unseen_set.contains(tool)
                {
                    return Err(format!(
                        "seen tool '{}' placed in unseen_tools split (example '{}')",
                        tool, ex.id
                    ));
                }
            }
        }
    }

    let train_val: Vec<(&EvalExample, HashSet<String>)> = dataset
        .examples
        .iter()
        .filter(|e| matches!(e.split, EvalSplit::Train | EvalSplit::Val))
        .map(|e| (e, word_trigrams(&e.text)))
        .collect();

    for ex in dataset
        .examples
        .iter()
        .filter(|e| matches!(e.split, EvalSplit::HeldOutTest | EvalSplit::UnseenTools))
    {
        let eval_grams = word_trigrams(&ex.text);
        if eval_grams.len() < 2 {
            continue;
        }
        for (tv_ex, tv_grams) in &train_val {
            if tv_grams.len() < 2 {
                continue;
            }
            let jaccard = jaccard_similarity(&eval_grams, tv_grams);
            if jaccard >= 0.65 {
                return Err(format!(
                    "near-duplicate paraphrase leakage (trigram jaccard={jaccard:.2}) between '{}' ({}) and '{}' ({})",
                    ex.id,
                    ex.split.as_str(),
                    tv_ex.id,
                    tv_ex.split.as_str()
                ));
            }
        }
    }

    Ok(())
}

fn word_trigrams(text: &str) -> HashSet<String> {
    let norm = normalize_for_match(text);
    let words = tokenize_words(&norm);
    words
        .windows(3)
        .map(|w| format!("{} {} {}", w[0], w[1], w[2]))
        .collect()
}

fn jaccard_similarity(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    let intersection = a.intersection(b).count();
    let union = a.union(b).count();
    if union == 0 {
        0.0
    } else {
        intersection as f64 / union as f64
    }
}

pub fn evaluate_default_benchmark(config: &EvalConfig) -> Result<PredictorEvalReport, String> {
    let dataset = default_eval_dataset();
    evaluate_predictor(&dataset, config)
}

pub fn evaluate_predictor(
    dataset: &EvalDataset,
    config: &EvalConfig,
) -> Result<PredictorEvalReport, String> {
    verify_zero_leakage(dataset)?;

    let mut classes = vec![NO_TOOL_CLASS.to_owned()];
    for tool in &dataset.seen_tools {
        if !classes.contains(tool) {
            classes.push(tool.clone());
        }
    }

    let train_utts: Vec<TrainingUtterance> = dataset
        .examples
        .iter()
        .filter(|e| e.split == EvalSplit::Train)
        .map(to_training_utterance)
        .collect();
    let val_utts: Vec<TrainingUtterance> = dataset
        .examples
        .iter()
        .filter(|e| e.split == EvalSplit::Val)
        .map(to_training_utterance)
        .collect();

    let train_report =
        train_l1_model_on_splits(&config.train_config, &classes, &train_utts, &val_utts);

    let wall = DateTime::from_timestamp(config.reference_wall_timestamp, 0)
        .unwrap_or(DateTime::UNIX_EPOCH);
    let auth = eval_auth_context(&dataset.catalog);

    let mut results = Vec::new();
    for split in [EvalSplit::HeldOutTest, EvalSplit::UnseenTools] {
        let split_examples: Vec<&EvalExample> = dataset
            .examples
            .iter()
            .filter(|e| e.split == split)
            .collect();

        for kind in [
            PredictorKind::Bm25RetrieverOnly,
            PredictorKind::L0RulesOnly,
            PredictorKind::MicroPredictor,
            PredictorKind::Oracle,
        ] {
            let res = evaluate_single_predictor(
                kind,
                split,
                &split_examples,
                &dataset.catalog,
                &train_report.weights,
                config,
                wall,
                &auth,
            );
            results.push(res);
        }
    }

    let split_counts = SplitCounts {
        train: train_utts.len(),
        val: val_utts.len(),
        held_out_test: dataset
            .examples
            .iter()
            .filter(|e| e.split == EvalSplit::HeldOutTest)
            .count(),
        unseen_tools: dataset
            .examples
            .iter()
            .filter(|e| e.split == EvalSplit::UnseenTools)
            .count(),
        seen_tool_count: dataset.seen_tools.len(),
        unseen_tool_count: dataset.unseen_tools.len(),
    };

    Ok(PredictorEvalReport {
        seed: config.train_config.seed,
        speculation_threshold: config.speculation_threshold,
        prefix_fractions: config.prefix_fractions.clone(),
        split_counts,
        leakage_verified: true,
        l1_train_metrics: train_report.metrics,
        results,
    })
}

fn to_training_utterance(ex: &EvalExample) -> TrainingUtterance {
    TrainingUtterance {
        text: ex.text.clone(),
        label: ex
            .expected_tool
            .clone()
            .unwrap_or_else(|| NO_TOOL_CLASS.to_owned()),
        args_ready_at_ratio: ex.args_ready_at_ratio,
        has_correction: ex.has_correction,
    }
}

fn eval_auth_context(catalog: &[ToolSpec]) -> AuthContext {
    let mut scopes = BTreeSet::new();
    for spec in catalog {
        for scope in &spec.required_scopes {
            scopes.insert(scope.clone());
        }
    }
    AuthContext {
        tenant: TenantId::new("eval-tenant"),
        principal: PrincipalId::new("eval-user"),
        scopes,
        policy_epoch: PolicyEpoch(1),
        locale: "en-US".to_owned(),
        timezone: "UTC".to_owned(),
    }
}

#[derive(Default)]
struct PrefixAccumulator {
    total: usize,
    tool_examples: usize,
    no_tool_examples: usize,
    tp: usize,
    fp: usize,
    fn_count: usize,
    full_arg_correct: usize,
    arg_ready_count: usize,
    no_tool_fp_count: usize,
    calib_points: Vec<(f64, f64)>,
    inference_latencies_ms: Vec<f64>,
}

impl PrefixAccumulator {
    fn finalize(self, prefix_fraction: f32) -> PrefixMetrics {
        let tool_precision = if self.tp + self.fp > 0 {
            Some(self.tp as f64 / (self.tp + self.fp) as f64)
        } else {
            None
        };
        let tool_recall = if self.tp + self.fn_count > 0 {
            Some(self.tp as f64 / (self.tp + self.fn_count) as f64)
        } else {
            None
        };
        let tool_f1 = match (tool_precision, tool_recall) {
            (Some(p), Some(r)) if p + r > 0.0 => Some(2.0 * p * r / (p + r)),
            _ => None,
        };
        let full_arg_accuracy = if self.tool_examples > 0 {
            Some(self.full_arg_correct as f64 / self.tool_examples as f64)
        } else {
            None
        };
        let arg_readiness_rate = if self.tool_examples > 0 {
            Some(self.arg_ready_count as f64 / self.tool_examples as f64)
        } else {
            None
        };
        let no_tool_false_positive_rate = if self.no_tool_examples > 0 {
            Some(self.no_tool_fp_count as f64 / self.no_tool_examples as f64)
        } else {
            None
        };
        let (ece, brier_score) = compute_ece_and_brier(&self.calib_points);

        PrefixMetrics {
            prefix_fraction,
            total_examples: self.total,
            tool_examples: self.tool_examples,
            no_tool_examples: self.no_tool_examples,
            tool_precision,
            tool_recall,
            tool_f1,
            full_arg_accuracy,
            arg_readiness_rate,
            ece,
            brier_score,
            no_tool_false_positive_rate,
            inference_latency_ms: summarize_latencies(self.inference_latencies_ms),
        }
    }
}

struct PredictedStep {
    top_candidate: Option<Candidate>,
    abstain_confidence: f32,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_single_predictor(
    kind: PredictorKind,
    split: EvalSplit,
    examples: &[&EvalExample],
    catalog: &[ToolSpec],
    l1_weights: &crate::predict::l1::L1ModelWeights,
    config: &EvalConfig,
    wall: DateTime<Utc>,
    auth: &AuthContext,
) -> PredictorSplitResult {
    let mut retriever = SchemaRetriever::default();
    retriever.index(1, catalog);

    let mut micro = MicroPredictor::new(PredictionConfig::default(), Some(l1_weights.clone()));
    micro.on_catalog_changed(catalog);

    let num_prefixes = config.prefix_fractions.len();
    let mut prefix_accs: Vec<PrefixAccumulator> = (0..num_prefixes)
        .map(|_| PrefixAccumulator::default())
        .collect();
    let mut all_calib_points: Vec<(f64, f64)> = Vec::new();
    let mut inference_latencies_ms = Vec::new();

    let mut tool_utterances = 0usize;
    let mut no_tool_utterances = 0usize;
    let mut spec_covered = 0usize;
    let mut end_to_end_covered = 0usize;
    let mut lead_times: Vec<f64> = Vec::new();
    let mut wasted_calls = 0usize;
    let mut total_spec_dispatches = 0usize;
    let mut corrected_or_cancelled = 0usize;
    let mut no_tool_fp_utterances = 0usize;
    let mut total_ready_points = 0usize;
    let mut total_tool_points = 0usize;

    for (turn_idx, &ex) in examples.iter().enumerate() {
        let is_tool = ex.expected_tool.is_some();
        if is_tool {
            tool_utterances += 1;
        } else {
            no_tool_utterances += 1;
        }

        let session = SessionId::new(format!("eval-{}-{}", kind.as_str(), split.as_str()));
        micro.reset_session(&session);

        let words: Vec<&str> = ex.text.split_whitespace().collect();
        let mut dispatched_keys: HashSet<(String, String)> = HashSet::new();
        let mut active_spec_key: Option<(String, String)> = None;
        let mut first_correct_ready_frac: Option<f64> = None;
        let mut utt_had_no_tool_fp = false;

        for (p_idx, &frac) in config.prefix_fractions.iter().enumerate() {
            let cut = if words.is_empty() {
                0
            } else {
                ((words.len() as f32 * frac).ceil() as usize).clamp(1, words.len())
            };
            let prefix_text = words[..cut].join(" ");
            let is_final = p_idx + 1 == num_prefixes || frac >= 1.0;

            let delta = TranscriptDelta {
                turn: TurnRef {
                    session: session.clone(),
                    turn: (turn_idx + 1) as u64,
                    revision: (p_idx + 1) as u64,
                },
                stable_prefix_bytes: prefix_text.len(),
                text: prefix_text.clone(),
                is_final,
                audio_end_sample: (cut as u64) * 4000,
                observed_at: MonoTime::from_ms(((p_idx + 1) as u64) * 200),
            };

            let inference_t0 = Instant::now();
            let step = run_predictor_step(
                kind, ex, frac, &delta, catalog, &retriever, &mut micro, auth, wall,
            );
            let inference_ms = inference_t0.elapsed().as_secs_f64() * 1000.0;
            prefix_accs[p_idx].inference_latencies_ms.push(inference_ms);
            inference_latencies_ms.push(inference_ms);

            let acc = &mut prefix_accs[p_idx];
            acc.total += 1;
            if is_tool {
                acc.tool_examples += 1;
                total_tool_points += 1;
            } else {
                acc.no_tool_examples += 1;
            }

            let top = step.top_candidate.as_ref();
            let pred_tool = top.map(|c| c.tool.as_str());
            let expected_tool = ex.expected_tool.as_deref();

            let tool_matches = matches!((pred_tool, expected_tool), (Some(p), Some(e)) if p == e);
            let args_match = top.is_some_and(|c| {
                tool_matches
                    && c.ready
                    && c.args.to_value().is_ok_and(|val| {
                        let expected =
                            canonicalize_tool_args(&c.tool, &ex.expected_args, auth, wall);
                        let actual = canonicalize_tool_args(&c.tool, &val, auth, wall);
                        expected.to_value().is_ok_and(|expected| {
                            actual
                                .to_value()
                                .is_ok_and(|actual| json_args_match(&expected, &actual))
                        })
                    })
            });

            match (pred_tool, expected_tool) {
                (Some(p), Some(e)) if p == e => acc.tp += 1,
                (Some(_), Some(_)) => {
                    acc.fp += 1;
                    acc.fn_count += 1;
                }
                (Some(_), None) => acc.fp += 1,
                (None, Some(_)) => acc.fn_count += 1,
                (None, None) => {}
            }

            if is_tool {
                if top.is_some_and(|c| c.ready) {
                    acc.arg_ready_count += 1;
                    total_ready_points += 1;
                }
                if args_match {
                    acc.full_arg_correct += 1;
                }
            }

            let (conf, y) = match top {
                Some(c) => (
                    f64::from(c.joint_confidence().clamp(0.0, 1.0)),
                    if args_match { 1.0 } else { 0.0 },
                ),
                None => (
                    f64::from(step.abstain_confidence.clamp(0.0, 1.0)),
                    if expected_tool.is_none() { 1.0 } else { 0.0 },
                ),
            };
            acc.calib_points.push((conf, y));
            all_calib_points.push((conf, y));

            let spec_eligible =
                top.filter(|c| c.ready && c.joint_confidence() >= config.speculation_threshold);

            if let Some(cand) = spec_eligible {
                let key = (cand.tool.as_str().to_owned(), cand.args.as_str().to_owned());
                if let Some(prev_key) = &active_spec_key
                    && prev_key != &key
                {
                    corrected_or_cancelled += 1;
                    first_correct_ready_frac = None;
                }
                active_spec_key = Some(key.clone());

                if !is_tool {
                    acc.no_tool_fp_count += 1;
                    utt_had_no_tool_fp = true;
                }

                if dispatched_keys.insert(key) {
                    total_spec_dispatches += 1;
                    if !args_match {
                        wasted_calls += 1;
                    }
                }

                if args_match && first_correct_ready_frac.is_none() {
                    first_correct_ready_frac = Some(f64::from(frac));
                }
            } else if active_spec_key.is_some() {
                corrected_or_cancelled += 1;
                active_spec_key = None;
                first_correct_ready_frac = None;
            }
        }

        if !is_tool && utt_had_no_tool_fp {
            no_tool_fp_utterances += 1;
        }
        if is_tool && let Some(first_frac) = first_correct_ready_frac {
            end_to_end_covered += 1;
            if first_frac < 1.0 {
                spec_covered += 1;
            }
            lead_times.push((1.0 - first_frac).max(0.0));
        }
    }

    let by_prefix: Vec<PrefixMetrics> = prefix_accs
        .into_iter()
        .zip(&config.prefix_fractions)
        .map(|(acc, &frac)| acc.finalize(frac))
        .collect();

    let final_metrics = by_prefix.last();
    let (ece, brier_score) = compute_ece_and_brier(&all_calib_points);

    let speculative_coverage = if tool_utterances > 0 {
        Some(spec_covered as f64 / tool_utterances as f64)
    } else {
        None
    };
    let end_to_end_coverage = if tool_utterances > 0 {
        Some(end_to_end_covered as f64 / tool_utterances as f64)
    } else {
        None
    };
    let mean_lead_time_fraction = if !lead_times.is_empty() {
        Some(lead_times.iter().sum::<f64>() / lead_times.len() as f64)
    } else {
        None
    };
    let arg_readiness_rate = if total_tool_points > 0 {
        Some(total_ready_points as f64 / total_tool_points as f64)
    } else {
        None
    };
    let no_tool_false_positive_rate = if no_tool_utterances > 0 {
        Some(no_tool_fp_utterances as f64 / no_tool_utterances as f64)
    } else {
        None
    };

    PredictorSplitResult {
        predictor: kind,
        split,
        utterance_count: examples.len(),
        tool_utterance_count: tool_utterances,
        no_tool_utterance_count: no_tool_utterances,
        final_tool_precision: final_metrics.and_then(|m| m.tool_precision),
        final_tool_recall: final_metrics.and_then(|m| m.tool_recall),
        final_tool_f1: final_metrics.and_then(|m| m.tool_f1),
        final_full_arg_accuracy: final_metrics.and_then(|m| m.full_arg_accuracy),
        arg_readiness_rate,
        ece,
        brier_score,
        speculative_coverage,
        end_to_end_coverage,
        mean_lead_time_fraction,
        wasted_calls,
        total_speculative_dispatches: total_spec_dispatches,
        corrected_or_cancelled,
        no_tool_false_positive_rate,
        inference_latency_ms: summarize_latencies(inference_latencies_ms),
        by_prefix,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_predictor_step(
    kind: PredictorKind,
    ex: &EvalExample,
    prefix_fraction: f32,
    delta: &TranscriptDelta,
    catalog: &[ToolSpec],
    retriever: &SchemaRetriever,
    micro: &mut MicroPredictor,
    auth: &AuthContext,
    wall: DateTime<Utc>,
) -> PredictedStep {
    match kind {
        PredictorKind::Bm25RetrieverOnly => {
            let slots = extract_slots(&delta.text, wall);
            if slots.negated {
                return PredictedStep {
                    top_candidate: None,
                    abstain_confidence: 0.92,
                };
            }
            let retrieved = retriever.retrieve(&delta.text, 3);
            let mut best: Option<Candidate> = None;
            for ret in retrieved {
                if let Some(spec) = catalog.iter().find(|s| s.id == ret.tool_id) {
                    let (args_val, p_args, ready) =
                        build_generic_args_with_text(spec, &slots, &delta.text);
                    if let Ok(args) = CanonicalArgs::from_value(&args_val) {
                        let mut p_stable: f32 = if delta.is_final { 0.92 } else { 0.82 };
                        if slots.had_correction {
                            p_stable *= 0.72;
                        }
                        let cand = Candidate {
                            turn: delta.turn.clone(),
                            tool: spec.id.clone(),
                            args,
                            arg_states: Default::default(),
                            p_tool: ret.normalized_score,
                            p_args_given_tool: p_args,
                            p_stable_given_args: p_stable.clamp(0.05, 0.99),
                            ready,
                            predicted_remaining_ms: if delta.is_final { 0 } else { 500 },
                            deadline: delta.observed_at.saturating_add_ms(1500),
                        };
                        if best
                            .as_ref()
                            .is_none_or(|b| cand.joint_confidence() > b.joint_confidence())
                        {
                            best = Some(cand);
                        }
                    }
                }
            }
            PredictedStep {
                top_candidate: best,
                abstain_confidence: 0.75,
            }
        }
        PredictorKind::L0RulesOnly => {
            let slots = extract_slots(&delta.text, wall);
            if slots.negated {
                return PredictedStep {
                    top_candidate: None,
                    abstain_confidence: 0.95,
                };
            }
            let l0_cands = predict_l0(&delta.text, &slots, catalog, delta.is_final);
            let top = l0_cands.into_iter().next().map(|c| Candidate {
                turn: delta.turn.clone(),
                tool: c.tool,
                args: c.args,
                arg_states: Default::default(),
                p_tool: c.p_tool,
                p_args_given_tool: c.p_args_given_tool,
                p_stable_given_args: c.p_stable_given_args,
                ready: c.ready,
                predicted_remaining_ms: if delta.is_final { 0 } else { 500 },
                deadline: delta.observed_at.saturating_add_ms(1500),
            });
            PredictedStep {
                top_candidate: top,
                abstain_confidence: 0.75,
            }
        }
        PredictorKind::MicroPredictor => {
            let cands = micro.update(&PredictionInput {
                delta,
                auth,
                assistant_context: None,
                catalog_version: 1,
                now_mono: delta.observed_at,
                now_wall: wall,
            });
            let abstain_confidence = micro.predict_no_tool_prob(&delta.text, wall);
            PredictedStep {
                top_candidate: cands.into_iter().next(),
                abstain_confidence,
            }
        }
        PredictorKind::Oracle => {
            let Some(tool_name) = &ex.expected_tool else {
                return PredictedStep {
                    top_candidate: None,
                    abstain_confidence: 1.0,
                };
            };
            let min_ready = if ex.has_correction {
                1.0
            } else {
                ex.args_ready_at_ratio
            };
            if prefix_fraction + 1e-4 < min_ready {
                return PredictedStep {
                    top_candidate: None,
                    abstain_confidence: 0.0,
                };
            }
            let args = CanonicalArgs::from_value(&ex.expected_args).unwrap_or_default();
            PredictedStep {
                top_candidate: Some(Candidate {
                    turn: delta.turn.clone(),
                    tool: ToolId::new(tool_name.clone()),
                    args,
                    arg_states: Default::default(),
                    p_tool: 1.0,
                    p_args_given_tool: 1.0,
                    p_stable_given_args: 1.0,
                    ready: true,
                    predicted_remaining_ms: if delta.is_final { 0 } else { 400 },
                    deadline: delta.observed_at.saturating_add_ms(1500),
                }),
                abstain_confidence: 0.0,
            }
        }
    }
}

fn json_args_match(expected: &Value, actual: &Value) -> bool {
    match (expected, actual) {
        (Value::Object(exp_map), Value::Object(act_map)) => {
            for (k, exp_v) in exp_map {
                let Some(act_v) = act_map.get(k) else {
                    return false;
                };
                if !json_value_match(exp_v, act_v) {
                    return false;
                }
            }
            true
        }
        _ => json_value_match(expected, actual),
    }
}

fn json_value_match(expected: &Value, actual: &Value) -> bool {
    match (expected, actual) {
        (Value::String(e), Value::String(a)) => {
            normalize_for_match(e.trim()) == normalize_for_match(a.trim())
        }
        (Value::Number(e), Value::Number(a)) => match (e.as_f64(), a.as_f64()) {
            (Some(ef), Some(af)) => (ef - af).abs() <= 1e-3,
            _ => e == a,
        },
        (Value::Bool(e), Value::Bool(a)) => e == a,
        (Value::Array(ea), Value::Array(aa)) => {
            ea.len() == aa.len()
                && ea
                    .iter()
                    .zip(aa.iter())
                    .all(|(ev, av)| json_value_match(ev, av))
        }
        (Value::Object(em), Value::Object(am)) => {
            em.len() == am.len()
                && em
                    .iter()
                    .all(|(k, ev)| am.get(k).is_some_and(|av| json_value_match(ev, av)))
        }
        _ => expected == actual,
    }
}

fn compute_ece_and_brier(points: &[(f64, f64)]) -> (f64, f64) {
    if points.is_empty() {
        return (0.0, 0.0);
    }
    let mut brier_sum = 0.0_f64;
    let mut bin_conf = [0.0_f64; 10];
    let mut bin_acc = [0.0_f64; 10];
    let mut bin_count = [0usize; 10];

    for &(conf, y) in points {
        let c = conf.clamp(0.0, 1.0);
        brier_sum += (c - y) * (c - y);
        let bin = ((c * 10.0) as usize).min(9);
        bin_conf[bin] += c;
        bin_acc[bin] += y;
        bin_count[bin] += 1;
    }

    let n = points.len() as f64;
    let brier = brier_sum / n;
    let mut ece = 0.0_f64;
    for bin in 0..10 {
        if bin_count[bin] > 0 {
            let cnt = bin_count[bin] as f64;
            let avg_conf = bin_conf[bin] / cnt;
            let avg_acc = bin_acc[bin] / cnt;
            ece += (cnt / n) * (avg_conf - avg_acc).abs();
        }
    }
    (ece, brier)
}

pub fn default_eval_catalog() -> Vec<ToolSpec> {
    let tool = |id: &str, desc: &str, schema: Value, scope: &str| ToolSpec {
        id: ToolId::new(id),
        upstream: UpstreamId::new("mock-lab"),
        name: id.to_owned(),
        description: desc.to_owned(),
        schema: ToolSchema {
            version: SchemaVersion::new("v1"),
            input_schema: schema,
            output_schema: None,
        },
        required_scopes: BTreeSet::from([scope.to_owned()]),
    };

    vec![
        tool(
            "weather.forecast",
            "Get weather forecast, rain, and temperature for a city location",
            json!({
                "type": "object",
                "properties": {
                    "location": { "type": "string", "description": "City name" },
                    "date": { "type": "string", "description": "ISO date YYYY-MM-DD" },
                    "units": { "type": "string", "enum": ["celsius", "fahrenheit"] }
                },
                "required": ["location"]
            }),
            "weather.read",
        ),
        tool(
            "location.resolve",
            "Resolve ambiguous city or place location names to coordinates and timezone",
            json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "City or place name to disambiguate" }
                },
                "required": ["query"]
            }),
            "location.read",
        ),
        tool(
            "calendar.next_event",
            "Get the next upcoming meeting or appointment on the calendar",
            json!({
                "type": "object",
                "properties": {
                    "date": { "type": "string" },
                    "range": { "type": "string" }
                }
            }),
            "calendar.read",
        ),
        tool(
            "calendar.list_events",
            "List all scheduled calendar events and meetings for a date or range",
            json!({
                "type": "object",
                "properties": {
                    "date": { "type": "string" },
                    "range": { "type": "string" }
                }
            }),
            "calendar.read",
        ),
        tool(
            "calendar.create_event",
            "Create and schedule a new calendar meeting or event with attendees",
            json!({
                "type": "object",
                "properties": {
                    "title": { "type": "string" },
                    "start_time": { "type": "string" },
                    "end_time": { "type": "string" },
                    "attendees": { "type": "array", "items": { "type": "string" } }
                },
                "required": ["title", "start_time"]
            }),
            "calendar.write",
        ),
        tool(
            "email.search",
            "Search inbox email messages by keyword query, sender, or unread status",
            json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Search topic" },
                    "from": { "type": "string", "description": "Sender name or address" },
                    "unread_only": { "type": "boolean" }
                }
            }),
            "email.read",
        ),
        tool(
            "email.send",
            "Compose and send an email message to a recipient",
            json!({
                "type": "object",
                "properties": {
                    "to": { "type": "string" },
                    "subject": { "type": "string" },
                    "body": { "type": "string" }
                },
                "required": ["to", "subject", "body"]
            }),
            "email.send",
        ),
        tool(
            "contacts.search",
            "Search personal contacts directory for a person name, phone number, or email address",
            json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Person name" }
                },
                "required": ["query"]
            }),
            "contacts.read",
        ),
        tool(
            "files.search",
            "Search local files, documents, notes, and folders by query or folder name",
            json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Document topic or filename" },
                    "folder": { "type": "string", "description": "Folder name" }
                }
            }),
            "files.read",
        ),
        tool(
            "travel.search_flights",
            "Search airline flights and airfare between origin and destination cities",
            json!({
                "type": "object",
                "properties": {
                    "origin": { "type": "string" },
                    "destination": { "type": "string" },
                    "date": { "type": "string" },
                    "cabin": { "type": "string" },
                    "max_price": { "type": "number" }
                },
                "required": ["origin", "destination"]
            }),
            "travel.read",
        ),
        tool(
            "calc.evaluate",
            "Evaluate arithmetic math expressions and percentage calculations",
            json!({
                "type": "object",
                "properties": {
                    "expression": { "type": "string", "description": "Arithmetic expression" }
                },
                "required": ["expression"]
            }),
            "calc.read",
        ),
        tool(
            "calc.convert_units",
            "Convert numeric values between measurement units such as miles, km, celsius, fahrenheit",
            json!({
                "type": "object",
                "properties": {
                    "value": { "type": "number" },
                    "from_unit": { "type": "string" },
                    "to_unit": { "type": "string" }
                },
                "required": ["value", "from_unit", "to_unit"]
            }),
            "calc.read",
        ),
        tool(
            "products.search",
            "Search the product catalog for items by query, category, maximum price, and stock availability",
            json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Product name or keyword" },
                    "category": { "type": "string", "enum": ["electronics", "office", "audio", "furniture"] },
                    "max_price": { "type": "number", "description": "Maximum price budget" },
                    "in_stock_only": { "type": "boolean", "description": "Filter only items currently in stock" }
                },
                "required": ["query"]
            }),
            "products.read",
        ),
        tool(
            "tickets.lookup",
            "Look up customer support tickets and issue tracking status by ticket ID or topic",
            json!({
                "type": "object",
                "properties": {
                    "ticket_id": { "type": "string", "description": "Support ticket identifier" },
                    "query": { "type": "string", "description": "Issue description keyword" },
                    "status": { "type": "string", "enum": ["open", "pending", "closed"] }
                }
            }),
            "tickets.read",
        ),
        tool(
            "stocks.quote",
            "Fetch real-time stock market ticker price and equity quote",
            json!({
                "type": "object",
                "properties": {
                    "ticker": { "type": "string", "description": "Stock market ticker symbol" }
                },
                "required": ["ticker"]
            }),
            "finance.read",
        ),
    ]
}

#[allow(clippy::too_many_arguments)]
fn ex(
    id: &str,
    split: EvalSplit,
    template_id: &str,
    family_id: &str,
    language: &str,
    text: &str,
    expected_tool: Option<&str>,
    expected_args: Value,
    has_correction: bool,
    is_negated: bool,
    args_ready_at_ratio: f32,
) -> EvalExample {
    EvalExample {
        id: id.to_owned(),
        split,
        template_id: template_id.to_owned(),
        family_id: family_id.to_owned(),
        language: language.to_owned(),
        text: text.to_owned(),
        expected_tool: expected_tool.map(ToOwned::to_owned),
        expected_args,
        has_correction,
        is_negated,
        args_ready_at_ratio,
    }
}

pub fn default_eval_dataset() -> EvalDataset {
    let catalog = default_eval_catalog();
    let seen_tools = vec![
        "weather.forecast".to_owned(),
        "location.resolve".to_owned(),
        "calendar.next_event".to_owned(),
        "calendar.list_events".to_owned(),
        "calendar.create_event".to_owned(),
        "email.search".to_owned(),
        "email.send".to_owned(),
        "contacts.search".to_owned(),
        "files.search".to_owned(),
        "travel.search_flights".to_owned(),
        "calc.evaluate".to_owned(),
        "calc.convert_units".to_owned(),
    ];
    let unseen_tools = vec![
        "products.search".to_owned(),
        "tickets.lookup".to_owned(),
        "stocks.quote".to_owned(),
    ];

    let examples = vec![
        ex(
            "tr-w1",
            EvalSplit::Train,
            "train_weather_1",
            "fam_tr_w1",
            "en",
            "what is the weather in Porto tomorrow",
            Some("weather.forecast"),
            json!({"location": "Porto", "date": "2025-12-05"}),
            false,
            false,
            0.75,
        ),
        ex(
            "tr-w2",
            EvalSplit::Train,
            "train_weather_2",
            "fam_tr_w2",
            "en",
            "will it rain in London on Friday",
            Some("weather.forecast"),
            json!({"location": "London", "date": "2025-12-05"}),
            false,
            false,
            0.75,
        ),
        ex(
            "tr-w3",
            EvalSplit::Train,
            "train_weather_3",
            "fam_tr_w3",
            "en",
            "tell me the temperature in Madrid today",
            Some("weather.forecast"),
            json!({"location": "Madrid", "date": "2025-12-04"}),
            false,
            false,
            0.75,
        ),
        ex(
            "tr-w4",
            EvalSplit::Train,
            "train_weather_4",
            "fam_tr_w4",
            "pt",
            "qual e o tempo no Porto amanha",
            Some("weather.forecast"),
            json!({"location": "Porto", "date": "2025-12-05"}),
            false,
            false,
            0.75,
        ),
        ex(
            "tr-w5",
            EvalSplit::Train,
            "train_weather_5",
            "fam_tr_w5",
            "pt",
            "como esta o clima em Lisboa hoje",
            Some("weather.forecast"),
            json!({"location": "Lisbon", "date": "2025-12-04"}),
            false,
            false,
            0.75,
        ),
        ex(
            "tr-w6",
            EvalSplit::Train,
            "train_weather_6",
            "fam_tr_w6",
            "en",
            "check the forecast in Paris actually Berlin tomorrow",
            Some("weather.forecast"),
            json!({"location": "Berlin", "date": "2025-12-05"}),
            true,
            false,
            0.90,
        ),
        ex(
            "tr-loc1",
            EvalSplit::Train,
            "train_loc_1",
            "fam_tr_loc1",
            "en",
            "where is Springfield located",
            Some("location.resolve"),
            json!({"query": "Springfield"}),
            false,
            false,
            0.75,
        ),
        ex(
            "tr-loc2",
            EvalSplit::Train,
            "train_loc_2",
            "fam_tr_loc2",
            "en",
            "resolve location Portland for me",
            Some("location.resolve"),
            json!({"query": "Portland"}),
            false,
            false,
            0.60,
        ),
        ex(
            "tr-loc3",
            EvalSplit::Train,
            "train_loc_3",
            "fam_tr_loc3",
            "en",
            "geocode Dublin and its timezone",
            Some("location.resolve"),
            json!({"query": "Dublin"}),
            false,
            false,
            0.50,
        ),
        ex(
            "tr-loc4",
            EvalSplit::Train,
            "train_loc_4",
            "fam_tr_loc4",
            "en",
            "find the coordinates of Austin",
            Some("location.resolve"),
            json!({"query": "Austin"}),
            false,
            false,
            0.85,
        ),
        ex(
            "tr-cn1",
            EvalSplit::Train,
            "train_cal_next_1",
            "fam_tr_cn1",
            "en",
            "what is my next meeting on the calendar",
            Some("calendar.next_event"),
            json!({}),
            false,
            false,
            0.55,
        ),
        ex(
            "tr-cn2",
            EvalSplit::Train,
            "train_cal_next_2",
            "fam_tr_cn2",
            "en",
            "when is my next appointment today",
            Some("calendar.next_event"),
            json!({"date": "2025-12-04"}),
            false,
            false,
            0.65,
        ),
        ex(
            "tr-cn3",
            EvalSplit::Train,
            "train_cal_next_3",
            "fam_tr_cn3",
            "pt",
            "qual e a minha proxima reuniao na agenda",
            Some("calendar.next_event"),
            json!({}),
            false,
            false,
            0.60,
        ),
        ex(
            "tr-cn4",
            EvalSplit::Train,
            "train_cal_next_4",
            "fam_tr_cn4",
            "en",
            "show my upcoming calendar event",
            Some("calendar.next_event"),
            json!({}),
            false,
            false,
            0.60,
        ),
        ex(
            "tr-cl1",
            EvalSplit::Train,
            "train_cal_list_1",
            "fam_tr_cl1",
            "en",
            "list all my meetings tomorrow",
            Some("calendar.list_events"),
            json!({"date": "2025-12-05"}),
            false,
            false,
            0.75,
        ),
        ex(
            "tr-cl2",
            EvalSplit::Train,
            "train_cal_list_2",
            "fam_tr_cl2",
            "en",
            "what events do I have on Monday",
            Some("calendar.list_events"),
            json!({"date": "2025-12-08"}),
            false,
            false,
            0.85,
        ),
        ex(
            "tr-cl3",
            EvalSplit::Train,
            "train_cal_list_3",
            "fam_tr_cl3",
            "en",
            "show my calendar schedule this week",
            Some("calendar.list_events"),
            json!({"range": "this_week"}),
            false,
            false,
            0.75,
        ),
        ex(
            "tr-cl4",
            EvalSplit::Train,
            "train_cal_list_4",
            "fam_tr_cl4",
            "pt",
            "que eventos tenho hoje no calendario",
            Some("calendar.list_events"),
            json!({"date": "2025-12-04"}),
            false,
            false,
            0.75,
        ),
        ex(
            "tr-cc1",
            EvalSplit::Train,
            "train_cal_create_1",
            "fam_tr_cc1",
            "en",
            "schedule a meeting titled Design Review tomorrow at 14:00",
            Some("calendar.create_event"),
            json!({"title": "Design Review", "start_time": "2025-12-05T14:00:00Z"}),
            false,
            false,
            0.90,
        ),
        ex(
            "tr-cc2",
            EvalSplit::Train,
            "train_cal_create_2",
            "fam_tr_cc2",
            "en",
            "create event Sprint Sync today at 10:00",
            Some("calendar.create_event"),
            json!({"title": "Sprint Sync", "start_time": "2025-12-04T10:00:00Z"}),
            false,
            false,
            0.90,
        ),
        ex(
            "tr-cc3",
            EvalSplit::Train,
            "train_cal_create_3",
            "fam_tr_cc3",
            "en",
            "book a meeting called Budget Check on Friday at 3pm",
            Some("calendar.create_event"),
            json!({"title": "Budget Check", "start_time": "2025-12-05T15:00:00Z"}),
            false,
            false,
            0.90,
        ),
        ex(
            "tr-cc4",
            EvalSplit::Train,
            "train_cal_create_4",
            "fam_tr_cc4",
            "en",
            "add an event titled Demo Day tomorrow at 11:00",
            Some("calendar.create_event"),
            json!({"title": "Demo Day", "start_time": "2025-12-05T11:00:00Z"}),
            false,
            false,
            0.90,
        ),
        ex(
            "tr-es1",
            EvalSplit::Train,
            "train_email_search_1",
            "fam_tr_es1",
            "en",
            "search my emails from Alex about budget",
            Some("email.search"),
            json!({"from": "Alex", "query": "budget"}),
            false,
            false,
            0.75,
        ),
        ex(
            "tr-es2",
            EvalSplit::Train,
            "train_email_search_2",
            "fam_tr_es2",
            "en",
            "find unread emails in my inbox",
            Some("email.search"),
            json!({"unread_only": true}),
            false,
            false,
            0.55,
        ),
        ex(
            "tr-es3",
            EvalSplit::Train,
            "train_email_search_3",
            "fam_tr_es3",
            "en",
            "check my inbox for messages from Sarah",
            Some("email.search"),
            json!({"from": "Sarah"}),
            false,
            false,
            0.80,
        ),
        ex(
            "tr-es4",
            EvalSplit::Train,
            "train_email_search_4",
            "fam_tr_es4",
            "en",
            "show unread emails about invoice",
            Some("email.search"),
            json!({"unread_only": true, "query": "invoice"}),
            false,
            false,
            0.75,
        ),
        ex(
            "tr-ew1",
            EvalSplit::Train,
            "train_email_send_1",
            "fam_tr_ew1",
            "en",
            "send an email to alice@example.com subject project update saying we are on track",
            Some("email.send"),
            json!({"to": "alice@example.com", "subject": "project update", "body": "we are on track"}),
            false,
            false,
            0.95,
        ),
        ex(
            "tr-ew2",
            EvalSplit::Train,
            "train_email_send_2",
            "fam_tr_ew2",
            "en",
            "email bob@example.com about dinner saying see you at 19:00",
            Some("email.send"),
            json!({"to": "bob@example.com", "subject": "dinner", "body": "see you at 19:00"}),
            false,
            false,
            0.95,
        ),
        ex(
            "tr-ew3",
            EvalSplit::Train,
            "train_email_send_3",
            "fam_tr_ew3",
            "pt",
            "envia um email para maria@example.com assunto reuniao a dizer chego em breve",
            Some("email.send"),
            json!({"to": "maria@example.com", "subject": "reuniao", "body": "chego em breve"}),
            false,
            false,
            0.95,
        ),
        ex(
            "tr-ew4",
            EvalSplit::Train,
            "train_email_send_4",
            "fam_tr_ew4",
            "en",
            "write an email to joao@example.com subject summary saying attached today",
            Some("email.send"),
            json!({"to": "joao@example.com", "subject": "summary", "body": "attached today"}),
            false,
            false,
            0.95,
        ),
        ex(
            "tr-co1",
            EvalSplit::Train,
            "train_contacts_1",
            "fam_tr_co1",
            "en",
            "find contact Alex Rivera",
            Some("contacts.search"),
            json!({"query": "Alex Rivera"}),
            false,
            false,
            0.75,
        ),
        ex(
            "tr-co2",
            EvalSplit::Train,
            "train_contacts_2",
            "fam_tr_co2",
            "en",
            "look up Sarah's phone number",
            Some("contacts.search"),
            json!({"query": "Sarah"}),
            false,
            false,
            0.65,
        ),
        ex(
            "tr-co3",
            EvalSplit::Train,
            "train_contacts_3",
            "fam_tr_co3",
            "en",
            "what is the email address for Jordan",
            Some("contacts.search"),
            json!({"query": "Jordan"}),
            false,
            false,
            0.85,
        ),
        ex(
            "tr-co4",
            EvalSplit::Train,
            "train_contacts_4",
            "fam_tr_co4",
            "en",
            "search contacts for Maya Patel",
            Some("contacts.search"),
            json!({"query": "Maya Patel"}),
            false,
            false,
            0.75,
        ),
        ex(
            "tr-fi1",
            EvalSplit::Train,
            "train_files_1",
            "fam_tr_fi1",
            "en",
            "find files in Documents about architecture",
            Some("files.search"),
            json!({"folder": "Documents", "query": "architecture"}),
            false,
            false,
            0.75,
        ),
        ex(
            "tr-fi2",
            EvalSplit::Train,
            "train_files_2",
            "fam_tr_fi2",
            "en",
            "search my Finance folder for tax receipt",
            Some("files.search"),
            json!({"folder": "Finance", "query": "tax receipt"}),
            false,
            false,
            0.75,
        ),
        ex(
            "tr-fi3",
            EvalSplit::Train,
            "train_files_3",
            "fam_tr_fi3",
            "en",
            "locate the Q4 roadmap document",
            Some("files.search"),
            json!({"query": "q4 roadmap"}),
            false,
            false,
            0.75,
        ),
        ex(
            "tr-fi4",
            EvalSplit::Train,
            "train_files_4",
            "fam_tr_fi4",
            "en",
            "search documents containing onboarding guide in Projects",
            Some("files.search"),
            json!({"query": "onboarding guide", "folder": "Projects"}),
            false,
            false,
            0.80,
        ),
        ex(
            "tr-fl1",
            EvalSplit::Train,
            "train_flights_1",
            "fam_tr_fl1",
            "en",
            "search flights from Boston to Seattle tomorrow",
            Some("travel.search_flights"),
            json!({"origin": "Boston", "destination": "Seattle", "date": "2025-12-05"}),
            false,
            false,
            0.75,
        ),
        ex(
            "tr-fl2",
            EvalSplit::Train,
            "train_flights_2",
            "fam_tr_fl2",
            "en",
            "find nonstop flights from SFO to JFK on Friday",
            Some("travel.search_flights"),
            json!({"origin": "SFO", "destination": "JFK", "date": "2025-12-05"}),
            false,
            false,
            0.75,
        ),
        ex(
            "tr-fl3",
            EvalSplit::Train,
            "train_flights_3",
            "fam_tr_fl3",
            "en",
            "check airfare from Austin to Miami under 400 dollars",
            Some("travel.search_flights"),
            json!({"origin": "Austin", "destination": "Miami", "max_price": 400.0}),
            false,
            false,
            0.75,
        ),
        ex(
            "tr-fl4",
            EvalSplit::Train,
            "train_flights_4",
            "fam_tr_fl4",
            "en",
            "look up flights from Chicago to Denver economy",
            Some("travel.search_flights"),
            json!({"origin": "Chicago", "destination": "Denver", "cabin": "economy"}),
            false,
            false,
            0.75,
        ),
        ex(
            "tr-ce1",
            EvalSplit::Train,
            "train_calc_eval_1",
            "fam_tr_ce1",
            "en",
            "calculate 15 * 24 + 10",
            Some("calc.evaluate"),
            json!({"expression": "15 * 24 + 10"}),
            false,
            false,
            0.85,
        ),
        ex(
            "tr-ce2",
            EvalSplit::Train,
            "train_calc_eval_2",
            "fam_tr_ce2",
            "en",
            "what is 20% of 450",
            Some("calc.evaluate"),
            json!({"expression": "20% of 450"}),
            false,
            false,
            0.85,
        ),
        ex(
            "tr-ce3",
            EvalSplit::Train,
            "train_calc_eval_3",
            "fam_tr_ce3",
            "en",
            "compute 18 percent of 250",
            Some("calc.evaluate"),
            json!({"expression": "18% of 250"}),
            false,
            false,
            0.85,
        ),
        ex(
            "tr-ce4",
            EvalSplit::Train,
            "train_calc_eval_4",
            "fam_tr_ce4",
            "en",
            "evaluate 125 plus 375",
            Some("calc.evaluate"),
            json!({"expression": "125 + 375"}),
            false,
            false,
            0.85,
        ),
        ex(
            "tr-cu1",
            EvalSplit::Train,
            "train_calc_unit_1",
            "fam_tr_cu1",
            "en",
            "convert 72 fahrenheit to celsius",
            Some("calc.convert_units"),
            json!({"value": 72.0, "from_unit": "fahrenheit", "to_unit": "celsius"}),
            false,
            false,
            0.85,
        ),
        ex(
            "tr-cu2",
            EvalSplit::Train,
            "train_calc_unit_2",
            "fam_tr_cu2",
            "en",
            "convert 10 miles to kilometers",
            Some("calc.convert_units"),
            json!({"value": 10.0, "from_unit": "miles", "to_unit": "km"}),
            false,
            false,
            0.85,
        ),
        ex(
            "tr-cu3",
            EvalSplit::Train,
            "train_calc_unit_3",
            "fam_tr_cu3",
            "en",
            "how many pounds in 5 kg",
            Some("calc.convert_units"),
            json!({"value": 5.0, "from_unit": "kg", "to_unit": "pounds"}),
            false,
            false,
            0.85,
        ),
        ex(
            "tr-cu4",
            EvalSplit::Train,
            "train_calc_unit_4",
            "fam_tr_cu4",
            "en",
            "convert 100 meters to feet",
            Some("calc.convert_units"),
            json!({"value": 100.0, "from_unit": "meters", "to_unit": "feet"}),
            false,
            false,
            0.85,
        ),
        ex(
            "tr-nt1",
            EvalSplit::Train,
            "train_no_tool_1",
            "fam_tr_nt1",
            "en",
            "hello how are you doing today",
            None,
            json!({}),
            false,
            false,
            0.50,
        ),
        ex(
            "tr-nt2",
            EvalSplit::Train,
            "train_no_tool_2",
            "fam_tr_nt2",
            "en",
            "thanks a lot that was very helpful",
            None,
            json!({}),
            false,
            false,
            0.50,
        ),
        ex(
            "tr-nt3",
            EvalSplit::Train,
            "train_no_tool_3",
            "fam_tr_nt3",
            "en",
            "never mind don't check the weather in Porto",
            None,
            json!({}),
            false,
            true,
            0.50,
        ),
        ex(
            "tr-nt4",
            EvalSplit::Train,
            "train_no_tool_4",
            "fam_tr_nt4",
            "en",
            "forget it cancel the email to Bob",
            None,
            json!({}),
            false,
            true,
            0.50,
        ),
        ex(
            "tr-nt5",
            EvalSplit::Train,
            "train_no_tool_5",
            "fam_tr_nt5",
            "pt",
            "ola tudo bem contigo hoje",
            None,
            json!({}),
            false,
            false,
            0.50,
        ),
        ex(
            "tr-nt6",
            EvalSplit::Train,
            "train_no_tool_6",
            "fam_tr_nt6",
            "pt",
            "esquece nao quero saber do tempo em Lisboa",
            None,
            json!({}),
            false,
            true,
            0.50,
        ),
        ex(
            "tr-nt7",
            EvalSplit::Train,
            "train_no_tool_7",
            "fam_tr_nt7",
            "en",
            "explain what recursion means in simple terms",
            None,
            json!({}),
            false,
            false,
            0.50,
        ),
        ex(
            "tr-nt8",
            EvalSplit::Train,
            "train_no_tool_8",
            "fam_tr_nt8",
            "en",
            "tell me a quick joke about programming",
            None,
            json!({}),
            false,
            false,
            0.50,
        ),
        ex(
            "va-w1",
            EvalSplit::Val,
            "val_weather_1",
            "fam_va_w1",
            "en",
            "is it sunny in Rome today",
            Some("weather.forecast"),
            json!({"location": "Rome", "date": "2025-12-04"}),
            false,
            false,
            0.75,
        ),
        ex(
            "va-w2",
            EvalSplit::Val,
            "val_weather_2",
            "fam_va_w2",
            "pt",
            "vai chover em Braga amanha",
            Some("weather.forecast"),
            json!({"location": "Braga", "date": "2025-12-05"}),
            false,
            false,
            0.75,
        ),
        ex(
            "va-loc1",
            EvalSplit::Val,
            "val_loc_1",
            "fam_va_loc1",
            "en",
            "which city is Amsterdam in and its timezone",
            Some("location.resolve"),
            json!({"query": "Amsterdam"}),
            false,
            false,
            0.60,
        ),
        ex(
            "va-cn1",
            EvalSplit::Val,
            "val_cal_next_1",
            "fam_va_cn1",
            "en",
            "tell me my next scheduled appointment",
            Some("calendar.next_event"),
            json!({}),
            false,
            false,
            0.65,
        ),
        ex(
            "va-cl1",
            EvalSplit::Val,
            "val_cal_list_1",
            "fam_va_cl1",
            "en",
            "show all meetings on Tuesday",
            Some("calendar.list_events"),
            json!({"date": "2025-12-09"}),
            false,
            false,
            0.75,
        ),
        ex(
            "va-cc1",
            EvalSplit::Val,
            "val_cal_create_1",
            "fam_va_cc1",
            "en",
            "create a meeting called Vendor Alignment tomorrow at 16:00",
            Some("calendar.create_event"),
            json!({"title": "Vendor Alignment", "start_time": "2025-12-05T16:00:00Z"}),
            false,
            false,
            0.90,
        ),
        ex(
            "va-es1",
            EvalSplit::Val,
            "val_email_search_1",
            "fam_va_es1",
            "en",
            "any unread messages from Claire about shipping",
            Some("email.search"),
            json!({"unread_only": true, "from": "Claire", "query": "shipping"}),
            false,
            false,
            0.75,
        ),
        ex(
            "va-ew1",
            EvalSplit::Val,
            "val_email_send_1",
            "fam_va_ew1",
            "en",
            "compose an email to nina@example.com subject quarterly wrap saying ready to publish",
            Some("email.send"),
            json!({"to": "nina@example.com", "subject": "quarterly wrap", "body": "ready to publish"}),
            false,
            false,
            0.95,
        ),
        ex(
            "va-co1",
            EvalSplit::Val,
            "val_contacts_1",
            "fam_va_co1",
            "en",
            "get contact info for Hannah Lee",
            Some("contacts.search"),
            json!({"query": "Hannah Lee"}),
            false,
            false,
            0.75,
        ),
        ex(
            "va-fi1",
            EvalSplit::Val,
            "val_files_1",
            "fam_va_fi1",
            "en",
            "find documents in Archive about lease agreement",
            Some("files.search"),
            json!({"folder": "Archive", "query": "lease agreement"}),
            false,
            false,
            0.75,
        ),
        ex(
            "va-fl1",
            EvalSplit::Val,
            "val_flights_1",
            "fam_va_fl1",
            "en",
            "find airline flights from Dallas to Phoenix tomorrow",
            Some("travel.search_flights"),
            json!({"origin": "Dallas", "destination": "Phoenix", "date": "2025-12-05"}),
            false,
            false,
            0.75,
        ),
        ex(
            "va-ce1",
            EvalSplit::Val,
            "val_calc_eval_1",
            "fam_va_ce1",
            "en",
            "calculate 640 divided by 16",
            Some("calc.evaluate"),
            json!({"expression": "640 / 16"}),
            false,
            false,
            0.85,
        ),
        ex(
            "va-cu1",
            EvalSplit::Val,
            "val_calc_unit_1",
            "fam_va_cu1",
            "en",
            "convert 20 liters to gallons",
            Some("calc.convert_units"),
            json!({"value": 20.0, "from_unit": "liters", "to_unit": "gallons"}),
            false,
            false,
            0.85,
        ),
        ex(
            "va-nt1",
            EvalSplit::Val,
            "val_no_tool_1",
            "fam_va_nt1",
            "en",
            "good afternoon I appreciate the quick response",
            None,
            json!({}),
            false,
            false,
            0.50,
        ),
        ex(
            "va-nt2",
            EvalSplit::Val,
            "val_no_tool_2",
            "fam_va_nt2",
            "en",
            "stop do not search my inbox right now",
            None,
            json!({}),
            false,
            true,
            0.50,
        ),
        ex(
            "va-nt3",
            EvalSplit::Val,
            "val_no_tool_3",
            "fam_va_nt3",
            "en",
            "summarize the difference between TCP and UDP briefly",
            None,
            json!({}),
            false,
            false,
            0.50,
        ),
        ex(
            "te-w1",
            EvalSplit::HeldOutTest,
            "test_weather_1",
            "fam_te_w1",
            "en",
            "do I need an umbrella in Vancouver tomorrow",
            Some("weather.forecast"),
            json!({"location": "Vancouver", "date": "2025-12-05"}),
            false,
            false,
            0.75,
        ),
        ex(
            "te-w2",
            EvalSplit::HeldOutTest,
            "test_weather_2",
            "fam_te_w2",
            "en",
            "give me the forecast for Zurich in celsius today",
            Some("weather.forecast"),
            json!({"location": "Zurich", "units": "celsius", "date": "2025-12-04"}),
            false,
            false,
            0.75,
        ),
        ex(
            "te-w3",
            EvalSplit::HeldOutTest,
            "test_weather_3",
            "fam_te_w3",
            "en",
            "check temperature in Sydney actually Singapore tomorrow",
            Some("weather.forecast"),
            json!({"location": "Singapore", "date": "2025-12-05"}),
            true,
            false,
            0.90,
        ),
        ex(
            "te-w4",
            EvalSplit::HeldOutTest,
            "test_weather_4",
            "fam_te_w4",
            "pt",
            "previsao de temperatura em Coimbra na verdade em Faro hoje",
            Some("weather.forecast"),
            json!({"location": "Faro", "date": "2025-12-04"}),
            true,
            false,
            0.90,
        ),
        ex(
            "te-loc1",
            EvalSplit::HeldOutTest,
            "test_loc_1",
            "fam_te_loc1",
            "en",
            "disambiguate location Springfield and show coordinates",
            Some("location.resolve"),
            json!({"query": "Springfield"}),
            false,
            false,
            0.50,
        ),
        ex(
            "te-loc2",
            EvalSplit::HeldOutTest,
            "test_loc_2",
            "fam_te_loc2",
            "en",
            "resolve Montreal timezone and city info",
            Some("location.resolve"),
            json!({"query": "Montreal"}),
            false,
            false,
            0.50,
        ),
        ex(
            "te-loc3",
            EvalSplit::HeldOutTest,
            "test_loc_3",
            "fam_te_loc3",
            "en",
            "locate Prague on the map",
            Some("location.resolve"),
            json!({"query": "Prague"}),
            false,
            false,
            0.50,
        ),
        ex(
            "te-cn1",
            EvalSplit::HeldOutTest,
            "test_cal_next_1",
            "fam_te_cn1",
            "en",
            "remind me when my next meeting starts",
            Some("calendar.next_event"),
            json!({}),
            false,
            false,
            0.65,
        ),
        ex(
            "te-cn2",
            EvalSplit::HeldOutTest,
            "test_cal_next_2",
            "fam_te_cn2",
            "pt",
            "mostra o meu proximo compromisso na agenda hoje",
            Some("calendar.next_event"),
            json!({"date": "2025-12-04"}),
            false,
            false,
            0.75,
        ),
        ex(
            "te-cl1",
            EvalSplit::HeldOutTest,
            "test_cal_list_1",
            "fam_te_cl1",
            "en",
            "what meetings are on my schedule on Wednesday",
            Some("calendar.list_events"),
            json!({"date": "2025-12-10"}),
            false,
            false,
            0.85,
        ),
        ex(
            "te-cl2",
            EvalSplit::HeldOutTest,
            "test_cal_list_2",
            "fam_te_cl2",
            "en",
            "list every calendar event next week",
            Some("calendar.list_events"),
            json!({"range": "next_week"}),
            false,
            false,
            0.75,
        ),
        ex(
            "te-cc1",
            EvalSplit::HeldOutTest,
            "test_cal_create_1",
            "fam_te_cc1",
            "en",
            "book a meeting titled Architecture Review on Monday at 13:30",
            Some("calendar.create_event"),
            json!({"title": "Architecture Review", "start_time": "2025-12-08T13:30:00Z"}),
            false,
            false,
            0.90,
        ),
        ex(
            "te-cc2",
            EvalSplit::HeldOutTest,
            "test_cal_create_2",
            "fam_te_cc2",
            "en",
            "schedule meeting called Security Triage tomorrow at 9am",
            Some("calendar.create_event"),
            json!({"title": "Security Triage", "start_time": "2025-12-05T09:00:00Z"}),
            false,
            false,
            0.90,
        ),
        ex(
            "te-es1",
            EvalSplit::HeldOutTest,
            "test_email_search_1",
            "fam_te_es1",
            "en",
            "look for unread emails from Marcus about deployment",
            Some("email.search"),
            json!({"unread_only": true, "from": "Marcus", "query": "deployment"}),
            false,
            false,
            0.75,
        ),
        ex(
            "te-es2",
            EvalSplit::HeldOutTest,
            "test_email_search_2",
            "fam_te_es2",
            "en",
            "find messages from finance@corp.io regarding reimbursement",
            Some("email.search"),
            json!({"from": "finance@corp.io", "query": "reimbursement"}),
            false,
            false,
            0.80,
        ),
        ex(
            "te-es3",
            EvalSplit::HeldOutTest,
            "test_email_search_3",
            "fam_te_es3",
            "en",
            "check inbox for recent emails mentioning compliance",
            Some("email.search"),
            json!({"query": "compliance"}),
            false,
            false,
            0.85,
        ),
        ex(
            "te-ew1",
            EvalSplit::HeldOutTest,
            "test_email_send_1",
            "fam_te_ew1",
            "en",
            "send mail to priya@acme.org subject release notes saying deployment finished cleanly",
            Some("email.send"),
            json!({"to": "priya@acme.org", "subject": "release notes", "body": "deployment finished cleanly"}),
            false,
            false,
            0.95,
        ),
        ex(
            "te-ew2",
            EvalSplit::HeldOutTest,
            "test_email_send_2",
            "fam_te_ew2",
            "pt",
            "manda um email para carlos@acme.org assunto proposta a dizer aprovado pelo cliente",
            Some("email.send"),
            json!({"to": "carlos@acme.org", "subject": "proposta", "body": "aprovado pelo cliente"}),
            false,
            false,
            0.95,
        ),
        ex(
            "te-co1",
            EvalSplit::HeldOutTest,
            "test_contacts_1",
            "fam_te_co1",
            "en",
            "pull up contact details for Elena Rossi",
            Some("contacts.search"),
            json!({"query": "Elena Rossi"}),
            false,
            false,
            0.75,
        ),
        ex(
            "te-co2",
            EvalSplit::HeldOutTest,
            "test_contacts_2",
            "fam_te_co2",
            "en",
            "what is Omar's phone number in the directory",
            Some("contacts.search"),
            json!({"query": "Omar"}),
            false,
            false,
            0.55,
        ),
        ex(
            "te-co3",
            EvalSplit::HeldOutTest,
            "test_contacts_3",
            "fam_te_co3",
            "en",
            "who is Liam Brooks in my contacts",
            Some("contacts.search"),
            json!({"query": "Liam Brooks"}),
            false,
            false,
            0.65,
        ),
        ex(
            "te-fi1",
            EvalSplit::HeldOutTest,
            "test_files_1",
            "fam_te_fi1",
            "en",
            "search the Legal folder for vendor agreement",
            Some("files.search"),
            json!({"folder": "Legal", "query": "vendor agreement"}),
            false,
            false,
            0.75,
        ),
        ex(
            "te-fi2",
            EvalSplit::HeldOutTest,
            "test_files_2",
            "fam_te_fi2",
            "en",
            "find spreadsheets in Reports about quarterly revenue",
            Some("files.search"),
            json!({"folder": "Reports", "query": "quarterly revenue"}),
            false,
            false,
            0.75,
        ),
        ex(
            "te-fi3",
            EvalSplit::HeldOutTest,
            "test_files_3",
            "fam_te_fi3",
            "en",
            "open the migration playbook document in Engineering",
            Some("files.search"),
            json!({"query": "migration playbook", "folder": "Engineering"}),
            false,
            false,
            0.80,
        ),
        ex(
            "te-fl1",
            EvalSplit::HeldOutTest,
            "test_flights_1",
            "fam_te_fl1",
            "en",
            "find roundtrip flights from Toronto to Barcelona on Monday",
            Some("travel.search_flights"),
            json!({"origin": "Toronto", "destination": "Barcelona", "date": "2025-12-08"}),
            false,
            false,
            0.75,
        ),
        ex(
            "te-fl2",
            EvalSplit::HeldOutTest,
            "test_flights_2",
            "fam_te_fl2",
            "en",
            "search airfare from LHR to CDG in business class under 650",
            Some("travel.search_flights"),
            json!({"origin": "LHR", "destination": "CDG", "cabin": "business", "max_price": 650.0}),
            false,
            false,
            0.75,
        ),
        ex(
            "te-fl3",
            EvalSplit::HeldOutTest,
            "test_flights_3",
            "fam_te_fl3",
            "en",
            "fly from Houston to Atlanta actually Miami tomorrow",
            Some("travel.search_flights"),
            json!({"origin": "Houston", "destination": "Miami", "date": "2025-12-05"}),
            true,
            false,
            0.90,
        ),
        ex(
            "te-ce1",
            EvalSplit::HeldOutTest,
            "test_calc_eval_1",
            "fam_te_ce1",
            "en",
            "compute 15% of 820 for the dinner tip",
            Some("calc.evaluate"),
            json!({"expression": "15% of 820"}),
            false,
            false,
            0.50,
        ),
        ex(
            "te-ce2",
            EvalSplit::HeldOutTest,
            "test_calc_eval_2",
            "fam_te_ce2",
            "en",
            "evaluate (140 + 60) / 5",
            Some("calc.evaluate"),
            json!({"expression": "(140 + 60) / 5"}),
            false,
            false,
            0.85,
        ),
        ex(
            "te-ce3",
            EvalSplit::HeldOutTest,
            "test_calc_eval_3",
            "fam_te_ce3",
            "en",
            "how much is 36 multiplied by 14",
            Some("calc.evaluate"),
            json!({"expression": "36 * 14"}),
            false,
            false,
            0.85,
        ),
        ex(
            "te-cu1",
            EvalSplit::HeldOutTest,
            "test_calc_unit_1",
            "fam_te_cu1",
            "en",
            "convert 42 km to miles",
            Some("calc.convert_units"),
            json!({"value": 42.0, "from_unit": "km", "to_unit": "miles"}),
            false,
            false,
            0.85,
        ),
        ex(
            "te-cu2",
            EvalSplit::HeldOutTest,
            "test_calc_unit_2",
            "fam_te_cu2",
            "en",
            "convert 85 pounds into kilograms",
            Some("calc.convert_units"),
            json!({"value": 85.0, "from_unit": "pounds", "to_unit": "kg"}),
            false,
            false,
            0.85,
        ),
        ex(
            "te-cu3",
            EvalSplit::HeldOutTest,
            "test_calc_unit_3",
            "fam_te_cu3",
            "en",
            "convert 30 celsius to fahrenheit",
            Some("calc.convert_units"),
            json!({"value": 30.0, "from_unit": "celsius", "to_unit": "fahrenheit"}),
            false,
            false,
            0.85,
        ),
        ex(
            "te-nt1",
            EvalSplit::HeldOutTest,
            "test_no_tool_1",
            "fam_te_nt1",
            "en",
            "what causes northern lights in the winter sky",
            None,
            json!({}),
            false,
            false,
            0.50,
        ),
        ex(
            "te-nt2",
            EvalSplit::HeldOutTest,
            "test_no_tool_2",
            "fam_te_nt2",
            "en",
            "draft a short thank you note in my head",
            None,
            json!({}),
            false,
            false,
            0.50,
        ),
        ex(
            "te-nt3",
            EvalSplit::HeldOutTest,
            "test_no_tool_3",
            "fam_te_nt3",
            "en",
            "never mind skip the flight search for Boston",
            None,
            json!({}),
            false,
            true,
            0.50,
        ),
        ex(
            "te-nt4",
            EvalSplit::HeldOutTest,
            "test_no_tool_4",
            "fam_te_nt4",
            "en",
            "scratch that don't schedule any meeting",
            None,
            json!({}),
            false,
            true,
            0.50,
        ),
        ex(
            "te-nt5",
            EvalSplit::HeldOutTest,
            "test_no_tool_5",
            "fam_te_nt5",
            "pt",
            "muito obrigado pela explicacao clara",
            None,
            json!({}),
            false,
            false,
            0.50,
        ),
        ex(
            "te-nt6",
            EvalSplit::HeldOutTest,
            "test_no_tool_6",
            "fam_te_nt6",
            "pt",
            "cancela nao envies o email para a Ana",
            None,
            json!({}),
            false,
            true,
            0.50,
        ),
        ex(
            "un-p1",
            EvalSplit::UnseenTools,
            "unseen_prod_1",
            "fam_un_p1",
            "en",
            "search the product catalog for wireless headphones under $150",
            Some("products.search"),
            json!({"query": "wireless headphones", "max_price": 150.0}),
            false,
            false,
            0.75,
        ),
        ex(
            "un-p2",
            EvalSplit::UnseenTools,
            "unseen_prod_2",
            "fam_un_p2",
            "en",
            "search products in electronics for ergonomic keyboard in stock",
            Some("products.search"),
            json!({"query": "ergonomic keyboard", "category": "electronics", "in_stock_only": true}),
            false,
            false,
            0.75,
        ),
        ex(
            "un-p3",
            EvalSplit::UnseenTools,
            "unseen_prod_3",
            "fam_un_p3",
            "en",
            "browse product catalog items for standing desk in furniture under 600",
            Some("products.search"),
            json!({"query": "standing desk", "category": "furniture", "max_price": 600.0}),
            false,
            false,
            0.75,
        ),
        ex(
            "un-p4",
            EvalSplit::UnseenTools,
            "unseen_prod_4",
            "fam_un_p4",
            "en",
            "search catalog products for noise cancelling microphone in audio",
            Some("products.search"),
            json!({"query": "noise cancelling microphone", "category": "audio"}),
            false,
            false,
            0.75,
        ),
        ex(
            "un-t1",
            EvalSplit::UnseenTools,
            "unseen_tkt_1",
            "fam_un_t1",
            "en",
            "look up customer support ticket TKT-1042 status",
            Some("tickets.lookup"),
            json!({"ticket_id": "TKT-1042"}),
            false,
            false,
            0.75,
        ),
        ex(
            "un-t2",
            EvalSplit::UnseenTools,
            "unseen_tkt_2",
            "fam_un_t2",
            "en",
            "check open support tickets about billing outage",
            Some("tickets.lookup"),
            json!({"status": "open", "query": "billing outage"}),
            false,
            false,
            0.75,
        ),
        ex(
            "un-t3",
            EvalSplit::UnseenTools,
            "unseen_tkt_3",
            "fam_un_t3",
            "en",
            "lookup issue tracking ticket INC-889 status",
            Some("tickets.lookup"),
            json!({"ticket_id": "INC-889"}),
            false,
            false,
            0.75,
        ),
        ex(
            "un-t4",
            EvalSplit::UnseenTools,
            "unseen_tkt_4",
            "fam_un_t4",
            "en",
            "find pending support tickets regarding login timeout",
            Some("tickets.lookup"),
            json!({"status": "pending", "query": "login timeout"}),
            false,
            false,
            0.75,
        ),
        ex(
            "un-s1",
            EvalSplit::UnseenTools,
            "unseen_stk_1",
            "fam_un_s1",
            "en",
            "get the stock market ticker quote for AAPL",
            Some("stocks.quote"),
            json!({"ticker": "AAPL"}),
            false,
            false,
            0.85,
        ),
        ex(
            "un-s2",
            EvalSplit::UnseenTools,
            "unseen_stk_2",
            "fam_un_s2",
            "en",
            "fetch real-time equity quote for ticker MSFT",
            Some("stocks.quote"),
            json!({"ticker": "MSFT"}),
            false,
            false,
            0.85,
        ),
        ex(
            "un-s3",
            EvalSplit::UnseenTools,
            "unseen_stk_3",
            "fam_un_s3",
            "en",
            "check stock ticker price for NVDA",
            Some("stocks.quote"),
            json!({"ticker": "NVDA"}),
            false,
            false,
            0.85,
        ),
        ex(
            "un-s4",
            EvalSplit::UnseenTools,
            "unseen_stk_4",
            "fam_un_s4",
            "en",
            "real-time stock market quote ticker GOOG",
            Some("stocks.quote"),
            json!({"ticker": "GOOG"}),
            false,
            false,
            0.85,
        ),
        ex(
            "un-nt1",
            EvalSplit::UnseenTools,
            "unseen_no_tool_1",
            "fam_un_nt1",
            "en",
            "never mind cancel the support ticket lookup",
            None,
            json!({}),
            false,
            true,
            0.50,
        ),
        ex(
            "un-nt2",
            EvalSplit::UnseenTools,
            "unseen_no_tool_2",
            "fam_un_nt2",
            "en",
            "don't check the stock market quote right now",
            None,
            json!({}),
            false,
            true,
            0.50,
        ),
        ex(
            "un-nt3",
            EvalSplit::UnseenTools,
            "unseen_no_tool_3",
            "fam_un_nt3",
            "en",
            "how do compound interest and dividends work conceptually",
            None,
            json!({}),
            false,
            false,
            0.50,
        ),
    ];

    EvalDataset {
        catalog,
        seen_tools,
        unseen_tools,
        examples,
    }
}

#[cfg(test)]
mod ranking;
#[cfg(test)]
mod readiness;
