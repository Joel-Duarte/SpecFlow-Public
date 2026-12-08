use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use serde_json::{Map, Value};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::canonicalize::canonicalize_value_with_policy;
use crate::config::PredictionConfig;
use crate::policy::{PolicyEngine, SpeculativeDecision, ToolEquivalencePolicy};
use crate::predict::l0::{
    CompiledSchemaValidator, build_generic_args_with_normalized, predict_l0_with_normalized,
    validate_args_against_schema,
};
use crate::predict::retriever::{FlatPostingTable, SchemaRetriever};
use crate::predict::slots::{
    ArgValueState, ExtractedSlots, contains_phrase, extract_slots, extract_slots_with_normalized,
    latest_correction_tail, normalize_for_match, tokenize_words,
};
use crate::traits::{ArgumentResolver, PredictionInput, Predictor};
use crate::types::{Candidate, CanonicalArgs, SessionId, ToolId, ToolSpec};

pub const NO_TOOL_CLASS: &str = "NO_TOOL";
pub const FEATURE_BUCKETS: usize = 1 << 16;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct L1ModelWeights {
    pub buckets: usize,
    pub classes: Vec<String>,
    pub temperature: f32,
    pub class_weights: Vec<BTreeMap<u32, f32>>,
    pub class_bias: Vec<f32>,
    pub readiness_weights: BTreeMap<u32, f32>,
    pub readiness_bias: f32,
    pub stability_weights: BTreeMap<u32, f32>,
    pub stability_bias: f32,
    pub remaining_ms_weights: BTreeMap<u32, f32>,
    pub remaining_ms_bias: f32,
}

impl L1ModelWeights {
    pub fn empty(classes: Vec<String>) -> Self {
        let num_classes = classes.len();
        Self {
            buckets: FEATURE_BUCKETS,
            classes,
            temperature: 1.0,
            class_weights: vec![BTreeMap::new(); num_classes],
            class_bias: vec![0.0; num_classes],
            readiness_weights: BTreeMap::new(),
            readiness_bias: 0.0,
            stability_weights: BTreeMap::new(),
            stability_bias: 0.5,
            remaining_ms_weights: BTreeMap::new(),
            remaining_ms_bias: 600.0,
        }
    }

    pub fn to_json_string(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    pub fn from_json_str(raw: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(raw)
    }

    pub fn predict_logits(&self, features: &[(u32, f32)]) -> Vec<f32> {
        let mut logits = Vec::with_capacity(self.classes.len());
        for (idx, weights) in self.class_weights.iter().enumerate() {
            let mut score = self.class_bias.get(idx).copied().unwrap_or(0.0);
            for &(bucket, val) in features {
                if let Some(&w) = weights.get(&bucket) {
                    score += w * val;
                }
            }
            logits.push(score);
        }
        logits
    }

    pub fn predict_probs(&self, features: &[(u32, f32)]) -> Vec<f32> {
        let logits = self.predict_logits(features);
        softmax_with_temperature(&logits, self.temperature)
    }

    pub fn predict_readiness(&self, features: &[(u32, f32)]) -> f32 {
        sigmoid(dot_sparse(
            &self.readiness_weights,
            self.readiness_bias,
            features,
        ))
    }

    pub fn predict_stability(&self, features: &[(u32, f32)]) -> f32 {
        sigmoid(dot_sparse(
            &self.stability_weights,
            self.stability_bias,
            features,
        ))
    }

    pub fn predict_remaining_ms(&self, features: &[(u32, f32)], is_final: bool) -> u32 {
        if is_final {
            return 0;
        }
        let raw = dot_sparse(&self.remaining_ms_weights, self.remaining_ms_bias, features);
        raw.clamp(0.0, 4000.0) as u32
    }
}

pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf29ce484222325;
    const PRIME: u64 = 0x100000001b3;
    let mut hash = OFFSET_BASIS;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

#[inline]
fn fnv1a_feed(mut hash: u64, bytes: &[u8]) -> u64 {
    const PRIME: u64 = 0x100000001b3;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

#[inline]
fn push_hashed_prefixed(
    out: &mut Vec<(u32, f32)>,
    mask_buckets: u64,
    prefix: &[u8],
    bytes: &[u8],
    weight: f32,
) {
    let h = fnv1a_feed(fnv1a_feed(0xcbf29ce484222325, prefix), bytes);
    let bucket = (h % mask_buckets) as u32;
    let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
    out.push((bucket, sign * weight));
}

#[inline]
fn push_hashed_literal(out: &mut Vec<(u32, f32)>, mask_buckets: u64, key: &[u8], weight: f32) {
    let h = fnv1a_64(key);
    let bucket = (h % mask_buckets) as u32;
    let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
    out.push((bucket, sign * weight));
}

pub fn extract_hashed_features(
    text: &str,
    slots: &ExtractedSlots,
    buckets: usize,
) -> Vec<(u32, f32)> {
    let normalized = normalize_for_match(text);
    let words = tokenize_words(&normalized);
    let mut out = Vec::with_capacity(words.len() * 8 + 16);
    extract_hashed_features_into(&words, slots, buckets, &mut out);
    out
}

pub(crate) fn extract_hashed_features_into(
    words: &[&str],
    slots: &ExtractedSlots,
    buckets: usize,
    out: &mut Vec<(u32, f32)>,
) {
    out.clear();
    let mask_buckets = buckets.max(1) as u64;

    for &word in words {
        push_hashed_prefixed(out, mask_buckets, b"w:", word.as_bytes(), 1.0);
        if word.is_ascii() {
            let bytes = word.as_bytes();
            for (n, prefix) in [(3usize, &b"c3:"[..]), (4, &b"c4:"[..]), (5, &b"c5:"[..])] {
                if bytes.len() >= n {
                    for win in bytes.windows(n) {
                        push_hashed_prefixed(out, mask_buckets, prefix, win, 0.35);
                    }
                }
            }
        } else {
            let chars: Vec<char> = word.chars().collect();
            let mut buf = [0u8; 20];
            for (n, prefix) in [(3usize, &b"c3:"[..]), (4, &b"c4:"[..]), (5, &b"c5:"[..])] {
                if chars.len() >= n {
                    for win in chars.windows(n) {
                        let mut pos = 0;
                        for &ch in win {
                            let encoded = ch.encode_utf8(&mut buf[pos..]);
                            pos += encoded.len();
                        }
                        push_hashed_prefixed(out, mask_buckets, prefix, &buf[..pos], 0.35);
                    }
                }
            }
        }
    }

    for pair in words.windows(2) {
        let h = fnv1a_feed(
            fnv1a_feed(
                fnv1a_feed(fnv1a_feed(0xcbf29ce484222325, b"b:"), pair[0].as_bytes()),
                b"_",
            ),
            pair[1].as_bytes(),
        );
        let bucket = (h % mask_buckets) as u32;
        let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
        out.push((bucket, sign * 1.2));
    }

    let len_key: &[u8] = match words.len() {
        0..=2 => b"len:xs",
        3..=5 => b"len:sm",
        6..=9 => b"len:md",
        _ => b"len:lg",
    };
    push_hashed_literal(out, mask_buckets, len_key, 0.8);

    if slots.location.is_some() {
        push_hashed_literal(out, mask_buckets, b"slot:location", 1.2);
    }
    if slots.date.is_some() {
        push_hashed_literal(out, mask_buckets, b"slot:date", 1.2);
    }
    if slots.range.is_some() {
        push_hashed_literal(out, mask_buckets, b"slot:range", 1.0);
    }
    if slots.time.is_some() {
        push_hashed_literal(out, mask_buckets, b"slot:time", 1.0);
    }
    if slots.recipient.is_some() {
        push_hashed_literal(out, mask_buckets, b"slot:recipient", 1.2);
    }
    if slots.subject.is_some() {
        push_hashed_literal(out, mask_buckets, b"slot:subject", 0.8);
    }
    if slots.body.is_some() {
        push_hashed_literal(out, mask_buckets, b"slot:body", 0.8);
    }
    if slots.person_name.is_some() {
        push_hashed_literal(out, mask_buckets, b"slot:person_name", 1.1);
    }
    if slots.email_from.is_some() {
        push_hashed_literal(out, mask_buckets, b"slot:email_from", 1.1);
    }
    if slots.unread_only {
        push_hashed_literal(out, mask_buckets, b"flag:unread_only", 1.2);
    }
    if slots.search_query.is_some() {
        push_hashed_literal(out, mask_buckets, b"slot:search_query", 0.9);
    }
    if slots.folder.is_some() {
        push_hashed_literal(out, mask_buckets, b"slot:folder", 1.2);
    }
    if slots.origin.is_some() {
        push_hashed_literal(out, mask_buckets, b"slot:origin", 1.2);
    }
    if slots.destination.is_some() {
        push_hashed_literal(out, mask_buckets, b"slot:destination", 1.2);
    }
    if slots.cabin.is_some() {
        push_hashed_literal(out, mask_buckets, b"slot:cabin", 0.9);
    }
    if slots.max_price.is_some() {
        push_hashed_literal(out, mask_buckets, b"slot:max_price", 0.9);
    }
    if slots.expression.is_some() {
        push_hashed_literal(out, mask_buckets, b"slot:expression", 1.4);
    }
    if slots.unit_value.is_some() && slots.from_unit.is_some() {
        push_hashed_literal(out, mask_buckets, b"slot:unit_conversion", 1.4);
    }
    if slots.event_title.is_some() {
        push_hashed_literal(out, mask_buckets, b"slot:event_title", 1.1);
    }
    if slots.identifier_token.is_some() {
        push_hashed_literal(out, mask_buckets, b"slot:identifier_token", 1.0);
    }
    if slots.in_stock_only {
        push_hashed_literal(out, mask_buckets, b"flag:in_stock_only", 1.0);
    }
    if slots.units.is_some() {
        push_hashed_literal(out, mask_buckets, b"slot:units", 0.8);
    }
    if slots.negated {
        push_hashed_literal(out, mask_buckets, b"flag:negated", 2.0);
    }
    if slots.had_correction {
        push_hashed_literal(out, mask_buckets, b"flag:correction", 1.5);
    }

    if out.is_empty() {
        return;
    }

    out.sort_unstable_by_key(|&(k, _)| k);
    let mut write = 0;
    for read in 1..out.len() {
        if out[read].0 == out[write].0 {
            out[write].1 += out[read].1;
        } else {
            write += 1;
            out[write] = out[read];
        }
    }
    out.truncate(write + 1);

    let norm = out.iter().map(|&(_, v)| v * v).sum::<f32>().sqrt().max(1.0);
    let inv_norm = 1.0 / norm;
    for (_, v) in out.iter_mut() {
        *v *= inv_norm;
    }
}

pub fn softmax_with_temperature(logits: &[f32], temperature: f32) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let temp = temperature.max(0.05);
    let scaled: Vec<f32> = logits.iter().map(|&x| x / temp).collect();
    let max_val = scaled.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scaled.iter().map(|&x| (x - max_val).exp()).collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
    exps.into_iter().map(|e| e / sum).collect()
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn dot_sparse(weights: &BTreeMap<u32, f32>, bias: f32, features: &[(u32, f32)]) -> f32 {
    let mut acc = bias;
    for &(bucket, val) in features {
        if let Some(&w) = weights.get(&bucket) {
            acc += w * val;
        }
    }
    acc
}

#[derive(Debug, Default)]
struct SessionState {
    last_turn: u64,
    last_revision: u64,
    stable_counts: HashMap<(ToolId, CanonicalArgs), u32>,
    last_location: Option<String>,
    last_date: Option<String>,
    last_person: Option<String>,
}

struct CompiledL1 {
    num_classes: usize,
    temperature: f32,
    class_index: HashMap<String, usize>,
    class_bias: Vec<f32>,
    readiness_bias: f32,
    stability_bias: f32,
    remaining_ms_bias: f32,
    bucket_postings: FlatPostingTable,
}

impl CompiledL1 {
    fn from_weights(w: &L1ModelWeights) -> Self {
        let num_classes = w.classes.len();
        let mut class_index = HashMap::with_capacity(num_classes);
        let mut postings: HashMap<u64, Vec<(u16, f32)>> = HashMap::new();
        for (c_idx, cw) in w.class_weights.iter().enumerate() {
            if let Some(name) = w.classes.get(c_idx) {
                class_index.insert(name.clone(), c_idx);
            }
            let Ok(target) = u16::try_from(c_idx) else {
                continue;
            };
            for (&bucket, &weight) in cw {
                postings
                    .entry(u64::from(bucket))
                    .or_default()
                    .push((target, weight));
            }
        }
        let r_idx = num_classes as u16;
        for (&bucket, &weight) in &w.readiness_weights {
            postings
                .entry(u64::from(bucket))
                .or_default()
                .push((r_idx, weight));
        }
        let s_idx = (num_classes + 1) as u16;
        for (&bucket, &weight) in &w.stability_weights {
            postings
                .entry(u64::from(bucket))
                .or_default()
                .push((s_idx, weight));
        }
        let rem_idx = (num_classes + 2) as u16;
        for (&bucket, &weight) in &w.remaining_ms_weights {
            postings
                .entry(u64::from(bucket))
                .or_default()
                .push((rem_idx, weight));
        }
        let mut class_bias = vec![0.0_f32; num_classes];
        for (i, &b) in w.class_bias.iter().take(num_classes).enumerate() {
            class_bias[i] = b;
        }
        let mut table = FlatPostingTable::default();
        table.build_from_map(postings);
        Self {
            num_classes,
            temperature: w.temperature,
            class_index,
            class_bias,
            readiness_bias: w.readiness_bias,
            stability_bias: w.stability_bias,
            remaining_ms_bias: w.remaining_ms_bias,
            bucket_postings: table,
        }
    }

    fn evaluate_into(
        &self,
        features: &[(u32, f32)],
        is_final: bool,
        probs_out: &mut Vec<f32>,
    ) -> (f32, f32, u32) {
        let n = self.num_classes;
        let mut stack_acc = [0.0_f32; 67];
        let mut heap_acc: Vec<f32> = if n + 3 > 67 {
            vec![0.0; n + 3]
        } else {
            Vec::new()
        };
        let acc: &mut [f32] = if n + 3 <= 67 {
            &mut stack_acc[..n + 3]
        } else {
            &mut heap_acc[..]
        };
        acc[..n].copy_from_slice(&self.class_bias);
        acc[n] = self.readiness_bias;
        acc[n + 1] = self.stability_bias;
        acc[n + 2] = self.remaining_ms_bias;

        for &(bucket, val) in features {
            if let Some(list) = self.bucket_postings.get(u64::from(bucket)) {
                for &(target, weight) in list {
                    let idx = target as usize;
                    if idx < acc.len() {
                        acc[idx] += weight * val;
                    }
                }
            }
        }

        softmax_with_temperature_into(&acc[..n], self.temperature, probs_out);
        let readiness = sigmoid(acc[n]);
        let stability = sigmoid(acc[n + 1]);
        let remaining_ms = if is_final {
            0
        } else {
            acc[n + 2].clamp(0.0, 4000.0) as u32
        };
        (readiness, stability, remaining_ms)
    }
}

fn softmax_with_temperature_into(logits: &[f32], temperature: f32, out: &mut Vec<f32>) {
    out.clear();
    if logits.is_empty() {
        return;
    }
    let inv_temp = 1.0 / temperature.max(0.05);
    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f32;
    for &l in logits {
        let e = ((l - max_logit) * inv_temp).exp();
        out.push(e);
        sum += e;
    }
    if sum > 0.0 {
        let inv_sum = 1.0 / sum;
        for v in out.iter_mut() {
            *v *= inv_sum;
        }
    }
}

pub struct MicroPredictor {
    config: PredictionConfig,
    catalog: Vec<ToolSpec>,
    validators: Vec<Option<CompiledSchemaValidator>>,
    catalog_version: u64,
    retriever: SchemaRetriever,
    l1: Option<L1ModelWeights>,
    compiled_l1: Option<CompiledL1>,
    sessions: HashMap<SessionId, SessionState>,
    policy: Option<Arc<PolicyEngine>>,
    argument_resolver: Option<Arc<dyn ArgumentResolver>>,
    feature_buf: Vec<(u32, f32)>,
    probs_buf: Vec<f32>,
    ret_hashes_buf: Vec<u64>,
    ret_scores_buf: Vec<f32>,
    ret_scored_buf: Vec<(usize, f32)>,
    counts_scratch: HashMap<(ToolId, CanonicalArgs), u32>,
}

impl MicroPredictor {
    pub fn new(config: PredictionConfig, l1: Option<L1ModelWeights>) -> Self {
        let compiled_l1 = l1.as_ref().map(CompiledL1::from_weights);
        Self {
            config,
            catalog: Vec::new(),
            validators: Vec::new(),
            catalog_version: 0,
            retriever: SchemaRetriever::default(),
            l1,
            compiled_l1,
            sessions: HashMap::new(),
            policy: None,
            argument_resolver: None,
            feature_buf: Vec::with_capacity(128),
            probs_buf: Vec::with_capacity(64),
            ret_hashes_buf: Vec::with_capacity(128),
            ret_scores_buf: Vec::with_capacity(64),
            ret_scored_buf: Vec::with_capacity(32),
            counts_scratch: HashMap::with_capacity(8),
        }
    }

    pub fn with_policy(mut self, policy: Arc<PolicyEngine>) -> Self {
        self.policy = Some(policy);
        self
    }

    pub fn with_argument_resolver(mut self, resolver: Arc<dyn ArgumentResolver>) -> Self {
        self.argument_resolver = Some(resolver);
        self
    }

    fn tool_spec_index(&self, id: &ToolId) -> Option<usize> {
        self.catalog.binary_search_by(|spec| spec.id.cmp(id)).ok()
    }

    fn tool_spec(&self, id: &ToolId) -> Option<&ToolSpec> {
        self.tool_spec_index(id).map(|index| &self.catalog[index])
    }

    fn authorized(&self, spec: &ToolSpec, input: &PredictionInput<'_>) -> bool {
        input.auth.has_scopes(&spec.required_scopes)
            && self.policy.as_ref().is_none_or(|policy| {
                policy.is_known(&spec.id) && policy.check_auth(&spec.id, input.auth).is_ok()
            })
    }

    fn schema_candidates(&self, input: &PredictionInput<'_>) -> Vec<Candidate> {
        let delta = input.delta;
        let slots = extract_slots(&delta.text, input.now_wall);
        if !input.auth.is_identified() || slots.negated {
            return Vec::new();
        }
        let extract_schema_slots = self.config.schema_slot_extraction;
        let text = if extract_schema_slots && slots.had_correction {
            latest_correction_tail(&delta.text)
        } else {
            &delta.text
        };
        let remaining_ms = if delta.is_final { 0 } else { 350 };
        let width = self.config.max_candidates;
        let mut candidates: Vec<_> = self
            .retriever
            .retrieve_where(text, width, |id| {
                self.tool_spec(id).is_some_and(|spec| {
                    self.authorized(spec, input)
                        && self.policy.as_ref().is_none_or(|policy| {
                            matches!(
                                policy.evaluate_speculative_read(id, input.auth, None),
                                SpeculativeDecision::Dispatch(_)
                            )
                        })
                })
            })
            .into_iter()
            .flat_map(|tool| {
                let spec_idx = self.tool_spec_index(&tool.tool_id).expect("retrieved tool");
                let spec = &self.catalog[spec_idx];
                let schema = &spec.schema.input_schema;
                let Some(validator) = self.validators.get(spec_idx).and_then(|v| v.as_ref()) else {
                    return Vec::new();
                };
                schema_arguments(
                    text,
                    delta.is_final,
                    schema,
                    width,
                    extract_schema_slots,
                    |name| {
                        let static_values = self
                            .config
                            .argument_candidates
                            .get(spec.id.as_str())
                            .and_then(|arguments| arguments.get(name));
                        let mut values = static_values
                            .into_iter()
                            .flatten()
                            .take(32)
                            .cloned()
                            .collect::<Vec<_>>();
                        if let Some(resolver) = &self.argument_resolver {
                            values.extend(
                                resolver
                                    .candidates(input, spec, name, 32)
                                    .into_iter()
                                    .take(32),
                            );
                        }
                        values
                    },
                )
                .into_iter()
                .filter_map(|(values, predicted, confidence)| {
                    let ready = validator.is_valid(&values);
                    let args = CanonicalArgs::from_value(&values).ok()?;
                    let mut arg_states = candidate_argument_states(schema, &args, false, false);
                    for (name, state) in predicted {
                        arg_states.insert(name, state);
                    }
                    Some(Candidate {
                        turn: delta.turn.clone(),
                        tool: tool.tool_id.clone(),
                        arg_states,
                        args,
                        p_tool: tool.normalized_score,
                        p_args_given_tool: if ready { confidence } else { 0.2 },
                        p_stable_given_args: if delta.is_final { 0.99 } else { 0.94 },
                        ready,
                        predicted_remaining_ms: remaining_ms,
                        deadline: input
                            .now_mono
                            .saturating_add_ms(u64::from(remaining_ms) + 1500),
                    })
                })
                .collect()
            })
            .collect();
        candidates.sort_by(|a, b| {
            b.joint_confidence()
                .total_cmp(&a.joint_confidence())
                .then_with(|| a.tool.cmp(&b.tool))
                .then_with(|| a.args.as_str().cmp(b.args.as_str()))
        });
        candidates.truncate(width);
        candidates
    }

    pub fn set_l1_weights(&mut self, weights: L1ModelWeights) {
        self.compiled_l1 = Some(CompiledL1::from_weights(&weights));
        self.l1 = Some(weights);
    }

    pub fn l1_weights(&self) -> Option<&L1ModelWeights> {
        self.l1.as_ref()
    }

    pub fn predict_no_tool_prob(&self, text: &str, now_wall: DateTime<Utc>) -> f32 {
        let slots = extract_slots(text, now_wall);
        if slots.negated {
            return 0.95;
        }
        let Some(l1) = &self.l1 else {
            return 0.75;
        };
        let features = extract_hashed_features(text, &slots, l1.buckets);
        let probs = l1.predict_probs(&features);
        l1.classes
            .iter()
            .position(|c| c == NO_TOOL_CLASS)
            .and_then(|idx| probs.get(idx).copied())
            .unwrap_or(0.5)
    }

    fn estimate_remaining_ms_heuristic(text: &str, is_final: bool) -> u32 {
        if is_final {
            return 0;
        }
        let words = text.split_whitespace().count();
        match words {
            0..=2 => 1200,
            3..=5 => 750,
            6..=8 => 400,
            _ => 200,
        }
    }
}

impl Predictor for MicroPredictor {
    fn update(&mut self, input: &PredictionInput<'_>) -> Vec<Candidate> {
        let delta = input.delta;
        if delta.text.trim().is_empty() || self.catalog.is_empty() {
            return Vec::new();
        }

        if self.retriever.catalog_version() != input.catalog_version && !self.catalog.is_empty() {
            self.retriever.index(input.catalog_version, &self.catalog);
            self.catalog_version = input.catalog_version;
        }

        if self.config.backend == "schema_only" {
            return self.schema_candidates(input);
        }

        let normalized = normalize_for_match(&delta.text);
        let words = tokenize_words(&normalized);
        let mut slots = extract_slots_with_normalized(&delta.text, &normalized, input.now_wall);
        if slots.negated {
            let state = self.sessions.entry(delta.turn.session.clone()).or_default();
            state.stable_counts.clear();
            return Vec::new();
        }

        let references_prior_location = contains_phrase(&normalized, "there")
            || contains_phrase(&normalized, "that city")
            || contains_phrase(&normalized, "same place")
            || contains_phrase(&normalized, "same location");
        let references_prior_date =
            contains_phrase(&normalized, "that day") || contains_phrase(&normalized, "same day");
        let references_prior_person = contains_phrase(&normalized, "his")
            || contains_phrase(&normalized, "her")
            || contains_phrase(&normalized, "their")
            || contains_phrase(&normalized, "email")
            || contains_phrase(&normalized, "phone")
            || contains_phrase(&normalized, "number")
            || contains_phrase(&normalized, "details")
            || contains_phrase(&normalized, "card");
        let prior = self.sessions.get(&delta.turn.session);
        let inferred_location = slots.location.is_none()
            && references_prior_location
            && prior
                .and_then(|state| state.last_location.as_ref())
                .is_some();
        let inferred_date = slots.date.is_none()
            && references_prior_date
            && prior.and_then(|state| state.last_date.as_ref()).is_some();
        let inferred_person = slots.person_name.is_none()
            && references_prior_person
            && prior.and_then(|state| state.last_person.as_ref()).is_some();
        if inferred_location {
            slots.location = prior.and_then(|state| state.last_location.clone());
        }
        if inferred_date {
            slots.date = prior.and_then(|state| state.last_date.clone());
        }
        if inferred_person {
            slots.person_name = prior.and_then(|state| state.last_person.clone());
        }

        let (has_l1_probs, l1_readiness, l1_stability, remaining_ms) =
            if let (Some(l1), Some(compiled)) = (&self.l1, &self.compiled_l1) {
                extract_hashed_features_into(&words, &slots, l1.buckets, &mut self.feature_buf);
                let (r, s, rem) =
                    compiled.evaluate_into(&self.feature_buf, delta.is_final, &mut self.probs_buf);
                (true, Some(r), Some(s), rem)
            } else {
                self.probs_buf.clear();
                (
                    false,
                    None,
                    None,
                    Self::estimate_remaining_ms_heuristic(&delta.text, delta.is_final),
                )
            };
        let deadline = input
            .now_mono
            .saturating_add_ms(u64::from(remaining_ms).saturating_add(1500));

        let l0_candidates = predict_l0_with_normalized(
            &delta.text,
            &normalized,
            &words,
            &slots,
            &self.catalog,
            delta.is_final,
            Some(&self.validators),
        );
        let mut ret_words: Vec<&str> = Vec::with_capacity(16);
        let catalog_ref = &self.catalog;
        let policy_ref = &self.policy;
        let retrieved = self.retriever.retrieve_where_normalized_into(
            &normalized,
            self.config.max_candidates.saturating_add(2),
            |id| {
                catalog_ref
                    .binary_search_by(|spec| spec.id.cmp(id))
                    .ok()
                    .map(|idx| &catalog_ref[idx])
                    .is_some_and(|spec| {
                        input.auth.has_scopes(&spec.required_scopes)
                            && policy_ref.as_ref().is_none_or(|policy| {
                                policy.is_known(&spec.id)
                                    && policy.check_auth(&spec.id, input.auth).is_ok()
                            })
                    })
            },
            &mut ret_words,
            &mut self.ret_hashes_buf,
            &mut self.ret_scores_buf,
            &mut self.ret_scored_buf,
        );

        let l1_prob_for = |name: &str| -> Option<f32> {
            if !has_l1_probs {
                return None;
            }
            let compiled = self.compiled_l1.as_ref()?;
            compiled
                .class_index
                .get(name)
                .and_then(|&idx| self.probs_buf.get(idx).copied())
        };
        let p_no_tool = l1_prob_for(NO_TOOL_CLASS).unwrap_or(0.0);

        let mut merged: Vec<(Candidate, Option<f32>)> =
            Vec::with_capacity(l0_candidates.len() + retrieved.len());

        for cand in l0_candidates {
            if !self
                .tool_spec(&cand.tool)
                .is_some_and(|spec| self.authorized(spec, input))
            {
                continue;
            }
            if merged.iter().any(|(c, _)| c.tool == cand.tool) {
                continue;
            }
            let l1_p = l1_prob_for(cand.tool.as_str());
            let p_tool = match l1_p {
                Some(p) => (0.65 * cand.p_tool + 0.35 * p).clamp(0.0, 0.99),
                None => cand.p_tool,
            };
            let p_args = match l1_readiness {
                Some(r) if cand.ready => {
                    (0.75 * cand.p_args_given_tool + 0.25 * r).clamp(0.0, 0.99)
                }
                _ => cand.p_args_given_tool,
            };
            let p_stable = match l1_stability {
                Some(s) => (0.70 * cand.p_stable_given_args + 0.30 * s).clamp(0.05, 0.99),
                None => cand.p_stable_given_args,
            };
            merged.push((
                Candidate {
                    turn: delta.turn.clone(),
                    tool: cand.tool,
                    args: cand.args,
                    arg_states: Default::default(),
                    p_tool,
                    p_args_given_tool: p_args,
                    p_stable_given_args: p_stable,
                    ready: cand.ready,
                    predicted_remaining_ms: remaining_ms,
                    deadline,
                },
                None,
            ));
        }

        for ret in retrieved {
            if let Some((existing, ret_score)) =
                merged.iter_mut().find(|(c, _)| c.tool == ret.tool_id)
            {
                existing.p_tool = (existing.p_tool + 0.08 * ret.normalized_score).clamp(0.0, 0.99);
                *ret_score = Some(ret.score);
                continue;
            }
            if let Some(spec_idx) = self.tool_spec_index(&ret.tool_id) {
                let spec = &self.catalog[spec_idx];
                let validator = self.validators.get(spec_idx).and_then(|v| v.as_ref());
                let (args_val, p_args, ready) =
                    build_generic_args_with_normalized(spec, &slots, &normalized, validator);
                if let Ok(args) = CanonicalArgs::from_value(&args_val) {
                    let l1_p = l1_prob_for(spec.id.as_str());
                    let p_tool = match l1_p {
                        Some(p) => (0.55 * ret.normalized_score + 0.45 * p).clamp(0.0, 0.95),
                        None => ret.normalized_score,
                    };
                    let mut p_stable: f32 = if delta.is_final { 0.92 } else { 0.82 };
                    if slots.had_correction {
                        p_stable *= 0.72;
                    }
                    merged.push((
                        Candidate {
                            turn: delta.turn.clone(),
                            tool: spec.id.clone(),
                            args,
                            arg_states: Default::default(),
                            p_tool,
                            p_args_given_tool: p_args,
                            p_stable_given_args: p_stable.clamp(0.05, 0.99),
                            ready,
                            predicted_remaining_ms: remaining_ms,
                            deadline,
                        },
                        Some(ret.score),
                    ));
                }
            }
        }

        if has_l1_probs && p_no_tool < 0.55 {
            for (spec_idx, spec) in self.catalog.iter().enumerate() {
                if merged.iter().any(|(c, _)| c.tool == spec.id) || !self.authorized(spec, input) {
                    continue;
                }
                if let Some(l1_p) = l1_prob_for(spec.id.as_str())
                    && l1_p >= 0.45
                {
                    let validator = self.validators.get(spec_idx).and_then(|v| v.as_ref());
                    let (args_val, p_args, ready) =
                        build_generic_args_with_normalized(spec, &slots, &normalized, validator);
                    if let Ok(args) = CanonicalArgs::from_value(&args_val) {
                        let p_args_adj = match l1_readiness {
                            Some(r) if ready => (0.70 * p_args + 0.30 * r).clamp(0.0, 0.99),
                            _ => p_args,
                        };
                        let mut p_stable: f32 = match l1_stability {
                            Some(s) => {
                                let base = if delta.is_final { 0.93 } else { 0.84 };
                                (0.65 * base + 0.35 * s).clamp(0.05, 0.99)
                            }
                            None => {
                                if delta.is_final {
                                    0.92
                                } else {
                                    0.82
                                }
                            }
                        };
                        if slots.had_correction {
                            p_stable *= 0.72;
                        }
                        merged.push((
                            Candidate {
                                turn: delta.turn.clone(),
                                tool: spec.id.clone(),
                                args,
                                arg_states: Default::default(),
                                p_tool: l1_p.clamp(0.0, 0.96),
                                p_args_given_tool: p_args_adj,
                                p_stable_given_args: p_stable.clamp(0.05, 0.99),
                                ready,
                                predicted_remaining_ms: remaining_ms,
                                deadline,
                            },
                            None,
                        ));
                    }
                }
            }
        }

        let catalog = &self.catalog;
        let validators = &self.validators;
        let state = self.sessions.entry(delta.turn.session.clone()).or_default();
        if state.last_turn != delta.turn.turn {
            state.last_turn = delta.turn.turn;
            state.last_revision = 0;
            state.stable_counts.clear();
        }
        state.last_revision = delta.turn.revision;
        if delta.is_final {
            if let Some(location) = slots.location.as_ref()
                && !inferred_location
            {
                state.last_location = Some(location.clone());
            }
            if let Some(date) = slots.date.as_ref()
                && !inferred_date
            {
                state.last_date = Some(date.clone());
            }
            if let Some(person) = slots.person_name.as_ref()
                && !inferred_person
            {
                state.last_person = Some(person.clone());
            }
        }

        let mut next_counts = std::mem::take(&mut self.counts_scratch);
        next_counts.clear();
        let mut out: Vec<Candidate> = merged
            .into_iter()
            .filter_map(|(mut cand, ret_score)| {
                let known_to_l1 = l1_prob_for(cand.tool.as_str()).is_some();
                let strong_unseen_retrieval =
                    !known_to_l1 && ret_score.is_some_and(|score| score >= 2.8);
                if !strong_unseen_retrieval
                    && ((known_to_l1 && p_no_tool > 0.72 && cand.p_tool < 0.72)
                        || (p_no_tool > 0.85 && cand.p_tool < 0.70))
                {
                    return None;
                }
                if let Ok(spec_idx) = catalog.binary_search_by(|spec| spec.id.cmp(&cand.tool))
                    && let Ok(raw_args) = cand.args.to_value()
                {
                    let spec = &catalog[spec_idx];
                    let default_eq = ToolEquivalencePolicy::default();
                    let eq = self
                        .policy
                        .as_ref()
                        .map_or(&default_eq, |p| &p.policy_for(&cand.tool).equivalence);
                    let canon_val = canonicalize_value_with_policy(
                        &raw_args,
                        Some(&spec.schema.input_schema),
                        eq,
                        input.auth,
                        input.now_wall,
                    );
                    if let Ok(canon_args) = CanonicalArgs::from_value(&canon_val) {
                        cand.args = canon_args;
                    }
                    cand.ready = match validators.get(spec_idx).and_then(|v| v.as_ref()) {
                        Some(v) => v.is_valid(&canon_val),
                        None => validate_args_against_schema(&spec.schema.input_schema, &canon_val),
                    };
                    cand.arg_states = candidate_argument_states_from_value(
                        &spec.schema.input_schema,
                        &canon_val,
                        inferred_location,
                        inferred_date,
                    );
                }
                let key = (cand.tool.clone(), cand.args.clone());
                let prev = state.stable_counts.get(&key).copied().unwrap_or(0);
                let count = if slots.had_correction {
                    1
                } else {
                    prev.saturating_add(1)
                };
                next_counts.insert(key, count);

                if count >= 2 && !slots.had_correction {
                    cand.p_stable_given_args =
                        (cand.p_stable_given_args + 0.05 * (count - 1).min(3) as f32).min(0.99);
                }
                Some(cand)
            })
            .collect();
        self.counts_scratch = std::mem::replace(&mut state.stable_counts, next_counts);

        out.sort_by(|a, b| {
            b.joint_confidence()
                .total_cmp(&a.joint_confidence())
                .then_with(|| a.tool.cmp(&b.tool))
        });
        if self.config.schema_slot_extraction && p_no_tool <= 0.72 {
            let supplements = self
                .schema_candidates(input)
                .into_iter()
                .filter(|candidate| {
                    candidate.ready
                        && candidate.args.as_str() != "{}"
                        && !out.iter().any(|existing| {
                            existing.ready
                                && existing.tool == candidate.tool
                                && existing.args == candidate.args
                        })
                })
                .collect::<Vec<_>>();
            out.retain(|candidate| {
                !supplements
                    .iter()
                    .any(|new| !candidate.ready && candidate.tool == new.tool)
            });
            out.extend(supplements);
        }
        if self.config.parallel_arg_hypotheses && self.config.max_candidates > 1 {
            let mut expanded = Vec::new();
            let base_count = out.len();
            for cand in &out {
                if !cand.ready {
                    continue;
                }
                let Ok(spec_idx) = self
                    .catalog
                    .binary_search_by(|spec| spec.id.cmp(&cand.tool))
                else {
                    continue;
                };
                let spec = &self.catalog[spec_idx];
                let validator = self.validators.get(spec_idx).and_then(|v| v.as_ref());
                if let Ok(base_val) = cand.args.to_value() {
                    for (alt_val, p_scale) in expand_argument_hypotheses(
                        spec,
                        &base_val,
                        &slots,
                        input.now_wall,
                        validator,
                    ) {
                        let default_eq = ToolEquivalencePolicy::default();
                        let eq = self
                            .policy
                            .as_ref()
                            .map_or(&default_eq, |p| &p.policy_for(&cand.tool).equivalence);
                        let canon_val = canonicalize_value_with_policy(
                            &alt_val,
                            Some(&spec.schema.input_schema),
                            eq,
                            input.auth,
                            input.now_wall,
                        );
                        let valid = match validator {
                            Some(v) => v.is_valid(&canon_val),
                            None => {
                                validate_args_against_schema(&spec.schema.input_schema, &canon_val)
                            }
                        };
                        if !valid {
                            continue;
                        }
                        if let Ok(alt_args) = CanonicalArgs::from_value(&canon_val) {
                            let dup = out
                                .iter()
                                .chain(expanded.iter())
                                .any(|c| c.tool == cand.tool && c.args == alt_args);
                            if !dup {
                                let mut alt = cand.clone();
                                alt.args = alt_args;
                                alt.p_args_given_tool =
                                    (cand.p_args_given_tool * p_scale).clamp(0.1, 0.96);
                                alt.arg_states = candidate_argument_states_from_value(
                                    &spec.schema.input_schema,
                                    &canon_val,
                                    inferred_location,
                                    inferred_date,
                                );
                                expanded.push(alt);
                                if base_count + expanded.len() >= self.config.max_candidates {
                                    break;
                                }
                            }
                        }
                    }
                }
                if base_count + expanded.len() >= self.config.max_candidates {
                    break;
                }
            }
            out.extend(expanded);
        }

        out.sort_by(|a, b| {
            b.joint_confidence()
                .total_cmp(&a.joint_confidence())
                .then_with(|| a.tool.cmp(&b.tool))
                .then_with(|| a.args.as_str().cmp(b.args.as_str()))
        });
        out.truncate(self.config.max_candidates);
        out
    }

    fn on_catalog_changed(&mut self, catalog: &[ToolSpec]) {
        self.catalog = catalog.to_vec();
        self.catalog.sort_unstable_by(|a, b| a.id.cmp(&b.id));
        self.validators = self
            .catalog
            .iter()
            .map(|spec| CompiledSchemaValidator::compile(&spec.schema.input_schema))
            .collect();
        self.catalog_version = self.catalog_version.saturating_add(1);
        self.retriever.index(self.catalog_version, &self.catalog);
    }

    fn reset_session(&mut self, session: &SessionId) {
        self.sessions.remove(session);
    }
}

fn expand_argument_hypotheses(
    spec: &ToolSpec,
    base_val: &Value,
    slots: &ExtractedSlots,
    now_wall: DateTime<Utc>,
    validator: Option<&CompiledSchemaValidator>,
) -> Vec<(Value, f32)> {
    let Some(base_obj) = base_val.as_object() else {
        return Vec::new();
    };
    let props = spec
        .schema
        .input_schema
        .get("properties")
        .and_then(Value::as_object);
    let required: Vec<&str> = spec
        .schema
        .input_schema
        .get("required")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();

    let mut out: Vec<(Value, f32)> = Vec::new();
    let is_valid = |val: &Value| -> bool {
        match validator {
            Some(v) => v.is_valid(val),
            None => validate_args_against_schema(&spec.schema.input_schema, val),
        }
    };

    // 1. Temporal date alternatives: relative ("today"/"tomorrow") <-> ISO YYYY-MM-DD, plus optional omit
    if let Some(date_val) = base_obj.get("date").and_then(Value::as_str) {
        let today_iso = now_wall.date_naive().format("%Y-%m-%d").to_string();
        let tomorrow_iso = (now_wall.date_naive() + chrono::Duration::days(1))
            .format("%Y-%m-%d")
            .to_string();
        let alt_date = if date_val.eq_ignore_ascii_case("today") {
            Some(today_iso.as_str())
        } else if date_val.eq_ignore_ascii_case("tomorrow") {
            Some(tomorrow_iso.as_str())
        } else if date_val == today_iso {
            Some("today")
        } else if date_val == tomorrow_iso {
            Some("tomorrow")
        } else {
            None
        };
        if let Some(alt) = alt_date {
            let mut next = base_obj.clone();
            next.insert("date".to_owned(), Value::String(alt.to_owned()));
            let v = Value::Object(next);
            if is_valid(&v) {
                out.push((v, 0.93));
            }
        }
        if !required.contains(&"date") {
            let mut next = base_obj.clone();
            next.remove("date");
            let v = Value::Object(next);
            if is_valid(&v) {
                out.push((v, 0.88));
            }
        }
    }

    // 2. Query / entity alternatives: multi-word -> first token, or email `from` <-> `query`
    if let Some(q) = base_obj.get("query").and_then(Value::as_str) {
        let trimmed = q.trim();
        let mut parts = trimmed.split_whitespace();
        if let (Some(first), Some(_second)) = (parts.next(), parts.next()) {
            let mut next = base_obj.clone();
            next.insert("query".to_owned(), Value::String(first.to_owned()));
            let v = Value::Object(next);
            if is_valid(&v) {
                out.push((v, 0.86));
            }
        }
        if let Some(person) = slots.person_name.as_ref()
            && let Some(first_person) = person.split_whitespace().next()
            && first_person != trimmed
        {
            let mut next = base_obj.clone();
            next.insert("query".to_owned(), Value::String(first_person.to_owned()));
            let v = Value::Object(next);
            if is_valid(&v) {
                out.push((v, 0.87));
            }
        }
        if q.bytes().any(|b| b.is_ascii_uppercase()) {
            let lower_q = q.to_ascii_lowercase();
            let mut next = base_obj.clone();
            next.insert("query".to_owned(), Value::String(lower_q));
            let v = Value::Object(next);
            if is_valid(&v) {
                out.push((v, 0.85));
            }
        }
        if props.is_some_and(|p| p.contains_key("from"))
            && let Some(email) = slots.email_from.as_ref()
        {
            let mut next = base_obj.clone();
            next.remove("query");
            next.insert("from".to_owned(), Value::String(email.clone()));
            let v = Value::Object(next);
            if is_valid(&v) {
                out.push((v, 0.91));
            }
        }
    }
    if base_obj.contains_key("from")
        && props.is_some_and(|p| p.contains_key("query"))
        && let Some(person) = slots.person_name.as_ref()
    {
        let mut next = base_obj.clone();
        next.remove("from");
        next.insert("query".to_owned(), Value::String(person.clone()));
        let v = Value::Object(next);
        if is_valid(&v) {
            out.push((v, 0.89));
        }
    }

    // 3. Exact-wire unit-pair and cabin alternatives
    if let (Some(from_u), Some(to_u)) = (
        base_obj.get("from_unit").and_then(Value::as_str),
        base_obj.get("to_unit").and_then(Value::as_str),
    ) {
        let pairs: &[(&str, &str)] = match (from_u, to_u) {
            ("km" | "kilometers", "mi" | "miles") => &[("km", "mi"), ("kilometers", "miles")],
            ("mi" | "miles", "km" | "kilometers") => &[("mi", "km"), ("miles", "kilometers")],
            ("c" | "celsius", "f" | "fahrenheit") => &[("c", "f"), ("celsius", "fahrenheit")],
            ("f" | "fahrenheit", "c" | "celsius") => &[("f", "c"), ("fahrenheit", "celsius")],
            _ => &[],
        };
        for &(af, at) in pairs {
            if af == from_u && at == to_u {
                continue;
            }
            let mut next = base_obj.clone();
            next.insert("from_unit".to_owned(), Value::String(af.to_owned()));
            next.insert("to_unit".to_owned(), Value::String(at.to_owned()));
            let v = Value::Object(next);
            if is_valid(&v) {
                out.push((v, 0.90));
            }
        }
    }
    if props.is_some_and(|p| p.contains_key("cabin")) && !base_obj.contains_key("cabin") {
        let mut next = base_obj.clone();
        next.insert("cabin".to_owned(), Value::String("economy".to_owned()));
        let v = Value::Object(next);
        if is_valid(&v) {
            out.push((v, 0.88));
        }
    }

    // 4. Enum alternatives on unseen schemas when optional or single-slot
    if let Some(prop_map) = props {
        for (pname, pschema) in prop_map {
            if let Some(enums) = pschema.get("enum").and_then(Value::as_array)
                && base_obj.contains_key(pname)
            {
                for ev in enums.iter().take(2) {
                    if base_obj.get(pname) != Some(ev) {
                        let mut next = base_obj.clone();
                        next.insert(pname.clone(), ev.clone());
                        let v = Value::Object(next);
                        if is_valid(&v) {
                            out.push((v, 0.85));
                        }
                    }
                }
            }
        }
    }

    out.truncate(4);
    out
}

fn quoted_tokens(text: &str) -> Vec<&str> {
    let mut words = Vec::new();
    let mut start = 0;
    let mut open = false;
    let mut escaped = false;
    for (offset, ch) in text.char_indices() {
        if open && escaped {
            escaped = false;
        } else if open && ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            open = !open;
        } else if !open && ch.is_whitespace() {
            if start < offset {
                words.push(&text[start..offset]);
            }
            start = offset + ch.len_utf8();
        }
    }
    if start < text.len() {
        words.push(&text[start..]);
    }
    words
}

fn schema_argument_tokens<'a>(
    text: &'a str,
    properties: &Map<String, Value>,
    extract_schema_slots: bool,
) -> Option<(HashMap<String, &'a str>, Vec<&'a str>)> {
    let tokens: Vec<_> = if extract_schema_slots {
        quoted_tokens(text)
    } else {
        text.split_whitespace().collect()
    };
    let labels: Vec<_> = if extract_schema_slots {
        properties
            .keys()
            .map(|name| (name, name.split(['_', '-']).collect::<Vec<_>>()))
            .collect()
    } else {
        Vec::new()
    };
    let mut named = HashMap::new();
    let mut unbound = Vec::new();
    let mut cursor = 0;
    while let Some(&word) = tokens.get(cursor) {
        if let Some((name, raw)) = word
            .split_once('=')
            .filter(|(name, _)| !name.starts_with('"'))
        {
            if properties.contains_key(name) && named.insert(name.to_owned(), raw).is_some() {
                return None;
            }
        } else if let Some((name, raw, consumed)) = labels.iter().find_map(|(name, label)| {
            let end = cursor + label.len();
            let raw = *tokens.get(end)?;
            let property = &properties[*name];
            let typed = matches!(
                property.get("type").and_then(Value::as_str),
                Some("integer" | "boolean" | "number")
            );
            (tokens[cursor..end]
                .iter()
                .zip(label)
                .all(|(term, label)| term.eq_ignore_ascii_case(label))
                && (raw.starts_with('"')
                    || ((typed || property.get("enum").is_some()) && !raw.contains('='))))
            .then_some((*name, raw, label.len()))
        }) {
            if named.insert(name.clone(), raw).is_some() {
                return None;
            }
            cursor += consumed;
        } else {
            unbound.push(word);
        }
        cursor += 1;
    }
    Some((named, unbound))
}

type SchemaArguments = (Value, BTreeMap<String, ArgValueState<Value>>, f32);

fn schema_arguments(
    text: &str,
    is_final: bool,
    schema: &Value,
    width: usize,
    extract_schema_slots: bool,
    supplied_values: impl Fn(&str) -> Vec<Value>,
) -> Vec<SchemaArguments> {
    let mut branches = vec![(Map::new(), BTreeMap::new(), 0.97)];
    let Some(properties) = schema.get("properties").and_then(Value::as_object) else {
        return vec![(Value::Object(Map::new()), BTreeMap::new(), 0.97)];
    };
    let Some((named, words)) = schema_argument_tokens(text, properties, extract_schema_slots)
    else {
        return Vec::new();
    };
    let text = normalize_for_match(&words.join(" "));
    for (name, property) in properties {
        let variants = property.get("enum").and_then(Value::as_array);
        let explicit = named.get(name).copied();
        let kind = property.get("type").and_then(Value::as_str);
        if let Some(raw) = explicit.filter(|raw| !raw.is_empty()) {
            let value = match kind {
                Some("string") if !raw.starts_with('"') => Some(Value::String(raw.to_owned())),
                Some("string" | "boolean" | "number" | "integer") | None => serde_json::from_str::<
                    Value,
                >(raw)
                .ok()
                .filter(|value| value.is_string() || value.is_boolean() || value.is_number())
                .or_else(|| {
                    let value = Value::String(raw.to_owned());
                    (kind.is_none() && variants.is_some_and(|items| items.contains(&value)))
                        .then_some(value)
                }),
                _ => None,
            };
            if let Some(value) = value
                && variants.is_none_or(|items| items.contains(&value))
            {
                for (args, _, _) in &mut branches {
                    args.insert(name.clone(), value.clone());
                }
                continue;
            }
        }

        let mut matches = Vec::new();
        let prefix = explicit
            .filter(|raw| !raw.is_empty() && !is_final)
            .map(normalize_for_match);
        for value in variants
            .into_iter()
            .flatten()
            .take(32)
            .cloned()
            .chain(supplied_values(name))
        {
            if !variants.is_none_or(|items| items.contains(&value)) {
                continue;
            }
            let Some(label) = value.as_str() else {
                continue;
            };
            let label = normalize_for_match(label);
            let matched = match explicit {
                Some(_) => prefix
                    .as_ref()
                    .is_some_and(|prefix| label.starts_with(prefix)),
                None => !label.is_empty() && contains_phrase(&text, &label),
            };
            if matched && !matches.contains(&value) {
                matches.push(value);
            }
        }
        if is_final && matches.len() > 1 {
            return Vec::new();
        }
        if matches.is_empty() {
            if explicit.is_some() {
                return Vec::new();
            }
            if extract_schema_slots
                && kind == Some("string")
                && matches!(
                    name.as_str(),
                    "near"
                        | "location"
                        | "city"
                        | "query"
                        | "destination"
                        | "origin"
                        | "topic"
                        | "item"
                )
                && let Some(phrase) = extract_prepositional_phrase(&text, name)
            {
                matches.push(Value::String(phrase));
            } else {
                continue;
            }
        }
        let confidence = if explicit.is_none() && matches.len() == 1 {
            0.97
        } else {
            0.84 / (matches.len() as f32).sqrt()
        };
        let ambiguity = (extract_schema_slots && matches.len() > 1)
            .then(|| ArgValueState::Ambiguous(matches.clone()));
        matches.truncate(width);
        branches = branches
            .into_iter()
            .flat_map(|(args, provenance, prior)| {
                let ambiguity = &ambiguity;
                matches.iter().map(move |value| {
                    let mut args = args.clone();
                    args.insert(name.clone(), value.clone());
                    let mut provenance = provenance.clone();
                    provenance.insert(
                        name.clone(),
                        ambiguity
                            .clone()
                            .unwrap_or_else(|| ArgValueState::Predicted(value.clone())),
                    );
                    (args, provenance, prior * (confidence / 0.97))
                })
            })
            .take(width)
            .collect();
    }
    branches
        .into_iter()
        .map(|(args, predicted, confidence)| (Value::Object(args), predicted, confidence))
        .collect()
}

fn extract_prepositional_phrase(text: &str, prop_name: &str) -> Option<String> {
    let lower = text.to_ascii_lowercase();
    let prefixes: &[&str] = match prop_name {
        "near" => &[" near ", " around "],
        "destination" => &[" to ", " toward "],
        "origin" => &[" from "],
        "location" | "city" => &[" in ", " at ", " near "],
        _ => &[" for ", " about ", " on "],
    };
    for prefix in prefixes {
        if let Some(pos) = lower.rfind(prefix) {
            let tail = text[pos + prefix.len()..]
                .trim()
                .trim_end_matches(['.', '?', '!', ',']);
            let mut words: Vec<&str> = Vec::new();
            for w in tail.split_whitespace().take(4) {
                let lw = w.trim_matches(|c: char| !c.is_alphanumeric());
                if matches!(
                    lw,
                    "today"
                        | "tomorrow"
                        | "yesterday"
                        | "tonight"
                        | "and"
                        | "then"
                        | "that"
                        | "which"
                        | "so"
                        | "please"
                ) {
                    break;
                }
                words.push(w);
            }
            if !words.is_empty() {
                return Some(words.join(" "));
            }
        }
    }
    None
}

fn candidate_argument_states(
    schema: &serde_json::Value,
    args: &CanonicalArgs,
    inferred_location: bool,
    inferred_date: bool,
) -> BTreeMap<String, ArgValueState<serde_json::Value>> {
    let Ok(val) = args.to_value() else {
        return BTreeMap::new();
    };
    candidate_argument_states_from_value(schema, &val, inferred_location, inferred_date)
}

fn candidate_argument_states_from_value(
    schema: &serde_json::Value,
    val: &serde_json::Value,
    inferred_location: bool,
    inferred_date: bool,
) -> BTreeMap<String, ArgValueState<serde_json::Value>> {
    let mut states = BTreeMap::new();
    let Some(values) = val.as_object() else {
        return states;
    };
    for (name, value) in values {
        let state = match (name.as_str(), inferred_location, inferred_date) {
            ("location", true, _) | ("query", true, _) => {
                ArgValueState::InferredFromContext(value.clone())
            }
            ("date", _, true) => ArgValueState::InferredFromContext(value.clone()),
            _ => ArgValueState::Known(value.clone()),
        };
        states.insert(name.clone(), state);
    }
    if let Some(required) = schema.get("required").and_then(serde_json::Value::as_array) {
        for name in required.iter().filter_map(serde_json::Value::as_str) {
            states
                .entry(name.to_owned())
                .or_insert(ArgValueState::Missing);
        }
    }
    states
}

#[cfg(test)]
mod schema_backend_tests {
    use super::*;
    use crate::clock::MonoTime;
    use crate::types::{
        PolicyEpoch, PrincipalId, SchemaVersion, TenantId, ToolSchema, TurnRef, UpstreamId,
    };
    use serde_json::json;

    #[test]
    fn operator_catalog_supplies_unfamiliar_slots_and_respects_scopes() {
        let tool = |name: &str, scopes: &[&str]| ToolSpec {
            id: ToolId::new(name),
            upstream: UpstreamId::new("deployment"),
            name: name.to_owned(),
            description: "Retrieve kiln firing telemetry".to_owned(),
            schema: ToolSchema {
                version: SchemaVersion::new("1"),
                input_schema: json!({
                    "type":"object","properties":{"chamber_code":{"type":"string"},"sample_count":{"type":"integer"}},
                    "required":["chamber_code"],"additionalProperties":false
                }),
                output_schema: None,
            },
            required_scopes: scopes.iter().map(|s| (*s).to_owned()).collect(),
        };
        let mut predictor = MicroPredictor::new(
            PredictionConfig {
                backend: "schema_only".to_owned(),
                max_candidates: 1,
                ..Default::default()
            },
            None,
        );
        let allowed = tool("kiln.telemetry", &["kiln.read"]);
        let prohibited = tool("kiln.firing.telemetry", &["kiln.admin"]);
        predictor.on_catalog_changed(&[prohibited, allowed.clone()]);
        let auth = crate::types::AuthContext {
            tenant: TenantId::new("tenant"),
            principal: PrincipalId::new("operator"),
            scopes: ["kiln.read".to_owned()].into(),
            policy_epoch: PolicyEpoch(1),
            locale: "en-US".to_owned(),
            timezone: "UTC".to_owned(),
        };
        let turn = TurnRef {
            session: SessionId::new("session"),
            turn: 1,
            revision: 1,
        };
        let now = chrono::Utc::now();
        let delta = |text: &str| crate::types::TranscriptDelta {
            turn: turn.clone(),
            stable_prefix_bytes: text.len(),
            text: text.to_owned(),
            is_final: false,
            audio_end_sample: 0,
            observed_at: MonoTime::ZERO,
        };
        let predict = |predictor: &mut MicroPredictor, text: &str| {
            predictor.update(&PredictionInput {
                delta: &delta(text),
                auth: &auth,
                assistant_context: None,
                catalog_version: 1,
                now_mono: MonoTime::ZERO,
                now_wall: now,
            })
        };
        let result = predict(
            &mut predictor,
            "kiln firing telemetry chamber_code=WEST-17 sample_count=4",
        );
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].tool, allowed.id);
        assert!(result[0].ready);
        assert_eq!(
            result[0].args.to_value().unwrap(),
            json!({"chamber_code":"WEST-17","sample_count":4})
        );
        assert!(!predict(&mut predictor, "kiln firing telemetry")[0].ready);
        assert!(
            predict(
                &mut predictor,
                "kiln firing telemetry chamber_code=WEST-17 sample_count=bad",
            )
            .iter()
            .all(|candidate| !candidate.ready)
        );
        assert!(
            predict(
                &mut predictor,
                "kiln firing telemetry chamber_code=WEST-17 chamber_code=EAST-02"
            )
            .is_empty()
        );
        let mut changed = allowed;
        changed.schema.input_schema["required"] = json!(["chamber_code", "sample_count"]);
        predictor.on_catalog_changed(&[changed]);
        assert!(!predict(&mut predictor, "kiln firing telemetry chamber_code=WEST-17")[0].ready);
        predictor.config.max_candidates = 2;
        let mut enumerated = tool("kiln.telemetry", &["kiln.read"]);
        enumerated.schema.input_schema["properties"]["chamber_code"]["enum"] =
            json!(["WEST-17", "WEST-29", "EAST-02"]);
        predictor.on_catalog_changed(&[enumerated]);
        let prefix = predict(&mut predictor, "kiln firing telemetry chamber_code=WEST");
        assert_eq!(prefix.len(), 2);
        for (candidate, expected) in prefix.iter().zip(["WEST-17", "WEST-29"]) {
            assert!(candidate.ready);
            assert_eq!(
                candidate.args.to_value().unwrap(),
                json!({"chamber_code": expected})
            );
            assert_eq!(
                candidate.arg_states["chamber_code"],
                ArgValueState::Predicted(json!(expected))
            );
            assert!(candidate.p_args_given_tool < result[0].p_args_given_tool);
        }
        let natural = predict(&mut predictor, "kiln firing telemetry for east-02");
        assert_eq!(natural.len(), 1);
        assert!(natural[0].ready);
        assert_eq!(
            natural[0].args.to_value().unwrap(),
            json!({"chamber_code":"EAST-02"})
        );
        predictor.on_catalog_changed(&[tool("kiln.telemetry", &["kiln.read"])]);
        predictor.config.backend = "rules_then_sparse".to_owned();
        predictor.config.schema_slot_extraction = true;
        predictor.config.max_candidates = 4;
        let augmented = predict(
            &mut predictor,
            r#"kiln firing telemetry chamber_code="West chamber 17""#,
        );
        assert!(augmented.iter().any(|candidate| candidate.ready
            && candidate.args.to_value().unwrap() == json!({"chamber_code":"West chamber 17"})));
        predictor.on_catalog_changed(&[]);
        assert!(predict(&mut predictor, "kiln firing telemetry chamber_code=WEST-17").is_empty());
    }
    #[test]
    fn schema_labels_preserve_quoted_literals_and_reject_duplicate_slots() {
        let schema = json!({"type":"object", "properties":{
            "shelf_ref":{"type":"string"}, "sample_count":{"type":"integer"}
        }});
        let parse = |text| schema_arguments(text, false, &schema, 4, true, |_| Vec::new());
        let parsed = parse(r#"inventory shelf ref "R = 09 \"north\"" sample count 4"#);
        assert_eq!(
            parsed[0].0,
            json!({"shelf_ref":"R = 09 \"north\"", "sample_count":4})
        );
        assert!(parse(r#"inventory shelf_ref="R = 09" shelf ref "R-10""#).is_empty());
        assert!(parse(r#"inventory shelf_ref="unfinished"#).is_empty());
        assert_eq!(
            latest_correction_tail("número 3 actually shelf_ref=R-10").trim(),
            "shelf_ref=R-10"
        );
    }

    #[test]
    #[ignore = "release evaluation on independent operator schemas"]
    fn schema_catalog_evaluation() {
        let catalog: Vec<_> = [
            ("warehouse.inventory", "Retrieve warehouse shelf inventory", "shelf_ref", "string"),
            ("astronomy.ephemeris", "Retrieve satellite ephemeris orbital position", "orbit_number", "integer"),
            ("wildlife.acoustics", "Read wildlife acoustic recording results", "recording_ref", "string"),
        ].into_iter().map(|(name, description, key, ty)| ToolSpec {
            id: ToolId::new(name), upstream: UpstreamId::new("deployment"),
            name: name.to_owned(), description: description.to_owned(),
            schema: ToolSchema { version: SchemaVersion::new("1"), input_schema: json!({
                "type":"object","properties":{(key):{"type":ty}},"required":[key],"additionalProperties":false
            }), output_schema: None },
            required_scopes: ["research.read".to_owned()].into(),
        }).collect();

        let cases = [
            (
                "warehouse inventory shelf_ref=R-09",
                "warehouse.inventory",
                json!({"shelf_ref":"R-09"}),
            ),
            (
                "satellite ephemeris orbit_number=44",
                "astronomy.ephemeris",
                json!({"orbit_number":44}),
            ),
            (
                "wildlife acoustics recording_ref=BAT-31",
                "wildlife.acoustics",
                json!({"recording_ref":"BAT-31"}),
            ),
            ("warehouse shelf inventory", "", json!({})),
            ("satellite ephemeris orbit_number=APRIL", "", json!({})),
            (
                "wildlife acoustics recording_ref=BAT-31 recording_ref=BAT-32",
                "",
                json!({}),
            ),
        ];
        let auth = crate::types::AuthContext {
            tenant: TenantId::new("tenant"),
            principal: PrincipalId::new("operator"),
            scopes: ["research.read".to_owned()].into(),
            policy_epoch: PolicyEpoch(1),
            locale: "en-US".to_owned(),
            timezone: "UTC".to_owned(),
        };
        let wall = chrono::DateTime::from_timestamp(1_778_580_000, 0).unwrap();
        for backend in ["rules_then_sparse", "schema_only"] {
            let mut predictor = MicroPredictor::new(
                PredictionConfig {
                    backend: backend.to_owned(),
                    max_candidates: 4,
                    ..Default::default()
                },
                None,
            );
            predictor.on_catalog_changed(&catalog);
            let mut exact = 0;
            let mut abstained = 0;
            for (index, (text, expected_tool, expected_args)) in cases.iter().enumerate() {
                let delta = crate::types::TranscriptDelta {
                    turn: TurnRef {
                        session: SessionId::new(index.to_string()),
                        turn: 1,
                        revision: 1,
                    },
                    text: text.to_string(),
                    stable_prefix_bytes: text.len(),
                    is_final: false,
                    audio_end_sample: 0,
                    observed_at: MonoTime::ZERO,
                };
                let candidates = predictor.update(&PredictionInput {
                    delta: &delta,
                    auth: &auth,
                    assistant_context: None,
                    catalog_version: 1,
                    now_mono: MonoTime::ZERO,
                    now_wall: wall,
                });
                let ready: Vec<_> = candidates.iter().filter(|c| c.ready).collect();
                if expected_tool.is_empty() {
                    abstained += usize::from(ready.is_empty());
                } else {
                    exact += usize::from(ready.iter().any(|c| {
                        c.tool.as_str() == *expected_tool
                            && c.args.to_value().unwrap() == *expected_args
                    }));
                }
            }
            println!(
                "{}",
                json!({"backend": backend, "recall_at_4": exact, "positive_cases": 3,
                "abstained": abstained, "negative_cases": 3})
            );
            if backend == "schema_only" {
                assert_eq!((exact, abstained), (3, 3));
            }
        }
    }
}
