use std::collections::BTreeMap;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::predict::l1::{
    FEATURE_BUCKETS, L1ModelWeights, NO_TOOL_CLASS, extract_hashed_features, sigmoid,
    softmax_with_temperature,
};
use crate::predict::slots::extract_slots;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainConfig {
    pub seed: u64,
    pub epochs: usize,
    pub learning_rate: f32,
    pub l2_reg: f32,
    pub val_fraction: f32,
    pub buckets: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            epochs: 40,
            learning_rate: 0.8,
            l2_reg: 1e-4,
            val_fraction: 0.25,
            buckets: FEATURE_BUCKETS,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationMetrics {
    pub train_examples: usize,
    pub val_examples: usize,
    pub top1_accuracy: f32,
    pub top2_recall: f32,
    pub brier_score: f32,
    pub ece: f32,
    pub nll_before_cal: f32,
    pub nll_after_cal: f32,
    pub temperature: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainReport {
    pub weights: L1ModelWeights,
    pub metrics: CalibrationMetrics,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingUtterance {
    pub text: String,
    pub label: String,
    pub args_ready_at_ratio: f32,
    pub has_correction: bool,
}

#[derive(Debug, Clone)]
struct PrefixExample {
    features: Vec<(u32, f32)>,
    class_idx: usize,
    args_ready: f32,
    stable: f32,
    remaining_ms: f32,
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

pub fn train_l1_model(config: &TrainConfig) -> TrainReport {
    let classes = vec![
        NO_TOOL_CLASS.to_owned(),
        "weather.forecast".to_owned(),
        "location.resolve".to_owned(),
        "calendar.next_event".to_owned(),
        "calendar.list_events".to_owned(),
        "calendar.create_event".to_owned(),
        "email.send".to_owned(),
        "email.search".to_owned(),
        "contacts.search".to_owned(),
        "files.search".to_owned(),
        "travel.search_flights".to_owned(),
        "calc.evaluate".to_owned(),
        "calc.convert_units".to_owned(),
    ];

    let utterances = generate_synthetic_utterances();
    let mut rng = SplitMix64::new(config.seed);
    let mut by_class: BTreeMap<String, Vec<TrainingUtterance>> = BTreeMap::new();
    for utt in utterances {
        by_class.entry(utt.label.clone()).or_default().push(utt);
    }

    let mut train_utts = Vec::new();
    let mut val_utts = Vec::new();
    for mut group in by_class.into_values() {
        rng.shuffle(&mut group);
        let val_count = ((group.len() as f32) * config.val_fraction)
            .round()
            .clamp(1.0, (group.len().saturating_sub(1)) as f32) as usize;
        let split_idx = group.len().saturating_sub(val_count);
        let (tr, va) = group.split_at(split_idx);
        train_utts.extend_from_slice(tr);
        val_utts.extend_from_slice(va);
    }

    train_l1_model_on_splits(config, &classes, &train_utts, &val_utts)
}

pub fn train_l1_model_on_splits(
    config: &TrainConfig,
    classes: &[String],
    train_utts: &[TrainingUtterance],
    val_utts: &[TrainingUtterance],
) -> TrainReport {
    let mut rng = SplitMix64::new(config.seed);
    let reference_wall = DateTime::from_timestamp(1_764_842_400, 0).unwrap_or(DateTime::UNIX_EPOCH);
    let mut train_examples = expand_prefixes(train_utts, classes, config.buckets, reference_wall);
    let val_examples = expand_prefixes(val_utts, classes, config.buckets, reference_wall);

    let mut weights = L1ModelWeights::empty(classes.to_vec());
    weights.buckets = config.buckets;

    for epoch in 0..config.epochs {
        rng.shuffle(&mut train_examples);
        let lr = config.learning_rate / (1.0 + 0.05 * epoch as f32);

        for ex in &train_examples {
            let probs = weights.predict_probs(&ex.features);
            for (c_idx, &p) in probs.iter().enumerate() {
                let target = if c_idx == ex.class_idx { 1.0 } else { 0.0 };
                let grad = p - target;
                weights.class_bias[c_idx] -= lr * grad;
                let w_map = &mut weights.class_weights[c_idx];
                for &(bucket, val) in &ex.features {
                    let entry = w_map.entry(bucket).or_insert(0.0);
                    *entry -= lr * (grad * val + config.l2_reg * *entry);
                }
            }

            let r_pred = weights.predict_readiness(&ex.features);
            let r_grad = r_pred - ex.args_ready;
            weights.readiness_bias -= lr * 0.5 * r_grad;
            update_sparse(
                &mut weights.readiness_weights,
                &ex.features,
                r_grad,
                lr * 0.5,
                config.l2_reg,
            );

            let s_pred = weights.predict_stability(&ex.features);
            let s_grad = s_pred - ex.stable;
            weights.stability_bias -= lr * 0.5 * s_grad;
            update_sparse(
                &mut weights.stability_weights,
                &ex.features,
                s_grad,
                lr * 0.5,
                config.l2_reg,
            );

            let rem_pred = dot_map(
                &weights.remaining_ms_weights,
                weights.remaining_ms_bias,
                &ex.features,
            );
            let rem_grad = (rem_pred - ex.remaining_ms) / 1000.0;
            weights.remaining_ms_bias -= lr * 20.0 * rem_grad;
            update_sparse(
                &mut weights.remaining_ms_weights,
                &ex.features,
                rem_grad,
                lr * 20.0,
                config.l2_reg,
            );
        }
    }

    prune_small_weights(&mut weights, 1e-4);

    let nll_before = eval_nll(&weights, &val_examples, 1.0);
    let best_temp = calibrate_temperature(&weights, &val_examples);
    weights.temperature = best_temp;
    let nll_after = eval_nll(&weights, &val_examples, best_temp);

    let (top1_accuracy, top2_recall, brier_score, ece) = eval_metrics(&weights, &val_examples);

    TrainReport {
        weights,
        metrics: CalibrationMetrics {
            train_examples: train_examples.len(),
            val_examples: val_examples.len(),
            top1_accuracy,
            top2_recall,
            brier_score,
            ece,
            nll_before_cal: nll_before,
            nll_after_cal: nll_after,
            temperature: best_temp,
        },
    }
}

fn update_sparse(
    map: &mut BTreeMap<u32, f32>,
    features: &[(u32, f32)],
    grad: f32,
    lr: f32,
    l2_reg: f32,
) {
    for &(bucket, val) in features {
        let entry = map.entry(bucket).or_insert(0.0);
        *entry -= lr * (grad * val + l2_reg * *entry);
    }
}

fn dot_map(map: &BTreeMap<u32, f32>, bias: f32, features: &[(u32, f32)]) -> f32 {
    let mut acc = bias;
    for &(bucket, val) in features {
        if let Some(&w) = map.get(&bucket) {
            acc += w * val;
        }
    }
    acc
}

fn prune_small_weights(weights: &mut L1ModelWeights, eps: f32) {
    for w_map in &mut weights.class_weights {
        w_map.retain(|_, v| v.abs() >= eps);
    }
    weights.readiness_weights.retain(|_, v| v.abs() >= eps);
    weights.stability_weights.retain(|_, v| v.abs() >= eps);
    weights.remaining_ms_weights.retain(|_, v| v.abs() >= eps);
}

fn calibrate_temperature(weights: &L1ModelWeights, val_examples: &[PrefixExample]) -> f32 {
    if val_examples.is_empty() {
        return 1.0;
    }
    let mut best_t = 1.0_f32;
    let mut best_nll = eval_nll(weights, val_examples, 1.0);
    for step in 5..=40 {
        let t = step as f32 * 0.1;
        let nll = eval_nll(weights, val_examples, t);
        if nll < best_nll {
            best_nll = nll;
            best_t = t;
        }
    }
    best_t
}

fn eval_nll(weights: &L1ModelWeights, examples: &[PrefixExample], temperature: f32) -> f32 {
    if examples.is_empty() {
        return 0.0;
    }
    let mut total = 0.0_f32;
    for ex in examples {
        let logits = weights.predict_logits(&ex.features);
        let probs = softmax_with_temperature(&logits, temperature);
        let p = probs.get(ex.class_idx).copied().unwrap_or(1e-6).max(1e-6);
        total -= p.ln();
    }
    total / examples.len() as f32
}

fn eval_metrics(weights: &L1ModelWeights, examples: &[PrefixExample]) -> (f32, f32, f32, f32) {
    if examples.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mut top1_correct = 0usize;
    let mut top2_correct = 0usize;
    let mut brier_sum = 0.0_f32;
    let mut bin_conf = [0.0_f32; 10];
    let mut bin_acc = [0.0_f32; 10];
    let mut bin_count = [0usize; 10];

    for ex in examples {
        let probs = weights.predict_probs(&ex.features);
        let mut ranked: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

        let pred_idx = ranked[0].0;
        let pred_conf = ranked[0].1;
        let is_correct = pred_idx == ex.class_idx;
        if is_correct {
            top1_correct += 1;
        }
        if ranked.iter().take(2).any(|&(idx, _)| idx == ex.class_idx) {
            top2_correct += 1;
        }

        for (c_idx, &p) in probs.iter().enumerate() {
            let y = if c_idx == ex.class_idx { 1.0 } else { 0.0 };
            brier_sum += (p - y) * (p - y);
        }

        let bin = ((pred_conf * 10.0) as usize).min(9);
        bin_conf[bin] += pred_conf;
        bin_acc[bin] += if is_correct { 1.0 } else { 0.0 };
        bin_count[bin] += 1;
    }

    let n = examples.len() as f32;
    let top1 = top1_correct as f32 / n;
    let top2 = top2_correct as f32 / n;
    let brier = brier_sum / n;

    let mut ece = 0.0_f32;
    for bin in 0..10 {
        if bin_count[bin] > 0 {
            let cnt = bin_count[bin] as f32;
            let avg_conf = bin_conf[bin] / cnt;
            let avg_acc = bin_acc[bin] / cnt;
            ece += (cnt / n) * (avg_conf - avg_acc).abs();
        }
    }

    (top1, top2, brier, ece)
}

fn expand_prefixes(
    utterances: &[TrainingUtterance],
    classes: &[String],
    buckets: usize,
    reference_wall: DateTime<Utc>,
) -> Vec<PrefixExample> {
    let mut out = Vec::new();
    for utt in utterances {
        let class_idx = classes.iter().position(|c| c == &utt.label).unwrap_or(0);
        let words: Vec<&str> = utt.text.split_whitespace().collect();
        if words.is_empty() {
            continue;
        }
        let step_indices = prefix_cutpoints(words.len());
        for cut in step_indices {
            let prefix = words[..cut].join(" ");
            let ratio = cut as f32 / words.len() as f32;
            let slots = extract_slots(&prefix, reference_wall);
            let features = extract_hashed_features(&prefix, &slots, buckets);
            let args_ready = if utt.label == NO_TOOL_CLASS || ratio >= utt.args_ready_at_ratio {
                1.0
            } else {
                0.0
            };
            let stable = if utt.has_correction && ratio < 0.85 {
                0.2
            } else if slots.negated {
                0.1
            } else {
                sigmoid(2.0 * ratio)
            };
            let remaining_ms = ((1.0 - ratio) * 1400.0).max(0.0);
            out.push(PrefixExample {
                features,
                class_idx,
                args_ready,
                stable,
                remaining_ms,
            });
        }
    }
    out
}

fn prefix_cutpoints(len: usize) -> Vec<usize> {
    if len <= 2 {
        return vec![len];
    }
    let mut cuts = vec![(len / 2).max(2), (len * 3 / 4).max(2), len];
    cuts.sort_unstable();
    cuts.dedup();
    cuts
}

fn generate_synthetic_utterances() -> Vec<TrainingUtterance> {
    let mut list = Vec::new();
    let mut push_group = |texts: &[&str], label: &str, ready_ratio: f32| {
        for &text in texts {
            let has_correction = text.contains("actually")
                || text.contains("wait")
                || text.contains("na verdade")
                || text.contains("espera");
            list.push(TrainingUtterance {
                text: text.to_owned(),
                label: label.to_owned(),
                args_ready_at_ratio: ready_ratio,
                has_correction,
            });
        }
    };

    push_group(
        &[
            "what is the weather in Porto tomorrow",
            "check the weather forecast for Lisbon today",
            "will it rain in London on Friday",
            "tell me the temperature in New York tomorrow",
            "weather forecast in Madrid today",
            "how is the weather in São Paulo tomorrow",
            "check the weather in Porto actually Lisbon tomorrow",
            "what is the weather in London wait no Paris today",
            "qual e o tempo no Porto amanha",
            "como esta o clima em Lisboa hoje",
            "vai chover em Londres na sexta",
            "previsao do tempo para Madrid amanha",
            "qual e a temperatura em Sao Paulo hoje",
            "qual e o tempo no Porto na verdade em Lisboa amanha",
            "verifica o tempo em Braga espera no Porto hoje",
        ],
        "weather.forecast",
        0.75,
    );

    push_group(
        &[
            "where is Springfield located",
            "resolve location Portland for me",
            "what are the coordinates of Austin",
            "locate Dublin and check its timezone",
            "which city is Springfield in",
            "geocode location Seattle",
        ],
        "location.resolve",
        0.65,
    );

    push_group(
        &[
            "what is my next meeting on the calendar",
            "when is my next appointment today",
            "show my next calendar event",
            "what is coming up next on my schedule",
            "qual e a minha proxima reuniao na agenda",
            "qual e o meu proximo compromisso hoje",
            "qual e o proximo evento no calendario",
        ],
        "calendar.next_event",
        0.5,
    );

    push_group(
        &[
            "list all my meetings tomorrow",
            "what events do I have on Monday",
            "show my calendar schedule for today",
            "list my calendar events this week",
            "do I have any meetings on Friday",
            "verifica o meu calendario para amanha",
            "que eventos tenho hoje no calendario",
            "mostra a minha agenda de amanha",
        ],
        "calendar.list_events",
        0.6,
    );

    push_group(
        &[
            "schedule a meeting titled Design Review tomorrow at 14:00 with Alex",
            "create event Project Sync today at 10:00",
            "book a meeting called Budget Review on Friday at 3pm",
            "add an event titled Sprint Demo tomorrow at 11:00",
            "create a meeting called Hiring Sync today at 2pm with Maria",
        ],
        "calendar.create_event",
        0.85,
    );

    push_group(
        &[
            "send an email to alice@example.com subject project update saying we are on track",
            "email bob@example.com about dinner saying see you at 19:00",
            "send mail to Maria subject invoice saying please review",
            "write an email to joao@example.com about meeting saying running late",
            "email Ana subject notes saying attached the summary",
            "envia um email para maria@example.com assunto reuniao a dizer chego em cinco minutos",
            "enviar email para joao@example.com sobre projeto dizendo tudo pronto",
            "manda um email para Ana assunto relatorio a dizer segue em anexo",
            "enviar email para Pedro sobre almoco mensagem encontramos as 13:00",
        ],
        "email.send",
        0.9,
    );

    push_group(
        &[
            "search my emails from Alex about budget",
            "find unread emails in my inbox",
            "check my inbox for messages from Sarah",
            "show unread emails about invoice",
            "look for recent emails mentioning roadmap",
            "find emails from billing@acme.com",
        ],
        "email.search",
        0.65,
    );

    push_group(
        &[
            "find contact Alex Rivera",
            "look up Sarah's phone number",
            "what is the email address for Jordan",
            "search contacts for Maya Patel",
            "get contact info for David Kim",
            "who is Marcus in my address book",
        ],
        "contacts.search",
        0.7,
    );

    push_group(
        &[
            "find files in Documents about architecture",
            "search my Finance folder for tax receipt",
            "locate the Q4 roadmap document",
            "find the onboarding handbook in Projects",
            "search documents containing quarterly report",
            "open files about vendor contract in Legal",
        ],
        "files.search",
        0.7,
    );

    push_group(
        &[
            "search flights from Boston to Seattle tomorrow",
            "find nonstop flights from SFO to JFK on Friday",
            "look up flights from Chicago to Denver economy",
            "check airfare from Austin to Miami under 400 dollars",
            "flights from London to Lisbon on Monday",
            "find flights from New York to Atlanta today",
        ],
        "travel.search_flights",
        0.75,
    );

    push_group(
        &[
            "calculate 15 * 24 + 10",
            "what is 20% of 450",
            "compute 18 percent of 250",
            "evaluate 125 plus 375",
            "calculate 1000 divided by 8",
            "how much is 42 times 19",
        ],
        "calc.evaluate",
        0.75,
    );

    push_group(
        &[
            "convert 72 fahrenheit to celsius",
            "convert 10 miles to kilometers",
            "how many pounds in 5 kg",
            "convert 100 meters to feet",
            "convert 3 liters to gallons",
            "change 25 celsius into fahrenheit",
        ],
        "calc.convert_units",
        0.75,
    );

    push_group(
        &[
            "hello how are you doing today",
            "thanks a lot that was very helpful",
            "tell me a quick joke about programming",
            "never mind don't check the weather",
            "forget it cancel the email",
            "ola tudo bem contigo hoje",
            "obrigado pela ajuda foi otimo",
            "esquece nao quero saber do tempo",
            "cancela nao envies o email",
            "explain what recursion means in simple terms",
            "what is the capital of France",
            "bom dia como estas",
            "that sounds great appreciate your help",
            "good morning ready to get started",
        ],
        NO_TOOL_CLASS,
        0.5,
    );

    list
}
