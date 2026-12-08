use super::*;

const FEATURES: usize = 8;
const HIDDEN: usize = 8;

struct Operation {
    features: [f32; FEATURES],
    exact: bool,
    key: (ToolId, CanonicalArgs),
    baseline: f32,
}

struct Replay {
    split: EvalSplit,
    has_tool: bool,
    prefixes: Vec<Vec<Operation>>,
}

struct Ranker {
    hidden: [[f32; FEATURES]; HIDDEN],
    bias: [f32; HIDDEN],
    output: [f32; HIDDEN],
    intercept: f32,
}

impl Ranker {
    fn new() -> Self {
        Self {
            hidden: std::array::from_fn(|i| {
                std::array::from_fn(|j| ((i * 13 + j * 7) as f32).sin() * 0.2)
            }),
            bias: [0.0; HIDDEN],
            output: [0.1; HIDDEN],
            intercept: 0.0,
        }
    }

    fn forward(&self, x: &[f32; FEATURES]) -> ([f32; HIDDEN], f32) {
        let hidden = std::array::from_fn(|i| {
            let weighted_sum = self.hidden[i]
                .iter()
                .zip(x)
                .map(|(w, x)| w * x)
                .sum::<f32>();
            (weighted_sum + self.bias[i]).tanh()
        });
        let logit = self
            .output
            .iter()
            .zip(hidden)
            .map(|(w, h)| w * h)
            .sum::<f32>()
            + self.intercept;
        (hidden, super::super::l1::sigmoid(logit))
    }

    fn update(&mut self, x: &[f32; FEATURES], exact: bool, weight: f32) {
        let (hidden, score) = self.forward(x);
        let change = (f32::from(exact) - score) * 0.025 * weight;
        self.intercept += change;
        for (i, activation) in hidden.into_iter().enumerate() {
            let gradient = change * self.output[i] * (1.0 - activation * activation);
            self.output[i] += change * activation;
            self.bias[i] += gradient;
            for (weight, x) in self.hidden[i].iter_mut().zip(x) {
                *weight += gradient * x;
            }
        }
    }
}

fn features(operation: &Operation, sparse: bool) -> [f32; FEATURES] {
    let mut features = operation.features;
    if !sparse {
        features[5..].fill(0.0);
    }
    features
}

fn replay(
    dataset: &EvalDataset,
    config: &EvalConfig,
    width: usize,
) -> (Vec<Replay>, Vec<u128>, Vec<u128>) {
    let classes = std::iter::once(NO_TOOL_CLASS.to_owned())
        .chain(dataset.seen_tools.iter().cloned())
        .collect::<Vec<_>>();
    let train = |split| {
        dataset
            .examples
            .iter()
            .filter(|ex| ex.split == split)
            .map(to_training_utterance)
            .collect::<Vec<_>>()
    };
    let weights = train_l1_model_on_splits(
        &config.train_config,
        &classes,
        &train(EvalSplit::Train),
        &train(EvalSplit::Val),
    )
    .weights;
    let mut predictor = MicroPredictor::new(
        PredictionConfig {
            max_candidates: width,
            ..Default::default()
        },
        Some(weights),
    );
    predictor.on_catalog_changed(&dataset.catalog);
    let mut retriever = SchemaRetriever::default();
    retriever.index(1, &dataset.catalog);
    let auth = eval_auth_context(&dataset.catalog);
    let wall = DateTime::from_timestamp(config.reference_wall_timestamp, 0).unwrap();
    let mut baseline_ns = Vec::new();
    let mut retrieval_ns = Vec::new();
    let mut rows = Vec::new();
    for example in &dataset.examples {
        let session = SessionId::new(&example.id);
        let words = example.text.split_whitespace().collect::<Vec<_>>();
        let mut prefixes = Vec::new();
        for (index, fraction) in config.prefix_fractions.iter().enumerate() {
            let cut = (words.len() as f32 * fraction).ceil() as usize;
            let text = words[..cut].join(" ");
            let now = MonoTime::from_ms(index as u64 * 200);
            let delta = TranscriptDelta {
                turn: TurnRef {
                    session: session.clone(),
                    turn: 1,
                    revision: index as u64 + 1,
                },
                stable_prefix_bytes: text.len(),
                text,
                is_final: index + 1 == config.prefix_fractions.len(),
                audio_end_sample: 0,
                observed_at: now,
            };
            let start = Instant::now();
            let candidates = predictor.update(&PredictionInput {
                delta: &delta,
                auth: &auth,
                assistant_context: None,
                catalog_version: 1,
                now_mono: now,
                now_wall: wall,
            });
            if matches!(
                example.split,
                EvalSplit::HeldOutTest | EvalSplit::UnseenTools
            ) {
                baseline_ns.push(start.elapsed().as_nanos());
            }
            let start = Instant::now();
            let retrieved = retriever.retrieve(&delta.text, dataset.catalog.len());
            if matches!(
                example.split,
                EvalSplit::HeldOutTest | EvalSplit::UnseenTools
            ) {
                retrieval_ns.push(start.elapsed().as_nanos());
            }
            prefixes.push(
                candidates
                    .into_iter()
                    .filter(|c| c.ready)
                    .map(|candidate| {
                        let schema = &dataset
                            .catalog
                            .iter()
                            .find(|spec| spec.id == candidate.tool)
                            .unwrap()
                            .schema
                            .input_schema;
                        let required = schema["required"].as_array().map_or(0, Vec::len);
                        let explicit = candidate
                            .arg_states
                            .values()
                            .filter(|state| {
                                matches!(state, crate::predict::ArgValueState::Known(_))
                            })
                            .count();
                        let rank = retrieved
                            .iter()
                            .position(|item| item.tool_id == candidate.tool);
                        let expected = canonicalize_tool_args(
                            &candidate.tool,
                            &example.expected_args,
                            &auth,
                            wall,
                        );
                        Operation {
                            features: [
                                rank.map_or(0.0, |index| retrieved[index].normalized_score),
                                rank.map_or(0.0, |index| 1.0 / (1 + index) as f32),
                                explicit.min(4) as f32 / 4.0,
                                required.min(4) as f32 / 4.0,
                                f32::from(delta.is_final),
                                candidate.p_tool,
                                candidate.p_args_given_tool,
                                candidate.p_stable_given_args,
                            ],
                            baseline: candidate.joint_confidence(),
                            exact: example.expected_tool.as_deref()
                                == Some(candidate.tool.as_str())
                                && expected == candidate.args,
                            key: (candidate.tool, candidate.args),
                        }
                    })
                    .collect(),
            );
        }
        predictor.reset_session(&session);
        rows.push(Replay {
            split: example.split,
            has_tool: example.expected_tool.is_some(),
            prefixes,
        });
    }
    (rows, baseline_ns, retrieval_ns)
}

fn evaluate(
    rows: &[Replay],
    split: EvalSplit,
    score: &impl Fn(&Operation) -> f32,
    threshold: f32,
) -> Value {
    let mut tool_cases = 0;
    let mut coverage = 0;
    let mut wasted = 0;
    let mut requests = 0;
    let mut lead_ms = Vec::new();
    let mut recall = [[0; 3]; 4];
    let mut generator_recall = [0; 4];
    let mut times = Vec::new();
    for row in rows.iter().filter(|row| row.split == split) {
        tool_cases += usize::from(row.has_tool);
        let mut earliest = None;
        let mut dispatched = HashSet::new();
        for (index, operations) in row.prefixes.iter().enumerate() {
            generator_recall[index] +=
                usize::from(operations.iter().any(|operation| operation.exact));
            let start = Instant::now();
            let mut ranked = operations
                .iter()
                .map(|operation| (score(operation), operation))
                .collect::<Vec<_>>();
            ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
            times.push(start.elapsed().as_nanos());
            for (slot, k) in [1, 2, 4].into_iter().enumerate() {
                recall[index][slot] +=
                    usize::from(ranked.iter().take(k).any(|(_, operation)| operation.exact));
            }
            if let Some((_, operation)) = ranked.first().filter(|(score, _)| *score >= threshold)
                && dispatched.insert(&operation.key)
            {
                requests += 1;
                wasted += usize::from(!operation.exact);
                if operation.exact {
                    earliest.get_or_insert(index);
                }
            }
        }
        if let Some(index) = earliest {
            coverage += 1;
            lead_ms.push((3 - index) * 200);
        }
    }
    times.sort_unstable();
    json!({
        "split": split, "threshold": threshold, "tool_cases": tool_cases, "recall_at_1_2_4": recall,
        "covered": coverage, "wasted": wasted, "requests": requests, "nominal_lead_ms": lead_ms,
        "ready_generator_recall": generator_recall,
        "rank_ns_p50": times[times.len() / 2], "rank_ns_p95": times[times.len() * 95 / 100],
    })
}

#[test]
#[ignore = "release CPU experiment for portable schema-conditioned ranking"]
fn schema_ranker_replay() {
    let config = EvalConfig::default();
    let dataset = default_eval_dataset();
    verify_zero_leakage(&dataset).unwrap();
    let (rows, mut baseline_ns, mut retrieval_ns) = replay(&dataset, &config, 4);
    baseline_ns.sort_unstable();
    retrieval_ns.sort_unstable();
    let splits = [
        EvalSplit::Train,
        EvalSplit::Val,
        EvalSplit::HeldOutTest,
        EvalSplit::UnseenTools,
    ]
    .map(|split| rows.iter().filter(|row| row.split == split).count());
    println!(
        "RANKER_META {}",
        json!({
            "model_parameters": std::mem::size_of::<Ranker>() / std::mem::size_of::<f32>(),
            "shared_candidate_generation_ns_p50": baseline_ns[baseline_ns.len() / 2],
            "shared_candidate_generation_ns_p95": baseline_ns[baseline_ns.len() * 95 / 100],
            "additional_bm25_retrieval_ns_p50": retrieval_ns[retrieval_ns.len() / 2],
            "additional_bm25_retrieval_ns_p95": retrieval_ns[retrieval_ns.len() * 95 / 100],
            "seed": config.train_config.seed, "epochs": 100, "prefixes": config.prefix_fractions,
            "splits": splits
        })
    );
    let mut rankers = [Ranker::new(), Ranker::new()];
    for (model, sparse) in rankers.iter_mut().zip([false, true]) {
        for _ in 0..100 {
            for operation in rows
                .iter()
                .filter(|row| row.split == EvalSplit::Train)
                .flat_map(|row| row.prefixes.iter().flatten())
            {
                model.update(&features(operation, sparse), operation.exact, 1.0);
            }
        }
    }
    for round in 0..5 {
        for offset in 0..3 {
            let variant = (round + offset) % 3;
            let score = |operation: &Operation| match variant {
                0 => operation.baseline,
                _ => {
                    rankers[variant - 1]
                        .forward(&features(operation, variant == 2))
                        .1
                }
            };
            let threshold = (0..=20)
                .map(|i| i as f32 / 20.0)
                .max_by_key(|threshold| {
                    let val = evaluate(&rows, EvalSplit::Val, &score, *threshold);
                    let utility =
                        2 * val["covered"].as_i64().unwrap() - val["wasted"].as_i64().unwrap();
                    (utility, -(val["wasted"].as_i64().unwrap()))
                })
                .unwrap();
            for split in [EvalSplit::HeldOutTest, EvalSplit::UnseenTools] {
                let mut result = evaluate(&rows, split, &score, threshold);
                result["variant"] =
                    json!(["sparse_rules", "schema_mlp", "schema_sparse_mlp"][variant]);
                result["round"] = json!(round);
                println!("RANKER {result}");
            }
        }
    }
}

#[test]
#[ignore = "release CPU experiment for latency-aware ranking"]
fn latency_aware_ranker_replay() {
    let config = EvalConfig::default();
    let dataset = default_eval_dataset();
    verify_zero_leakage(&dataset).unwrap();
    let (rows, mut base_ns, mut feature_ns) = replay(&dataset, &config, 4);
    let (wide, _, _) = replay(&dataset, &config, dataset.catalog.len());
    base_ns.sort_unstable();
    feature_ns.sort_unstable();
    let mut baseline = Ranker::new();
    let mut weighted = Ranker::new();
    for _ in 0..100 {
        for row in rows.iter().filter(|row| row.split == EvalSplit::Train) {
            for (index, prefix) in row.prefixes.iter().enumerate() {
                for operation in prefix {
                    let x = features(operation, true);
                    baseline.update(&x, operation.exact, 1.0);
                    let weight = match (operation.exact, index) {
                        (true, 0..=2) => 3.0,
                        (true, _) => 0.2,
                        (false, _) => 1.0,
                    };
                    weighted.update(&x, operation.exact, weight);
                }
            }
        }
    }
    let utility = |result: &Value| {
        let hidden = result["nominal_lead_ms"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap().min(80))
            .sum::<i64>();
        hidden - 40 * result["wasted"].as_i64().unwrap() - 10 * result["requests"].as_i64().unwrap()
    };
    let split_counts = [
        EvalSplit::Train,
        EvalSplit::Val,
        EvalSplit::HeldOutTest,
        EvalSplit::UnseenTools,
    ]
    .map(|split| rows.iter().filter(|row| row.split == split).count());
    println!(
        "LATENCY_RANK_META {}",
        json!({
            "width": 4, "diagnostic_width":dataset.catalog.len(), "service_ms":80,
            "miss_cost_ms":40, "request_cost_ms":10, "epochs":100,
            "base_ns_p50": base_ns[base_ns.len()/2], "base_ns_p95": base_ns[base_ns.len()*95/100],
            "extra_retrieval_ns_p50": feature_ns[feature_ns.len()/2],
            "extra_retrieval_ns_p95": feature_ns[feature_ns.len()*95/100],
            "split_counts": split_counts,
        })
    );
    for round in 0..5 {
        for offset in 0..4 {
            let model = (round + offset) % 4;
            let score = |operation: &Operation| match model {
                0 => operation.features[0],
                1 => operation.baseline,
                2 => baseline.forward(&features(operation, true)).1,
                _ => weighted.forward(&features(operation, true)).1,
            };
            let threshold = (0..=20)
                .map(|i| i as f32 / 20.0)
                .chain([f32::INFINITY])
                .max_by_key(|threshold| {
                    utility(&evaluate(&rows, EvalSplit::Val, &score, *threshold))
                })
                .unwrap();
            for split in [EvalSplit::HeldOutTest, EvalSplit::UnseenTools] {
                let mut row = evaluate(&rows, split, &score, threshold);
                row["abstain_all"] = json!(threshold.is_infinite());
                row["round"] = json!(round);
                row["model"] = json!(
                    [
                        "schema_overlap",
                        "sparse_rules",
                        "hybrid",
                        "early_weighted_hybrid"
                    ][model]
                );
                row["estimated_net_ms"] = json!(utility(&row));
                row["wide_ready_generator_recall"] =
                    evaluate(&wide, split, &score, threshold)["ready_generator_recall"].clone();
                println!("LATENCY_RANK {row}");
            }
        }
    }
}
