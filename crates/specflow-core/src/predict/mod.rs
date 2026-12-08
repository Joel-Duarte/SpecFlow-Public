pub mod eval;
pub mod l0;
pub mod l1;
pub mod retriever;
pub mod slots;
pub mod trainer;
pub(crate) mod transition;

pub use eval::{
    EvalConfig, EvalDataset, EvalExample, EvalSplit, PredictorEvalReport, PredictorKind,
    PredictorSplitResult, PrefixMetrics, SplitCounts, default_eval_catalog, default_eval_dataset,
    evaluate_default_benchmark, evaluate_predictor, verify_zero_leakage,
};
pub use l0::{L0Candidate, is_l0_known_tool, predict_l0, validate_args_against_schema};
pub use l1::{FEATURE_BUCKETS, L1ModelWeights, MicroPredictor, NO_TOOL_CLASS};
pub use retriever::{RetrievedTool, SchemaRetriever};
pub use slots::{ArgValueState, ExtractedSlots, extract_slots};
pub use trainer::{
    CalibrationMetrics, TrainConfig, TrainReport, TrainingUtterance, train_l1_model,
    train_l1_model_on_splits,
};

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use chrono::{DateTime, Utc};
    use serde_json::json;

    use crate::clock::MonoTime;
    use crate::config::PredictionConfig;
    use crate::predict::{
        ArgValueState, EvalConfig, EvalSplit, L1ModelWeights, MicroPredictor, PredictorKind,
        TrainConfig, default_eval_catalog, default_eval_dataset, evaluate_default_benchmark,
        extract_slots, is_l0_known_tool, train_l1_model, verify_zero_leakage,
    };
    use crate::traits::{PredictionInput, Predictor};
    use crate::types::{
        AuthContext, PolicyEpoch, PrincipalId, SchemaVersion, SessionId, TenantId, ToolId,
        ToolSchema, ToolSpec, TranscriptDelta, TurnRef, UpstreamId,
    };

    fn sample_catalog() -> Vec<ToolSpec> {
        vec![
            ToolSpec {
                id: ToolId::new("weather.forecast"),
                upstream: UpstreamId::new("mock"),
                name: "weather.forecast".to_owned(),
                description: "Get weather forecast and temperature for a city location".to_owned(),
                schema: ToolSchema {
                    version: SchemaVersion::new("v1"),
                    input_schema: json!({
                        "type": "object",
                        "properties": {
                            "location": { "type": "string", "description": "City name" },
                            "date": { "type": "string", "description": "ISO date YYYY-MM-DD" }
                        },
                        "required": ["location"]
                    }),
                    output_schema: None,
                },
                required_scopes: BTreeSet::from(["weather.read".to_owned()]),
            },
            ToolSpec {
                id: ToolId::new("calendar.next_event"),
                upstream: UpstreamId::new("mock"),
                name: "calendar.next_event".to_owned(),
                description: "List upcoming calendar events or next meeting".to_owned(),
                schema: ToolSchema {
                    version: SchemaVersion::new("v1"),
                    input_schema: json!({
                        "type": "object",
                        "properties": {
                            "date": { "type": "string" },
                            "range": { "type": "string" }
                        }
                    }),
                    output_schema: None,
                },
                required_scopes: BTreeSet::from(["calendar.read".to_owned()]),
            },
            ToolSpec {
                id: ToolId::new("email.send"),
                upstream: UpstreamId::new("mock"),
                name: "email.send".to_owned(),
                description: "Send an email message to a recipient".to_owned(),
                schema: ToolSchema {
                    version: SchemaVersion::new("v1"),
                    input_schema: json!({
                        "type": "object",
                        "properties": {
                            "to": { "type": "string" },
                            "subject": { "type": "string" },
                            "body": { "type": "string" }
                        },
                        "required": ["to", "subject", "body"]
                    }),
                    output_schema: None,
                },
                required_scopes: BTreeSet::from(["email.send".to_owned()]),
            },
        ]
    }

    fn sample_auth() -> AuthContext {
        AuthContext {
            tenant: TenantId::new("t1"),
            principal: PrincipalId::new("u1"),
            scopes: BTreeSet::from([
                "weather.read".to_owned(),
                "calendar.read".to_owned(),
                "email.send".to_owned(),
            ]),
            policy_epoch: PolicyEpoch(1),
            locale: "en-US".to_owned(),
            timezone: "UTC".to_owned(),
        }
    }

    fn fixed_wall() -> DateTime<Utc> {
        DateTime::from_timestamp(1_764_842_400, 0).expect("valid timestamp")
    }

    fn make_delta(
        session: &str,
        turn: u64,
        revision: u64,
        text: &str,
        is_final: bool,
    ) -> TranscriptDelta {
        TranscriptDelta {
            turn: TurnRef {
                session: SessionId::new(session),
                turn,
                revision,
            },
            stable_prefix_bytes: text.len(),
            text: text.to_owned(),
            is_final,
            audio_end_sample: 16_000,
            observed_at: MonoTime::from_ms(100 * revision),
        }
    }

    #[test]
    fn en_and_pt_weather_calendar_email_and_no_tool() {
        let mut predictor = MicroPredictor::new(PredictionConfig::default(), None);
        predictor.on_catalog_changed(&sample_catalog());
        let auth = sample_auth();
        let wall = fixed_wall();

        let en_weather = make_delta("s1", 1, 1, "check the weather in Porto tomorrow", false);
        let cands = predictor.update(&PredictionInput {
            delta: &en_weather,
            auth: &auth,
            assistant_context: None,
            catalog_version: 1,
            now_mono: MonoTime::from_ms(100),
            now_wall: wall,
        });
        assert!(!cands.is_empty());
        assert_eq!(cands[0].tool.as_str(), "weather.forecast");
        assert!(cands[0].ready);
        let args = cands[0].args.to_value().expect("valid json");
        assert_eq!(args["location"], "Porto");
        assert_eq!(args["date"], "2025-12-05");

        let pt_cal = make_delta(
            "s1",
            2,
            1,
            "qual é a minha próxima reunião na agenda",
            false,
        );
        let cands = predictor.update(&PredictionInput {
            delta: &pt_cal,
            auth: &auth,
            assistant_context: None,
            catalog_version: 1,
            now_mono: MonoTime::from_ms(200),
            now_wall: wall,
        });
        assert!(!cands.is_empty());
        assert_eq!(cands[0].tool.as_str(), "calendar.next_event");
        assert!(cands[0].ready);

        let pt_email = make_delta(
            "s1",
            3,
            1,
            "envia um email para maria@example.com assunto projeto a dizer tudo pronto",
            true,
        );
        let cands = predictor.update(&PredictionInput {
            delta: &pt_email,
            auth: &auth,
            assistant_context: None,
            catalog_version: 1,
            now_mono: MonoTime::from_ms(300),
            now_wall: wall,
        });
        assert!(!cands.is_empty());
        assert_eq!(cands[0].tool.as_str(), "email.send");
        assert!(cands[0].ready);
        let email_args = cands[0].args.to_value().expect("valid json");
        assert_eq!(email_args["to"], "maria@example.com");
        assert_eq!(email_args["subject"], "projeto");
        assert_eq!(email_args["body"], "tudo pronto");

        let chitchat = make_delta("s1", 4, 1, "hello how are you doing", true);
        let cands = predictor.update(&PredictionInput {
            delta: &chitchat,
            auth: &auth,
            assistant_context: None,
            catalog_version: 1,
            now_mono: MonoTime::from_ms(400),
            now_wall: wall,
        });
        assert!(cands.is_empty());
    }

    #[test]
    fn porto_to_lisbon_correction_retracts_and_lowers_stability() {
        let mut predictor = MicroPredictor::new(PredictionConfig::default(), None);
        predictor.on_catalog_changed(&sample_catalog());
        let auth = sample_auth();
        let wall = fixed_wall();

        let rev1 = make_delta("s2", 1, 1, "what is the weather in Porto", false);
        let cands1 = predictor.update(&PredictionInput {
            delta: &rev1,
            auth: &auth,
            assistant_context: None,
            catalog_version: 1,
            now_mono: MonoTime::from_ms(100),
            now_wall: wall,
        });
        assert_eq!(cands1[0].args.to_value().unwrap()["location"], "Porto");
        let stable_before = cands1[0].p_stable_given_args;

        let rev2 = make_delta(
            "s2",
            1,
            2,
            "what is the weather in Porto actually Lisbon",
            false,
        );
        let slots = extract_slots(&rev2.text, wall);
        assert!(slots.had_correction);
        assert_eq!(slots.location.as_deref(), Some("Lisbon"));
        assert_eq!(slots.retracted_locations, vec!["Porto".to_owned()]);

        let cands2 = predictor.update(&PredictionInput {
            delta: &rev2,
            auth: &auth,
            assistant_context: None,
            catalog_version: 1,
            now_mono: MonoTime::from_ms(200),
            now_wall: wall,
        });
        assert_eq!(cands2[0].args.to_value().unwrap()["location"], "Lisbon");
        assert!(cands2[0].p_stable_given_args < stable_before);
    }

    #[test]
    fn negation_abstains_en_and_pt() {
        let mut predictor = MicroPredictor::new(PredictionConfig::default(), None);
        predictor.on_catalog_changed(&sample_catalog());
        let auth = sample_auth();
        let wall = fixed_wall();

        for text in [
            "never mind don't check the weather in Porto",
            "esquece não quero saber do tempo em Lisboa",
            "cancel the email to alice@example.com",
        ] {
            let delta = make_delta("s3", 1, 1, text, true);
            let cands = predictor.update(&PredictionInput {
                delta: &delta,
                auth: &auth,
                assistant_context: None,
                catalog_version: 1,
                now_mono: MonoTime::from_ms(100),
                now_wall: wall,
            });
            assert!(cands.is_empty(), "expected abstention for: {text}");
        }
    }

    #[test]
    fn unseen_dynamic_mcp_tool_retrieval() {
        let mut catalog = sample_catalog();
        catalog.push(ToolSpec {
            id: ToolId::new("stocks.quote"),
            upstream: UpstreamId::new("finance-mcp"),
            name: "stocks.quote".to_owned(),
            description: "Fetch real-time stock market ticker price and quote".to_owned(),
            schema: ToolSchema {
                version: SchemaVersion::new("v1"),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "ticker": { "type": "string", "description": "Stock ticker symbol" }
                    }
                }),
                output_schema: None,
            },
            required_scopes: BTreeSet::from(["finance.read".to_owned()]),
        });

        let mut predictor = MicroPredictor::new(PredictionConfig::default(), None);
        predictor.on_catalog_changed(&catalog);
        let mut auth = sample_auth();
        auth.scopes.extend(
            catalog
                .iter()
                .flat_map(|tool| tool.required_scopes.iter().cloned()),
        );
        let wall = fixed_wall();

        let delta = make_delta("s4", 1, 1, "get the stock market ticker quote", false);
        let cands = predictor.update(&PredictionInput {
            delta: &delta,
            auth: &auth,
            assistant_context: None,
            catalog_version: 1,
            now_mono: MonoTime::from_ms(100),
            now_wall: wall,
        });
        assert!(!cands.is_empty());
        assert_eq!(cands[0].tool.as_str(), "stocks.quote");
        assert!(cands[0].ready);
    }

    #[test]
    fn trainer_produces_calibrated_serializable_l1_weights() {
        let report = train_l1_model(&TrainConfig::default());
        assert!(report.metrics.train_examples > 20);
        assert!(report.metrics.val_examples > 5);
        assert!(
            report.metrics.top1_accuracy >= 0.70,
            "top1_accuracy too low: {}",
            report.metrics.top1_accuracy
        );
        assert!(
            report.metrics.brier_score < 0.60,
            "brier_score too high: {}",
            report.metrics.brier_score
        );
        assert!(
            report.metrics.ece <= 0.35,
            "ece too high: {}",
            report.metrics.ece
        );
        assert!(report.metrics.nll_after_cal <= report.metrics.nll_before_cal + 1e-4);

        let serialized = report.weights.to_json_string().expect("serialize weights");
        let reloaded = L1ModelWeights::from_json_str(&serialized).expect("deserialize weights");
        assert_eq!(reloaded.classes, report.weights.classes);

        let mut predictor = MicroPredictor::new(PredictionConfig::default(), Some(reloaded));
        predictor.on_catalog_changed(&sample_catalog());
        let auth = sample_auth();
        let delta = make_delta("s5", 1, 1, "qual é o tempo no Porto amanhã", false);
        let cands = predictor.update(&PredictionInput {
            delta: &delta,
            auth: &auth,
            assistant_context: None,
            catalog_version: 1,
            now_mono: MonoTime::from_ms(100),
            now_wall: fixed_wall(),
        });
        assert!(!cands.is_empty());
        assert_eq!(cands[0].tool.as_str(), "weather.forecast");
        assert!(cands[0].joint_confidence() > 0.5);
    }

    #[test]
    fn expanded_en_domains_extract_slots_and_predict_ready_args() {
        let catalog = default_eval_catalog();
        let mut predictor = MicroPredictor::new(PredictionConfig::default(), None);
        predictor.on_catalog_changed(&catalog);
        let mut auth = sample_auth();
        auth.scopes.extend(
            catalog
                .iter()
                .flat_map(|tool| tool.required_scopes.iter().cloned()),
        );
        let wall = fixed_wall();

        let cases: &[(&str, &str, serde_json::Value)] = &[
            (
                "find contact Alex Rivera",
                "contacts.search",
                json!({"query": "Alex Rivera"}),
            ),
            (
                "search my unread emails from Sarah about budget",
                "email.search",
                json!({"from": "Sarah", "query": "budget", "unread_only": true}),
            ),
            (
                "find files in Finance about quarterly report",
                "files.search",
                json!({"folder": "Finance", "query": "quarterly report"}),
            ),
            (
                "search flights from Boston to Seattle tomorrow under 450",
                "travel.search_flights",
                json!({"origin": "Boston", "destination": "Seattle", "date": "2025-12-05", "max_price": 450.0}),
            ),
            (
                "calculate 20% of 450",
                "calc.evaluate",
                json!({"expression": "20% of 450"}),
            ),
            (
                "convert 72 fahrenheit to celsius",
                "calc.convert_units",
                json!({"value": 72.0, "from_unit": "fahrenheit", "to_unit": "celsius"}),
            ),
            (
                "resolve location Portland for me",
                "location.resolve",
                json!({"query": "Portland"}),
            ),
            (
                "list all my meetings tomorrow",
                "calendar.list_events",
                json!({"date": "2025-12-05"}),
            ),
            (
                "schedule a meeting titled Design Review tomorrow at 14:00 with Alex",
                "calendar.create_event",
                json!({"title": "Design Review", "start_time": "2025-12-05T14:00:00Z", "attendees": ["Alex"]}),
            ),
        ];

        for (idx, (text, expected_tool, expected_args)) in cases.iter().enumerate() {
            let delta = make_delta("en-domains", (idx + 1) as u64, 1, text, true);
            let cands = predictor.update(&PredictionInput {
                delta: &delta,
                auth: &auth,
                assistant_context: None,
                catalog_version: 1,
                now_mono: MonoTime::from_ms(((idx + 1) as u64) * 100),
                now_wall: wall,
            });
            assert!(!cands.is_empty(), "no candidate for: {text}");
            assert_eq!(
                cands[0].tool.as_str(),
                *expected_tool,
                "wrong tool for: {text}"
            );
            assert!(cands[0].ready, "expected ready args for: {text}");
            let actual = cands[0].args.to_value().expect("valid json");
            for (k, v) in expected_args.as_object().expect("expected object") {
                assert_eq!(
                    actual.get(k),
                    Some(v),
                    "arg mismatch on key '{k}' for '{text}': actual={actual}"
                );
            }
        }
    }

    #[test]
    fn carries_referenced_arguments_and_marks_their_provenance() {
        let mut predictor = MicroPredictor::new(PredictionConfig::default(), None);
        predictor.on_catalog_changed(&sample_catalog());
        let auth = sample_auth();
        let wall = fixed_wall();
        let first = make_delta("carry", 1, 1, "Check the weather in Lisbon tomorrow", true);
        let first_candidates = predictor.update(&PredictionInput {
            delta: &first,
            auth: &auth,
            assistant_context: None,
            catalog_version: 1,
            now_mono: MonoTime::from_ms(100),
            now_wall: wall,
        });
        assert!(first_candidates.iter().any(|candidate| {
            candidate.tool.as_str() == "weather.forecast"
                && matches!(
                    candidate.arg_states.get("location"),
                    Some(ArgValueState::Known(_))
                )
        }));

        let next = make_delta("carry", 2, 1, "What's the forecast there tomorrow?", true);
        let next_candidates = predictor.update(&PredictionInput {
            delta: &next,
            auth: &auth,
            assistant_context: None,
            catalog_version: 1,
            now_mono: MonoTime::from_ms(200),
            now_wall: wall,
        });
        let weather = next_candidates
            .iter()
            .find(|candidate| candidate.tool.as_str() == "weather.forecast")
            .expect("weather candidate");
        assert_eq!(weather.args.to_value().unwrap()["location"], "Lisbon");
        assert!(matches!(
            weather.arg_states.get("location"),
            Some(ArgValueState::InferredFromContext(value)) if value == "Lisbon"
        ));
    }

    #[test]
    fn partial_arguments_remain_unready_and_report_missing_required_slots() {
        let mut predictor = MicroPredictor::new(PredictionConfig::default(), None);
        predictor.on_catalog_changed(&sample_catalog());
        let auth = sample_auth();
        let delta = make_delta("partial", 1, 1, "What's the weather forecast?", false);
        let candidates = predictor.update(&PredictionInput {
            delta: &delta,
            auth: &auth,
            assistant_context: None,
            catalog_version: 1,
            now_mono: MonoTime::from_ms(100),
            now_wall: fixed_wall(),
        });
        let weather = candidates
            .iter()
            .find(|candidate| candidate.tool.as_str() == "weather.forecast")
            .expect("partial weather candidate");
        assert!(!weather.ready);
        assert_eq!(weather.args.to_value().unwrap(), json!({}));
        assert!(matches!(
            weather.arg_states.get("location"),
            Some(ArgValueState::Missing)
        ));
    }

    #[test]
    fn flight_destination_correction_updates_slots() {
        let wall = fixed_wall();
        let slots = extract_slots("fly from Houston to Atlanta actually Miami tomorrow", wall);
        assert!(slots.had_correction);
        assert_eq!(slots.origin.as_deref(), Some("Houston"));
        assert_eq!(slots.destination.as_deref(), Some("Miami"));
        assert_eq!(slots.date.as_deref(), Some("2025-12-05"));
    }

    #[test]
    fn unseen_tools_have_zero_l0_rules_and_generalize_via_schema_retriever() {
        let catalog = default_eval_catalog();
        for unseen_id in ["products.search", "tickets.lookup", "stocks.quote"] {
            let spec = catalog
                .iter()
                .find(|s| s.id.as_str() == unseen_id)
                .expect("unseen tool in catalog");
            assert!(
                !is_l0_known_tool(spec),
                "{unseen_id} must not be hardcoded in L0 rules"
            );
        }

        let mut predictor = MicroPredictor::new(PredictionConfig::default(), None);
        predictor.on_catalog_changed(&catalog);
        let mut auth = sample_auth();
        auth.scopes.extend(
            catalog
                .iter()
                .flat_map(|tool| tool.required_scopes.iter().cloned()),
        );
        let wall = fixed_wall();

        let prod_delta = make_delta(
            "unseen",
            1,
            1,
            "search the product catalog for wireless headphones under $150",
            true,
        );
        let prod_cands = predictor.update(&PredictionInput {
            delta: &prod_delta,
            auth: &auth,
            assistant_context: None,
            catalog_version: 1,
            now_mono: MonoTime::from_ms(100),
            now_wall: wall,
        });
        assert!(!prod_cands.is_empty());
        assert_eq!(prod_cands[0].tool.as_str(), "products.search");
        assert!(prod_cands[0].ready);
        let prod_args = prod_cands[0].args.to_value().unwrap();
        assert_eq!(prod_args["query"], "wireless headphones");
        assert_eq!(prod_args["max_price"], 150.0);

        let tkt_delta = make_delta(
            "unseen",
            2,
            1,
            "look up customer support ticket TKT-1042 status",
            true,
        );
        let tkt_cands = predictor.update(&PredictionInput {
            delta: &tkt_delta,
            auth: &auth,
            assistant_context: None,
            catalog_version: 1,
            now_mono: MonoTime::from_ms(200),
            now_wall: wall,
        });
        assert!(!tkt_cands.is_empty());
        assert_eq!(tkt_cands[0].tool.as_str(), "tickets.lookup");
        assert!(tkt_cands[0].ready);
        assert_eq!(
            tkt_cands[0].args.to_value().unwrap()["ticket_id"],
            "TKT-1042"
        );
    }

    #[test]
    fn zero_leakage_validator_passes_default_and_catches_leaks() {
        let dataset = default_eval_dataset();
        assert!(
            verify_zero_leakage(&dataset).is_ok(),
            "default dataset failed leakage check: {:?}",
            verify_zero_leakage(&dataset)
        );

        let mut dup_template = dataset.clone();
        dup_template
            .examples
            .iter_mut()
            .find(|e| e.split == EvalSplit::HeldOutTest)
            .unwrap()
            .template_id = "train_weather_1".to_owned();
        assert!(verify_zero_leakage(&dup_template).is_err());

        let mut dup_family = dataset.clone();
        dup_family
            .examples
            .iter_mut()
            .find(|e| e.split == EvalSplit::HeldOutTest)
            .unwrap()
            .family_id = "fam_tr_w1".to_owned();
        assert!(verify_zero_leakage(&dup_family).is_err());

        let mut dup_paraphrase = dataset.clone();
        dup_paraphrase
            .examples
            .iter_mut()
            .find(|e| e.split == EvalSplit::HeldOutTest)
            .unwrap()
            .text = "what is the weather in Porto tomorrow please".to_owned();
        assert!(verify_zero_leakage(&dup_paraphrase).is_err());

        let mut leaked_unseen_tool = dataset;
        leaked_unseen_tool
            .examples
            .iter_mut()
            .find(|e| e.split == EvalSplit::Train)
            .unwrap()
            .expected_tool = Some("products.search".to_owned());
        assert!(verify_zero_leakage(&leaked_unseen_tool).is_err());
    }

    #[test]
    fn section_12_generalization_eval_compares_all_four_predictors_across_prefixes() {
        let report = evaluate_default_benchmark(&EvalConfig::default())
            .expect("default predictor evaluation should succeed");
        assert!(report.leakage_verified);
        assert_eq!(report.prefix_fractions, vec![0.25, 0.50, 0.75, 1.0]);
        assert!(report.split_counts.unseen_tool_count >= 2);
        assert_eq!(report.results.len(), 8);

        let find = |kind: PredictorKind, split: EvalSplit| {
            report
                .results
                .iter()
                .find(|r| r.predictor == kind && r.split == split)
                .expect("result present")
        };

        let micro_test = find(PredictorKind::MicroPredictor, EvalSplit::HeldOutTest);
        let l0_test = find(PredictorKind::L0RulesOnly, EvalSplit::HeldOutTest);
        let bm25_test = find(PredictorKind::Bm25RetrieverOnly, EvalSplit::HeldOutTest);
        let oracle_test = find(PredictorKind::Oracle, EvalSplit::HeldOutTest);

        assert_eq!(micro_test.by_prefix.len(), 4);
        assert!(
            micro_test.final_tool_precision.unwrap_or(0.0) >= 0.85,
            "micro held_out tool precision too low: {:?}",
            micro_test.final_tool_precision
        );
        assert!(
            micro_test.final_tool_recall.unwrap_or(0.0) >= 0.85,
            "micro held_out tool recall too low: {:?}",
            micro_test.final_tool_recall
        );
        assert!(
            micro_test.final_full_arg_accuracy.unwrap_or(0.0) >= 0.75,
            "micro held_out full arg accuracy too low: {:?}",
            micro_test.final_full_arg_accuracy
        );
        assert!(
            micro_test.no_tool_false_positive_rate.unwrap_or(1.0) <= 0.20,
            "micro held_out no-tool FP too high: {:?}",
            micro_test.no_tool_false_positive_rate
        );
        assert!(
            micro_test.final_tool_recall.unwrap_or(0.0)
                >= bm25_test.final_tool_recall.unwrap_or(0.0)
        );
        assert!(
            oracle_test.final_full_arg_accuracy.unwrap_or(0.0)
                >= micro_test.final_full_arg_accuracy.unwrap_or(0.0)
        );
        assert!(oracle_test.wasted_calls == 0);
        assert!(l0_test.final_tool_recall.unwrap_or(0.0) >= 0.80);

        let micro_unseen = find(PredictorKind::MicroPredictor, EvalSplit::UnseenTools);
        let l0_unseen = find(PredictorKind::L0RulesOnly, EvalSplit::UnseenTools);
        let bm25_unseen = find(PredictorKind::Bm25RetrieverOnly, EvalSplit::UnseenTools);

        assert_eq!(
            l0_unseen.final_tool_recall.unwrap_or(0.0),
            0.0,
            "L0 rules must have 0% recall on unseen tools"
        );
        assert!(
            bm25_unseen.final_tool_recall.unwrap_or(0.0) >= 0.75,
            "BM25 retriever unseen recall too low: {:?}",
            bm25_unseen.final_tool_recall
        );
        assert!(
            micro_unseen.final_tool_recall.unwrap_or(0.0) >= 0.75,
            "MicroPredictor unseen recall too low: {:?}",
            micro_unseen.final_tool_recall
        );
        assert!(
            micro_unseen.final_full_arg_accuracy.unwrap_or(0.0) >= 0.65,
            "MicroPredictor unseen full arg accuracy too low: {:?}",
            micro_unseen.final_full_arg_accuracy
        );

        let json_out = report.to_json_pretty().expect("serialize report");
        assert!(json_out.contains("bm25_retriever_only"));
        assert!(json_out.contains("unseen_tools"));
        let md_out = report.to_markdown();
        assert!(md_out.contains("# Predictor Generalization Evaluation Report"));
        assert!(md_out.contains("held_out_test"));
        assert!(md_out.contains("unseen_tools"));
    }
}
