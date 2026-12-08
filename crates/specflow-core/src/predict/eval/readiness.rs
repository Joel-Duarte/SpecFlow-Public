use super::*;

#[derive(Deserialize)]
struct Tool {
    description: String,
    schema: Value,
}

#[derive(Deserialize)]
struct Scenario {
    id: String,
    tool: Option<ToolId>,
    args: Value,
    earliest_oracle_prefix: Option<usize>,
    prefixes: [String; 4],
}

#[derive(Deserialize)]
struct Cohort {
    prefix_observed_ms: [u64; 4],
    catalogs: BTreeMap<String, BTreeMap<ToolId, Tool>>,
    scenarios: BTreeMap<String, Vec<Scenario>>,
}

fn prefix_result(
    expected: &Scenario,
    candidates: &[Candidate],
    retrieved: &[crate::predict::retriever::RetrievedTool],
    prefix: usize,
    cut: u64,
    elapsed_ns: u128,
) -> Value {
    let target = |candidate: &&Candidate| Some(&candidate.tool) == expected.tool.as_ref();
    let exact = |candidate: &&Candidate| {
        target(candidate)
            && candidate.ready
            && candidate.args.to_value().ok().as_ref() == Some(&expected.args)
    };
    let generated = candidates.iter().any(|candidate| exact(&candidate));
    let available = expected
        .earliest_oracle_prefix
        .is_some_and(|earliest| earliest <= prefix);
    let target_rank = retrieved
        .iter()
        .position(|row| Some(&row.tool_id) == expected.tool.as_ref())
        .map(|i| i + 1);
    let ready: Vec<_> = candidates
        .iter()
        .filter(|candidate| candidate.ready)
        .collect();
    let exact_rank = ready.iter().position(exact).map(|i| i + 1);
    let no_ready = ready.is_empty();
    let diagnosis = match (expected.tool.is_some(), available, generated) {
        (false, _, _) => {
            if no_ready {
                "no_ready_candidate"
            } else {
                "ready_without_final_demand"
            }
        }
        (true, false, _) => "arguments_not_yet_causally_available",
        (true, true, true) => "exact_generated",
        (true, true, false) if target_rank.is_none() => "tool_retrieval_miss",
        (true, true, false) => match candidates.iter().find(target) {
            Some(candidate)
                if candidate
                    .arg_states
                    .values()
                    .any(|state| matches!(state, crate::predict::ArgValueState::Ambiguous(_))) =>
            {
                "ambiguous_entities"
            }
            Some(candidate) if candidate.ready => "incorrect_extraction",
            Some(candidate)
                if !candidate
                    .arg_states
                    .values()
                    .any(|state| matches!(state, crate::predict::ArgValueState::Missing)) =>
            {
                "schema_validation_failure"
            }
            _ => "missing_argument_candidate",
        },
    };
    let selected = ready.first().filter(|c| c.joint_confidence() >= 0.60);
    json!({
        "prefix":prefix, "observed_ms":cut, "oracle_exact_available":available,
        "tool_retrieval_rank":target_rank, "exact_ready_rank":exact_rank,
        "diagnosis":diagnosis, "generation_ns":elapsed_ns, "ready_candidates":ready.len(),
        "selection_confidence":selected.map(|c|c.joint_confidence()),
        "selected_exact":selected.is_some_and(exact),
        "selection":if selected.is_none() { "abstain" } else { "select" },
        "top_ready_confidence":ready.first().map(|c|c.joint_confidence()),
        "ready_tools":ready.iter().map(|candidate| candidate.tool.as_str()).collect::<Vec<_>>(),
    })
}

#[test]
#[ignore = "release causal readiness diagnostic on frozen synthetic catalogs"]
fn causal_readiness_replay() {
    let cohort: Cohort = serde_json::from_str(include_str!(
        "../../../../../benchmarks/manifests/m8-readiness.json"
    ))
    .unwrap();
    let wall = DateTime::from_timestamp(DEFAULT_REFERENCE_WALL_TS, 0).unwrap();
    for (catalog_id, tools) in cohort.catalogs {
        let catalog: Vec<_> = tools
            .into_iter()
            .map(|(id, tool)| ToolSpec {
                name: id.as_str().to_owned(),
                id,
                upstream: UpstreamId::new(&catalog_id),
                description: tool.description,
                schema: ToolSchema {
                    version: SchemaVersion::new("1"),
                    input_schema: tool.schema,
                    output_schema: None,
                },
                required_scopes: BTreeSet::new(),
            })
            .collect();
        let mut retriever = SchemaRetriever::default();
        retriever.index(1, &catalog);
        let auth = eval_auth_context(&catalog);
        for (round, schema_slot_extraction) in
            (0..5).flat_map(|round| [(round, round % 2 == 1), (round, round % 2 == 0)])
        {
            let mut predictor = MicroPredictor::new(
                PredictionConfig {
                    backend: "schema_only".to_owned(),
                    schema_slot_extraction,
                    max_candidates: 4,
                    ..Default::default()
                },
                None,
            );
            predictor.on_catalog_changed(&catalog);
            for scenario in &cohort.scenarios[&catalog_id] {
                let session = SessionId::new(&scenario.id);
                let mut prefixes = Vec::new();
                for (index, (text, cut)) in scenario
                    .prefixes
                    .iter()
                    .zip(cohort.prefix_observed_ms)
                    .enumerate()
                {
                    let delta = TranscriptDelta {
                        turn: TurnRef {
                            session: session.clone(),
                            turn: 1,
                            revision: index as u64 + 1,
                        },
                        stable_prefix_bytes: text.len(),
                        text: text.to_owned(),
                        is_final: index == 3,
                        audio_end_sample: 0,
                        observed_at: MonoTime::from_ms(cut),
                    };
                    let retrieved = retriever.retrieve(text, catalog.len());
                    let start = Instant::now();
                    let candidates = predictor.update(&PredictionInput {
                        delta: &delta,
                        auth: &auth,
                        assistant_context: None,
                        catalog_version: 1,
                        now_mono: delta.observed_at,
                        now_wall: wall,
                    });
                    prefixes.push(prefix_result(
                        scenario,
                        &candidates,
                        &retrieved,
                        index + 1,
                        cut,
                        start.elapsed().as_nanos(),
                    ));
                }
                println!(
                    "READINESS {}",
                    json!({"catalog":catalog_id,"case":scenario.id,"round":round,"schema_slot_extraction":schema_slot_extraction,"has_tool":scenario.tool.is_some(),"earliest_oracle_prefix":scenario.earliest_oracle_prefix,"prefixes":prefixes})
                );
                predictor.reset_session(&session);
            }
        }
    }
}
