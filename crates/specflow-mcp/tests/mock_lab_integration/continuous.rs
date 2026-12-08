use super::*;
use specflow_core::config::{DependentDispatch, DependentPrediction};
use specflow_core::types::{AssistantDelta, BargeIn};
use specflow_mcp::mock_services::AdminResetRequest;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Variant {
    Cache,
    One,
    Two,
    Adaptive,
    Historical,
    Continuous,
    Freshness,
    Oracle,
}

#[derive(Clone, Copy, Debug)]
enum Case {
    Required,
    ParentOnly,
    Competing,
    Assistant,
    LateResult,
    Interrupted,
    LaterTurn,
}

impl Case {
    fn demand(self) -> bool {
        matches!(
            self,
            Self::Required | Self::Assistant | Self::LateResult | Self::LaterTurn
        )
    }
}

fn engine(replay: &ContactReplay, variant: Variant, case: Case) -> SpecflowEngine {
    let edge =
        matches!(
            variant,
            Variant::Two
                | Variant::Adaptive
                | Variant::Historical
                | Variant::Continuous
                | Variant::Freshness
        ) || (variant == Variant::Oracle && case.demand() && !matches!(case, Case::LaterTurn));
    let source = format!(
        "{CONTACT_READS}{}",
        if edge { CONTACT_DEPENDENCY } else { "" }
    );
    let dispatch = if variant == Variant::Freshness {
        DependentDispatch::FreshnessAware
    } else {
        DependentDispatch::Immediate
    };
    ordered_engine(replay, variant, case, &source, dispatch)
}

fn ordered_engine(
    replay: &ContactReplay,
    variant: Variant,
    case: Case,
    source: &str,
    dispatch: DependentDispatch,
) -> SpecflowEngine {
    let policy = Arc::new(PolicyEngine::from_toml_str(source).unwrap());
    let mut cfg = SpecflowConfig::default();
    cfg.engine.mode = if variant == Variant::Cache {
        OperationMode::Observe
    } else {
        OperationMode::Transparent
    };
    cfg.engine.allow_oracle_prefetch = variant == Variant::Oracle;
    cfg.speculation.transparent_beam = true;
    cfg.speculation.dependent_dispatch = dispatch;
    cfg.speculation.dependent_prediction = match variant {
        Variant::Adaptive => DependentPrediction::Adaptive,
        Variant::Oracle if matches!(case, Case::Assistant | Case::LateResult) => {
            DependentPrediction::Continuous
        }
        Variant::Historical => DependentPrediction::Historical,
        Variant::Continuous | Variant::Freshness => DependentPrediction::Continuous,
        _ => DependentPrediction::Fixed,
    };
    cfg.prediction.backend = "schema_only".to_owned();
    cfg.prediction.max_candidates = 2;
    cfg.prediction.min_joint_confidence = 0.45;
    cfg.telemetry.trace_level = TraceLevel::Detailed;
    let predictor = MicroPredictor::new(cfg.prediction.clone(), None).with_policy(policy.clone());
    let engine = SpecflowEngine::new(
        cfg,
        policy,
        Box::new(predictor),
        replay.client.clone(),
        Arc::new(InMemoryWriteLedger::new()),
        None,
        replay.clock.clone(),
    )
    .unwrap();
    engine.register_tools(replay.catalog.clone());
    engine
}

fn auth() -> AuthContext {
    let mut auth = test_auth();
    auth.scopes.insert("contacts.detail".to_owned());
    auth
}

async fn input(
    replay: &ContactReplay,
    engine: &SpecflowEngine,
    turn: &TurnRef,
    text: &str,
    final_input: bool,
) {
    engine
        .process_event(
            Event::TranscriptDelta(TranscriptDelta {
                turn: turn.clone(),
                stable_prefix_bytes: text.len(),
                text: text.to_owned(),
                is_final: final_input,
                audio_end_sample: 0,
                observed_at: replay.clock.now_mono(),
            }),
            Some(auth()),
        )
        .await;
}

async fn call(engine: &SpecflowEngine, turn: &TurnRef, tool: &str, args: Value) -> ToolCallOrigin {
    let mut request = call_req(tool, args.clone());
    request.auth = auth();
    request.turn = Some(turn.clone());
    let result = engine.call(request).await.unwrap();
    assert!(!result.is_error, "{result:?}");
    if let Some(value) = args.get("contact_id") {
        assert_eq!(&result.payload["contact_id"], value);
    }
    result.origin
}

async fn assistant(
    replay: &ContactReplay,
    engine: &SpecflowEngine,
    turn: &TurnRef,
    identity: AuthContext,
) {
    engine
        .process_event(
            Event::AssistantDelta(AssistantDelta {
                turn: turn.clone(),
                text: "Next I will consult contacts.get".to_owned(),
                is_final: false,
                observed_at: replay.clock.now_mono(),
            }),
            Some(identity),
        )
        .await;
}

async fn wait_for_reads(engine: &SpecflowEngine) {
    tokio::time::timeout(Duration::from_secs(2), async {
        while engine.stats_snapshot().inflight_requests > 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn continuous_assistant_requires_a_confirmed_current_result_and_matching_identity() {
    let replay = ContactReplay::start().await;
    let engine = engine(&replay, Variant::Continuous, Case::Assistant);
    let mut turn = TurnRef {
        session: SessionId::new("continuous"),
        turn: 1,
        revision: 1,
    };
    input(&replay, &engine, &turn, "find the contact", true).await;
    assistant(&replay, &engine, &turn, auth()).await;
    assert_eq!(engine.stats_snapshot().speculative_dispatches, 0);
    call(
        &engine,
        &turn,
        "contacts.search",
        json!({"query":"Maria Silva"}),
    )
    .await;
    let mut other = auth();
    other.tenant = TenantId::new("foreign");
    assistant(&replay, &engine, &turn, other).await;
    assert_eq!(engine.stats_snapshot().speculative_dispatches, 0);
    assistant(&replay, &engine, &turn, auth()).await;
    assistant(&replay, &engine, &turn, auth()).await;
    wait_for_reads(&engine).await;
    assert_eq!(engine.stats_snapshot().speculative_dispatches, 1);
    let mut request = call_req("contacts.get", json!({"contact_id":"cnt-maria-silva"}));
    request.auth = auth();
    request.turn = Some(turn.clone());
    let cached = engine.call(request.clone()).await.unwrap();
    assert_eq!(cached.origin, ToolCallOrigin::CacheHit);
    engine.cache().clear();
    let ordinary = engine.call(request).await.unwrap();
    assert_eq!(ordinary.origin, ToolCallOrigin::Upstream);
    assert_eq!(cached.payload, ordinary.payload);
    assert_eq!(cached.schema_version, ordinary.schema_version);
    assert_eq!(cached.source_version, ordinary.source_version);
    assert!(!cached.is_error && !ordinary.is_error);
    turn.turn += 1;
    input(&replay, &engine, &turn, "second contact", true).await;
    call(
        &engine,
        &turn,
        "contacts.search",
        json!({"query":"Elena Costa"}),
    )
    .await;
    engine
        .process_event(
            Event::BargeIn(BargeIn {
                session: turn.session.clone(),
                turn: turn.turn,
                observed_at: replay.clock.now_mono(),
            }),
            Some(auth()),
        )
        .await;
    assistant(&replay, &engine, &turn, auth()).await;
    assert_eq!(engine.stats_snapshot().speculative_dispatches, 1);
    replay.shutdown().await;
}

#[derive(Clone, Copy)]
struct Signals {
    transcript: bool,
    history: bool,
    assistant: bool,
}

async fn ordered_case(
    replay: &ContactReplay,
    variant: Variant,
    case: Case,
    lead: u64,
    gap: u64,
    keep_trace: bool,
) -> Value {
    ordered_with_signals(
        replay,
        variant,
        case,
        lead,
        gap,
        keep_trace,
        Signals {
            transcript: !matches!(case, Case::Assistant | Case::LateResult | Case::LaterTurn),
            history: matches!(case, Case::Required | Case::LateResult),
            assistant: matches!(case, Case::Assistant),
        },
    )
    .await
}

async fn ordered_with_signals(
    replay: &ContactReplay,
    variant: Variant,
    case: Case,
    lead: u64,
    gap: u64,
    keep_trace: bool,
    signals: Signals,
) -> Value {
    let engine = engine(replay, variant, case);
    let mut turn = TurnRef {
        session: SessionId::new("ordered"),
        turn: 1,
        revision: 1,
    };
    for _ in 0..5 {
        input(replay, &engine, &turn, "look those up", true).await;
        call(
            &engine,
            &turn,
            "contacts.search",
            json!({"query":"David Kim"}),
        )
        .await;
        if signals.history {
            tokio::time::sleep(Duration::from_millis(70)).await;
            call(
                &engine,
                &turn,
                "contacts.get",
                json!({"contact_id":"cnt-david-kim"}),
            )
            .await;
        }
        turn.turn += 1;
    }
    let trace = engine.event_trace().unwrap();
    let mut cursor = 0;
    loop {
        let page = trace.read(cursor, 64);
        cursor = page.next_after;
        if page.events.len() < 64 {
            break;
        }
    }
    let audit_before = replay.mock.audit_log().entries.len();
    let start = Instant::now();
    if !signals.transcript {
        input(replay, &engine, &turn, "look up the person", false).await;
    } else {
        input(replay, &engine, &turn, "contacts search", false).await;
    }
    tokio::time::sleep(Duration::from_millis(15)).await;
    turn.revision += 1;
    let text = if !signals.transcript {
        "look up the person"
    } else if matches!(case, Case::Interrupted) {
        "contacts search query=David"
    } else if matches!(case, Case::Required) {
        "contacts search query=Elena then contacts.get"
    } else {
        "contacts search query=Elena"
    };
    let predict_started = Instant::now();
    input(replay, &engine, &turn, text, false).await;
    let ingest_us = predict_started.elapsed().as_micros();
    if matches!(case, Case::Interrupted) {
        engine
            .process_event(
                Event::BargeIn(BargeIn {
                    session: turn.session.clone(),
                    turn: turn.turn,
                    observed_at: replay.clock.now_mono(),
                }),
                Some(auth()),
            )
            .await;
        turn.revision += 1;
        input(replay, &engine, &turn, "contacts search query=Elena", true).await;
    }
    tokio::time::sleep(Duration::from_millis(lead)).await;
    let parent_demand = replay.clock.now_mono();
    let mut foreground = Instant::now();
    let parent = call(&engine, &turn, "contacts.search", json!({"query":"Elena"})).await;
    let mut foreground_us = foreground.elapsed().as_micros();
    let parent_wait_us = foreground_us;
    if signals.assistant {
        assistant(replay, &engine, &turn, auth()).await;
    }
    tokio::time::sleep(Duration::from_millis(gap)).await;
    let mut child = None;
    let mut child_demand = None;
    let mut child_wait_us = None;
    if matches!(case, Case::LaterTurn) {
        turn.turn += 1;
        turn.revision = 1;
        input(
            replay,
            &engine,
            &turn,
            "contacts get contact_id=cnt-elena-costa",
            false,
        )
        .await;
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    if case.demand() || matches!(case, Case::Competing) {
        child_demand = Some(replay.clock.now_mono());
        foreground = Instant::now();
        let id = if case.demand() {
            "cnt-elena-costa"
        } else {
            "cnt-maria-silva"
        };
        child = Some(call(&engine, &turn, "contacts.get", json!({"contact_id":id})).await);
        child_wait_us = Some(foreground.elapsed().as_micros());
        foreground_us += child_wait_us.unwrap();
    }
    let total_us = start.elapsed().as_micros();
    wait_for_reads(&engine).await;
    let audit = replay.mock.audit_log();
    let rows = &audit.entries[audit_before..];
    let traced = trace.read(cursor, 64);
    assert!(traced.events.len() < 64);
    let mut parent_op = None;
    let mut child_op = None;
    for event in &traced.events {
        if let TraceKind::AgentCallStarted { operation, .. } = event.event {
            if parent_op.is_none() {
                parent_op = Some(operation);
            } else {
                child_op = Some(operation);
            }
        }
    }
    let mut parent_lead_ms = None;
    let mut child_lead_ms = None;
    let mut parent_recalled = false;
    let mut child_scheduled = 0;
    for event in &traced.events {
        match event.event {
            TraceKind::Hypothesis {
                operation, ready, ..
            } if Some(operation) == parent_op => {
                parent_recalled |= ready;
            }
            TraceKind::Dispatch { operation, .. } if Some(operation) == parent_op => {
                parent_lead_ms = Some(parent_demand.saturating_sub_ms(event.mono_ns));
            }
            TraceKind::Dispatch { operation, .. } if Some(operation) == child_op => {
                child_lead_ms = child_demand.map(|demand| demand.saturating_sub_ms(event.mono_ns));
            }
            _ => {}
        }
        if matches!(event.event, TraceKind::Dispatch { .. }) {
            child_scheduled += 1;
        }
    }
    json!({
        "variant": format!("{variant:?}"), "case": format!("{case:?}"), "lead_ms": lead, "model_gap_ms": gap,
        "forecast_lead_ms": [parent_lead_ms, child_lead_ms], "parent_ready_exact_at_2": parent_recalled,
        "origins": [Some(parent), child], "demands": 1 + usize::from(child.is_some()),
        "foreground_us": foreground_us, "parent_foreground_us": parent_wait_us,
        "child_foreground_us": child_wait_us, "total_us": total_us, "ingest_us": ingest_us,
        "dispatches": child_scheduled,
        "actual_upstream": rows.iter().map(|row| json!({"tool":row.tool, "service_us":(row.completed_mono_ns - row.started_mono_ns) / 1000, "error":row.is_error, "write":row.write_committed})).collect::<Vec<_>>(),
        "trace": keep_trace.then_some(traced.events),
    })
}

#[tokio::test]
#[ignore = "release replay for continuous prediction over ordered conversations"]
async fn continuous_ordered_replay() {
    let replay = ContactReplay::start().await;
    let variants = [
        Variant::Cache,
        Variant::One,
        Variant::Two,
        Variant::Adaptive,
        Variant::Historical,
        Variant::Continuous,
        Variant::Oracle,
    ];
    ordered_case(&replay, Variant::Cache, Case::ParentOnly, 25, 0, false).await;
    for round in 0..5 {
        for (case, lead, gap) in [
            (Case::Required, 25, 100),
            (Case::ParentOnly, 120, 0),
            (Case::Competing, 120, 65),
            (Case::Assistant, 25, 100),
            (Case::LateResult, 80, 130),
            (Case::Interrupted, 25, 0),
            (Case::LaterTurn, 1100, 0),
        ] {
            let latency = if matches!(case, Case::Competing | Case::LaterTurn) {
                80
            } else {
                40
            };
            replay.mock.set_fault_profile(FaultProfile {
                default_latency: LatencyProfile::Fixed { ms: latency },
                ..Default::default()
            });
            for offset in 0..variants.len() {
                let variant = variants[(round + offset) % variants.len()];
                let mut row = ordered_case(
                    &replay,
                    variant,
                    case,
                    lead,
                    gap,
                    round == 0 && variant == Variant::Continuous,
                )
                .await;
                row["round"] = json!(round);
                println!("CONTINUOUS {row}");
            }
        }
    }
    replay.shutdown().await;
}

#[tokio::test]
async fn continuous_rate_limit_keeps_the_ordinary_follow_on() {
    let replay = ContactReplay::start().await;
    let engine = engine(&replay, Variant::Continuous, Case::Assistant);
    let turn = TurnRef {
        session: SessionId::new("rate-limit"),
        turn: 1,
        revision: 1,
    };
    input(&replay, &engine, &turn, "find the contact", true).await;
    call(
        &engine,
        &turn,
        "contacts.search",
        json!({"query":"Maria Silva"}),
    )
    .await;
    replay.mock.set_fault_profile(FaultProfile {
        rules: vec![FaultRule {
            tools: vec!["contacts.get".to_owned()],
            probability: 1.0,
            only_attempts: Some(vec![1]),
            kind: FaultKind::RateLimit {
                retry_after_ms: 10,
                message: None,
            },
        }],
        ..Default::default()
    });
    assistant(&replay, &engine, &turn, auth()).await;
    wait_for_reads(&engine).await;
    assert_eq!(engine.stats_snapshot().speculative_dispatches, 1);
    let origin = call(
        &engine,
        &turn,
        "contacts.get",
        json!({"contact_id":"cnt-maria-silva"}),
    )
    .await;
    assert_eq!(origin, ToolCallOrigin::Upstream);
    assert!(
        replay
            .mock
            .audit_log()
            .entries
            .iter()
            .any(|row| row.tool == "contacts.get" && row.is_error)
    );
    replay.shutdown().await;
}

#[tokio::test]
async fn scoped_mcp_turn_metadata_associates_the_actual_parent_call() {
    use rmcp::model::{CallToolRequestParams, RequestMetaObject};
    use specflow_core::error::Result;
    use specflow_core::traits::BoxFuture;
    use specflow_core::types::ToolCallResponse;
    use specflow_mcp::{GatewayToolHandler, SpecflowMcpServer, StaticIdentityMapper};

    struct Gateway(SpecflowEngine);

    impl GatewayToolHandler for Gateway {
        fn list_tools(&self) -> BoxFuture<'_, Result<Vec<ToolSpec>>> {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn call(&self, req: ToolCallRequest) -> BoxFuture<'_, Result<ToolCallResponse>> {
            Box::pin(self.0.call(req))
        }
    }

    let replay = ContactReplay::start().await;
    let engine = engine(&replay, Variant::Continuous, Case::Assistant);
    let turn = TurnRef {
        session: SessionId::new("downstream"),
        turn: 1,
        revision: 1,
    };
    input(&replay, &engine, &turn, "find the contact", true).await;
    let gateway = SpecflowMcpServer::new(
        Arc::new(Gateway(engine.clone())),
        Arc::new(StaticIdentityMapper::new(auth()).unwrap()),
        true,
    );
    let (a, b) = tokio::io::duplex(64 * 1024);
    let server = tokio::spawn(async move {
        rmcp::serve_server(gateway, b)
            .await
            .unwrap()
            .waiting()
            .await
            .unwrap();
    });
    let client = rmcp::serve_client((), a).await.unwrap();
    let mut params =
        CallToolRequestParams::new("contacts.search").with_arguments(serde_json::Map::from_iter([
            ("query".to_owned(), json!("Maria Silva")),
        ]));
    let mut metadata = RequestMetaObject::new();
    metadata.insert("specflow.dev/turn".to_owned(), json!(&turn));
    params.meta = Some(metadata);
    let result = client.peer().call_tool(params).await.unwrap();
    assert_eq!(
        result.structured_content.unwrap()["matches"][0]["contact_id"],
        "cnt-maria-silva"
    );
    assistant(&replay, &engine, &turn, auth()).await;
    wait_for_reads(&engine).await;
    assert_eq!(engine.stats_snapshot().speculative_dispatches, 1);
    client.cancel().await.unwrap();
    server.await.unwrap();
    replay.shutdown().await;
}

#[tokio::test]
async fn confirmed_parent_can_rebind_an_expired_speculative_child() {
    let replay = ContactReplay::start().await;
    let row = ordered_case(
        &replay,
        Variant::Continuous,
        Case::Required,
        2200,
        100,
        true,
    )
    .await;
    assert_eq!(row["origins"], json!(["cache_hit", "cache_hit"]), "{row}");
    assert_eq!(row["dispatches"], 3);
    replay.shutdown().await;
}

#[tokio::test]
#[ignore = "release replay for lead times longer than the speculative child deadline"]
async fn continuous_long_lead_replay() {
    let replay = ContactReplay::start().await;
    let variants = [
        Variant::One,
        Variant::Two,
        Variant::Continuous,
        Variant::Freshness,
    ];
    ordered_case(&replay, Variant::One, Case::ParentOnly, 25, 0, false).await;
    for round in 0..5 {
        for offset in 0..variants.len() {
            let variant = variants[(round + offset) % variants.len()];
            let mut row = ordered_case(
                &replay,
                variant,
                Case::Required,
                2200,
                100,
                round == 0 && matches!(variant, Variant::Continuous | Variant::Freshness),
            )
            .await;
            row["round"] = json!(round);
            println!("LONG_LEAD {row}");
        }
    }
    replay.shutdown().await;
}

#[tokio::test]
#[ignore = "release wall-clock ablation of ordered contextual inputs"]
async fn continuous_signal_ablation() {
    let replay = ContactReplay::start().await;
    let arms = [
        ("ordinary_cache", Variant::Cache, false, false, false),
        ("transcript", Variant::One, true, false, false),
        (
            "transcript_speculative_result",
            Variant::Two,
            true,
            false,
            false,
        ),
        (
            "foreground_result",
            Variant::Continuous,
            false,
            false,
            false,
        ),
        (
            "history_without_result_trigger",
            Variant::Historical,
            false,
            true,
            false,
        ),
        (
            "foreground_result_and_history",
            Variant::Continuous,
            false,
            true,
            false,
        ),
        (
            "foreground_result_and_assistant",
            Variant::Continuous,
            false,
            false,
            true,
        ),
        ("combined", Variant::Continuous, true, true, true),
    ];
    for round in 0..5 {
        for (case, lead, gap) in [(Case::Required, 25, 100), (Case::ParentOnly, 120, 0)] {
            for offset in 0..arms.len() {
                let (name, variant, transcript, history, assistant) =
                    arms[(round + offset) % arms.len()];
                let signals = Signals {
                    transcript,
                    history,
                    assistant,
                };
                let mut row =
                    ordered_with_signals(&replay, variant, case, lead, gap, round == 0, signals)
                        .await;
                row["round"] = json!(round);
                row["arm"] = json!(name);
                println!("SIGNALS {row}");
            }
        }
    }
    replay.shutdown().await;
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FreshnessCase {
    ShortTtl,
    ShortLead,
    LongTtl,
    EarlyDemand,
    LateDemand,
    VariableLatency,
    Invalidated,
    Interrupted,
}

async fn freshness_trial(
    replay: &ContactReplay,
    variant: Variant,
    dispatch: DependentDispatch,
    case: FreshnessCase,
) -> Value {
    let gap_ms = if case == FreshnessCase::ShortLead {
        65
    } else {
        350
    };
    let ttl_ms = if case == FreshnessCase::LongTtl {
        700
    } else {
        120
    };
    let source = format!("{CONTACT_READS}{CONTACT_DEPENDENCY}").replace(
        "max_ttl_ms = 30000\nrequires = [\"contacts.detail\"]",
        &format!("max_ttl_ms = {ttl_ms}\nrequires = [\"contacts.detail\"]"),
    );
    let engine = ordered_engine(replay, variant, Case::Required, &source, dispatch);
    let mut turn = TurnRef {
        session: SessionId::new("freshness"),
        turn: 1,
        revision: 1,
    };
    for (query, id) in [
        ("David Kim", "cnt-david-kim"),
        ("Alex Chen", "cnt-alex-chen"),
        ("Sam Patel", "cnt-sam-patel"),
        ("Sam Brooks", "cnt-sam-brooks"),
    ] {
        input(replay, &engine, &turn, "please look up the person", true).await;
        call(&engine, &turn, "contacts.search", json!({"query":query})).await;
        tokio::time::sleep(Duration::from_millis(gap_ms)).await;
        call(&engine, &turn, "contacts.get", json!({"contact_id":id})).await;
        turn.turn += 1;
    }
    let trace = engine.event_trace().unwrap();
    let audit_before = replay.mock.audit_log().entries.len();
    input(replay, &engine, &turn, "please look up the person", true).await;
    let start = Instant::now();
    let parent = call(
        &engine,
        &turn,
        "contacts.search",
        json!({"query":"Elena Costa"}),
    )
    .await;
    let parent_us = start.elapsed().as_micros();
    assert_eq!(parent, ToolCallOrigin::Upstream);
    match case {
        FreshnessCase::Invalidated => {
            engine
                .process_event(
                    Event::ResourceChanged(specflow_core::types::ResourceChanged {
                        upstream: UpstreamId::new("lab"),
                        source_id: "contacts".to_owned(),
                        source_version: specflow_core::types::SourceVersion::new("updated"),
                        observed_at: replay.clock.now_mono(),
                    }),
                    Some(auth()),
                )
                .await;
        }
        FreshnessCase::Interrupted => {
            engine
                .process_event(
                    Event::BargeIn(BargeIn {
                        session: turn.session.clone(),
                        turn: turn.turn,
                        observed_at: replay.clock.now_mono(),
                    }),
                    Some(auth()),
                )
                .await;
        }
        _ => {}
    }
    let consumption_gap = match case {
        FreshnessCase::EarlyDemand => 25,
        FreshnessCase::LateDemand => gap_ms + 240,
        _ => gap_ms,
    };
    let oracle_lead = if variant == Variant::Oracle {
        consumption_gap.min(if case == FreshnessCase::VariableLatency {
            90
        } else {
            55
        })
    } else {
        0
    };
    tokio::time::sleep(Duration::from_millis(consumption_gap - oracle_lead)).await;
    if variant == Variant::Oracle
        && !matches!(
            case,
            FreshnessCase::Invalidated | FreshnessCase::Interrupted
        )
    {
        engine
            .oracle_prefetch(
                turn.session.clone(),
                turn.turn,
                ToolId::new("contacts.get"),
                CanonicalArgs::from_value(&json!({"contact_id":"cnt-elena-costa"})).unwrap(),
                auth(),
            )
            .await
            .unwrap();
    }
    if oracle_lead > 0 {
        tokio::time::sleep(Duration::from_millis(oracle_lead)).await;
    }
    let demand = replay.clock.now_mono();
    let child_start = Instant::now();
    let origin = call(
        &engine,
        &turn,
        "contacts.get",
        json!({"contact_id":"cnt-elena-costa"}),
    )
    .await;
    let child_us = child_start.elapsed().as_micros();
    let total_us = start.elapsed().as_micros();
    if case == FreshnessCase::EarlyDemand {
        tokio::time::sleep(Duration::from_millis(gap_ms)).await;
    }
    wait_for_reads(&engine).await;
    let mut cursor = 0;
    let mut events = Vec::new();
    loop {
        let page = trace.read(cursor, 64);
        cursor = page.next_after;
        let done = page.events.len() < 64;
        events.extend(page.events.into_iter().filter(|event| {
            event
                .turn
                .as_ref()
                .is_some_and(|t| t.turn == turn.turn && t.revision == turn.revision)
        }));
        if done {
            break;
        }
    }
    let dispatch_lead_ms = events.iter().find_map(|event| {
        matches!(event.event, TraceKind::Dispatch { .. })
            .then(|| demand.saturating_sub_ms(event.mono_ns))
    });
    let delay_ms = events.iter().find_map(|event| match event.event {
        TraceKind::SpeculationDeferred { delay_ms, .. } => Some(delay_ms),
        _ => None,
    });
    let audit = replay.mock.audit_log();
    let actual = &audit.entries[audit_before..];
    assert!(
        actual
            .iter()
            .all(|row| !row.is_error && !row.write_committed)
    );
    json!({"case":format!("{case:?}"), "variant":format!("{variant:?}/{dispatch:?}"),
        "demand_gap_ms": consumption_gap, "ttl_ms": ttl_ms, "origin":origin,
        "delay_ms":delay_ms, "dispatch_lead_ms":dispatch_lead_ms, "parent_us":parent_us,
        "child_us":child_us, "total_us":total_us, "upstream_calls":actual.len(), "trace":events})
}

#[tokio::test]
async fn transcript_read_defers_to_preserve_short_ttl() {
    let replay = ContactReplay::start().await;
    let source = CONTACT_READS.replace(
        "max_ttl_ms = 30000\nrequires = [\"contacts.read\"]",
        "max_ttl_ms = 120\nrequires = [\"contacts.read\"]",
    );
    let engine = ordered_engine(
        &replay,
        Variant::Freshness,
        Case::ParentOnly,
        &source,
        DependentDispatch::FreshnessAware,
    );
    let mut turn = TurnRef {
        session: SessionId::new("deferred-transcript"),
        turn: 1,
        revision: 1,
    };
    for query in ["David Kim", "Maria Silva", "Sam Brooks"] {
        input(&replay, &engine, &turn, "look up the person", true).await;
        call(&engine, &turn, "contacts.search", json!({"query": query})).await;
        turn.turn += 1;
    }

    input(
        &replay,
        &engine,
        &turn,
        "contacts search query=Elena",
        false,
    )
    .await;
    assert_eq!(engine.stats_snapshot().speculative_dispatches, 0);
    assert!(
        engine
            .event_trace()
            .unwrap()
            .read(0, 64)
            .events
            .iter()
            .any(|entry| { matches!(entry.event, TraceKind::SpeculationDeferred { .. }) })
    );
    tokio::time::sleep(Duration::from_millis(365)).await;
    assert_eq!(
        call(&engine, &turn, "contacts.search", json!({"query": "Elena"})).await,
        ToolCallOrigin::CacheHit
    );
    replay.shutdown().await;
}

#[tokio::test]
async fn deferred_child_rechecks_demand_interruption_and_source_version() {
    let replay = ContactReplay::start().await;
    for case in [
        FreshnessCase::EarlyDemand,
        FreshnessCase::Invalidated,
        FreshnessCase::Interrupted,
    ] {
        let row = freshness_trial(
            &replay,
            Variant::Continuous,
            DependentDispatch::FreshnessAware,
            case,
        )
        .await;
        assert!(row["delay_ms"].as_u64().unwrap() > 0);
        assert_eq!(row["origin"], json!(ToolCallOrigin::Upstream));
        assert_eq!(row["upstream_calls"], 2);
        assert!(row["dispatch_lead_ms"].is_null());
    }
    replay.shutdown().await;
}

#[tokio::test]
#[ignore = "release wall-clock replay for freshness-aware dispatch"]
async fn freshness_aware_ordered_replay() {
    let replay = ContactReplay::start().await;
    let variance = ContactReplay::start_with_latency(LatencyProfile::Range {
        min_ms: 20,
        max_ms: 100,
    })
    .await;
    let variants = [
        (Variant::Continuous, DependentDispatch::Immediate),
        (Variant::Continuous, DependentDispatch::FreshnessAware),
        (Variant::Oracle, DependentDispatch::Immediate),
    ];
    for round in 0..5 {
        for case in [
            FreshnessCase::ShortTtl,
            FreshnessCase::ShortLead,
            FreshnessCase::LongTtl,
            FreshnessCase::EarlyDemand,
            FreshnessCase::LateDemand,
            FreshnessCase::VariableLatency,
            FreshnessCase::Invalidated,
            FreshnessCase::Interrupted,
        ] {
            let service = if case == FreshnessCase::VariableLatency {
                &variance
            } else {
                &replay
            };
            for offset in 0..variants.len() {
                let (variant, dispatch) = variants[(round + offset) % variants.len()];
                service.mock.reset(AdminResetRequest {
                    scenario_id: format!("freshness-{case:?}"),
                    seed: 42 + round as u64,
                    ..Default::default()
                });
                let mut row = freshness_trial(service, variant, dispatch, case).await;
                row["round"] = json!(round);
                println!("FRESHNESS {row}");
            }
        }
    }
    replay.shutdown().await;
    variance.shutdown().await;
}
