use super::*;
use crate::config::{DependentDispatch, SpeculationPolicyProfile};
use crate::predict::transition::TransitionHistory;
use crate::session::clamp_to_char_boundary;
use crate::types::{AssistantDelta, CandidateSource};

pub(super) struct Observation {
    turn: TurnRef,
    auth: AuthContext,
    key: CacheKey,
    token: Arc<()>,
    started: MonoTime,
}

impl SpecflowEngine {
    pub(super) fn begin_observation(&self, req: &ToolCallRequest) -> Option<Observation> {
        if !matches!(
            self.config.speculation.dependent_prediction,
            DependentPrediction::Historical | DependentPrediction::Continuous
        ) || req.speculative
            || !req.auth.is_identified()
        {
            return None;
        }
        let turn = req.turn.as_ref()?;
        let key = self.build_cache_key(&req.auth, &req.tool, &req.args);
        let catalog = self.catalog_version.load(Ordering::SeqCst);
        let mut sessions = self.sessions.lock().ok()?;
        let state = sessions.get_mut(&turn.session)?;
        if state.closed
            || state.current_turn_ref() != *turn
            || state.auth.as_ref() != Some(&req.auth)
        {
            return None;
        }
        let history = state.transitions.get_or_insert_with(Default::default);
        if history.catalog != catalog {
            **history = TransitionHistory::default();
            history.catalog = catalog;
        }
        if history.foreground_call.is_some() {
            history.interrupt();
        }
        history.pending = None;
        history.deferred = None;
        history.epoch = Arc::new(());
        let token = Arc::new(());
        history.foreground_call = Some(token.clone());
        Some(Observation {
            turn: turn.clone(),
            auth: req.auth.clone(),
            key,
            token,
            started: self.clock.now_mono(),
        })
    }

    pub(super) fn finish_observation(
        &self,
        observation: Observation,
        result: &Result<ToolCallResponse>,
    ) {
        let Observation {
            turn,
            auth,
            key,
            token,
            started,
        } = observation;
        let now = self.clock.now_mono();
        let catalog = self.catalog_version.load(Ordering::SeqCst);
        let parent = Candidate {
            turn: turn.clone(),
            tool: key.tool_id.clone(),
            args: key.canonical_args.clone(),
            arg_states: BTreeMap::new(),
            p_tool: 1.0,
            p_args_given_tool: 1.0,
            p_stable_given_args: 1.0,
            ready: true,
            predicted_remaining_ms: 0,
            deadline: now.saturating_add_ms(3000),
        };
        let success = result.as_ref().ok().filter(|response| !response.is_error);
        let plan =
            success.and_then(|result| self.bind_dependent_read(&parent, &auth, &key, result, 0));
        let decision = {
            let Ok(mut sessions) = self.sessions.lock() else {
                return;
            };
            let Some(state) = sessions.get_mut(&turn.session) else {
                return;
            };
            if state.closed
                || state.current_turn_ref() != turn
                || state.auth.as_ref() != Some(&auth)
            {
                return;
            }
            let Some(history) = &mut state.transitions else {
                return;
            };
            if history.catalog != catalog
                || !history
                    .foreground_call
                    .as_ref()
                    .is_some_and(|active| Arc::ptr_eq(active, &token))
            {
                return;
            }
            history.foreground_call = None;
            if success.is_none()
                || key.relevant_source_version.as_str()
                    != self.cache_generation.load(Ordering::SeqCst).to_string()
            {
                history.interrupt();
                return;
            }
            let prediction = plan
                .as_ref()
                .and_then(|plan| history.probability(&key.tool_id, &plan.candidate.tool));
            if let Some(resp) = success {
                if let Some((parent_tool, parent_payload)) = history.last_read_output.as_ref()
                    && *parent_tool != key.tool_id
                    && self.can_learn_param_edge(parent_tool, &key.tool_id)
                    && let Ok(child_args) = key.canonical_args.to_value()
                {
                    self.record_learned_param_edges(
                        &auth,
                        catalog,
                        parent_tool,
                        parent_payload,
                        &key.tool_id,
                        &child_args,
                    );
                }
                if self.can_learn_param_source(&key.tool_id) {
                    history.last_read_output = Some((key.tool_id.clone(), resp.payload.clone()));
                }
            }
            history.observe(
                &key.tool_id,
                &key.canonical_args,
                plan.as_ref(),
                started,
                now,
            );
            if self.config.speculation.dependent_prediction == DependentPrediction::Continuous {
                if let Some(mut plan) = plan {
                    let (probability, lead) = prediction.unwrap_or_default();
                    let aggressive = self.config.speculation.policy_profile
                        == Some(SpeculationPolicyProfile::Aggressive);
                    if !aggressive
                        && (probability < self.config.prediction.min_joint_confidence || lead == 0)
                    {
                        history.pending = Some(plan);
                        None
                    } else {
                        let prob = if aggressive && probability == 0.0 {
                            0.9
                        } else {
                            probability
                        };
                        plan.candidate.p_tool = prob;
                        plan.candidate.predicted_remaining_ms = lead;
                        Some((history.epoch.clone(), plan, prob))
                    }
                } else {
                    None
                }
            } else {
                None
            }
        };
        if success.is_some_and(|response| response.origin == ToolCallOrigin::Upstream)
            && let Ok(mut scheduler) = self.scheduler.lock()
        {
            scheduler.record_latency(
                &key.tool_id,
                now.saturating_sub_ns(started) as f64 / 1_000_000.0,
            );
        }
        if let Some((epoch, plan, probability)) = decision {
            self.trace_transition(&plan, &auth, probability, "agent_result");
            self.schedule_read_plan(Some(Prerequisite::Observed(epoch)), &auth, plan);
        }
    }

    fn can_learn_param_source(&self, tool: &ToolId) -> bool {
        let pol = self.policy.policy_for(tool);
        pol.effect.is_read_only() && pol.speculate && pol.cache
    }

    fn can_learn_param_edge(&self, parent: &ToolId, child: &ToolId) -> bool {
        self.can_learn_param_source(parent) && self.can_learn_param_source(child)
    }

    fn record_learned_param_edges(
        &self,
        auth: &AuthContext,
        catalog: u64,
        parent_tool: &ToolId,
        parent_payload: &Value,
        child_tool: &ToolId,
        child_args: &Value,
    ) {
        let Some(child_obj) = child_args.as_object() else {
            return;
        };
        let Some(parent_obj) = parent_payload.as_object() else {
            return;
        };
        let mut discovered: Vec<(String, String, String)> = Vec::new();
        for (arg_name, arg_val) in child_obj {
            let matches_val = |candidate: &Value| -> bool {
                if let Some(needle) = arg_val.as_str() {
                    !needle.is_empty() && needle.len() <= 256 && candidate.as_str() == Some(needle)
                } else if let Some(needle_num) = arg_val.as_i64() {
                    candidate.as_i64() == Some(needle_num)
                } else {
                    false
                }
            };
            if arg_val
                .as_str()
                .is_some_and(|s| s.is_empty() || s.len() > 256)
                || (arg_val.as_str().is_none() && arg_val.as_i64().is_none())
            {
                continue;
            }
            let before_len = discovered.len();
            for (coll_key, coll_val) in parent_obj {
                if let Some(items) = coll_val.as_array() {
                    for item in items.iter().take(16) {
                        if let Some(item_obj) = item.as_object() {
                            for (field_key, field_val) in item_obj {
                                if matches_val(field_val) {
                                    discovered.push((
                                        format!("/{coll_key}"),
                                        format!("/{field_key}"),
                                        arg_name.clone(),
                                    ));
                                    break;
                                }
                            }
                        }
                        if discovered.len() > before_len {
                            break;
                        }
                    }
                } else if matches_val(coll_val) {
                    discovered.push((String::new(), format!("/{coll_key}"), arg_name.clone()));
                }
                if discovered.len() > before_len {
                    break;
                }
            }
        }
        if discovered.is_empty() {
            return;
        }
        let Ok(mut map) = self.learned_param_edges.lock() else {
            return;
        };
        let key = (
            auth.tenant.clone(),
            auth.principal.clone(),
            auth.policy_epoch,
            catalog,
        );
        let entries = map.entry(key).or_default();
        for (collection_pointer, value_pointer, argument) in discovered {
            if let Some(existing) = entries.iter_mut().find(|e| {
                e.parent_tool == *parent_tool
                    && e.child_tool == *child_tool
                    && e.collection_pointer == collection_pointer
                    && e.value_pointer == value_pointer
                    && e.argument == argument
            }) {
                existing.confirmations = existing.confirmations.saturating_add(1);
            } else if entries.len() < 32 {
                entries.push(crate::predict::transition::LearnedParamEdge {
                    parent_tool: parent_tool.clone(),
                    child_tool: child_tool.clone(),
                    collection_pointer,
                    value_pointer,
                    argument,
                    confirmations: 1,
                });
            }
        }
    }

    pub(super) fn learned_param_min_confirmations(&self) -> u32 {
        match self.config.speculation.policy_profile {
            Some(crate::config::SpeculationPolicyProfile::Aggressive)
            | Some(crate::config::SpeculationPolicyProfile::Adaptive) => 1,
            _ => 2,
        }
    }

    pub(super) fn has_learned_param_edges_for(
        &self,
        auth: &AuthContext,
        parent_tool: &ToolId,
    ) -> bool {
        let min_conf = self.learned_param_min_confirmations();
        let catalog = self.catalog_version.load(Ordering::SeqCst);
        self.learned_param_edges.lock().ok().is_some_and(|map| {
            map.get(&(
                auth.tenant.clone(),
                auth.principal.clone(),
                auth.policy_epoch,
                catalog,
            ))
            .is_some_and(|entries| {
                entries
                    .iter()
                    .any(|e| e.parent_tool == *parent_tool && e.confirmations >= min_conf)
            })
        })
    }

    pub(super) fn learned_param_edge_probability(
        &self,
        auth: &AuthContext,
        parent_tool: &ToolId,
        child_tool: &ToolId,
    ) -> Option<(f32, u32)> {
        let min_conf = self.learned_param_min_confirmations();
        let catalog = self.catalog_version.load(Ordering::SeqCst);
        let map = self.learned_param_edges.lock().ok()?;
        let entries = map.get(&(
            auth.tenant.clone(),
            auth.principal.clone(),
            auth.policy_epoch,
            catalog,
        ))?;
        entries
            .iter()
            .any(|e| {
                e.parent_tool == *parent_tool
                    && e.child_tool == *child_tool
                    && e.confirmations >= min_conf
            })
            .then_some((0.85, 0))
    }

    pub(super) fn transition_probability(
        &self,
        turn: &TurnRef,
        auth: &AuthContext,
        parent: &ToolId,
        child: &ToolId,
    ) -> Option<(f32, u32)> {
        let sessions = self.sessions.lock().ok()?;
        let state = sessions.get(&turn.session)?;
        let history = state.transitions.as_ref()?;
        if state.closed
            || state.current_turn_ref() != *turn
            || state.auth.as_ref() != Some(auth)
            || history.catalog != self.catalog_version.load(Ordering::SeqCst)
        {
            return None;
        }
        history.probability(parent, child)
    }

    pub(super) fn user_requests_dependency(
        &self,
        turn: &TurnRef,
        auth: &AuthContext,
        child: &ToolId,
    ) -> bool {
        self.sessions.lock().ok().is_some_and(|sessions| {
            sessions.get(&turn.session).is_some_and(|state| {
                !state.closed
                    && state.current_turn_ref() == *turn
                    && state.auth.as_ref() == Some(auth)
                    && (mentions_tool(&state.transcript, child)
                        || natural_dependency_cue(&state.transcript, child))
            })
        })
    }

    pub(super) fn on_assistant_prediction(&self, delta: &AssistantDelta, auth: &AuthContext) {
        for (tool, args) in parse_assistant_tool_calls(&delta.text) {
            self.submit_external_or_stream_candidate(
                delta.turn.clone(),
                tool,
                args,
                0.92,
                CandidateSource::AssistantStream,
                Some(auth.clone()),
            );
        }

        let pending_trigger = {
            let Ok(mut sessions) = self.sessions.lock() else {
                return;
            };
            let Some(state) = sessions.get_mut(&delta.turn.session) else {
                return;
            };
            if state.closed
                || state.current_turn_ref() != delta.turn
                || state.auth.as_ref() != Some(auth)
            {
                return;
            }
            let Some(history) = &mut state.transitions else {
                return;
            };
            let Some(plan) = &history.pending else {
                return;
            };
            if plan.candidate.deadline <= self.clock.now_mono()
                || history.catalog != self.catalog_version.load(Ordering::SeqCst)
            {
                history.pending = None;
                return;
            }
            if !mentions_tool(&delta.text, &plan.candidate.tool) {
                return;
            }
            let Some(plan) = history.pending.take() else {
                return;
            };
            Some((history.epoch.clone(), plan))
        };
        if let Some((epoch, mut plan)) = pending_trigger {
            plan.candidate.p_tool = 0.9;
            plan.candidate.predicted_remaining_ms = 250;
            self.trace_transition(&plan, auth, 0.9, "assistant");
            self.schedule_read_plan(Some(Prerequisite::Observed(epoch)), auth, plan);
        }
    }

    pub(super) fn schedule_read_plan(
        &self,
        parent: Option<Prerequisite>,
        auth: &AuthContext,
        plan: DependentPlan,
    ) {
        self.schedule_read_plan_with_hop(parent, auth, plan, 0);
    }

    pub(super) fn schedule_read_plan_with_hop(
        &self,
        parent: Option<Prerequisite>,
        auth: &AuthContext,
        mut plan: DependentPlan,
        hop: u8,
    ) {
        let now = self.clock.now_mono();
        let delay_ms =
            if self.config.speculation.dependent_dispatch == DependentDispatch::FreshnessAware {
                self.scheduler.lock().ok().map_or(0, |scheduler| {
                    scheduler.freshness_delay_ms(&plan.candidate, plan.grant.max_ttl_ms, now)
                })
            } else {
                0
            };
        if delay_ms == 0 {
            self.dispatch_read_plan_with_hop(parent, auth, plan, hop);
            return;
        }

        let turn = plan.candidate.turn.clone();
        let (cancel, mut cancelled) = tokio::sync::oneshot::channel();
        let fence = {
            let Ok(mut sessions) = self.sessions.lock() else {
                return;
            };
            let Some(state) = sessions.get_mut(&turn.session) else {
                return;
            };
            if state.closed || state.current_turn_ref() != turn || state.auth.as_ref() != Some(auth)
            {
                return;
            }
            if let Some(Prerequisite::Speculative(id)) = parent.as_ref()
                && !state.active_tasks.contains_key(id)
            {
                return;
            }
            let history = state.transitions.get_or_insert_with(Default::default);
            let fence = match parent {
                Some(Prerequisite::Observed(epoch)) if Arc::ptr_eq(&history.epoch, &epoch) => {
                    Prerequisite::Observed(epoch)
                }
                Some(Prerequisite::Speculative(id)) if history.deferred.is_none() => {
                    Prerequisite::DeferredSpeculative(id, history.epoch.clone())
                }
                None if history.deferred.is_none() => {
                    Prerequisite::DeferredTranscript(history.epoch.clone())
                }
                _ => return,
            };
            if history.foreground_call.is_some() {
                return;
            }
            history.deferred = Some(cancel);
            fence
        };
        if let Some(trace) = &self.event_trace {
            self.trace(
                Some(&turn),
                TraceKind::SpeculationDeferred {
                    operation: trace.operation(&plan.candidate.tool, &plan.candidate.args, auth),
                    delay_ms,
                },
            );
        }

        let engine = self.clone();
        let auth = auth.clone();
        let wake = tokio::time::Instant::now() + Duration::from_millis(delay_ms);
        tokio::spawn(async move {
            tokio::select! {
                biased;
                _ = &mut cancelled => return,
                _ = tokio::time::sleep_until(wake) => {}
            }
            cancelled.close();
            if let Ok(mut sessions) = engine.sessions.lock()
                && let Some(history) = sessions
                    .get_mut(&turn.session)
                    .and_then(|state| state.transitions.as_mut())
                && history
                    .deferred
                    .as_ref()
                    .is_some_and(|sender| sender.is_closed())
            {
                history.deferred = None;
            }
            let remaining_ms = plan.candidate.predicted_remaining_ms.saturating_sub(
                u32::try_from(engine.clock.now_mono().saturating_sub_ms(now)).unwrap_or(u32::MAX),
            );
            plan.candidate.predicted_remaining_ms = remaining_ms;
            if remaining_ms > 0 {
                engine.dispatch_read_plan_with_hop(Some(fence), &auth, plan, hop);
            }
        });
    }

    pub(super) fn trace_transition(
        &self,
        plan: &DependentPlan,
        auth: &AuthContext,
        probability: f32,
        trigger: &'static str,
    ) {
        if let (Some(trace), Some(parent)) = (&self.event_trace, plan.parent_operation) {
            self.trace(
                Some(&plan.candidate.turn),
                TraceKind::TransitionPrediction {
                    parent,
                    child: trace.operation(&plan.candidate.tool, &plan.candidate.args, auth),
                    probability,
                    lead_ms: plan.candidate.predicted_remaining_ms,
                    trigger,
                },
            );
        }
    }
}

fn mentions_tool(text: &str, tool: &ToolId) -> bool {
    let suffix = clamp_to_char_boundary(text, text.len().saturating_sub(256));
    text[suffix..]
        .split(|c: char| !c.is_alphanumeric() && !matches!(c, '.' | '_' | '-'))
        .any(|token| token == tool.as_str())
}

fn natural_dependency_cue(text: &str, child: &ToolId) -> bool {
    let id = child.as_str();
    let is_read_child = id.ends_with(".get")
        || id.ends_with(".read")
        || id.ends_with("_get")
        || id.ends_with("_read");
    if !is_read_child {
        return false;
    }
    let lower = text.to_ascii_lowercase();
    [
        "read it",
        "read the",
        "open it",
        "full contact",
        "contact details",
        "contact card",
        "check their details",
        "phone number",
        "email address",
        "contents",
        "show details",
    ]
    .iter()
    .any(|cue| lower.contains(cue))
}

fn parse_assistant_tool_calls(text: &str) -> Vec<(ToolId, CanonicalArgs)> {
    let mut out = Vec::new();
    let mut start = 0usize;
    while let Some(rel) = text[start..].find('{') {
        let obj_start = start + rel;
        let mut depth = 0usize;
        let mut in_str = false;
        let mut escaped = false;
        let mut end = None;
        for (idx, ch) in text[obj_start..].char_indices() {
            if in_str {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    in_str = false;
                }
                continue;
            }
            match ch {
                '"' => in_str = true,
                '{' => depth += 1,
                '}' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        end = Some(obj_start + idx + ch.len_utf8());
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(obj_end) = end else {
            break;
        };
        if let Ok(val) = serde_json::from_str::<Value>(&text[obj_start..obj_end])
            && let Some(obj) = val.as_object()
        {
            let name = obj
                .get("name")
                .or_else(|| obj.get("tool"))
                .and_then(Value::as_str);
            let args_val = obj
                .get("arguments")
                .or_else(|| obj.get("args"))
                .cloned()
                .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
            if let Some(tool_name) = name.filter(|s| !s.trim().is_empty())
                && let Ok(canon) = CanonicalArgs::from_value(&args_val)
            {
                out.push((ToolId::new(tool_name), canon));
            }
        }
        start = obj_end;
    }
    out
}
