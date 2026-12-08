use std::collections::VecDeque;
use std::sync::Arc;

use crate::cache::CacheKey;
use crate::clock::MonoTime;
use crate::policy::SpeculativeReadGrant;
use crate::telemetry::TraceId;
use crate::types::{Candidate, CanonicalArgs, ToolId};

#[derive(Debug, Clone)]
pub(crate) struct DependentPlan {
    pub candidate: Candidate,
    pub grant: SpeculativeReadGrant,
    pub key: CacheKey,
    pub parent_operation: Option<TraceId>,
    pub parent_call: Option<(ToolId, CanonicalArgs)>,
}

#[derive(Debug)]
struct Outcome {
    previous: Option<ToolId>,
    parent: ToolId,
    child: ToolId,
    lead_ms: Option<u32>,
}

#[derive(Debug)]
struct Opportunity {
    previous: Option<ToolId>,
    parent: ToolId,
    child: ToolId,
    args: CanonicalArgs,
    ready_at: MonoTime,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LearnedParamEdge {
    pub parent_tool: ToolId,
    pub child_tool: ToolId,
    pub collection_pointer: String,
    pub value_pointer: String,
    pub argument: String,
    pub confirmations: u32,
}

#[derive(Debug, Default)]
pub(crate) struct TransitionHistory {
    pub catalog: u64,
    pub epoch: Arc<()>,
    pub foreground_call: Option<Arc<()>>,
    pub pending: Option<DependentPlan>,
    pub deferred: Option<tokio::sync::oneshot::Sender<()>>,
    pub last_read_output: Option<(ToolId, serde_json::Value)>,
    last_tool: Option<ToolId>,
    opportunity: Option<Opportunity>,
    outcomes: VecDeque<Outcome>,
}

impl TransitionHistory {
    pub fn probability(&self, parent: &ToolId, child: &ToolId) -> Option<(f32, u32)> {
        let mut total = 0.0;
        let mut used = 0.0;
        let mut count = 0;
        let mut leads = Vec::new();
        for (index, row) in self.outcomes.iter().rev().enumerate() {
            if &row.parent != parent || &row.child != child {
                continue;
            }
            count += 1;
            let recency = if index < 8 { 1.0 } else { 0.5 };
            let context = if row.previous == self.last_tool {
                2.0
            } else {
                1.0
            };
            let weight = recency * context;
            total += weight;
            if let Some(lead) = row.lead_ms {
                used += weight;
                leads.push(lead);
            }
        }
        leads.sort_unstable();
        let lead = leads.get(leads.len() / 2).copied().unwrap_or_default();
        (count >= 3).then_some(((1.0 + used) / (2.0 + total), lead))
    }

    pub fn observe(
        &mut self,
        tool: &ToolId,
        args: &CanonicalArgs,
        plan: Option<&DependentPlan>,
        started: MonoTime,
        finished: MonoTime,
    ) {
        self.finish_opportunity(Some((tool, args, started)));
        self.opportunity = plan.map(|plan| Opportunity {
            previous: self.last_tool.clone(),
            parent: tool.clone(),
            child: plan.candidate.tool.clone(),
            args: plan.key.canonical_args.clone(),
            ready_at: finished,
        });
        self.last_tool = Some(tool.clone());
    }

    pub fn advance_turn(&mut self) {
        if self.foreground_call.is_some() {
            self.interrupt();
        } else {
            self.finish_opportunity(None);
            self.pending = None;
            self.deferred = None;
            self.epoch = Arc::new(());
        }
    }

    pub fn interrupt(&mut self) {
        self.opportunity = None;
        self.pending = None;
        self.deferred = None;
        self.last_tool = None;
        self.foreground_call = None;
        self.epoch = Arc::new(());
    }

    fn finish_opportunity(&mut self, actual: Option<(&ToolId, &CanonicalArgs, MonoTime)>) {
        if let Some(opportunity) = self.opportunity.take() {
            if self.outcomes.len() == 32 {
                self.outcomes.pop_front();
            }
            self.outcomes.push_back(Outcome {
                lead_ms: actual.and_then(|(tool, args, started)| {
                    (tool == &opportunity.child && args == &opportunity.args)
                        .then(|| started.saturating_sub_ms(opportunity.ready_at).min(3000) as u32)
                }),
                previous: opportunity.previous,
                parent: opportunity.parent,
                child: opportunity.child,
            });
        }
    }
}
