use std::future::Future;

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct PlanStep {
    pub tool: String,
    #[serde(default)]
    pub params: serde_json::Value,
}

#[derive(Debug, Clone)]
pub enum AgentOutput {
    Plan(Vec<PlanStep>),
    Final(String),
}

pub trait AgentInterface {
    fn process_input(&mut self, prompt: &str) -> impl Future<Output = Result<String, String>> + Send;
    fn execute_plans(&self, steps: &[PlanStep]) -> impl Future<Output = String> + Send;
}
