pub trait AiTool: Send + Sync {
    fn name(&self) -> &str;
    fn schema(&self) -> String;
    fn execute(&self, params: &str) -> Result<String, String>;
}
