use futures_util::Stream;
use mistralrs::RequestBuilder;
use std::future::Future;
use std::pin::Pin;

pub type BoxStream<'a, T> = Pin<Box<dyn Stream<Item = T> + Send + 'a>>;

pub trait InterfenceEngine {
    type Error;

    fn load_model(&mut self) -> impl Future<Output = Result<bool, Self::Error>> + Send;
    fn infer(
        &self,
        data: RequestBuilder,
    ) -> impl Future<Output = Result<BoxStream<'_, mistralrs::Response>, Self::Error>> + Send;
}
