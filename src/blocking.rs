//! Blocking work (a `nix` call, `pdftotext`) run off the async executor.
//!
//! pax-core's progress sink is per thread, so work moved onto the blocking
//! pool or into a task of its own takes the caller's with it ([`spawn_blocking`],
//! [`spawn`]): a `nix` call there still reports its progress.

use std::future::Future;
use std::time::Duration;

use pax_core::events;
use tokio::task::JoinHandle;

/// Runs blocking work on tokio's blocking pool, so it never stalls the
/// executor; `None` once `timeout` passes. The work itself can't be
/// cancelled and runs on to its end in the background.
pub(crate) async fn blocking_with_timeout<T: Send + 'static>(
    timeout: Duration,
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<Option<T>, String> {
    match tokio::time::timeout(timeout, spawn_blocking(work)).await {
        Ok(joined) => joined
            .map(Some)
            .map_err(|e| format!("the task failed: {e}")),
        Err(_) => Ok(None),
    }
}

/// `tokio::task::spawn_blocking`, with the caller's progress sink in scope.
pub(crate) fn spawn_blocking<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> JoinHandle<T> {
    let sink = events::current();
    tokio::task::spawn_blocking(move || match sink {
        Some(sink) => events::with_sink(sink, work),
        None => work(),
    })
}

/// `tokio::spawn`, with the caller's progress sink in scope.
#[cfg_attr(not(feature = "mcp"), allow(dead_code))]
pub(crate) fn spawn<F>(future: F) -> JoinHandle<F::Output>
where
    F: Future + Send + 'static,
    F::Output: Send + 'static,
{
    let sink = events::current();
    tokio::spawn(async move {
        match sink {
            Some(sink) => events::observe(sink, future).await,
            None => future.await,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use pax_core::events::{Event, EventSink};
    use std::sync::Arc;

    #[tokio::test]
    async fn blocking_work_past_its_timeout_is_reported_as_none() {
        let slow = blocking_with_timeout(Duration::from_millis(10), || {
            std::thread::sleep(Duration::from_millis(500));
        })
        .await
        .unwrap();
        assert!(slow.is_none());
        let quick = blocking_with_timeout(Duration::from_secs(5), || 42)
            .await
            .unwrap();
        assert_eq!(quick, Some(42));
    }

    #[tokio::test]
    async fn the_callers_sink_follows_work_onto_the_pool_and_into_a_task() {
        let sink: Arc<dyn EventSink> = Arc::new(|_: &Event| {});
        events::observe(sink, async {
            let on_pool = spawn_blocking(|| events::current().is_some())
                .await
                .unwrap();
            let in_task = spawn(async { events::current().is_some() }).await.unwrap();
            assert!(on_pool && in_task);
        })
        .await;
        let outside = spawn_blocking(|| events::current().is_some())
            .await
            .unwrap();
        assert!(!outside);
    }
}
