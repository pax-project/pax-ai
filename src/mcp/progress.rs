//! pax-core's progress events, sent to the client as MCP progress
//! notifications while a tool runs, so an agent can tell a long `refs`,
//! `sync` or rate-limited search from a hung one.
//!
//! A client that wants them sends a `progressToken` with the tool call.
//! [`Forwarder::start`] then puts a sink in scope for the call; each event
//! worth a line ([`message`]) is queued, in order, and a task sends it as
//! `notifications/progress` with that token. [`Forwarder::finish`] sends
//! whatever is still queued before the tool's result goes out, since the
//! protocol has no progress for a request after its response.

use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use pax_core::events::{Event, EventSink, PaperTask, ProviderTask};
use rmcp::RoleServer;

use crate::index::{IndexProgress, PaperStatus, ProgressFn};
use rmcp::model::{ProgressNotificationParam, ProgressToken};
use rmcp::service::{Peer, RequestContext};
use tokio::sync::mpsc::{UnboundedSender, unbounded_channel};
use tokio::task::JoinHandle;

/// A pacer wait shorter than this isn't worth a notification: Semantic
/// Scholar's requests are spaced a second apart as a matter of course.
const WAIT_WORTH_NOTING: Duration = Duration::from_secs(2);

/// Queues each event's [`message`] for the sending task. Once the tool is
/// done the sender is taken, so work a timeout left running (a `nix` call
/// carries the sink onto the blocking pool) can't notify any more.
struct Queue {
    sender: Mutex<Option<UnboundedSender<String>>>,
}

impl Queue {
    fn push(&self, message: String) {
        let sender = self.sender.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(sender) = sender.as_ref() {
            let _ = sender.send(message);
        }
    }
}

impl EventSink for Queue {
    fn event(&self, event: &Event) {
        if let Some(message) = message(event) {
            self.push(message);
        }
    }
}

tokio::task_local! {
    /// The running tool call's queue, for progress that isn't a pax-core
    /// event ([`index_progress`]).
    static QUEUE: Arc<Queue>;
}

/// Where `index` sends its [`IndexProgress`]: the running call's queue,
/// when its client asked for progress.
pub(super) fn index_progress() -> Option<ProgressFn> {
    let queue = QUEUE.try_with(Arc::clone).ok()?;
    Some(Arc::new(move |progress: &IndexProgress| {
        if let Some(message) = index_message(progress) {
            queue.push(message);
        }
    }))
}

/// One tool call's progress notifications.
pub(super) struct Forwarder {
    queue: Arc<Queue>,
    sending: JoinHandle<()>,
}

impl Forwarder {
    /// A forwarder for a call whose client sent a progress token; `None`
    /// for one that didn't ask for progress.
    pub(super) fn start(context: &RequestContext<RoleServer>) -> Option<Self> {
        let token = context.meta.get_progress_token()?;
        Some(Self::to(context.peer.clone(), token))
    }

    fn to(peer: Peer<RoleServer>, token: ProgressToken) -> Self {
        let (sender, mut receiver) = unbounded_channel::<String>();
        let sending = tokio::spawn(async move {
            // The protocol wants progress to increase with every
            // notification; the total is rarely known up front.
            let progress = AtomicU64::new(0);
            while let Some(message) = receiver.recv().await {
                let n = progress.fetch_add(1, Ordering::Relaxed) + 1;
                let param =
                    ProgressNotificationParam::new(token.clone(), n as f64).with_message(message);
                if peer.notify_progress(param).await.is_err() {
                    break;
                }
            }
        });
        Forwarder {
            queue: Arc::new(Queue {
                sender: Mutex::new(Some(sender)),
            }),
            sending,
        }
    }

    /// Runs `call` with this forwarder's queue in scope, for pax-core's
    /// events and `index`'s progress, then sends what's still queued.
    pub(super) async fn run<F: Future>(self, call: F) -> F::Output {
        let sink: Arc<dyn EventSink> = self.queue.clone();
        let observed = pax_core::events::observe(sink, call);
        let output = QUEUE.scope(self.queue.clone(), observed).await;
        self.finish().await;
        output
    }

    /// Stops queueing and waits until everything queued has been sent.
    async fn finish(self) {
        drop(
            self.queue
                .sender
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take(),
        );
        let _ = self.sending.await;
    }
}

/// What an agent is told about `event`, if anything: provider calls,
/// pages, rate-limit waits and retries, seeds, papers and the commands run.
/// File writes, short pacer waits and quiet finishes are left out.
pub(super) fn message(event: &Event) -> Option<String> {
    Some(match event {
        Event::ProviderStarted { provider, task } => format!("{provider}: {}", doing(*task)),
        Event::PageReceived {
            provider,
            kept,
            total,
            ..
        } => format!("{provider}: {kept} so far, of {total}"),
        Event::ProviderFinished {
            provider,
            error: Some(error),
            elapsed,
            ..
        } => format!("{provider}: failed after {}: {error}", seconds(*elapsed)),
        Event::ProviderFinished {
            provider,
            works,
            elapsed,
            ..
        } => format!("{provider}: {works} in {}", seconds(*elapsed)),
        Event::Waiting { provider, wait } if *wait >= WAIT_WORTH_NOTING => {
            format!("{provider}: waiting {} for its rate limit", seconds(*wait))
        }
        Event::Retrying {
            provider,
            retry,
            max_retries,
            wait,
            error,
        } => format!(
            "{provider}: {error}; retrying in {} (retry {retry} of {max_retries})",
            seconds(*wait)
        ),
        Event::SeedStarted { index, count, seed } => {
            format!("seed {} of {count}: {seed}", index + 1)
        }
        Event::SeedFinished {
            index,
            count,
            same_as: Some(same_as),
            ..
        } => format!(
            "seed {} of {count}: the same paper as seed {}",
            index + 1,
            same_as + 1
        ),
        Event::SeedFinished {
            index,
            count,
            error: Some(error),
            ..
        } => format!("seed {} of {count}: {error}", index + 1),
        Event::PaperStarted {
            index,
            count,
            citation_key,
            task,
        } => format!(
            "[{}/{count}] {} {citation_key}",
            index + 1,
            paper_doing(*task)
        ),
        Event::PaperFinished {
            index,
            count,
            citation_key,
            error: Some(error),
            ..
        } => format!("[{}/{count}] {citation_key}: {error}", index + 1),
        Event::CommandStarted { program, args } => {
            format!("running {program} {}", args.join(" "))
        }
        _ => return None,
    })
}

/// What an agent is told about `index`'s progress: each paper as it starts
/// and, when it isn't fully indexed, why; extraction, each OCR page and
/// each embedded batch in between.
pub(super) fn index_message(progress: &IndexProgress) -> Option<String> {
    Some(match progress {
        IndexProgress::PaperStarted {
            index,
            count,
            citation_key,
        } => format!("[{}/{count}] indexing {citation_key}", index + 1),
        IndexProgress::Extracting { citation_key } => {
            format!("{citation_key}: extracting the text")
        }
        IndexProgress::OcrPage {
            citation_key,
            read,
            pages,
        } => format!("{citation_key}: OCR read page {read} of {pages}"),
        IndexProgress::Embedded {
            citation_key,
            embedded,
            chunks,
        } => format!("{citation_key}: embedded {embedded} of {chunks} passages"),
        IndexProgress::PaperFinished {
            index,
            count,
            citation_key,
            status: PaperStatus::Fallback { reason } | PaperStatus::Failed { reason },
        } => format!("[{}/{count}] {citation_key}: {reason}", index + 1),
        _ => return None,
    })
}

fn doing(task: ProviderTask) -> &'static str {
    match task {
        ProviderTask::Search => "searching",
        ProviderTask::AuthorSearch => "searching by author",
        ProviderTask::Doi => "looking up the DOI",
        ProviderTask::Lookup => "looking up the record",
        ProviderTask::References => "fetching references",
        ProviderTask::CitedBy => "fetching citing works",
        ProviderTask::Related => "fetching related works",
        _ => "working",
    }
}

fn paper_doing(task: PaperTask) -> &'static str {
    match task {
        PaperTask::Fetch => "fetching",
        PaperTask::Restore => "restoring",
        PaperTask::Check => "checking",
        PaperTask::Export => "exporting",
        _ => "working on",
    }
}

fn seconds(duration: Duration) -> String {
    format!("{:.1}s", duration.as_secs_f64())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pax_core::ProviderId;

    #[test]
    fn a_retry_says_why_how_long_and_how_many_are_left() {
        let event = Event::Retrying {
            provider: ProviderId::SemanticScholar,
            retry: 2,
            max_retries: 5,
            wait: Duration::from_millis(4000),
            error: "Semantic Scholar answered 429".into(),
        };
        assert_eq!(
            message(&event).as_deref(),
            Some("semanticscholar: Semantic Scholar answered 429; retrying in 4.0s (retry 2 of 5)")
        );
    }

    #[test]
    fn index_progress_names_the_paper_and_why_it_fell_back() {
        let started = IndexProgress::PaperStarted {
            index: 2,
            count: 40,
            citation_key: "turing1936".into(),
        };
        let page = IndexProgress::OcrPage {
            citation_key: "turing1936".into(),
            read: 5,
            pages: 30,
        };
        let fallback = IndexProgress::PaperFinished {
            index: 2,
            count: 40,
            citation_key: "turing1936".into(),
            status: PaperStatus::Fallback {
                reason: "OCR didn't finish within 900s".into(),
            },
        };
        let indexed = IndexProgress::PaperFinished {
            index: 2,
            count: 40,
            citation_key: "turing1936".into(),
            status: PaperStatus::Indexed {
                chunks: 12,
                ocr: false,
            },
        };
        assert_eq!(
            index_message(&started).as_deref(),
            Some("[3/40] indexing turing1936")
        );
        assert_eq!(
            index_message(&page).as_deref(),
            Some("turing1936: OCR read page 5 of 30")
        );
        assert_eq!(
            index_message(&fallback).as_deref(),
            Some("[3/40] turing1936: OCR didn't finish within 900s")
        );
        assert_eq!(index_message(&indexed), None);
    }

    #[tokio::test]
    async fn index_progress_reaches_the_calls_queue_only_inside_a_call() {
        assert!(index_progress().is_none());
        let (sender, mut receiver) = unbounded_channel();
        let queue = Arc::new(Queue {
            sender: Mutex::new(Some(sender)),
        });
        QUEUE
            .scope(queue, async {
                let progress = index_progress().expect("inside a call");
                progress(&IndexProgress::Extracting {
                    citation_key: "turing1936".into(),
                });
            })
            .await;
        assert_eq!(
            receiver.recv().await.as_deref(),
            Some("turing1936: extracting the text")
        );
    }

    #[test]
    fn short_waits_file_writes_and_quiet_finishes_are_left_out() {
        let wait = Event::Waiting {
            provider: ProviderId::SemanticScholar,
            wait: Duration::from_secs(1),
        };
        let written = Event::FileWritten {
            path: "research/papers.nix".into(),
        };
        let seed = Event::SeedFinished {
            index: 0,
            count: 1,
            seed: "hewitt1973".into(),
            same_as: None,
            error: None,
        };
        assert_eq!(message(&wait), None);
        assert_eq!(message(&written), None);
        assert_eq!(message(&seed), None);
    }
}
