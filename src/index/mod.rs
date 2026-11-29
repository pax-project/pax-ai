//! The embedding index shared by related-paper recommendations, full-text
//! semantic search and RAG retrieval: each paper's full text, extracted from
//! its PDF and chunked, plus a title + venue vector (see #52).
//!
//! [`PaperIndex::build`] fills the [`EmbeddingStore`] from `papers.nix`;
//! [`PaperIndex::vectors`] reads one paper's vector set back. There is no
//! manifest: both load `papers.nix` through pax-core and work out each
//! paper's store keys, so `papers.nix` alone decides what's indexed.

pub mod candidates;
pub mod chunk;
pub mod extract;
pub mod similarity;
pub mod store;

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use pax_core::{Exclusions, Library, Paper, PaxError, ResolvedArtifact};
use serde::Serialize;

use crate::blocking::blocking_with_timeout;
use crate::port::{EmbedKind, Embedder};
pub use store::{EmbeddingStore, Entry, EntryKey, StoredChunk};

/// How long resolving a paper's PDF may take. A paper downloaded by URL is
/// built through `nix`, which may download it again if this machine's store
/// lost it.
const RESOLVE_TIMEOUT: Duration = Duration::from_secs(300);

/// How long `pdftotext` may take on one PDF.
const EXTRACT_TIMEOUT: Duration = Duration::from_secs(120);

/// How long OCR may take on one scanned PDF: tens of pages, each rendered
/// and read by `tesseract`, take minutes.
const OCR_TIMEOUT: Duration = Duration::from_secs(15 * 60);

/// The most chunks sent to the embedder in one call.
const EMBED_BATCH: usize = 32;

/// The embedding index of one library.
pub struct PaperIndex {
    root: PathBuf,
    store: EmbeddingStore,
}

/// What [`PaperIndex::build`] did, one report per declared paper, in
/// library order.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[cfg_attr(feature = "mcp", derive(schemars::JsonSchema))]
pub struct BuildReport {
    pub papers: Vec<PaperReport>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[cfg_attr(feature = "mcp", derive(schemars::JsonSchema))]
pub struct PaperReport {
    pub citation_key: String,
    #[serde(flatten)]
    pub status: PaperStatus,
}

/// Where a paper stands in the index after a build.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[cfg_attr(feature = "mcp", derive(schemars::JsonSchema))]
#[serde(tag = "status", rename_all = "kebab-case")]
pub enum PaperStatus {
    /// Its title + venue vector and `chunks` full-text chunks are stored.
    /// `ocr` is set when the text was read by OCR (a scanned PDF), by this
    /// build or by the one that stored a reused full-text entry.
    Indexed {
        chunks: usize,
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        ocr: bool,
    },
    /// Only its title + venue vector is stored: no PDF on this machine, or
    /// its text couldn't be extracted or embedded.
    Fallback { reason: String },
    /// Not even its title + venue vector was stored (an embedding error).
    Failed { reason: String },
}

/// What [`PaperIndex::build_reporting`] is doing, for a caller to show
/// while it runs (pax-mcp sends it as MCP progress). A paper's steps come
/// between its `PaperStarted` and `PaperFinished`; one whose stored entries
/// are reused has none.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum IndexProgress {
    /// The `index`-th (from 0) of the `count` declared papers.
    PaperStarted {
        index: usize,
        count: usize,
        citation_key: String,
    },
    /// Its PDF is being resolved and its text layer extracted.
    Extracting { citation_key: String },
    /// OCR has read `read` of the scan's `pages` pages.
    OcrPage {
        citation_key: String,
        read: usize,
        pages: usize,
    },
    /// `embedded` of its `chunks` full-text chunks are embedded.
    Embedded {
        citation_key: String,
        embedded: usize,
        chunks: usize,
    },
    PaperFinished {
        index: usize,
        count: usize,
        citation_key: String,
        status: PaperStatus,
    },
}

/// Where [`PaperIndex::build_reporting`] sends its [`IndexProgress`]:
/// called from the build's task and, for OCR pages, from the blocking pool.
pub type ProgressFn = Arc<dyn Fn(&IndexProgress) + Send + Sync>;

/// A paper's vector set: title + venue first, then full-text chunks if
/// indexed. `fallback` is set when it has no full-text chunks; `chunks` is
/// empty when the paper isn't indexed at all (for this model).
#[derive(Debug, Clone, PartialEq)]
pub struct PaperVectors {
    pub citation_key: String,
    pub fallback: bool,
    pub chunks: Vec<StoredChunk>,
}

impl PaperIndex {
    /// The index of the library at `root` (the directory containing
    /// `research/`). Touches nothing on disk itself.
    pub fn open(root: &Path) -> Self {
        Self {
            root: root.to_path_buf(),
            store: EmbeddingStore::for_library(root),
        }
    }

    /// Indexes every declared paper (excluded papers never are): embeds its
    /// title + venue as a document, then its PDF's full text in chunks,
    /// reusing whatever the store already has, so a rebuild only embeds
    /// what changed. One paper's failure is that paper's report, never the
    /// run's; only a `papers.nix` that can't be read is an error. Ends by
    /// pruning the store of every entry the current `papers.nix` doesn't
    /// imply for this embedder's model, another model's entries included.
    ///
    /// The `nix` call that resolves a PDF and `pdftotext` run on tokio's
    /// blocking pool, each with a timeout, so this must run on a tokio
    /// runtime.
    pub async fn build(&self, embedder: &impl Embedder) -> Result<BuildReport, PaxError> {
        self.build_reporting(embedder, Arc::new(|_: &IndexProgress| {}))
            .await
    }

    /// [`build`](Self::build), sending `progress` what it's doing as it
    /// goes ([`IndexProgress`]), so a long first build doesn't look hung.
    pub async fn build_reporting(
        &self,
        embedder: &impl Embedder,
        progress: ProgressFn,
    ) -> Result<BuildReport, PaxError> {
        let library = Library::load(&pax_core::nix::papers_path(&self.root))?;
        let model_id = embedder.model_id();
        let mut keep = HashSet::new();
        let count = library.papers().len();
        let mut papers = Vec::with_capacity(count);
        for (index, paper) in library.papers().iter().enumerate() {
            let citation_key = &paper.local.citation_key;
            progress(&IndexProgress::PaperStarted {
                index,
                count,
                citation_key: citation_key.clone(),
            });
            let keys = PaperKeys::of(paper, model_id);
            let report = Report {
                progress: &progress,
                citation_key,
            };
            let status = self.build_paper(embedder, paper, &keys, &report).await;
            progress(&IndexProgress::PaperFinished {
                index,
                count,
                citation_key: citation_key.clone(),
                status: status.clone(),
            });
            keep.insert(keys.title_venue);
            keep.extend(keys.full_text);
            papers.push(PaperReport {
                citation_key: paper.local.citation_key.clone(),
                status,
            });
        }
        self.store.prune(&keep);
        Ok(BuildReport { papers })
    }

    /// A paper's vector set: title + venue first, then full-text chunks if indexed.
    ///
    /// `name` is a citation key or an alias, as for pax-core; an excluded
    /// paper's alias is [`PaxError::ExcludedNotDeclared`], an unknown name
    /// [`PaxError::NoSuchPaper`].
    pub fn vectors(&self, model_id: &str, name: &str) -> Result<PaperVectors, PaxError> {
        let library = Library::load(&pax_core::nix::papers_path(&self.root))?;
        let Some(paper) = library.find(name).or_else(|| library.find_alias(name)) else {
            let exclusions = Exclusions::load(&pax_core::nix::excluded_path(&self.root))?;
            return Err(match exclusions.find_alias(name) {
                Some(exclusion) => PaxError::ExcludedNotDeclared {
                    name: name.to_string(),
                    key: exclusion.key.clone(),
                },
                None => PaxError::NoSuchPaper(name.to_string()),
            });
        };
        Ok(self.paper_vectors(paper, model_id))
    }

    /// Every declared paper's vector set, in `papers.nix` order: what
    /// `similar` and `search` rank over. A paper with no entries for
    /// `model_id` (not indexed yet) has empty `chunks`.
    pub fn all_vectors(&self, model_id: &str) -> Result<Vec<PaperVectors>, PaxError> {
        let library = Library::load(&pax_core::nix::papers_path(&self.root))?;
        Ok(library
            .papers()
            .iter()
            .map(|paper| self.paper_vectors(paper, model_id))
            .collect())
    }

    fn paper_vectors(&self, paper: &Paper, model_id: &str) -> PaperVectors {
        let keys = PaperKeys::of(paper, model_id);
        let mut chunks = self
            .store
            .get(&keys.title_venue)
            .map(|entry| entry.chunks)
            .unwrap_or_default();
        let full_text = keys.full_text.and_then(|key| self.store.get(&key));
        let fallback = full_text.is_none();
        chunks.extend(full_text.into_iter().flat_map(|entry| entry.chunks));
        PaperVectors {
            citation_key: paper.local.citation_key.clone(),
            fallback,
            chunks,
        }
    }

    async fn build_paper(
        &self,
        embedder: &impl Embedder,
        paper: &Paper,
        keys: &PaperKeys,
        report: &Report<'_>,
    ) -> PaperStatus {
        if self.store.get(&keys.title_venue).is_none() {
            match embed_documents(embedder, &[keys.title_venue_text.as_str()]).await {
                Ok(chunks) => self
                    .store
                    .put(&keys.title_venue, &Entry { chunks, ocr: false }),
                Err(e) => {
                    return PaperStatus::Failed {
                        reason: format!("embedding the title and venue failed: {e}"),
                    };
                }
            }
        }

        let Some(full_text_key) = &keys.full_text else {
            return PaperStatus::Fallback {
                reason: no_pdf_reason(paper),
            };
        };
        if let Some(entry) = self.store.get(full_text_key) {
            return PaperStatus::Indexed {
                chunks: entry.chunks.len(),
                ocr: entry.ocr,
            };
        }
        report.send(|citation_key| IndexProgress::Extracting { citation_key });
        let (chunks, ocr) = match self.full_text_chunks(report).await {
            Ok(text) => text,
            Err(reason) => return PaperStatus::Fallback { reason },
        };
        let mut stored = Vec::with_capacity(chunks.len());
        for batch in chunks.chunks(EMBED_BATCH) {
            let texts: Vec<&str> = batch.iter().map(|c| c.text.as_str()).collect();
            match embed_documents(embedder, &texts).await {
                Ok(embedded) => {
                    stored.extend(embedded);
                    report.send(|citation_key| IndexProgress::Embedded {
                        citation_key,
                        embedded: stored.len(),
                        chunks: chunks.len(),
                    });
                }
                Err(e) => {
                    return PaperStatus::Fallback {
                        reason: format!("embedding the full text failed: {e}"),
                    };
                }
            }
        }
        let count = stored.len();
        self.store.put(
            full_text_key,
            &Entry {
                chunks: stored,
                ocr,
            },
        );
        PaperStatus::Indexed { chunks: count, ocr }
    }

    /// The paper's PDF, resolved through pax-core, extracted and chunked,
    /// and whether the text came from OCR; the fallback reason when there's
    /// no text to embed.
    async fn full_text_chunks(
        &self,
        report: &Report<'_>,
    ) -> Result<(Vec<chunk::Chunk>, bool), String> {
        let (key, root) = (report.citation_key.to_string(), self.root.clone());
        let resolved = blocking_with_timeout(RESOLVE_TIMEOUT, move || {
            pax_core::resolve_artifact_path(&key, &root)
        })
        .await
        .map_err(|e| format!("resolving the PDF failed: {e}"))?
        .ok_or_else(|| {
            format!(
                "nix didn't resolve the PDF within {}s",
                RESOLVE_TIMEOUT.as_secs()
            )
        })?;
        let pdf = match resolved {
            Ok(ResolvedArtifact::Path(pdf)) => pdf,
            Ok(ResolvedArtifact::NotFetched) => return Err(NOT_FETCHED.to_string()),
            Ok(ResolvedArtifact::NoSourceUrl) => return Err(NO_SOURCE_URL.to_string()),
            Err(PaxError::LocalArtifactMissing(_)) => return Err(LOCAL_MISSING.to_string()),
            Err(e) => return Err(format!("the PDF couldn't be resolved: {e}")),
        };
        let (text, ocr) = pdf_text(pdf, report.ocr_pages()).await?;
        let chunks = chunk::chunk(&text);
        if chunks.is_empty() {
            return Err(extract::ExtractError::Empty.to_string());
        }
        Ok((chunks, ocr))
    }
}

/// One paper's [`IndexProgress`] sender.
struct Report<'a> {
    progress: &'a ProgressFn,
    citation_key: &'a str,
}

impl Report<'_> {
    fn send(&self, event: impl FnOnce(String) -> IndexProgress) {
        (self.progress)(&event(self.citation_key.to_string()));
    }

    /// OCR's `page_read`, owned so it can go onto the blocking pool.
    fn ocr_pages(&self) -> OcrPages {
        let (progress, citation_key) = (self.progress.clone(), self.citation_key.to_string());
        Arc::new(move |read, pages| {
            progress(&IndexProgress::OcrPage {
                citation_key: citation_key.clone(),
                read,
                pages,
            })
        })
    }
}

/// Called with `(read, pages)` as OCR reads each page.
type OcrPages = Arc<dyn Fn(usize, usize) + Send + Sync>;

/// A PDF's text, and whether it came from OCR: its text layer, unless it
/// has none or only a sparse one ([`extract::is_sparse`]), when OCR reads
/// it instead. With no text layer, an OCR failure or timeout is the
/// fallback reason; with a sparse one, the text layer is kept, as it was
/// before OCR, and so is a sparse layer OCR reads less text from.
async fn pdf_text(pdf: PathBuf, ocr_pages: OcrPages) -> Result<(String, bool), String> {
    let layer_pdf = pdf.clone();
    let layer = blocking_with_timeout(EXTRACT_TIMEOUT, move || {
        let text = extract::extract_text(&layer_pdf)?;
        // A PDF whose pages can't be counted keeps its text layer.
        let sparse =
            extract::page_count(&layer_pdf).is_ok_and(|pages| extract::is_sparse(&text, pages));
        Ok((text, sparse))
    })
    .await
    .map_err(|e| format!("extracting the text failed: {e}"))?
    .ok_or_else(|| {
        format!(
            "pdftotext didn't finish within {}s",
            EXTRACT_TIMEOUT.as_secs()
        )
    })?;
    match layer {
        Ok((text, false)) => Ok((text, false)),
        Ok((text, true)) => match ocr_text(pdf, ocr_pages).await {
            Ok(read) if non_whitespace(&read) > non_whitespace(&text) => Ok((read, true)),
            _ => Ok((text, false)),
        },
        Err(extract::ExtractError::Empty) => ocr_text(pdf, ocr_pages)
            .await
            .map(|read| (read, true))
            .map_err(|reason| format!("the PDF has no text layer, and {reason}")),
        Err(e) => Err(e.to_string()),
    }
}

/// `extract::ocr_text` on the blocking pool, within `OCR_TIMEOUT`; the
/// reason it gave no text.
async fn ocr_text(pdf: PathBuf, ocr_pages: OcrPages) -> Result<String, String> {
    blocking_with_timeout(OCR_TIMEOUT, move || {
        extract::ocr_text_reporting(&pdf, &|read, pages| ocr_pages(read, pages))
    })
    .await
    .map_err(|e| format!("OCR failed: {e}"))?
    .ok_or_else(|| format!("OCR didn't finish within {}s", OCR_TIMEOUT.as_secs()))?
    .map_err(|e| format!("OCR failed: {e}"))
}

fn non_whitespace(text: &str) -> usize {
    text.chars().filter(|c| !c.is_whitespace()).count()
}

/// One paper [`PaperIndex::similar`] recommends.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[cfg_attr(feature = "mcp", derive(schemars::JsonSchema))]
pub struct SimilarPaper {
    pub citation_key: String,
    /// The paper's chunk-set similarity to the seed.
    pub score: f32,
    /// Only its title + venue vector is indexed, so its score compares less.
    pub fallback: bool,
}

/// The papers most similar to a seed paper, by their indexed vectors.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[cfg_attr(feature = "mcp", derive(schemars::JsonSchema))]
pub struct Similar {
    /// The seed's citation key.
    pub seed: String,
    pub seed_fallback: bool,
    /// Best first, at most `limit`, never the seed.
    pub papers: Vec<SimilarPaper>,
    /// Citation keys of the declared papers not indexed for this model,
    /// the seed included when it isn't.
    pub unindexed: Vec<String>,
}

impl PaperIndex {
    /// The `limit` declared papers most similar to the one `name` names.
    ///
    /// `name` is a citation key or alias, resolved as `vectors` does. Scores are
    /// `chunk_set_similarity`. An unindexed seed gives empty `papers`.
    /// Equal scores keep `papers.nix` order. Reads only the store: nothing
    /// is embedded.
    pub fn similar(&self, model_id: &str, name: &str, limit: usize) -> Result<Similar, PaxError> {
        let seed = self.vectors(model_id, name)?;
        let all = self.all_vectors(model_id)?;
        let unindexed = all
            .iter()
            .filter(|paper| paper.chunks.is_empty())
            .map(|paper| paper.citation_key.clone())
            .collect();
        let mut papers = Vec::new();
        if !seed.chunks.is_empty() {
            let seed_set = vector_set(&seed);
            papers = all
                .iter()
                .filter(|paper| paper.citation_key != seed.citation_key && !paper.chunks.is_empty())
                .map(|paper| SimilarPaper {
                    citation_key: paper.citation_key.clone(),
                    score: similarity::chunk_set_similarity(&seed_set, &vector_set(paper)),
                    fallback: paper.fallback,
                })
                .collect();
            papers.sort_by(|a, b| b.score.total_cmp(&a.score));
            papers.truncate(limit);
        }
        Ok(Similar {
            seed: seed.citation_key,
            seed_fallback: seed.fallback,
            papers,
            unindexed,
        })
    }
}

/// A paper's vectors, as the similarity functions take them.
fn vector_set(paper: &PaperVectors) -> Vec<&[f32]> {
    paper.chunks.iter().map(|c| c.vector.as_slice()).collect()
}

const NOT_FETCHED: &str = "the PDF hasn't been fetched yet";
const NO_SOURCE_URL: &str = "no PDF source is recorded, so there's no PDF to index";
const LOCAL_MISSING: &str =
    "the PDF was added from a local file, which isn't in this machine's Nix store";

/// Why a paper with no recorded hash has no PDF, as pax-core's
/// `resolve_artifact_path` tells the two cases apart, without calling it.
fn no_pdf_reason(paper: &Paper) -> String {
    if paper.artifact.source_url.is_some() {
        NOT_FETCHED
    } else {
        NO_SOURCE_URL
    }
    .to_string()
}

/// The store keys `papers.nix` implies for one paper under one model: a
/// title + venue key always, and a full-text key once its PDF's hash is
/// recorded.
struct PaperKeys {
    /// The text the title + venue vector embeds: the title, then the venue
    /// on its own line when there is one.
    title_venue_text: String,
    title_venue: EntryKey,
    full_text: Option<EntryKey>,
}

impl PaperKeys {
    fn of(paper: &Paper, model_id: &str) -> Self {
        let identity = &paper.identity;
        let text = match identity.venue.as_deref().map(str::trim) {
            Some(venue) if !venue.is_empty() => format!("{}\n{venue}", identity.title.trim()),
            _ => identity.title.trim().to_string(),
        };
        PaperKeys {
            title_venue: EntryKey::TitleVenue {
                model_id: model_id.to_string(),
                text: text.clone(),
            },
            title_venue_text: text,
            full_text: paper.artifact.hash.as_ref().map(|hash| EntryKey::FullText {
                model_id: model_id.to_string(),
                artifact_hash: hash.clone(),
                extractor_version: extract::EXTRACTOR_VERSION,
                chunker_version: chunk::CHUNKER_VERSION,
            }),
        }
    }
}

/// `texts` embedded as documents and L2-normalized, paired with their text.
async fn embed_documents(
    embedder: &impl Embedder,
    texts: &[&str],
) -> Result<Vec<StoredChunk>, String> {
    let vectors = embedder
        .embed(texts, EmbedKind::Document)
        .await
        .map_err(|e| e.to_string())?;
    if vectors.len() != texts.len() {
        return Err(format!(
            "the embedder returned {} vectors for {} texts",
            vectors.len(),
            texts.len()
        ));
    }
    Ok(texts
        .iter()
        .zip(vectors)
        .map(|(text, mut vector)| {
            similarity::normalize(&mut vector);
            StoredChunk {
                text: text.to_string(),
                vector,
            }
        })
        .collect())
}

// Full-text semantic search (#8).

/// Why [`PaperIndex::search`] couldn't run: `papers.nix` couldn't be read,
/// or the query couldn't be embedded.
#[derive(Debug, thiserror::Error)]
pub enum SearchError {
    #[error(transparent)]
    Library(#[from] PaxError),
    #[error(transparent)]
    Embed(#[from] crate::error::PortError),
}

/// One paper matching a [`PaperIndex::search`] query, by its best chunk.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[cfg_attr(feature = "mcp", derive(schemars::JsonSchema))]
pub struct SearchHit {
    pub citation_key: String,
    /// Cosine similarity of the best-matching chunk to the query.
    pub score: f32,
    /// That chunk's text (the title + venue text for a fallback paper).
    pub chunk: String,
    /// Only the paper's title + venue is indexed (no full text).
    pub fallback: bool,
}

/// What [`PaperIndex::search`] found: hits best first, and the declared
/// papers not indexed for the embedder's model, which `build` would add.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[cfg_attr(feature = "mcp", derive(schemars::JsonSchema))]
pub struct SemanticResults {
    pub hits: Vec<SearchHit>,
    /// Citation keys, in `papers.nix` order.
    pub unindexed: Vec<String>,
}

impl PaperIndex {
    /// Embeds `query` as `EmbedKind::Query`, normalizes it, scores each paper by
    /// `best_chunk`, best first, at most `limit`, one hit per paper.
    ///
    /// Ranks over [`PaperIndex::all_vectors`] for the embedder's model, so
    /// `papers.nix` is read before the embedder is called; ties keep
    /// `papers.nix` order.
    pub async fn search(
        &self,
        embedder: &impl Embedder,
        query: &str,
        limit: usize,
    ) -> Result<SemanticResults, SearchError> {
        let papers = self.all_vectors(embedder.model_id())?;
        let vectors = embedder.embed(&[query], EmbedKind::Query).await?;
        let mut query = match <[Vec<f32>; 1]>::try_from(vectors) {
            Ok([vector]) => vector,
            Err(vectors) => {
                return Err(crate::error::PortError::UnexpectedResponse(format!(
                    "the embedder returned {} vectors for one query",
                    vectors.len()
                ))
                .into());
            }
        };
        similarity::normalize(&mut query);

        let mut hits = Vec::new();
        let mut unindexed = Vec::new();
        for paper in papers {
            let chunks: Vec<&[f32]> = paper.chunks.iter().map(|c| c.vector.as_slice()).collect();
            match similarity::best_chunk(&query, &chunks) {
                Some((best, score)) => hits.push(SearchHit {
                    chunk: paper.chunks[best].text.clone(),
                    citation_key: paper.citation_key,
                    score,
                    fallback: paper.fallback,
                }),
                None => unindexed.push(paper.citation_key),
            }
        }
        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        hits.truncate(limit);
        Ok(SemanticResults { hits, unindexed })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::error::PortError;
    use std::fs;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// An offline [`Embedder`]: a text's vector is derived from its bytes
    /// (so equal texts get equal vectors), and any text containing
    /// `fail_on` fails the whole call. Counts the texts it embeds, and
    /// records the kind of each call.
    pub(crate) struct FakeEmbedder {
        pub(crate) fail_on: Option<&'static str>,
        pub(crate) embedded: AtomicUsize,
        pub(crate) kinds: Mutex<Vec<EmbedKind>>,
    }

    impl FakeEmbedder {
        pub(crate) fn new() -> Self {
            FakeEmbedder {
                fail_on: None,
                embedded: AtomicUsize::new(0),
                kinds: Mutex::new(Vec::new()),
            }
        }

        pub(crate) fn failing_on(marker: &'static str) -> Self {
            FakeEmbedder {
                fail_on: Some(marker),
                ..Self::new()
            }
        }

        pub(crate) fn embedded(&self) -> usize {
            self.embedded.load(Ordering::Relaxed)
        }
    }

    impl Embedder for FakeEmbedder {
        fn model_id(&self) -> &str {
            "fake:model"
        }

        async fn embed(&self, texts: &[&str], kind: EmbedKind) -> Result<Vec<Vec<f32>>, PortError> {
            self.kinds.lock().unwrap().push(kind);
            if let Some(marker) = self.fail_on
                && texts.iter().any(|t| t.contains(marker))
            {
                return Err(PortError::Request("the fake backend is down".to_string()));
            }
            self.embedded.fetch_add(texts.len(), Ordering::Relaxed);
            Ok(texts
                .iter()
                .map(|t| {
                    let bytes = t.as_bytes();
                    let sum: u32 = bytes.iter().map(|&b| u32::from(b)).sum();
                    vec![bytes.len() as f32 + 1.0, (sum % 97) as f32, 3.0]
                })
                .collect())
        }
    }

    struct Scratch(PathBuf);

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn paper(key: &str, title: &str, venue: Option<&str>, source_url: Option<&str>) -> String {
        let quoted = |v: Option<&str>| v.map_or("null".to_string(), |v| format!("\"{v}\""));
        format!(
            "  {key} = {{\n    doi = null;\n    title = \"{title}\";\n    authors = [ ];\n    \
             year = 2020;\n    venue = {};\n    source_url = {};\n    hash = null;\n    \
             tags = [ ];\n    notes = null;\n  }};\n",
            quoted(venue),
            quoted(source_url),
        )
    }

    /// A library whose papers have no hash, so nothing runs `nix`.
    fn library(name: &str, papers: &[String]) -> Scratch {
        let root = std::env::temp_dir().join(format!("pax-ai-index-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("research")).unwrap();
        write_papers(&root, papers);
        Scratch(root)
    }

    fn write_papers(root: &Path, papers: &[String]) {
        fs::write(
            root.join("research/papers.nix"),
            format!("{{\n{}}}\n", papers.concat()),
        )
        .unwrap();
    }

    fn statuses(report: &BuildReport) -> Vec<(&str, &PaperStatus)> {
        report
            .papers
            .iter()
            .map(|p| (p.citation_key.as_str(), &p.status))
            .collect()
    }

    fn entries(root: &Path) -> usize {
        fs::read_dir(root.join("research/.pax-ai/embeddings"))
            .map(|dir| dir.count())
            .unwrap_or(0)
    }

    #[tokio::test]
    async fn each_paper_is_reported_from_start_to_finish() {
        let scratch = library(
            "progress",
            &[
                paper("a2020", "Attention", Some("NeurIPS"), None),
                paper("b2020", "Bert", None, None),
            ],
        );
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let recorded = seen.clone();
        let progress: ProgressFn =
            Arc::new(move |p: &IndexProgress| recorded.lock().unwrap().push(p.clone()));
        PaperIndex::open(&scratch.0)
            .build_reporting(&FakeEmbedder::new(), progress)
            .await
            .unwrap();
        let seen = seen.lock().unwrap().clone();
        let started = |index: usize, key: &str| IndexProgress::PaperStarted {
            index,
            count: 2,
            citation_key: key.into(),
        };
        let finished = |index: usize, key: &str| IndexProgress::PaperFinished {
            index,
            count: 2,
            citation_key: key.into(),
            status: PaperStatus::Fallback {
                reason: NO_SOURCE_URL.to_string(),
            },
        };
        assert_eq!(
            seen,
            [
                started(0, "a2020"),
                finished(0, "a2020"),
                started(1, "b2020"),
                finished(1, "b2020"),
            ]
        );
    }

    #[tokio::test]
    async fn papers_without_a_pdf_get_a_normalized_title_venue_vector() {
        let scratch = library(
            "fallback",
            &[
                paper(
                    "a2020",
                    "Attention",
                    Some("NeurIPS"),
                    Some("https://x/a.pdf"),
                ),
                paper("b2020", "Bert", None, None),
            ],
        );
        let index = PaperIndex::open(&scratch.0);
        let embedder = FakeEmbedder::new();

        let report = index.build(&embedder).await.unwrap();
        assert_eq!(
            statuses(&report),
            [
                (
                    "a2020",
                    &PaperStatus::Fallback {
                        reason: NOT_FETCHED.to_string()
                    }
                ),
                (
                    "b2020",
                    &PaperStatus::Fallback {
                        reason: NO_SOURCE_URL.to_string()
                    }
                ),
            ]
        );
        assert_eq!(embedder.embedded(), 2);

        let vectors = index.vectors("fake:model", "a2020").unwrap();
        assert_eq!(vectors.citation_key, "a2020");
        assert!(vectors.fallback);
        assert_eq!(vectors.chunks.len(), 1);
        assert_eq!(vectors.chunks[0].text, "Attention\nNeurIPS");
        let norm: f32 = vectors.chunks[0].vector.iter().map(|x| x * x).sum();
        assert!((norm - 1.0).abs() < 1e-5, "{norm}");
        assert!(scratch.0.join("research/.pax-ai/.gitignore").exists());
    }

    #[tokio::test]
    async fn a_rebuild_reuses_stored_entries_without_the_embedder() {
        let scratch = library("reuse", &[paper("a2020", "Attention", None, None)]);
        let index = PaperIndex::open(&scratch.0);
        let first = index.build(&FakeEmbedder::new()).await.unwrap();

        let embedder = FakeEmbedder::new();
        let second = index.build(&embedder).await.unwrap();
        assert_eq!(second, first);
        assert_eq!(embedder.embedded(), 0);
    }

    #[tokio::test]
    async fn an_embedding_failure_fails_only_that_paper() {
        let scratch = library(
            "failed",
            &[
                paper("a2020", "Attention", None, None),
                paper("b2020", "Broken", None, None),
            ],
        );
        let index = PaperIndex::open(&scratch.0);

        let report = index
            .build(&FakeEmbedder::failing_on("Broken"))
            .await
            .unwrap();
        let [a, b] = &report.papers[..] else {
            panic!("{report:?}");
        };
        assert!(matches!(a.status, PaperStatus::Fallback { .. }), "{a:?}");
        let PaperStatus::Failed { reason } = &b.status else {
            panic!("{b:?}");
        };
        assert!(reason.contains("the fake backend is down"), "{reason}");

        let vectors = index.vectors("fake:model", "b2020").unwrap();
        assert!(vectors.chunks.is_empty());
        assert!(vectors.fallback);
    }

    #[tokio::test]
    async fn a_stored_full_text_entry_is_reused_without_resolving_the_pdf() {
        // A local artifact's hash with no entry would run `nix`; with its
        // entry stored, nothing does.
        let scratch = library("full-text", &[]);
        let mut with_hash = paper("a2020", "Attention", None, None);
        with_hash = with_hash.replace("hash = null", "hash = \"sha256-AAAA\"");
        write_papers(&scratch.0, &[with_hash]);
        let index = PaperIndex::open(&scratch.0);
        let full_text = EntryKey::FullText {
            model_id: "fake:model".to_string(),
            artifact_hash: "sha256-AAAA".to_string(),
            extractor_version: extract::EXTRACTOR_VERSION,
            chunker_version: chunk::CHUNKER_VERSION,
        };
        let chunk = |text: &str, vector: Vec<f32>| StoredChunk {
            text: text.to_string(),
            vector,
        };
        index.store.put(
            &full_text,
            &Entry {
                chunks: vec![chunk("one", vec![1.0, 0.0]), chunk("two", vec![0.0, 1.0])],
                ocr: false,
            },
        );

        let report = index.build(&FakeEmbedder::new()).await.unwrap();
        assert_eq!(
            statuses(&report),
            [(
                "a2020",
                &PaperStatus::Indexed {
                    chunks: 2,
                    ocr: false
                }
            )]
        );
        let vectors = index.vectors("fake:model", "a2020").unwrap();
        assert!(!vectors.fallback);
        let texts: Vec<&str> = vectors.chunks.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(texts, ["Attention", "one", "two"]);
    }

    #[tokio::test]
    async fn a_reused_ocr_entry_still_reports_ocr() {
        // An entry an earlier build stored from a scanned PDF: reusing it
        // calls neither OCR, `nix`, nor the embedder.
        let scratch = library("reuse-ocr", &[]);
        let with_hash = paper("a2020", "Attention", None, None)
            .replace("hash = null", "hash = \"sha256-AAAA\"");
        write_papers(&scratch.0, &[with_hash]);
        let index = PaperIndex::open(&scratch.0);
        let vector = |text: &str| StoredChunk {
            text: text.to_string(),
            vector: vec![1.0, 0.0],
        };
        index.store.put(
            &EntryKey::TitleVenue {
                model_id: "fake:model".to_string(),
                text: "Attention".to_string(),
            },
            &Entry {
                chunks: vec![vector("Attention")],
                ocr: false,
            },
        );
        index.store.put(
            &EntryKey::FullText {
                model_id: "fake:model".to_string(),
                artifact_hash: "sha256-AAAA".to_string(),
                extractor_version: extract::EXTRACTOR_VERSION,
                chunker_version: chunk::CHUNKER_VERSION,
            },
            &Entry {
                chunks: vec![vector("scanned text")],
                ocr: true,
            },
        );

        let embedder = FakeEmbedder::new();
        let report = index.build(&embedder).await.unwrap();
        assert_eq!(
            statuses(&report),
            [(
                "a2020",
                &PaperStatus::Indexed {
                    chunks: 1,
                    ocr: true
                }
            )]
        );
        assert_eq!(embedder.embedded(), 0, "the embedder was called");
    }

    #[tokio::test]
    async fn a_build_prunes_entries_papers_nix_no_longer_implies() {
        let scratch = library(
            "prune",
            &[
                paper("a2020", "Attention", None, None),
                paper("b2020", "Bert", None, None),
            ],
        );
        let index = PaperIndex::open(&scratch.0);
        index.build(&FakeEmbedder::new()).await.unwrap();
        assert_eq!(entries(&scratch.0), 2);

        // A retitled paper's old vector, and a removed paper's, are orphans.
        write_papers(&scratch.0, &[paper("a2020", "Attention Again", None, None)]);
        index.build(&FakeEmbedder::new()).await.unwrap();
        assert_eq!(entries(&scratch.0), 1);
        assert_eq!(
            index.vectors("fake:model", "a2020").unwrap().chunks[0].text,
            "Attention Again"
        );
    }

    #[test]
    fn vectors_resolve_aliases_and_refuse_unknown_or_excluded_names() {
        let scratch = library("names", &[]);
        let aliased = paper("a2020", "Attention", None, None)
            .replace("notes = null;", "notes = null;\n    alias = \"P1\";");
        write_papers(&scratch.0, &[aliased]);
        fs::write(
            scratch.0.join("research/excluded.nix"),
            "{\n  \"10.1/x\" = {\n    title = \"Gone\";\n    reason = \"off topic\";\n    \
             stage = \"screening\";\n    alias = \"P2\";\n  };\n}\n",
        )
        .unwrap();
        let index = PaperIndex::open(&scratch.0);

        let vectors = index.vectors("fake:model", "P1").unwrap();
        assert_eq!(vectors.citation_key, "a2020");
        assert!(vectors.chunks.is_empty());
        assert!(matches!(
            index.vectors("fake:model", "P2"),
            Err(PaxError::ExcludedNotDeclared { .. })
        ));
        assert!(matches!(
            index.vectors("fake:model", "nobody"),
            Err(PaxError::NoSuchPaper(_))
        ));
    }

    #[tokio::test]
    async fn all_vectors_lists_every_paper_in_order_indexed_or_not() {
        let scratch = library("all", &[paper("a2020", "Attention", None, None)]);
        let index = PaperIndex::open(&scratch.0);
        index.build(&FakeEmbedder::new()).await.unwrap();
        write_papers(
            &scratch.0,
            &[
                paper("a2020", "Attention", None, None),
                paper("b2020", "Bert", None, None),
            ],
        );

        let all = index.all_vectors("fake:model").unwrap();
        let keys: Vec<&str> = all.iter().map(|v| v.citation_key.as_str()).collect();
        assert_eq!(keys, ["a2020", "b2020"]);
        assert_eq!(all[0], index.vectors("fake:model", "a2020").unwrap());
        assert!(all[0].fallback && all[0].chunks.len() == 1);
        assert!(all[1].chunks.is_empty(), "b2020 isn't indexed yet");
        assert!(
            index.all_vectors("other:model").unwrap()[0]
                .chunks
                .is_empty()
        );
    }

    #[tokio::test]
    async fn an_unreadable_library_is_an_error() {
        let index = PaperIndex::open(Path::new("/nonexistent/pax-ai-index"));
        assert!(index.build(&FakeEmbedder::new()).await.is_err());
    }

    /// Stores `title_venue` as the paper's title + venue vector (for a
    /// paper titled `title`, with no venue) and, when given, `full_text`'s
    /// vectors as the full-text chunks of its hash.
    fn store_vectors(
        index: &PaperIndex,
        title: &str,
        title_venue: Vec<f32>,
        full_text: Option<(&str, Vec<Vec<f32>>)>,
    ) {
        let stored = |vectors: Vec<Vec<f32>>| Entry {
            chunks: vectors
                .into_iter()
                .map(|vector| StoredChunk {
                    text: title.to_string(),
                    vector,
                })
                .collect(),
            ocr: false,
        };
        let key = EntryKey::TitleVenue {
            model_id: "fake:model".to_string(),
            text: title.to_string(),
        };
        index.store.put(&key, &stored(vec![title_venue]));
        if let Some((hash, chunks)) = full_text {
            let key = EntryKey::FullText {
                model_id: "fake:model".to_string(),
                artifact_hash: hash.to_string(),
                extractor_version: extract::EXTRACTOR_VERSION,
                chunker_version: chunk::CHUNKER_VERSION,
            };
            index.store.put(&key, &stored(chunks));
        }
    }

    /// A seed with full text (aliased `P1`), a full-text match, a fallback
    /// paper and an unindexed one, stored without the embedder or `nix`.
    fn similar_library(name: &str) -> (Scratch, PaperIndex) {
        let with_hash = |key: &str, title: &str, hash: &str| {
            paper(key, title, None, None).replace("hash = null", &format!("hash = \"{hash}\""))
        };
        let seed = with_hash("a2020", "Attention", "sha256-AAAA")
            .replace("notes = null;", "notes = null;\n    alias = \"P1\";");
        let scratch = library(name, &[]);
        write_papers(
            &scratch.0,
            &[
                paper("c2020", "Capsules", None, None),
                seed,
                paper("d2020", "Dropout", None, None),
                with_hash("b2020", "Bert", "sha256-BBBB"),
            ],
        );
        let index = PaperIndex::open(&scratch.0);
        store_vectors(
            &index,
            "Attention",
            vec![1.0, 0.0],
            Some(("sha256-AAAA", vec![vec![1.0, 0.0], vec![0.0, 1.0]])),
        );
        store_vectors(
            &index,
            "Bert",
            vec![1.0, 0.0],
            Some(("sha256-BBBB", vec![vec![0.0, 1.0]])),
        );
        store_vectors(&index, "Capsules", vec![0.0, 1.0], None);
        (scratch, index)
    }

    #[test]
    fn similar_ranks_by_chunk_set_similarity_and_lists_the_unindexed() {
        let (_scratch, index) = similar_library("similar");

        let similar = index.similar("fake:model", "P1", 10).unwrap();
        assert_eq!(similar.seed, "a2020");
        assert!(!similar.seed_fallback);
        // Bert matches every seed vector exactly both ways; Capsules matches
        // one of the seed's three, and the seed matches it: (1/3 + 1) / 2.
        let ranked: Vec<(&str, bool)> = similar
            .papers
            .iter()
            .map(|p| (p.citation_key.as_str(), p.fallback))
            .collect();
        assert_eq!(ranked, [("b2020", false), ("c2020", true)]);
        assert!((similar.papers[0].score - 1.0).abs() < 1e-5);
        assert!((similar.papers[1].score - 2.0 / 3.0).abs() < 1e-5);
        assert_eq!(similar.unindexed, ["d2020"]);

        let top = index.similar("fake:model", "a2020", 1).unwrap();
        assert_eq!(top.papers.len(), 1);
        assert_eq!(top.papers[0].citation_key, "b2020");
    }

    #[test]
    fn a_fallback_seed_still_finds_papers() {
        let (_scratch, index) = similar_library("similar-fallback");

        let similar = index.similar("fake:model", "c2020", 10).unwrap();
        assert!(similar.seed_fallback);
        let keys: Vec<&str> = similar
            .papers
            .iter()
            .map(|p| p.citation_key.as_str())
            .collect();
        assert_eq!(keys, ["b2020", "a2020"]);
    }

    #[test]
    fn an_unindexed_seed_gives_no_papers() {
        let (_scratch, index) = similar_library("similar-unindexed");

        let similar = index.similar("fake:model", "d2020", 10).unwrap();
        assert_eq!(similar.seed, "d2020");
        assert!(similar.papers.is_empty());
        assert_eq!(similar.unindexed, ["d2020"]);

        let other_model = index.similar("other:model", "a2020", 10).unwrap();
        assert!(other_model.papers.is_empty());
        assert_eq!(other_model.unindexed, ["c2020", "a2020", "d2020", "b2020"]);
    }

    #[test]
    fn similar_refuses_unknown_names() {
        let (_scratch, index) = similar_library("similar-names");
        assert!(matches!(
            index.similar("fake:model", "nobody", 10),
            Err(PaxError::NoSuchPaper(_))
        ));
    }

    #[test]
    fn the_report_serializes_with_a_flat_status() {
        let report = BuildReport {
            papers: vec![
                PaperReport {
                    citation_key: "a".to_string(),
                    status: PaperStatus::Indexed {
                        chunks: 3,
                        ocr: false,
                    },
                },
                PaperReport {
                    citation_key: "b".to_string(),
                    status: PaperStatus::Fallback {
                        reason: "no PDF".to_string(),
                    },
                },
                PaperReport {
                    citation_key: "c".to_string(),
                    status: PaperStatus::Indexed {
                        chunks: 5,
                        ocr: true,
                    },
                },
            ],
        };
        assert_eq!(
            serde_json::to_value(&report).unwrap(),
            serde_json::json!({ "papers": [
                { "citation_key": "a", "status": "indexed", "chunks": 3 },
                { "citation_key": "b", "status": "fallback", "reason": "no PDF" },
                { "citation_key": "c", "status": "indexed", "chunks": 5, "ocr": true },
            ]})
        );
    }

    /// `bytes` written to a file in `scratch`, as a resolved PDF.
    fn pdf_file(scratch: &Scratch, name: &str, bytes: &[u8]) -> PathBuf {
        let path = scratch.0.join(name);
        fs::write(&path, bytes).unwrap();
        path
    }

    #[tokio::test]
    async fn a_pdf_without_a_text_layer_is_read_by_ocr() {
        use extract::tests::{image_only_pdf, ocr_available, pdftotext_available};
        if !ocr_available() || !pdftotext_available() {
            eprintln!("skipped: pdftotext, pdfinfo, pdftoppm or tesseract isn't available");
            return;
        }
        let scratch = library("ocr", &[]);
        let lines = [
            "Introduction",
            "This scanned paper has no text layer at all.",
        ];
        let scan = pdf_file(
            &scratch,
            "scan.pdf",
            &image_only_pdf("index-ocr", &lines).unwrap(),
        );
        let (text, ocr) = pdf_text(scan, Arc::new(|_, _| {})).await.unwrap();
        assert!(ocr);
        assert!(text.contains("no text layer at all"), "{text}");

        // A full text layer is used as it is.
        let page = [
            "A typed paper has a text layer long enough to stand for its page.",
            "It runs past the hundred characters a page a scan has fewer of.",
        ];
        let typed = pdf_file(
            &scratch,
            "typed.pdf",
            &extract::tests::pdf_with_lines(&page),
        );
        let (text, ocr) = pdf_text(typed, Arc::new(|_, _| {})).await.unwrap();
        assert!(!ocr);
        assert_eq!(text, page.join("\n"));
    }

    #[tokio::test]
    async fn a_blank_scan_falls_back_with_the_ocr_reason() {
        use extract::tests::{image_only_pdf, ocr_available, pdftotext_available};
        if !ocr_available() || !pdftotext_available() {
            eprintln!("skipped: pdftotext, pdfinfo, pdftoppm or tesseract isn't available");
            return;
        }
        let scratch = library("ocr-blank", &[]);
        let blank = pdf_file(
            &scratch,
            "blank.pdf",
            &image_only_pdf("index-ocr-blank", &[]).unwrap(),
        );
        let reason = pdf_text(blank, Arc::new(|_, _| {})).await.unwrap_err();
        assert!(
            reason.starts_with("the PDF has no text layer, and OCR failed"),
            "{reason}"
        );
    }

    // Full-text semantic search (#8).

    /// `text`'s normalized vector under [`FakeEmbedder`], as `build` stores it.
    async fn fake_vector(text: &str) -> Vec<f32> {
        let mut vector = FakeEmbedder::new()
            .embed(&[text], EmbedKind::Document)
            .await
            .unwrap()
            .remove(0);
        similarity::normalize(&mut vector);
        vector
    }

    #[tokio::test]
    async fn search_embeds_the_query_as_a_query_and_ranks_papers_by_their_best_chunk() {
        let scratch = library(
            "search",
            &[
                paper("a2020", "Attention", Some("NeurIPS"), None),
                paper("b2020", "Bert", None, None),
            ],
        );
        let index = PaperIndex::open(&scratch.0);
        index.build(&FakeEmbedder::new()).await.unwrap();
        write_papers(
            &scratch.0,
            &[
                paper("a2020", "Attention", Some("NeurIPS"), None),
                paper("b2020", "Bert", None, None),
                paper("c2020", "Unbuilt", None, None),
            ],
        );

        let embedder = FakeEmbedder::new();
        let results = index.search(&embedder, "Bert", 10).await.unwrap();
        assert_eq!(*embedder.kinds.lock().unwrap(), [EmbedKind::Query]);
        let keys: Vec<&str> = results
            .hits
            .iter()
            .map(|h| h.citation_key.as_str())
            .collect();
        assert_eq!(keys, ["b2020", "a2020"], "one hit per indexed paper");
        let best = &results.hits[0];
        assert_eq!(best.chunk, "Bert");
        assert!(best.fallback);
        assert!((best.score - 1.0).abs() < 1e-5, "{best:?}");
        assert!(results.hits[1].score < best.score);
        assert_eq!(results.hits[1].chunk, "Attention\nNeurIPS");
        assert_eq!(results.unindexed, ["c2020"]);

        let top = index.search(&embedder, "Bert", 1).await.unwrap();
        assert_eq!(top.hits, results.hits[..1]);
        assert_eq!(top.unindexed, ["c2020"]);
    }

    #[tokio::test]
    async fn search_returns_a_full_text_chunk_as_the_hit() {
        let scratch = library("search-full-text", &[]);
        let with_hash = paper("a2020", "Attention", None, None)
            .replace("hash = null", "hash = \"sha256-AAAA\"");
        write_papers(&scratch.0, &[with_hash]);
        let index = PaperIndex::open(&scratch.0);
        let chunk = |text: &str, vector: Vec<f32>| StoredChunk {
            text: text.to_string(),
            vector,
        };
        index.store.put(
            &EntryKey::TitleVenue {
                model_id: "fake:model".to_string(),
                text: "Attention".to_string(),
            },
            &Entry {
                chunks: vec![chunk("Attention", fake_vector("Attention").await)],
                ocr: false,
            },
        );
        index.store.put(
            &EntryKey::FullText {
                model_id: "fake:model".to_string(),
                artifact_hash: "sha256-AAAA".to_string(),
                extractor_version: extract::EXTRACTOR_VERSION,
                chunker_version: chunk::CHUNKER_VERSION,
            },
            &Entry {
                chunks: vec![
                    chunk("an introduction", fake_vector("an introduction").await),
                    chunk(
                        "self-attention layers",
                        fake_vector("self-attention layers").await,
                    ),
                ],
                ocr: false,
            },
        );

        let results = index
            .search(&FakeEmbedder::new(), "self-attention layers", 10)
            .await
            .unwrap();
        let [hit] = &results.hits[..] else {
            panic!("{results:?}");
        };
        assert_eq!(hit.citation_key, "a2020");
        assert_eq!(hit.chunk, "self-attention layers");
        assert!(!hit.fallback);
        assert!(results.unindexed.is_empty());
    }

    #[tokio::test]
    async fn search_errors_tell_the_library_from_the_embedder() {
        let scratch = library("search-errors", &[paper("a2020", "Attention", None, None)]);
        let index = PaperIndex::open(&scratch.0);
        let failed = index
            .search(&FakeEmbedder::failing_on("down"), "is it down", 10)
            .await;
        assert!(matches!(failed, Err(SearchError::Embed(_))), "{failed:?}");

        let missing = PaperIndex::open(Path::new("/nonexistent/pax-ai-index"))
            .search(&FakeEmbedder::new(), "anything", 10)
            .await;
        assert!(
            matches!(missing, Err(SearchError::Library(_))),
            "{missing:?}"
        );
    }

    #[test]
    fn semantic_results_serialize_flat() {
        let results = SemanticResults {
            hits: vec![SearchHit {
                citation_key: "a".to_string(),
                score: 0.5,
                chunk: "text".to_string(),
                fallback: true,
            }],
            unindexed: vec!["b".to_string()],
        };
        assert_eq!(
            serde_json::to_value(&results).unwrap(),
            serde_json::json!({
                "hits": [{ "citation_key": "a", "score": 0.5, "chunk": "text", "fallback": true }],
                "unindexed": ["b"],
            })
        );
    }
}
