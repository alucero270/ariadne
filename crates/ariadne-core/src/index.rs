//! The index: one source folder of Markdown, searchable by keyword and, when an embedder is
//! configured, by meaning. Derived data: delete the database and it rebuilds from the source.
//!
//! One writer and any number of readers may open the same database at once. Readers keep
//! answering while a writer rebuilds, and pick up the new data once the rebuild commits.

use crate::chunk::{chunk_document, reference, Chunk};
use crate::extract::{covering_format, document_markdown, enabled_formats, extract, Format};
use crate::ports::{normalize, Embedder, Models};
use crate::rank::{cap_per_key, fts_query, fuse};
use crate::source::{resolve_inside, walk_sources, DEFAULT_EXCLUDES};
use crate::store;
use anyhow::{bail, Result};
use rusqlite::Connection;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// What to index: a root folder (read-only), the paths under it to skip, the formats to read,
/// and the largest chunk in characters. See GLOSSARY.md.
#[derive(Debug, Clone)]
pub struct Source {
    root: PathBuf,
    excludes: Vec<String>,
    max_chars: usize,
    formats: Vec<Format>,
}

impl Source {
    /// A source with the default excludes (VCS and editor folders, `node_modules`, scratch
    /// artifacts), markdown as the only format, and chunks of at most 1200 characters.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            excludes: DEFAULT_EXCLUDES.iter().map(|s| s.to_string()).collect(),
            max_chars: 1200,
            formats: enabled_formats("md").expect("the markdown format is always enabled"),
        }
    }

    /// Chunk size in characters. Values below 1 are treated as 1.
    pub fn with_max_chars(self, max_chars: usize) -> Self {
        Self {
            max_chars: max_chars.max(1),
            ..self
        }
    }

    /// The formats this source reads, replacing the default. The list comes from
    /// [`enabled_formats`], where an unknown format is a startup error that lists the supported
    /// values; this function only stores the list it is given.
    pub fn with_formats(self, formats: Vec<Format>) -> Self {
        Self { formats, ..self }
    }

    /// The formats this source reads.
    pub fn formats(&self) -> &[Format] {
        &self.formats
    }

    /// A stable signature of the enabled formats, stored in the build settings so changing the
    /// list triggers a full rebuild: a file that was ignored before may now be indexable, and one
    /// that was indexed before may now be ignored.
    pub fn formats_signature(&self) -> String {
        self.formats
            .iter()
            .map(|f| f.id)
            .collect::<Vec<_>>()
            .join(",")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Hybrid,
    Bm25,
    Dense,
}

impl Mode {
    pub const ALL: [Mode; 3] = [Mode::Bm25, Mode::Dense, Mode::Hybrid];

    pub fn name(self) -> &'static str {
        match self {
            Mode::Hybrid => "hybrid",
            Mode::Bm25 => "bm25",
            Mode::Dense => "dense",
        }
    }

    fn retrievers(self) -> &'static [Retriever] {
        match self {
            Mode::Hybrid => &[Retriever::Keyword, Retriever::Dense],
            Mode::Bm25 => &[Retriever::Keyword],
            Mode::Dense => &[Retriever::Dense],
        }
    }
}

/// One way of finding chunks. See GLOSSARY.md.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Retriever {
    Keyword,
    Dense,
}

impl Retriever {
    /// The name callers see in `Hit::ranks`, matching the `mode` names.
    fn label(self) -> &'static str {
        match self {
            Retriever::Keyword => "bm25",
            Retriever::Dense => "dense",
        }
    }
}

/// Hits kept from fusion before reranking and the per-document cap, so both have enough
/// candidates to choose from even when `k` is small.
const MIN_FUSION_POOL: usize = 20;

/// Largest file, in characters of section text, that `expand_file` returns whole. Search ranks
/// sections, but a file's best-matching section can miss the asked-for fact while another
/// section of the same short file holds it (pantheon#322). Parent-document retrieval: match on
/// sections, answer from the file. Longer files keep the single section.
pub const EXPAND_FILE_CHARS: usize = 6000;

impl std::str::FromStr for Mode {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "hybrid" => Ok(Mode::Hybrid),
            "bm25" => Ok(Mode::Bm25),
            "dense" => Ok(Mode::Dense),
            other => bail!("unknown mode {other}; use hybrid, bm25, or dense"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SearchOptions {
    k: usize,
    mode: Mode,
    rerank: bool,
    /// Candidates taken from each retriever before fusion.
    candidates: usize,
    /// At most this many hits per document; `None` for no cap.
    max_per_document: Option<usize>,
    /// Append the rest of the top hit's file, in document order, when the file is short.
    expand_file: bool,
    /// Restrict the search to indexed paths starting with this string, like the file
    /// listing's prefix. `None` searches the whole index.
    prefix: Option<String>,
}

impl SearchOptions {
    /// `k` hits in `mode`; `rerank` applies the reranker when one is configured. Each document
    /// contributes at most one hit, so `k` hits name `k` different files.
    pub fn new(k: usize, mode: Mode, rerank: bool) -> Self {
        Self {
            k,
            mode,
            rerank,
            candidates: 40,
            max_per_document: Some(1),
            expand_file: false,
            prefix: None,
        }
    }

    /// Same options, with the top hit carrying the rest of its file when the file is short.
    pub fn with_expand_file(self, expand_file: bool) -> Self {
        Self {
            expand_file,
            ..self
        }
    }

    /// Same options, restricted to indexed paths starting with `prefix` — the same plain
    /// string prefix the file listing matches. The per-document cap still applies, so a
    /// folder scope stays spread across its files; `search` lifts it only when the prefix is
    /// exactly one indexed file, to return that file's `k` best sections (#176).
    pub fn with_prefix(self, prefix: Option<String>) -> Self {
        Self { prefix, ..self }
    }
}

#[derive(Debug, Clone, Default, Serialize, PartialEq)]
pub struct BuildStats {
    pub files_seen: usize,
    pub files_changed: usize,
    pub files_removed: usize,
    pub files_skipped: usize,
    /// Files with a disabled extension, by extension, from this build.
    pub ignored: std::collections::BTreeMap<String, usize>,
    pub chunks_written: usize,
    pub seconds: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct IndexStats {
    pub files: i64,
    pub chunks: i64,
    pub skipped: i64,
    /// Files with a disabled extension, by extension, from the last build. Small: keyed by the
    /// extension, not by file, so the count stays small no matter how many files match.
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub ignored: std::collections::BTreeMap<String, usize>,
    pub embedder: Option<String>,
    pub reranker: Option<String>,
    pub indexed_at: Option<String>,
}

/// Whether one file in the source is in the index or was left out by the last build.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum FileState {
    Indexed,
    Skipped,
}

/// One file's standing in the index, as reported by [`Index::files`]. `chunks` and `chars`
/// are zero for a skipped file, whose `reason` says what went wrong.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct FileStatus {
    pub path: String,
    pub status: FileState,
    pub chunks: i64,
    pub chars: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Hit {
    pub id: i64,
    /// Citation: path without `.md`, plus `#heading`.
    #[serde(rename = "ref")]
    pub reference: String,
    pub path: String,
    pub title: String,
    pub heading: String,
    pub text: String,
    /// LLM-written context for this chunk, when the index has a contextualizer.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub context: String,
    pub score: f64,
    /// 1-based rank from each retriever that found this chunk.
    pub ranks: HashMap<String, usize>,
}

/// A document whose content changed since the last build, read and chunked.
struct ChangedDocument {
    path: String,
    sha: String,
    text: String,
    chunks: Vec<Chunk>,
}

/// A chunk still waiting for its context.
struct PendingContext {
    document: usize,
    chunk: usize,
    key: String,
}

struct DocumentVectors {
    per_document: Vec<Option<Vec<Vec<f32>>>>,
    dimensions: Option<usize>,
}

/// Longest context kept, in characters. Contexts are meant to be a sentence or two.
const MAX_CONTEXT_CHARS: usize = 600;

/// Vectors held in memory for dense search, tagged with the database version they came from.
struct VectorCache {
    data_version: i64,
    ids: Vec<i64>,
    /// Each chunk's path beside its id, so a scoped dense search can filter by prefix.
    paths: Vec<String>,
    vectors: Vec<Vec<f32>>,
}

pub struct Index {
    conn: Connection,
    source: Source,
    models: Models,
    cache: Option<VectorCache>,
}

impl Index {
    pub fn open(db: &Path, source: Source, models: Models) -> Result<Self> {
        Ok(Self {
            conn: store::open(db)?,
            source,
            models,
            cache: None,
        })
    }

    fn embedder_name(&self) -> String {
        self.models
            .embedder
            .as_ref()
            .map(|e| e.name())
            .unwrap_or_else(|| "none".into())
    }

    /// Bring the index up to date with the source. Unchanged files are skipped; a different
    /// embedder, contextualizer, chunk size, root, or format list rebuilds everything.
    pub fn build(&mut self) -> Result<BuildStats> {
        let start = Instant::now();
        let root = self.source.root.canonicalize()?;
        // Walk the source for every enabled format. Files with a disabled extension are not
        // indexed but are counted by extension, so the count stays small.
        let mut ignored: std::collections::BTreeMap<String, usize> = Default::default();
        let files = walk_sources(
            &root,
            &self.source.excludes,
            self.source.formats(),
            &mut ignored,
        )?;
        let settings = [
            ("embedder", self.embedder_name()),
            ("contextualizer", self.contextualizer_name()),
            ("max_chars", self.source.max_chars.to_string()),
            ("root", root.to_string_lossy().into_owned()),
            ("formats", self.source.formats_signature()),
        ];
        let mut full = false;
        for (key, value) in &settings {
            full |= store::meta(&self.conn, key)?.as_deref() != Some(value.as_str());
        }
        let known = match full {
            true => HashMap::new(),
            false => store::file_hashes(&self.conn)?,
        };
        let mut stats = BuildStats {
            files_seen: files.len(),
            ..Default::default()
        };

        // Read and chunk changed documents. No write lock is held until the last step. A file
        // that cannot be read or extracted is recorded as skipped with a warning, and the build
        // moves on. Only store and transaction errors fail the build. A file enters `seen`
        // only if it ends up indexed: its hash matches the last build, or its extraction
        // succeeds. Every skip path leaves it out, so a previously indexed file that now fails
        // falls out of `seen` and its stale `files` row and chunks are deleted by the gone
        // cleanup below; the next successful build re-indexes it.
        let mut changed = Vec::new();
        let mut skipped: Vec<(String, String)> = Vec::new();
        let mut seen = HashSet::new();
        for file in &files {
            // A format may allow files bigger than the ordinary cap into the walk so the build
            // can report them (`report_oversize`): check the size here, before reading, and
            // skip with a reason (#150). The file is not in `seen`, so a previously indexed file
            // that has outgrown its format falls out of the index.
            if let Some(format) =
                covering_format(self.source.formats(), &file.rel).filter(|f| f.report_oversize)
            {
                let len = std::fs::metadata(&file.abs).map(|m| m.len()).unwrap_or(0);
                if len > format.max_bytes {
                    let reason = format!(
                        "file over the {} MB limit",
                        format.max_bytes / (1024 * 1024)
                    );
                    eprintln!("warning: skipping {}: {reason}", file.rel);
                    skipped.push((file.rel.clone(), reason));
                    continue;
                }
            }
            let raw = match std::fs::read(&file.abs) {
                Ok(raw) => raw,
                Err(e) => {
                    eprintln!("warning: skipping {}: {e}", file.rel);
                    skipped.push((file.rel.clone(), e.to_string()));
                    continue;
                }
            };
            let sha = format!("{:x}", Sha256::digest(&raw));
            if known.get(&file.rel) == Some(&sha) {
                // Unchanged since the last build: it is still indexed, so it is in `seen`.
                seen.insert(file.rel.clone());
                continue;
            }
            // Dispatch to the extractor for this file's format, then chunk the document. An
            // extraction error (the format's bytes are not what the extractor expects) becomes a
            // skip, like a read error, not a build failure.
            let document = match extract(&file.rel, &raw, self.source.formats()) {
                Ok(document) => document,
                Err(e) => {
                    eprintln!("warning: skipping {}: {e}", file.rel);
                    skipped.push((file.rel.clone(), e.to_string()));
                    continue;
                }
            };
            // Extraction succeeded, so it ends up indexed and enters `seen`.
            seen.insert(file.rel.clone());
            let chunks = chunk_document(&file.rel, &document, self.source.max_chars);
            let text = String::from_utf8_lossy(&raw).into_owned();
            changed.push(ChangedDocument {
                path: file.rel.clone(),
                sha,
                text,
                chunks,
            });
        }
        stats.files_skipped = skipped.len();
        stats.ignored = ignored;

        self.add_contexts(&mut changed)?;
        let vectors = self.embed_documents(&changed, full)?;

        let tx = self.conn.transaction()?;
        if full {
            store::clear(&tx)?;
        }
        for (doc, doc_vectors) in changed.iter().zip(&vectors.per_document) {
            store::write_file(
                &tx,
                &doc.path,
                &doc.sha,
                &doc.chunks,
                doc_vectors.as_deref(),
            )?;
            stats.files_changed += 1;
            stats.chunks_written += doc.chunks.len();
        }
        for gone in known.keys().filter(|p| !seen.contains(*p)) {
            store::delete_file(&tx, gone)?;
            stats.files_removed += 1;
        }
        store::replace_skipped(&tx, &skipped)?;
        store::set_meta(&tx, "ignored", &serde_json::to_string(&stats.ignored)?)?;
        for (key, value) in &settings {
            store::set_meta(&tx, key, value)?;
        }
        if let Some(d) = vectors.dimensions {
            store::set_meta(&tx, "dimensions", &d.to_string())?;
        }
        store::set_meta(&tx, "indexed_at", &now_utc())?;
        tx.commit()?;
        self.cache = None;
        stats.seconds = (start.elapsed().as_secs_f64() * 100.0).round() / 100.0;
        Ok(stats)
    }

    /// Give each chunk its context: from the cache when this contextualizer has already
    /// described identical text, otherwise from the contextualizer, several at a time. Every new
    /// context is cached as soon as it arrives, so an interrupted build loses no finished work.
    fn add_contexts(&self, docs: &mut [ChangedDocument]) -> Result<()> {
        let Some(contextualizer) = &self.models.contextualizer else {
            return Ok(());
        };
        let name = contextualizer.name();
        let mut pending = Vec::new();
        for (d, doc) in docs.iter_mut().enumerate() {
            for (c, chunk) in doc.chunks.iter_mut().enumerate() {
                let key = context_key(&name, &chunk.embed_text());
                match store::cached_context(&self.conn, &key)? {
                    Some(context) => chunk.context = context,
                    None => pending.push(PendingContext {
                        document: d,
                        chunk: c,
                        key,
                    }),
                }
            }
        }
        if pending.is_empty() {
            return Ok(());
        }

        let workers = contextualizer.parallelism().clamp(1, 32).min(pending.len());
        let next = AtomicUsize::new(0);
        let stop = AtomicBool::new(false);
        let mut contexts: Vec<Option<String>> = vec![None; pending.len()];
        let mut failure: Option<anyhow::Error> = None;
        {
            let (pending, next, stop, docs) = (&pending, &next, &stop, &*docs);
            let (sender, receiver) = mpsc::channel::<(usize, Result<String>)>();
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    let sender = sender.clone();
                    scope.spawn(move || {
                        while !stop.load(Ordering::Relaxed) {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            let Some(job) = pending.get(i) else { break };
                            let doc = &docs[job.document];
                            let described = contextualizer
                                .describe(&doc.text, &doc.chunks[job.chunk].embed_text());
                            if sender.send((i, described)).is_err() {
                                break;
                            }
                        }
                    });
                }
                drop(sender);
                for (i, described) in receiver {
                    let saved = described.and_then(clean_context).and_then(|context| {
                        store::cache_context(&self.conn, &pending[i].key, &context)?;
                        Ok(context)
                    });
                    match saved {
                        Ok(context) => contexts[i] = Some(context),
                        Err(e) => {
                            stop.store(true, Ordering::Relaxed);
                            failure.get_or_insert(e);
                        }
                    }
                }
            });
        }
        if let Some(e) = failure {
            return Err(e.context(format!("contextualizer {name} failed")));
        }
        for (job, context) in pending.iter().zip(contexts) {
            docs[job.document].chunks[job.chunk].context =
                context.expect("every job finished without a failure");
        }
        Ok(())
    }

    fn embed_documents(&self, docs: &[ChangedDocument], full: bool) -> Result<DocumentVectors> {
        let mut dimensions: Option<usize> = match full {
            true => None,
            false => store::meta(&self.conn, "dimensions")?.and_then(|d| d.parse().ok()),
        };
        let mut per_document = Vec::with_capacity(docs.len());
        for doc in docs {
            let vectors = match &self.models.embedder {
                Some(e) if !doc.chunks.is_empty() => {
                    let texts: Vec<String> = doc.chunks.iter().map(|c| c.embed_text()).collect();
                    Some(embed_checked(e.as_ref(), &texts)?)
                }
                _ => None,
            };
            for v in vectors.iter().flatten() {
                match dimensions {
                    None => dimensions = Some(v.len()),
                    Some(d) if d != v.len() => bail!(
                        "embedding size changed from {d} to {} under the same embedder name; \
                         delete the index file to rebuild",
                        v.len()
                    ),
                    Some(_) => {}
                }
            }
            per_document.push(vectors);
        }
        Ok(DocumentVectors {
            per_document,
            dimensions,
        })
    }

    fn contextualizer_name(&self) -> String {
        self.models
            .contextualizer
            .as_ref()
            .map(|c| c.name())
            .unwrap_or_else(|| "none".into())
    }

    pub(crate) fn has_embedder(&self) -> bool {
        self.models.embedder.is_some()
    }

    pub(crate) fn has_reranker(&self) -> bool {
        self.models.reranker.is_some()
    }

    pub fn stats(&self) -> Result<IndexStats> {
        let (files, chunks, skipped) = store::counts(&self.conn)?;
        let ignored: std::collections::BTreeMap<String, usize> =
            match store::meta(&self.conn, "ignored")? {
                Some(value) => serde_json::from_str(&value)?,
                None => std::collections::BTreeMap::new(),
            };
        Ok(IndexStats {
            files,
            chunks,
            skipped,
            ignored,
            embedder: store::meta(&self.conn, "embedder")?,
            reranker: self.models.reranker.as_ref().map(|r| r.name()),
            indexed_at: store::meta(&self.conn, "indexed_at")?,
        })
    }

    /// Every file the index knows about, sorted by path: indexed files with their chunk
    /// counts, skipped files with the reason from the last build.
    pub fn files(&self) -> Result<Vec<FileStatus>> {
        Ok(store::file_statuses(&self.conn)?
            .into_iter()
            .map(|(path, indexed, chunks, chars, reason)| FileStatus {
                path,
                status: if indexed {
                    FileState::Indexed
                } else {
                    FileState::Skipped
                },
                chunks,
                chars,
                reason,
            })
            .collect())
    }

    /// Best chunks for `query`, cited. Hybrid mode fuses keyword and dense rankings; without an
    /// embedder it is keyword-only and dense mode returns nothing.
    pub fn search(&mut self, query: &str, opts: &SearchOptions) -> Result<Vec<Hit>> {
        let rankings = self.retrieve(query, opts)?;
        let fused = fuse(
            &rankings
                .iter()
                .map(|(_, r)| r.as_slice())
                .collect::<Vec<_>>(),
        );
        let mut hits = fused
            .into_iter()
            .take(opts.k.max(MIN_FUSION_POOL))
            .map(|(id, score)| self.to_hit(id, score, &rankings))
            .collect::<Result<Vec<_>>>()?;
        if opts.rerank {
            self.rerank(query, &mut hits)?;
        }
        let cap = match opts.prefix.as_deref() {
            Some(path) if store::is_indexed(&self.conn, path)? => None,
            _ => opts.max_per_document,
        };
        if let Some(cap) = cap {
            hits = cap_per_key(hits, cap, |h| h.path.as_str());
        }
        hits.truncate(opts.k);
        if opts.expand_file {
            if let Some(top) = hits.first_mut() {
                self.expand_file(top)?;
            }
        }
        Ok(hits)
    }

    /// Appends every other section of `top`'s file, in document order and each under its own
    /// citation, when the whole file fits in `EXPAND_FILE_CHARS`. Otherwise `top` is unchanged.
    fn expand_file(&self, top: &mut Hit) -> Result<()> {
        let (count, chars) = store::file_size(&self.conn, &top.path)?;
        if count < 2 || chars > EXPAND_FILE_CHARS {
            return Ok(());
        }
        let sections = store::file_chunks(&self.conn, &top.path)?;
        for (id, anchor, body) in sections {
            if id != top.id {
                top.text.push_str(&format!(
                    "\n\n[also in this file: {}]\n{}",
                    reference(&top.path, &anchor),
                    body
                ));
            }
        }
        Ok(())
    }

    /// The full text of an indexed document as Markdown, or `None` if `path` isn't one. A
    /// Markdown file returns its source; any other indexed format is extracted again and
    /// rendered, so a read of a book yields its headings and text, not its container bytes.
    /// Nothing outside the index or the source root is ever read.
    pub fn read_document(&self, path: &str) -> Result<Option<String>> {
        let path = path.trim_start_matches('/');
        // Exact indexed path wins; `.md` is inferred only for an extension-less path whose
        // `.md` sibling is indexed (a cited path already carries its own extension).
        let exact = store::is_indexed(&self.conn, path)?;
        let inferred = if exact {
            None
        } else if std::path::Path::new(path).extension().is_none() {
            let with_md = format!("{path}.md");
            store::is_indexed(&self.conn, &with_md)?.then_some(with_md)
        } else {
            None
        };
        let Some(path) = exact.then(|| path.to_string()).or(inferred) else {
            return Ok(None);
        };
        let file = match resolve_inside(&self.source.root, &path) {
            Ok(file) => file,
            Err(_) => return Ok(None),
        };
        if path.ends_with(".md") {
            return Ok(Some(std::fs::read_to_string(file)?));
        }
        // Not markdown: re-run the file's extractor and render the document as Markdown, so a
        // reader gets the book's text instead of the container bytes.
        let Some(format) = covering_format(self.source.formats(), &path) else {
            return Ok(None);
        };
        let bytes = std::fs::read(&file)?;
        let document = (format.extract)(&path, &bytes)?;
        Ok(Some(document_markdown(&document)))
    }

    /// Ranked chunk ids from each retriever the mode uses; empty rankings are dropped.
    /// The options' prefix, when set, filters each retriever before it takes its
    /// candidates, so a scope's chunks rank among themselves (#176).
    fn retrieve(
        &mut self,
        query: &str,
        opts: &SearchOptions,
    ) -> Result<Vec<(Retriever, Vec<i64>)>> {
        let mut rankings = Vec::new();
        for &retriever in opts.mode.retrievers() {
            let ids = match retriever {
                Retriever::Keyword => store::keyword_ids(
                    &self.conn,
                    &fts_query(query),
                    opts.candidates,
                    opts.prefix.as_deref(),
                )?,
                Retriever::Dense => {
                    self.dense_ids(query, opts.candidates, opts.prefix.as_deref())?
                }
            };
            if !ids.is_empty() {
                rankings.push((retriever, ids));
            }
        }
        Ok(rankings)
    }

    fn dense_ids(&mut self, query: &str, limit: usize, prefix: Option<&str>) -> Result<Vec<i64>> {
        let Some(embedder) = &self.models.embedder else {
            return Ok(Vec::new());
        };
        if store::meta(&self.conn, "embedder")?.as_deref() != Some(embedder.name().as_str()) {
            return Ok(Vec::new());
        }
        let data_version = store::data_version(&self.conn)?;
        if self.cache.as_ref().map(|c| c.data_version) != Some(data_version) {
            let (ids, paths, vectors) = store::vectors(&self.conn)?;
            self.cache = Some(VectorCache {
                data_version,
                ids,
                paths,
                vectors,
            });
        }
        let cache = self.cache.as_ref().expect("cache filled above");
        if cache.ids.is_empty() {
            return Ok(Vec::new());
        }
        let query_vector = embed_checked(embedder.as_ref(), &[query.to_string()])?
            .pop()
            .expect("embed_checked returns one vector per input");
        let stored = cache.vectors[0].len();
        if query_vector.len() != stored {
            bail!(
                "query embedding has {} dimensions but the index has {stored}; \
                 delete the index file to rebuild",
                query_vector.len()
            );
        }
        // The prefix filter runs before the cut to `limit`, like the keyword side: a
        // scope's chunks rank among themselves, not against the whole index (#176).
        // starts_with is the same plain string match the file listing uses.
        let mut scored: Vec<(f32, i64)> = Vec::new();
        for ((id, path), vector) in cache.ids.iter().zip(&cache.paths).zip(&cache.vectors) {
            if prefix.is_some_and(|p| !path.starts_with(p)) {
                continue;
            }
            scored.push((
                vector.iter().zip(&query_vector).map(|(a, b)| a * b).sum(),
                *id,
            ));
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        Ok(scored.into_iter().take(limit).map(|(_, id)| id).collect())
    }

    fn to_hit(&self, id: i64, score: f64, rankings: &[(Retriever, Vec<i64>)]) -> Result<Hit> {
        let c = store::chunk(&self.conn, id)?;
        let ranks = rankings
            .iter()
            .filter_map(|(retriever, r)| {
                r.iter()
                    .position(|x| *x == id)
                    .map(|p| (retriever.label().to_string(), p + 1))
            })
            .collect();
        Ok(Hit {
            id,
            reference: reference(&c.path, &c.anchor),
            path: c.path,
            title: c.title,
            heading: c.heading,
            text: c.body,
            context: c.context,
            score,
            ranks,
        })
    }

    fn rerank(&self, query: &str, hits: &mut [Hit]) -> Result<()> {
        let Some(reranker) = &self.models.reranker else {
            return Ok(());
        };
        if hits.is_empty() {
            return Ok(());
        }
        let docs: Vec<String> = hits
            .iter()
            .map(|h| format!("{} > {}\n\n{}", h.title, h.heading, h.text))
            .collect();
        let scores = reranker.rerank(query, &docs)?;
        for (h, s) in hits.iter_mut().zip(scores) {
            h.score = f64::from(s);
        }
        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        Ok(())
    }
}

/// Cache key: the contextualizer and the exact text it describes. Editing one section of a
/// document re-describes only that section.
fn context_key(contextualizer: &str, chunk_text: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(contextualizer.as_bytes());
    hasher.update([0]);
    hasher.update(chunk_text.as_bytes());
    format!("{:x}", hasher.finalize())
}

/// Collapse whitespace, cap the length, and refuse an empty answer.
fn clean_context(raw: String) -> Result<String> {
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        bail!("contextualizer returned an empty context");
    }
    Ok(match collapsed.char_indices().nth(MAX_CONTEXT_CHARS) {
        Some((i, _)) => collapsed[..i].to_string(),
        None => collapsed,
    })
}

/// Hold the `Embedder` contract here rather than trusting each adapter: one vector per input,
/// and unit length so a dot product is cosine similarity.
fn embed_checked(embedder: &dyn Embedder, texts: &[String]) -> Result<Vec<Vec<f32>>> {
    let vectors = embedder.embed(texts)?;
    if vectors.len() != texts.len() {
        bail!(
            "embedder {} returned {} vectors for {} texts",
            embedder.name(),
            vectors.len(),
            texts.len()
        );
    }
    Ok(vectors.into_iter().map(normalize).collect())
}

fn now_utc() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let (h, m, s) = (secs % 86_400 / 3600, secs % 3600 / 60, secs % 60);
    // Civil-from-days (Howard Hinnant), to avoid a date dependency for one timestamp.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(mo <= 2);
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{m:02}:{s:02}Z")
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn zero_max_chars_is_clamped_so_chunking_ends() {
        assert_eq!(Source::new("/x").with_max_chars(0).max_chars, 1);
    }
    use crate::ports::Reranker;
    use std::fs;

    /// Deterministic bag-of-words embedder so dense search is testable without a model.
    pub struct HashEmbedder;

    impl Embedder for HashEmbedder {
        fn name(&self) -> String {
            "hash:64".into()
        }
        fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            Ok(texts
                .iter()
                .map(|t| {
                    let mut v = vec![0.0f32; 64];
                    for tok in t.to_lowercase().split_whitespace() {
                        v[usize::from(Sha256::digest(tok.as_bytes())[0]) % 64] += 1.0;
                    }
                    normalize(v)
                })
                .collect())
        }
    }

    pub(crate) struct ReverseReranker;

    impl Reranker for ReverseReranker {
        fn name(&self) -> String {
            "rerank:reverse".into()
        }
        fn rerank(&self, _: &str, docs: &[String]) -> Result<Vec<f32>> {
            Ok((0..docs.len()).map(|i| i as f32).collect())
        }
    }

    pub const PRINTER: &str = "# Qidi Plus 4\n\nIntro paragraph about the printer.\n\n## Network Placement\n\nIOT VLAN 30 at 192.168.30.10. Moonraker listens on port 7125.\n\n### Firewall\n\nOnly USER VLAN 20 may reach it.\n";
    pub const VOICE: &str = "# Voice Agent\n\n## Latency\n\nWhisper large-v3-turbo transcribes speech; Qwen3-TTS speaks the reply.\n";

    pub struct Fixture {
        pub src: tempfile::TempDir,
        pub db: tempfile::TempDir,
    }

    impl Fixture {
        pub fn new() -> Self {
            let src = tempfile::tempdir().unwrap();
            fs::create_dir_all(src.path().join("systems/fabrication")).unwrap();
            fs::write(src.path().join("systems/fabrication/qidi.md"), PRINTER).unwrap();
            fs::write(src.path().join("voice.md"), VOICE).unwrap();
            Self {
                src,
                db: tempfile::tempdir().unwrap(),
            }
        }

        pub fn open(&self, embedder: bool) -> Index {
            let models = Models {
                embedder: embedder.then(|| Box::new(HashEmbedder) as Box<dyn Embedder>),
                reranker: None,
                contextualizer: None,
            };
            self.open_with(models)
        }

        pub fn open_with(&self, models: Models) -> Index {
            Index::open(
                &self.db.path().join("i.db"),
                Source::new(self.src.path()),
                models,
            )
            .unwrap()
        }

        pub fn write(&self, rel: &str, text: &str) {
            let path = self.src.path().join(rel);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(path, text).unwrap();
        }
    }

    fn opts(mode: Mode, k: usize) -> SearchOptions {
        SearchOptions::new(k, mode, true)
    }

    #[test]
    fn timestamp_format() {
        let t = now_utc();
        assert_eq!(t.len(), 20);
        assert!(t.starts_with("20") && t.ends_with('Z'));
    }

    #[test]
    fn build_and_search_all_modes() {
        let f = Fixture::new();
        let mut idx = f.open(true);
        let stats = idx.build().unwrap();
        assert_eq!(
            (stats.files_seen, stats.files_changed, stats.chunks_written),
            (2, 2, 4)
        );
        for mode in [Mode::Bm25, Mode::Dense, Mode::Hybrid] {
            let hits = idx.search("moonraker port 7125", &opts(mode, 3)).unwrap();
            assert_eq!(
                hits[0].reference, "systems/fabrication/qidi#Network Placement",
                "{mode:?}"
            );
        }
        let hit = &idx
            .search("whisper speech", &opts(Mode::Hybrid, 1))
            .unwrap()[0];
        assert_eq!(hit.path, "voice.md");
        assert!(hit.ranks.keys().all(|k| k == "bm25" || k == "dense"));
    }

    #[test]
    fn query_syntax_cannot_break_search() {
        let f = Fixture::new();
        let mut idx = f.open(false);
        idx.build().unwrap();
        for q in ["\"unbalanced", "NEAR(", "a AND OR", "*", "the of"] {
            assert!(idx.search(q, &opts(Mode::Hybrid, 5)).is_ok(), "{q}");
        }
    }

    #[test]
    fn incremental_reindex_and_removal() {
        let f = Fixture::new();
        let mut idx = f.open(true);
        idx.build().unwrap();
        assert_eq!(idx.build().unwrap().files_changed, 0);

        f.write(
            "voice.md",
            &format!("{VOICE}\n## Barge-in\n\nInterruptions are supported.\n"),
        );
        assert_eq!(idx.build().unwrap().files_changed, 1);
        assert_eq!(
            idx.search("interruptions", &opts(Mode::Hybrid, 1)).unwrap()[0].heading,
            "Barge-in"
        );

        fs::remove_file(f.src.path().join("voice.md")).unwrap();
        assert_eq!(idx.build().unwrap().files_removed, 1);
        assert!(idx
            .search("whisper", &opts(Mode::Hybrid, 5))
            .unwrap()
            .iter()
            .all(|h| h.path != "voice.md"));
        assert_eq!(idx.stats().unwrap().files, 1);
    }

    #[cfg(unix)]
    #[test]
    fn an_unreadable_file_is_skipped_and_the_rest_index() {
        use std::os::unix::fs::PermissionsExt;
        let f = Fixture::new();
        f.write("locked.md", "# Locked\n\nsecret vault\n");
        fs::set_permissions(
            f.src.path().join("locked.md"),
            fs::Permissions::from_mode(0o0),
        )
        .unwrap();
        if fs::read(f.src.path().join("locked.md")).is_ok() {
            eprintln!("note: mode 000 is still readable (running as root?); skipping test");
            return;
        }
        let mut idx = f.open(false);
        let stats = idx.build().unwrap();
        // The unreadable file is skipped; the two fixture files still index.
        assert_eq!(stats.files_skipped, 1);
        assert_eq!(stats.files_changed, 2);
        assert_no_duplicate_paths(&idx.files().unwrap());

        let locked = idx
            .files()
            .unwrap()
            .into_iter()
            .find(|x| x.path == "locked.md")
            .unwrap();
        assert_eq!(locked.status, FileState::Skipped);
        assert_eq!(locked.chunks, 0);
        assert!(
            locked
                .reason
                .as_deref()
                .unwrap()
                .contains("Permission denied"),
            "reason: {:?}",
            locked.reason
        );
        let qidi = idx
            .files()
            .unwrap()
            .into_iter()
            .find(|x| x.path == "systems/fabrication/qidi.md")
            .unwrap();
        assert_eq!(qidi.status, FileState::Indexed);
        assert!(qidi.chunks > 0);

        // Fixing the file and rebuilding moves it from skipped to indexed.
        fs::set_permissions(
            f.src.path().join("locked.md"),
            fs::Permissions::from_mode(0o644),
        )
        .unwrap();
        assert_eq!(idx.build().unwrap().files_changed, 1);
        assert_no_duplicate_paths(&idx.files().unwrap());
        let locked = idx
            .files()
            .unwrap()
            .into_iter()
            .find(|x| x.path == "locked.md")
            .unwrap();
        assert_eq!(locked.status, FileState::Indexed);
        assert_eq!(locked.chunks, 1);
        assert_eq!(locked.reason, None);
    }

    #[test]
    fn files_lists_indexed_with_counts_and_sorted_by_path() {
        let f = Fixture::new();
        let mut idx = f.open(false);
        idx.build().unwrap();
        let files = idx.files().unwrap();
        assert_no_duplicate_paths(&files);
        // One entry per indexed file, sorted by path.
        assert_eq!(
            files.iter().map(|x| x.path.as_str()).collect::<Vec<_>>(),
            ["systems/fabrication/qidi.md", "voice.md"]
        );
        for x in &files {
            assert_eq!(x.status, FileState::Indexed);
            assert!(x.chunks > 0);
            assert!(x.chars > 0);
            assert_eq!(x.reason, None);
        }
        // PRINTER has three non-empty sections; VOICE has one.
        let qidi = files
            .iter()
            .find(|x| x.path == "systems/fabrication/qidi.md")
            .unwrap();
        assert_eq!(qidi.chunks, 3);
        let voice = files.iter().find(|x| x.path == "voice.md").unwrap();
        assert_eq!(voice.chunks, 1);
        assert_eq!(idx.stats().unwrap().skipped, 0);
    }

    #[cfg(unix)]
    #[test]
    fn a_previously_indexed_file_that_becomes_unreadable_is_skipped_once() {
        use std::os::unix::fs::PermissionsExt;
        let f = Fixture::new();
        f.write(
            "vault.md",
            "# Vault\n\nThe humming floor hides the copper coil.\n",
        );
        let mut idx = f.open(false);
        assert_eq!(idx.build().unwrap().files_skipped, 0);
        assert!(idx
            .search("humming", &opts(Mode::Bm25, 5))
            .unwrap()
            .iter()
            .any(|h| h.path == "vault.md"));

        fs::set_permissions(
            f.src.path().join("vault.md"),
            fs::Permissions::from_mode(0o0),
        )
        .unwrap();
        if fs::read(f.src.path().join("vault.md")).is_ok() {
            eprintln!("note: mode 000 is still readable (running as root?); skipping test");
            return;
        }
        assert_eq!(idx.build().unwrap().files_skipped, 1);

        // The file is listed exactly once, as skipped; its stale chunks are gone from search.
        let files = idx.files().unwrap();
        assert_no_duplicate_paths(&files);
        let vaults: Vec<&FileStatus> = files.iter().filter(|x| x.path == "vault.md").collect();
        assert_eq!(vaults.len(), 1, "vault.md listed once: {files:?}");
        assert_eq!(vaults[0].status, FileState::Skipped);
        assert_eq!(vaults[0].chunks, 0);
        assert!(vaults[0].reason.is_some());
        assert!(idx
            .search("humming", &opts(Mode::Bm25, 5))
            .unwrap()
            .iter()
            .all(|h| h.path != "vault.md"));

        // The next successful build re-indexes it.
        fs::set_permissions(
            f.src.path().join("vault.md"),
            fs::Permissions::from_mode(0o644),
        )
        .unwrap();
        assert_eq!(idx.build().unwrap().files_changed, 1);
        let vault = idx
            .files()
            .unwrap()
            .into_iter()
            .find(|x| x.path == "vault.md")
            .unwrap();
        assert_eq!(vault.status, FileState::Indexed);
    }

    /// A path must appear at most once in `Index::files`: an indexed row and a skipped row for
    /// the same file would list it twice.
    fn assert_no_duplicate_paths(files: &[FileStatus]) {
        let mut paths: Vec<&str> = files.iter().map(|x| x.path.as_str()).collect();
        paths.sort_unstable();
        let before = paths.len();
        paths.dedup();
        assert_eq!(paths.len(), before, "a path appears twice: {files:?}");
    }

    #[test]
    fn embedder_change_forces_full_rebuild() {
        let f = Fixture::new();
        f.open(false).build().unwrap();
        let mut idx = f.open(true);
        assert_eq!(idx.build().unwrap().files_changed, 2);
        assert!(!idx
            .search("whisper", &opts(Mode::Dense, 1))
            .unwrap()
            .is_empty());
    }

    #[test]
    fn keyword_only_without_embedder() {
        let f = Fixture::new();
        let mut idx = f.open(false);
        idx.build().unwrap();
        assert!(idx
            .search("whisper", &opts(Mode::Dense, 1))
            .unwrap()
            .is_empty());
        assert_eq!(
            idx.search("whisper", &opts(Mode::Hybrid, 1)).unwrap()[0].path,
            "voice.md"
        );
        assert_eq!(idx.stats().unwrap().embedder.as_deref(), Some("none"));
    }

    #[test]
    fn reranker_reorders_and_document_cap_applies() {
        let f = Fixture::new();
        let mut idx = f.open_with(Models {
            embedder: Some(Box::new(HashEmbedder)),
            reranker: Some(Box::new(ReverseReranker)),
            contextualizer: None,
        });
        idx.build().unwrap();
        let base = SearchOptions {
            k: 20,
            max_per_document: None,
            ..SearchOptions::new(8, Mode::Hybrid, true)
        };
        let plain = idx
            .search(
                "printer vlan",
                &SearchOptions {
                    rerank: false,
                    ..base.clone()
                },
            )
            .unwrap();
        let reranked = idx.search("printer vlan", &base).unwrap();
        let reversed: Vec<_> = plain.iter().rev().map(|h| h.id).collect();
        assert_eq!(reranked.iter().map(|h| h.id).collect::<Vec<_>>(), reversed);

        let capped = idx
            .search(
                "printer vlan moonraker whisper",
                &SearchOptions {
                    k: 10,
                    max_per_document: Some(1),
                    ..SearchOptions::new(8, Mode::Hybrid, true)
                },
            )
            .unwrap();
        let paths: HashSet<_> = capped.iter().map(|h| h.path.clone()).collect();
        assert_eq!(paths.len(), capped.len());
    }

    // #176: a prefix scopes the search to the paths it matches, with the same plain
    // string matching the file listing uses, and lifts the per-document cap inside
    // the scope so a scoped search returns the k best sections of the scope.

    fn scoped(mode: Mode, k: usize, prefix: &str) -> SearchOptions {
        SearchOptions::new(k, mode, false).with_prefix(Some(prefix.into()))
    }

    #[test]
    fn a_file_path_prefix_returns_that_documents_best_sections() {
        let f = Fixture::new();
        f.write(
            "books/a.md",
            "# A\n\n## One\n\nzebra in one\n\n## Two\n\nzebra in two\n",
        );
        f.write("books/b.md", "# B\n\n## One\n\nzebra in b\n");
        let mut idx = f.open(true);
        idx.build().unwrap();

        // Unscoped, the cap keeps one hit per document.
        let unscoped = idx.search("zebra", &opts(Mode::Hybrid, 5)).unwrap();
        let mut paths: Vec<_> = unscoped.iter().map(|h| h.path.as_str()).collect();
        paths.sort_unstable();
        paths.dedup();
        assert_eq!(paths.len(), unscoped.len(), "one hit per document unscoped");

        // Scoped to one file, the cap is lifted: both of its sections come back,
        // and nothing from outside the file.
        let hits = idx
            .search("zebra", &scoped(Mode::Hybrid, 5, "books/a.md"))
            .unwrap();
        assert!(!hits.is_empty(), "the file's sections are found");
        assert!(hits.iter().all(|h| h.path == "books/a.md"), "{hits:?}");
        assert!(
            hits.len() >= 2,
            "the cap is lifted inside one document: {}",
            hits.len()
        );
    }

    #[test]
    fn a_folder_prefix_returns_hits_only_under_that_folder() {
        let f = Fixture::new();
        f.write("books/a.md", "# A\n\n## One\n\nzebra in one\n");
        f.write("books/b.md", "# B\n\n## One\n\nzebra in b\n");
        f.write("books-old/c.md", "# C\n\n## One\n\nzebra in c\n");
        let mut idx = f.open(false);
        idx.build().unwrap();

        let hits = idx
            .search("zebra", &scoped(Mode::Bm25, 5, "books/"))
            .unwrap();
        assert_eq!(hits.len(), 2, "the two books under books/: {hits:?}");
        assert!(
            hits.iter().all(|h| h.path.starts_with("books/")),
            "{hits:?}"
        );
    }

    #[test]
    fn a_folder_prefix_keeps_one_hit_per_document() {
        let f = Fixture::new();
        f.write(
            "books/a.md",
            "# A\n\n## One\n\nzebra in one\n\n## Two\n\nzebra in two\n",
        );
        f.write(
            "books/b.md",
            "# B\n\n## One\n\nzebra in b one\n\n## Two\n\nzebra in b two\n",
        );
        let mut idx = f.open(false);
        idx.build().unwrap();

        let hits = idx
            .search("zebra", &scoped(Mode::Bm25, 5, "books/"))
            .unwrap();
        let mut paths: Vec<_> = hits.iter().map(|h| h.path.as_str()).collect();
        paths.sort_unstable();
        assert_eq!(
            paths,
            ["books/a.md", "books/b.md"],
            "one hit per document: {hits:?}"
        );
    }

    #[test]
    fn a_plain_string_prefix_also_matches_a_sibling_directory() {
        let f = Fixture::new();
        f.write("books/a.md", "# A\n\n## One\n\nzebra in one\n");
        f.write("books-old/c.md", "# C\n\n## One\n\nzebra in c\n");
        let mut idx = f.open(false);
        idx.build().unwrap();

        // `books` is a plain string prefix here, as in list_documents: it also
        // matches `books-old/...`.
        let hits = idx
            .search("zebra", &scoped(Mode::Bm25, 5, "books"))
            .unwrap();
        assert!(hits.iter().any(|h| h.path == "books-old/c.md"), "{hits:?}");
        assert!(hits.iter().all(|h| h.path.starts_with("books")), "{hits:?}");
    }

    #[test]
    fn a_prefix_that_matches_nothing_is_an_empty_result_not_an_error() {
        let f = Fixture::new();
        f.write("books/a.md", "# A\n\n## One\n\nzebra in one\n");
        let mut idx = f.open(false);
        idx.build().unwrap();

        let hits = idx
            .search("zebra", &scoped(Mode::Bm25, 5, "nowhere/"))
            .unwrap();
        assert!(hits.is_empty(), "{hits:?}");
        // The same query unscoped still finds the document.
        assert!(!idx
            .search("zebra", &opts(Mode::Bm25, 5))
            .unwrap()
            .is_empty());
    }

    #[test]
    fn a_scoped_search_finds_chunks_outside_the_global_top_candidates() {
        let f = Fixture::new();
        // Forty-five fillers outrank the target: the term sits in their headings
        // (the location column carries 3x weight) and twice in each body.
        for i in 0..45 {
            f.write(
                &format!("fillers/f{i:02}.md"),
                &format!("# F{i}\n\n## Zebra chapter\n\nzebra zebra and padding words\n"),
            );
        }
        f.write(
            "books/target.md",
            "# Target\n\n## Notes\n\nonly one zebra mention\n",
        );
        let mut idx = f.open(false);
        idx.build().unwrap();

        // Unscoped, the target's chunk ranks below the 40-candidate cut and never
        // comes back.
        let unscoped = idx
            .search("zebra", &SearchOptions::new(5, Mode::Bm25, false))
            .unwrap();
        assert!(
            unscoped.iter().all(|h| h.path != "books/target.md"),
            "{unscoped:?}"
        );

        // Scoped to the book, the filter runs before the candidate cut, so its
        // chunk comes back.
        let hits = idx
            .search("zebra", &scoped(Mode::Bm25, 5, "books/target.md"))
            .unwrap();
        assert_eq!(hits.len(), 1, "{hits:?}");
        assert_eq!(hits[0].path, "books/target.md");
    }

    #[test]
    fn expand_file_returns_the_rest_of_a_short_file_in_document_order() {
        let f = Fixture::new();
        let mut idx = f.open(true);
        idx.build().unwrap();
        let opts = SearchOptions::new(5, Mode::Hybrid, false);

        // Off by default: one section per hit.
        let plain = idx.search("qidi printer intro", &opts).unwrap();
        assert!(!plain[0].text.contains("[also in this file:"));

        let hits = idx
            .search("qidi printer intro", &opts.clone().with_expand_file(true))
            .unwrap();
        let top = &hits[0];
        assert!(top.path.ends_with("qidi.md"), "{top:?}");
        // The matched intro alone has no port; the expanded file does, sections in order.
        let net = top
            .text
            .find("Moonraker listens on port 7125")
            .expect("network section");
        let fw = top
            .text
            .find("Only USER VLAN 20")
            .expect("firewall section");
        assert!(net < fw, "{}", top.text);
        assert!(!top
            .text
            .contains(&format!("[also in this file: {}]", top.reference)));
        assert!(hits[1..]
            .iter()
            .all(|h| !h.text.contains("[also in this file:")));

        // A file over the limit keeps its single section.
        let big = format!(
            "# Big\n\n## Alpha\n\nzebra marker\n\n## Beta\n\n{}\n",
            "word ".repeat(EXPAND_FILE_CHARS / 4)
        );
        f.write("big.md", &big);
        idx.build().unwrap();
        let hits = idx
            .search("zebra marker", &opts.with_expand_file(true))
            .unwrap();
        assert!(hits[0].path.ends_with("big.md"));
        assert!(!hits[0].text.contains("[also in this file:"));
    }

    #[test]
    fn read_document_only_reads_indexed_files_inside_root() {
        let f = Fixture::new();
        f.write("notes.txt", "not indexed");
        let mut idx = f.open(false);
        idx.build().unwrap();
        assert!(idx
            .read_document("systems/fabrication/qidi")
            .unwrap()
            .unwrap()
            .contains("Moonraker"));
        // The explicit `.md` form returns the same raw source, byte for byte.
        assert_eq!(
            idx.read_document("systems/fabrication/qidi.md").unwrap(),
            idx.read_document("systems/fabrication/qidi").unwrap()
        );
        assert!(idx
            .read_document("/voice.md")
            .unwrap()
            .unwrap()
            .contains("Whisper"));
        for bad in ["notes.txt", "../etc/passwd", "missing.md"] {
            assert!(
                idx.read_document(bad).unwrap().is_none(),
                "{bad} should not be readable"
            );
        }
    }

    /// Same name as `HashEmbedder`, different size: a model swapped behind an unchanged name.
    struct ResizedEmbedder;

    impl Embedder for ResizedEmbedder {
        fn name(&self) -> String {
            "hash:64".into()
        }
        fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|_| normalize(vec![1.0; 32])).collect())
        }
    }

    #[test]
    fn a_resized_embedder_is_an_error_not_garbage() {
        let f = Fixture::new();
        f.open(true).build().unwrap();
        let mut resized = f.open_with(Models {
            embedder: Some(Box::new(ResizedEmbedder)),
            reranker: None,
            contextualizer: None,
        });
        let err = resized
            .search("whisper", &opts(Mode::Dense, 1))
            .unwrap_err();
        assert!(err.to_string().contains("dimensions"), "{err}");
        f.write("new.md", "# New\n\nfresh text\n");
        let err = resized.build().unwrap_err();
        assert!(err.to_string().contains("embedding size changed"), "{err}");
    }

    /// Succeeds until `fail_after` calls, then fails like a dead endpoint. The name matches
    /// `HashEmbedder`, so a rebuild stays incremental and nothing is rebuilt for free.
    struct FailingEmbedder {
        calls: AtomicUsize,
        fail_after: usize,
    }

    impl Embedder for FailingEmbedder {
        fn name(&self) -> String {
            "hash:64".into()
        }
        fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            if self.calls.fetch_add(1, Ordering::SeqCst) >= self.fail_after {
                bail!("embedding endpoint unavailable");
            }
            HashEmbedder.embed(texts)
        }
    }

    #[test]
    fn a_failed_embedder_keeps_the_previous_index() {
        let f = Fixture::new();
        f.open(true).build().unwrap();

        f.write(
            "bread.md",
            "# Bread\n\n## Sourdough\n\nFeed the starter daily.\n",
        );
        let mut failing = f.open_with(Models {
            embedder: Some(Box::new(FailingEmbedder {
                calls: AtomicUsize::new(0),
                fail_after: 0,
            })),
            reranker: None,
            contextualizer: None,
        });
        let err = failing.build().unwrap_err();
        assert!(err.to_string().contains("unavailable"), "{err}");

        assert_eq!(
            failing.stats().unwrap().files,
            2,
            "the previous index is intact"
        );
        assert!(
            failing
                .search("sourdough", &opts(Mode::Bm25, 5))
                .unwrap()
                .is_empty(),
            "the failed rebuild wrote nothing"
        );
        assert_eq!(
            failing.search("moonraker", &opts(Mode::Bm25, 1)).unwrap()[0].path,
            "systems/fabrication/qidi.md"
        );

        // The failure leaves no trace that blocks the next attempt.
        let mut good = f.open(true);
        assert_eq!(good.build().unwrap().files_changed, 1);
        assert!(!good
            .search("sourdough", &opts(Mode::Bm25, 5))
            .unwrap()
            .is_empty());
    }

    /// Breaks the port contract both ways: unnormalized vectors, and one vector too few.
    struct SloppyEmbedder {
        short: bool,
    }

    impl Embedder for SloppyEmbedder {
        fn name(&self) -> String {
            "sloppy".into()
        }
        fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            let n = if self.short {
                texts.len() - 1
            } else {
                texts.len()
            };
            let hashed = HashEmbedder.embed(&texts[..n])?;
            Ok(hashed
                .into_iter()
                .map(|v| v.iter().map(|x| x * 7.0).collect())
                .collect())
        }
    }

    #[test]
    fn the_index_holds_the_embedder_contract() {
        let f = Fixture::new();
        let mut unnormalized = f.open_with(Models {
            embedder: Some(Box::new(SloppyEmbedder { short: false })),
            reranker: None,
            contextualizer: None,
        });
        unnormalized.build().unwrap();
        let hits = unnormalized
            .search("moonraker port 7125", &opts(Mode::Dense, 1))
            .unwrap();
        assert_eq!(
            hits[0].reference,
            "systems/fabrication/qidi#Network Placement"
        );

        let g = Fixture::new();
        let mut short = g.open_with(Models {
            embedder: Some(Box::new(SloppyEmbedder { short: true })),
            reranker: None,
            contextualizer: None,
        });
        let err = short.build().unwrap_err();
        assert!(err.to_string().contains("returned"), "{err}");
    }

    /// Adds a word no document contains, counts calls, and fails on request.
    struct FakeContextualizer {
        name: &'static str,
        calls: std::sync::Arc<AtomicUsize>,
        fail_on: Option<&'static str>,
    }

    impl FakeContextualizer {
        fn new(name: &'static str) -> (Self, std::sync::Arc<AtomicUsize>) {
            let calls = std::sync::Arc::new(AtomicUsize::new(0));
            let fake = Self {
                name,
                calls: calls.clone(),
                fail_on: None,
            };
            (fake, calls)
        }
    }

    impl crate::ports::Contextualizer for FakeContextualizer {
        fn name(&self) -> String {
            self.name.into()
        }
        fn parallelism(&self) -> usize {
            3
        }
        fn describe(&self, document: &str, chunk: &str) -> Result<String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail_on.is_some_and(|word| chunk.contains(word)) {
                bail!("model unavailable");
            }
            let title = document
                .lines()
                .next()
                .unwrap_or_default()
                .trim_start_matches("# ");
            Ok(format!("  From {title}:\n  zebracrossing   context. "))
        }
    }

    fn with_contexts(fake: FakeContextualizer, embedder: bool) -> Models {
        Models {
            embedder: embedder.then(|| Box::new(HashEmbedder) as Box<dyn Embedder>),
            reranker: None,
            contextualizer: Some(Box::new(fake)),
        }
    }

    #[test]
    fn generated_context_is_searchable_and_returned() {
        let f = Fixture::new();
        let (fake, calls) = FakeContextualizer::new("ctx-a");
        let mut idx = f.open_with(with_contexts(fake, false));
        idx.build().unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 4);
        let hits = idx.search("zebracrossing", &opts(Mode::Bm25, 10)).unwrap();
        assert_eq!(hits.len(), 2, "four chunks in two documents, one hit each");
        let qidi = hits.iter().find(|h| h.path.contains("qidi")).unwrap();
        assert_eq!(qidi.context, "From Qidi Plus 4: zebracrossing context.");
    }

    #[test]
    fn contexts_are_cached_across_rebuilds_and_edits() {
        let f = Fixture::new();
        let (fake, calls) = FakeContextualizer::new("ctx-a");
        f.open_with(with_contexts(fake, false)).build().unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 4);

        // Adding an embedder forces a full rebuild; every context comes from the cache.
        let (fake, calls) = FakeContextualizer::new("ctx-a");
        let mut idx = f.open_with(with_contexts(fake, true));
        assert_eq!(idx.build().unwrap().files_changed, 2);
        assert_eq!(calls.load(Ordering::SeqCst), 0);

        f.write(
            "voice.md",
            &format!("{VOICE}\n## Barge-in\n\nInterruptions are supported.\n"),
        );
        idx.build().unwrap();
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "only the new section is described"
        );
    }

    #[test]
    fn changing_the_contextualizer_rebuilds() {
        let f = Fixture::new();
        f.open_with(with_contexts(FakeContextualizer::new("ctx-a").0, false))
            .build()
            .unwrap();
        let (fake, calls) = FakeContextualizer::new("ctx-b");
        let mut idx = f.open_with(with_contexts(fake, false));
        assert_eq!(idx.build().unwrap().files_changed, 2);
        assert_eq!(calls.load(Ordering::SeqCst), 4);
        let mut none = f.open(false);
        assert_eq!(none.build().unwrap().files_changed, 2);
        assert!(none
            .search("zebracrossing", &opts(Mode::Bm25, 5))
            .unwrap()
            .is_empty());
    }

    #[test]
    fn a_failed_description_keeps_the_index_and_finished_work() {
        let f = Fixture::new();
        // Build once so there is an index that a failed rebuild must not damage.
        f.open_with(with_contexts(FakeContextualizer::new("ctx-a").0, false))
            .build()
            .unwrap();

        // Only the new section needs a description, and that call fails.
        f.write(
            "bread.md",
            "# Bread\n\n## Sourdough\n\nFeed the starter daily.\n",
        );
        let (mut fake, calls) = FakeContextualizer::new("ctx-a");
        fake.fail_on = Some("Sourdough");
        let mut idx = f.open_with(with_contexts(fake, false));
        let err = idx.build().unwrap_err();
        assert!(format!("{err:#}").contains("model unavailable"), "{err:#}");
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "cached contexts are not requested again"
        );
        assert_eq!(
            idx.stats().unwrap().files,
            2,
            "the previous index is intact"
        );
        assert!(idx
            .search("sourdough", &opts(Mode::Bm25, 5))
            .unwrap()
            .is_empty());

        // Nothing finished is lost: the retry only describes the section that failed.
        let (fake, calls) = FakeContextualizer::new("ctx-a");
        let mut idx = f.open_with(with_contexts(fake, false));
        assert_eq!(idx.build().unwrap().files_changed, 1);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(!idx
            .search("sourdough", &opts(Mode::Bm25, 5))
            .unwrap()
            .is_empty());
    }

    #[test]
    fn readers_see_a_writers_rebuild_without_reopening() {
        let f = Fixture::new();
        let mut writer = f.open(true);
        let mut reader = f.open(true);
        writer.build().unwrap();
        assert!(reader
            .search("sourdough", &opts(Mode::Dense, 5))
            .unwrap()
            .iter()
            .all(|h| h.path != "bread.md"));

        f.write(
            "bread.md",
            "# Bread\n\n## Sourdough\n\nFeed the sourdough starter daily.\n",
        );
        writer.build().unwrap();
        let hits = reader
            .search("sourdough starter", &opts(Mode::Dense, 1))
            .unwrap();
        assert_eq!(hits[0].path, "bread.md");
    }

    // The default config indexes markdown through the new extractor dispatch exactly as before:
    // the standard fixture still yields its expected chunks, so a default index is unchanged.
    use crate::chunk::{chunk_document, markdown_document, Document};

    #[test]
    fn default_config_indexes_markdown_through_the_dispatch() {
        for (path, text, chunks) in [("qidi.md", PRINTER, 3), ("voice.md", VOICE, 1)] {
            let document = markdown_document(path, text);
            assert_eq!(
                chunk_document(path, &document, 1200).len(),
                chunks,
                "{path}"
            );
        }
        let f = Fixture::new();
        let mut idx = f.open(false);
        idx.build().unwrap();
        let files = idx.files().unwrap();
        let qidi = files
            .iter()
            .find(|x| x.path == "systems/fabrication/qidi.md")
            .unwrap();
        assert_eq!(qidi.chunks, 3);
        let voice = files.iter().find(|x| x.path == "voice.md").unwrap();
        assert_eq!(voice.chunks, 1);
    }

    /// A test-only extractor: indexes everything, except a file whose first line starts with
    /// `BOMB`, which fails (to prove an extractor error becomes a skip).
    fn fake_extract(_path: &str, bytes: &[u8]) -> Result<Document> {
        let text = String::from_utf8_lossy(bytes);
        if text.lines().next().unwrap_or_default().starts_with("BOMB") {
            return Err(anyhow::anyhow!("cannot extract"));
        }
        Ok(Document {
            title: "fake".into(),
            sections: vec![crate::chunk::Section {
                headings: vec!["fake".into()],
                body: text.into_owned(),
            }],
        })
    }

    #[test]
    fn formats_dispatch_rebuild_on_change_and_skip_on_error() {
        let f = Fixture::new(); // systems/fabrication/qidi.md, voice.md
        f.write("thing.fke", "a fake thing\n");
        f.write("bomb.fke", "BOMB should not index\n");
        let db = f.db.path().join("i.db");

        let md = || Format {
            id: "md",
            extensions: &["md"],
            max_bytes: crate::source::MAX_FILE_BYTES,
            report_oversize: false,
            extract: crate::extract::markdown,
        };
        let with_fake = vec![
            md(),
            Format {
                id: "fke",
                extensions: &["fke"],
                max_bytes: crate::source::MAX_FILE_BYTES,
                report_oversize: false,
                extract: fake_extract,
            },
        ];

        // Build 1: markdown plus the fake format.
        let mut idx = Index::open(
            &db,
            Source::new(f.src.path()).with_formats(with_fake.clone()),
            Models::default(),
        )
        .unwrap();
        let stats = idx.build().unwrap();
        let files = idx.files().unwrap();
        assert_no_duplicate_paths(&files);
        // Dispatch: the .fke file went to the fake extractor and is indexed...
        assert!(files
            .iter()
            .any(|x| x.path == "thing.fke" && x.status == FileState::Indexed));
        // ...and an extractor error is a skip, not a build failure.
        let bomb = files.iter().find(|x| x.path == "bomb.fke").unwrap();
        assert_eq!(bomb.status, FileState::Skipped);
        assert!(stats.files_skipped >= 1);

        // A format change forces a full rebuild that re-evaluates what is indexed: dropping the
        // fake format ignores both .fke files.
        let mut md_only = Index::open(
            &db,
            Source::new(f.src.path()).with_formats(vec![md()]),
            Models::default(),
        )
        .unwrap();
        let stats = md_only.build().unwrap();
        // The format change is a settings change, so the two markdown files are re-processed
        // even though their text is unchanged.
        assert_eq!(
            stats.files_changed, 2,
            "a format change re-processes the source: {stats:?}"
        );
        let files = md_only.files().unwrap();
        assert!(
            !files.iter().any(|x| x.path == "thing.fke"),
            "ignored after the format change: {files:?}"
        );
        assert_eq!(md_only.stats().unwrap().ignored.get("fke"), Some(&2));
    }

    /// A previously indexed file changes into content its extractor rejects: it drops out of
    /// the index and is listed once, as skipped, with its old text gone from search. Fixing the
    /// content indexes it again.
    #[test]
    fn a_previously_indexed_file_whose_extraction_fails_is_skipped_once() {
        let f = Fixture::new();
        f.write("thing.fke", "a quickfox hides in the reeds\n");
        let db = f.db.path().join("i.db");
        let with_fake = vec![
            md_format(),
            Format {
                id: "fke",
                extensions: &["fke"],
                max_bytes: crate::source::MAX_FILE_BYTES,
                report_oversize: false,
                extract: fake_extract,
            },
        ];
        let mut idx = Index::open(
            &db,
            Source::new(f.src.path()).with_formats(with_fake),
            Models::default(),
        )
        .unwrap();

        // Build 1: it indexes through the test extractor.
        idx.build().unwrap();
        let thing = idx
            .files()
            .unwrap()
            .into_iter()
            .find(|x| x.path == "thing.fke")
            .unwrap();
        assert_eq!(thing.status, FileState::Indexed);

        // Build 2: its content now fails the extractor.
        f.write("thing.fke", "BOMB should not index\n");
        let stats = idx.build().unwrap();
        assert_eq!(stats.files_skipped, 1);
        // It is listed exactly once, as skipped, and its old text is gone from search.
        let files = idx.files().unwrap();
        assert_no_duplicate_paths(&files);
        let things: Vec<&FileStatus> = files.iter().filter(|x| x.path == "thing.fke").collect();
        assert_eq!(things.len(), 1, "thing.fke listed once: {files:?}");
        assert_eq!(things[0].status, FileState::Skipped);
        assert!(things[0].reason.is_some());
        assert!(idx
            .search("quickfox", &opts(Mode::Bm25, 5))
            .unwrap()
            .is_empty());

        // Build 3: the content extracts again, so it is indexed once.
        f.write("thing.fke", "a quickfox hides in the reeds again\n");
        idx.build().unwrap();
        let thing = idx
            .files()
            .unwrap()
            .into_iter()
            .find(|x| x.path == "thing.fke")
            .unwrap();
        assert_eq!(thing.status, FileState::Indexed);
    }

    /// The format list is order-free: `md,epub` and `epub,md` carry the same signature, so
    /// switching between them is not a format change and triggers no rebuild.
    #[test]
    fn the_format_list_is_order_free() {
        let f = Fixture::new();
        let db = f.db.path().join("i.db");
        let a = Source::new(f.src.path()).with_formats(enabled_formats("md,epub").unwrap());
        let b = Source::new(f.src.path()).with_formats(enabled_formats("epub,md").unwrap());
        assert_eq!(a.formats_signature(), b.formats_signature());
        let mut idx = Index::open(&db, a, Models::default()).unwrap();
        idx.build().unwrap();
        drop(idx);
        let mut idx = Index::open(&db, b, Models::default()).unwrap();
        // The signature is unchanged, so nothing is re-processed: a full rebuild would give 2.
        let stats = idx.build().unwrap();
        assert_eq!(
            stats.files_changed, 0,
            "reordering the formats must not rebuild: {stats:?}"
        );
    }

    // EPUB (#153): enabling the format indexes books beside the markdown; the default formats
    // ignore them exactly as `main` ignores any uncovered extension; an over-limit book is
    // skipped with a reason (#150).
    fn md_format() -> Format {
        crate::extract::formats()
            .into_iter()
            .find(|f| f.id == "md")
            .unwrap()
    }

    fn epub_format() -> Format {
        crate::extract::formats()
            .into_iter()
            .find(|f| f.id == "epub")
            .unwrap()
    }

    #[test]
    fn an_epub_indexes_beside_markdown_and_cites_its_chapters() {
        let f = Fixture::new();
        crate::epub::fixtures::write_epub(
            f.src.path(),
            "Library/Some Book.epub",
            &crate::epub::fixtures::epub3_nav(),
        );
        let mut idx = Index::open(
            &f.db.path().join("i.db"),
            Source::new(f.src.path()).with_formats(vec![md_format(), epub_format()]),
            Models::default(),
        )
        .unwrap();
        let stats = idx.build().unwrap();
        // The two markdown fixtures and the book all index.
        assert_eq!(
            (stats.files_seen, stats.files_changed, stats.files_skipped),
            (3, 3, 0)
        );
        let book = idx
            .files()
            .unwrap()
            .into_iter()
            .find(|x| x.path == "Library/Some Book.epub")
            .unwrap();
        assert_eq!(book.status, FileState::Indexed);
        assert!(
            book.chunks >= 4,
            "one section per chapter heading: {book:?}"
        );

        let hits = idx
            .search("replication calibration cube", &opts(Mode::Bm25, 5))
            .unwrap();
        // The citation keeps the `.epub` extension and carries the chapter anchor.
        assert!(
            hits.iter()
                .any(|h| h.reference == "Library/Some Book.epub#Chapter 5 Replication"),
            "{:?}",
            hits.iter().map(|h| &h.reference).collect::<Vec<_>>()
        );
        // Markdown references still drop the `.md` suffix in the same index.
        let md_hit = idx.search("moonraker", &opts(Mode::Bm25, 1)).unwrap();
        assert!(md_hit[0].reference.starts_with("systems/fabrication/qidi#"));
    }

    #[test]
    fn an_over_limit_book_is_skipped_with_a_reason() {
        let f = Fixture::new();
        let path = f.src.path().join("Library/Huge Book.epub");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        // A 201 MiB sparse file: instant to create, and past the epub format's 200 MiB cap.
        let file = fs::File::create(&path).unwrap();
        file.set_len(201 * 1024 * 1024).unwrap();
        let mut idx = Index::open(
            &f.db.path().join("i.db"),
            Source::new(f.src.path()).with_formats(vec![md_format(), epub_format()]),
            Models::default(),
        )
        .unwrap();
        let stats = idx.build().unwrap();
        assert_eq!(stats.files_skipped, 1);
        let huge = idx
            .files()
            .unwrap()
            .into_iter()
            .find(|x| x.path == "Library/Huge Book.epub")
            .unwrap();
        assert_eq!(huge.status, FileState::Skipped);
        let reason = huge.reason.unwrap();
        assert!(reason.contains("over the 200 MB limit"), "{reason}");
        // The rest of the source still indexes.
        assert_eq!(stats.files_changed, 2);
    }

    /// An index over `md` plus `epub` with the made-up book beside the markdown fixtures.
    fn epub_index(f: &Fixture) -> Index {
        Index::open(
            &f.db.path().join("i.db"),
            Source::new(f.src.path()).with_formats(vec![md_format(), epub_format()]),
            Models::default(),
        )
        .unwrap()
    }

    // #154: reading a non-Markdown document returns its text, not the container's bytes.
    #[test]
    fn read_document_renders_an_epub_instead_of_returning_its_bytes() {
        let f = Fixture::new();
        crate::epub::fixtures::write_epub(
            f.src.path(),
            "Library/Some Book.epub",
            &crate::epub::fixtures::epub3_nav(),
        );
        let mut idx = epub_index(&f);
        idx.build().unwrap();

        // The path exactly as search cites it: extension kept, no `#heading`.
        let text = idx
            .read_document("Library/Some Book.epub")
            .unwrap()
            .expect("the book is indexed");
        assert!(text.starts_with("# Replication Basics"), "{text}");
        assert!(text.contains("## Chapter 5 Replication"), "{text}");
        assert!(text.contains("Print a calibration cube first."), "{text}");
        assert!(text.contains("### Belt tension"), "{text}");
        assert!(text.contains("## Chapter 1 Setup"), "{text}");
        assert!(
            text.contains("Plug in the press & level the bed."),
            "{text}"
        );
        // Spine order, not archive order.
        assert!(
            text.find("Chapter 5 Replication") < text.find("Chapter 1 Setup"),
            "{text}"
        );
        // No zip bytes: readable text all the way through.
        assert!(!text.contains("PK\u{3}\u{4}"), "{text}");
        assert!(!text.bytes().any(|b| b == 0), "{text:?}");
        assert!(std::str::from_utf8(text.as_bytes()).is_ok());

        // The extension-less form stays a markdown convenience: a cited epub needs its
        // extension, and so does any path that is not indexed.
        for other in [
            "Library/Some Book",
            "Library/Other Book.epub",
            "../outside",
            "../etc/passwd",
            "notes.txt",
        ] {
            assert!(idx.read_document(other).unwrap().is_none(), "{other}");
        }
        // Markdown through the same code path is still its raw source.
        assert!(idx
            .read_document("systems/fabrication/qidi")
            .unwrap()
            .unwrap()
            .starts_with("# Qidi Plus 4"));
    }

    #[test]
    fn read_document_of_an_epub_not_indexed_by_the_enabled_formats_is_none() {
        let f = Fixture::new();
        crate::epub::fixtures::write_epub(
            f.src.path(),
            "Library/Some Book.epub",
            &crate::epub::fixtures::epub3_nav(),
        );
        let mut idx = f.open(false); // markdown only: the book is ignored, not indexed
        idx.build().unwrap();
        assert!(idx
            .read_document("Library/Some Book.epub")
            .unwrap()
            .is_none());
    }

    #[test]
    fn expand_file_appends_the_rest_of_an_epub_to_its_top_hit() {
        let f = Fixture::new();
        crate::epub::fixtures::write_epub(
            f.src.path(),
            "Library/Some Book.epub",
            &crate::epub::fixtures::epub3_nav(),
        );
        let mut idx = epub_index(&f);
        idx.build().unwrap();

        let hits = idx
            .search(
                "calibration cube",
                &opts(Mode::Bm25, 3).with_expand_file(true),
            )
            .unwrap();
        let top = &hits[0];
        assert_eq!(top.path, "Library/Some Book.epub", "{top:?}");
        assert!(
            top.text.contains("Print a calibration cube first."),
            "{}",
            top.text
        );
        // The rest of the book follows, each part under its own citation.
        assert!(
            top.text
                .contains("[also in this file: Library/Some Book.epub#Chapter 1 Setup]"),
            "{}",
            top.text
        );
        assert!(top.text.contains("level the bed"), "{}", top.text);
        // The section that matched is not repeated among the appended ones.
        assert!(
            !top.text
                .contains(&format!("[also in this file: {}]", top.reference)),
            "{}",
            top.text
        );
    }

    #[test]
    fn the_default_formats_ignore_epub_files() {
        let f = Fixture::new();
        crate::epub::fixtures::write_epub(
            f.src.path(),
            "Library/Some Book.epub",
            &crate::epub::fixtures::epub3_nav(),
        );
        let mut idx = f.open(false); // the default: markdown only
        let stats = idx.build().unwrap();
        assert_eq!(stats.ignored.get("epub"), Some(&1));
        assert_eq!(stats.files_changed, 2);
        assert!(idx
            .files()
            .unwrap()
            .iter()
            .all(|x| !x.path.ends_with(".epub")));
    }
}
