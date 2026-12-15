//! SQLite persistence for the index. Private to the crate: `Index` is the only caller.

use crate::chunk::Chunk;
use anyhow::Result;
use rusqlite::{params, Connection, OptionalExtension, Transaction};
use std::collections::HashMap;
use std::path::Path;
use std::time::Duration;

/// Bump when the schema changes. An index at another version is dropped and rebuilt; it is
/// derived data, so nothing is lost but time.
const SCHEMA_VERSION: i64 = 2;

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, sha TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks(
  id INTEGER PRIMARY KEY,
  path TEXT NOT NULL,
  title TEXT NOT NULL,
  heading TEXT NOT NULL,
  anchor TEXT NOT NULL,
  ord INTEGER NOT NULL,
  body TEXT NOT NULL,
  context TEXT NOT NULL DEFAULT '',
  vec BLOB
);
CREATE INDEX IF NOT EXISTS chunks_path ON chunks(path);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(location, context, body, tokenize='porter unicode61');
CREATE TABLE IF NOT EXISTS contexts(key TEXT PRIMARY KEY, context TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS skipped(path TEXT PRIMARY KEY, reason TEXT NOT NULL);
";

const DROP_ALL: &str = "
DROP TABLE IF EXISTS meta;
DROP TABLE IF EXISTS files;
DROP TABLE IF EXISTS chunks;
DROP TABLE IF EXISTS chunks_fts;
DROP TABLE IF EXISTS contexts;
DROP TABLE IF EXISTS skipped;
";

/// A stored chunk as search needs it.
pub(crate) struct StoredChunk {
    pub path: String,
    pub title: String,
    pub heading: String,
    pub anchor: String,
    pub body: String,
    pub context: String,
}

/// Open the database in WAL mode so one writer and many readers don't block each other.
pub(crate) fn open(db: &Path) -> Result<Connection> {
    let conn = Connection::open(db)?;
    conn.busy_timeout(Duration::from_secs(10))?;
    conn.pragma_update(None, "journal_mode", "WAL")?;
    let version: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
    if version != SCHEMA_VERSION {
        conn.execute_batch(DROP_ALL)?;
        conn.pragma_update(None, "user_version", SCHEMA_VERSION)?;
    }
    conn.execute_batch(SCHEMA)?;
    Ok(conn)
}

pub(crate) fn meta(conn: &Connection, key: &str) -> Result<Option<String>> {
    Ok(conn
        .query_row("SELECT value FROM meta WHERE key=?1", [key], |r| r.get(0))
        .optional()?)
}

pub(crate) fn set_meta(tx: &Transaction, key: &str, value: &str) -> Result<()> {
    tx.execute(
        "INSERT OR REPLACE INTO meta(key, value) VALUES (?1, ?2)",
        params![key, value],
    )?;
    Ok(())
}

pub(crate) fn clear(tx: &Transaction) -> Result<()> {
    tx.execute_batch(
        "DELETE FROM chunks; DELETE FROM chunks_fts; DELETE FROM files; DELETE FROM skipped;",
    )?;
    Ok(())
}

pub(crate) fn file_hashes(conn: &Connection) -> Result<HashMap<String, String>> {
    let mut stmt = conn.prepare("SELECT path, sha FROM files")?;
    let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

pub(crate) fn is_indexed(conn: &Connection, path: &str) -> Result<bool> {
    Ok(conn
        .query_row("SELECT 1 FROM files WHERE path=?1", [path], |_| Ok(()))
        .optional()?
        .is_some())
}

pub(crate) fn delete_file(tx: &Transaction, path: &str) -> Result<()> {
    tx.execute(
        "DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE path=?1)",
        [path],
    )?;
    tx.execute("DELETE FROM chunks WHERE path=?1", [path])?;
    tx.execute("DELETE FROM files WHERE path=?1", [path])?;
    Ok(())
}

/// Replace a file's chunks. `vectors`, when present, holds one vector per chunk.
pub(crate) fn write_file(
    tx: &Transaction,
    path: &str,
    sha: &str,
    chunks: &[Chunk],
    vectors: Option<&[Vec<f32>]>,
) -> Result<()> {
    delete_file(tx, path)?;
    for (i, c) in chunks.iter().enumerate() {
        let blob = vectors.map(|v| to_blob(&v[i]));
        tx.execute(
            "INSERT INTO chunks(path, title, heading, anchor, ord, body, context, vec) VALUES (?1,?2,?3,?4,?5,?6,?7,?8)",
            params![c.path, c.title, c.heading, c.anchor, c.ord as i64, c.body, c.context, blob],
        )?;
        let id = tx.last_insert_rowid();
        tx.execute(
            "INSERT INTO chunks_fts(rowid, location, context, body) VALUES (?1, ?2, ?3, ?4)",
            params![
                id,
                format!("{} {} {}", c.title, c.heading, c.path),
                c.context,
                c.body
            ],
        )?;
    }
    tx.execute(
        "INSERT INTO files(path, sha) VALUES (?1, ?2)",
        params![path, sha],
    )?;
    Ok(())
}

/// Chunk ids best-first by BM25, weighting the title/heading/path column 3x the body and the
/// generated context 2x. An empty context column adds nothing, so scores without a
/// contextualizer are unchanged. `prefix` restricts the match to chunks whose path starts with
/// it, in the WHERE ahead of the LIMIT: a scoped search ranks the scope's own chunks among
/// themselves, so chunks outside the global top `limit` still come back (#176). The substr()
/// test is the same plain string prefix the file listing matches with starts_with.
pub(crate) fn keyword_ids(
    conn: &Connection,
    fts_query: &str,
    limit: usize,
    prefix: Option<&str>,
) -> Result<Vec<i64>> {
    if fts_query.is_empty() {
        return Ok(Vec::new());
    }
    match prefix {
        Some(prefix) => {
            let mut stmt = conn.prepare(
                "SELECT chunks_fts.rowid FROM chunks_fts \
                 JOIN chunks ON chunks.id = chunks_fts.rowid \
                 WHERE chunks_fts MATCH ?1 AND substr(chunks.path, 1, length(?2)) = ?2 \
                 ORDER BY bm25(chunks_fts, 3.0, 2.0, 1.0) LIMIT ?3",
            )?;
            let rows = stmt.query_map(params![fts_query, prefix, limit as i64], |r| r.get(0))?;
            Ok(rows.collect::<rusqlite::Result<Vec<i64>>>()?)
        }
        None => {
            let mut stmt = conn.prepare(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ?1 \
                 ORDER BY bm25(chunks_fts, 3.0, 2.0, 1.0) LIMIT ?2",
            )?;
            let rows = stmt.query_map(params![fts_query, limit as i64], |r| r.get(0))?;
            Ok(rows.collect::<rusqlite::Result<Vec<i64>>>()?)
        }
    }
}

/// The embedded chunks in id order: their ids, paths, and vectors.
type ChunkVectors = (Vec<i64>, Vec<String>, Vec<Vec<f32>>);

pub(crate) fn vectors(conn: &Connection) -> Result<ChunkVectors> {
    let mut stmt =
        conn.prepare("SELECT id, path, vec FROM chunks WHERE vec IS NOT NULL ORDER BY id")?;
    let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
    let (mut ids, mut paths, mut vecs) = (Vec::new(), Vec::new(), Vec::new());
    for row in rows {
        let (id, path, blob): (i64, String, Vec<u8>) = row?;
        ids.push(id);
        paths.push(path);
        vecs.push(from_blob(&blob));
    }
    Ok((ids, paths, vecs))
}

pub(crate) fn chunk(conn: &Connection, id: i64) -> Result<StoredChunk> {
    Ok(conn.query_row(
        "SELECT path, title, heading, anchor, body, context FROM chunks WHERE id=?1",
        [id],
        |r| {
            Ok(StoredChunk {
                path: r.get(0)?,
                title: r.get(1)?,
                heading: r.get(2)?,
                anchor: r.get(3)?,
                body: r.get(4)?,
                context: r.get(5)?,
            })
        },
    )?)
}

/// Number of chunks in `path` and their total body length in characters, computed in SQLite so
/// a large file's text is never loaded just to learn it is too large.
pub(crate) fn file_size(conn: &Connection, path: &str) -> Result<(usize, usize)> {
    let (n, chars): (i64, i64) = conn.query_row(
        "SELECT COUNT(*), COALESCE(SUM(LENGTH(body)), 0) FROM chunks WHERE path=?1",
        [path],
        |r| Ok((r.get(0)?, r.get(1)?)),
    )?;
    Ok((n as usize, chars as usize))
}

/// Every chunk of `path` in document order, as (id, anchor, body).
pub(crate) fn file_chunks(conn: &Connection, path: &str) -> Result<Vec<(i64, String, String)>> {
    let mut stmt =
        conn.prepare("SELECT id, anchor, body FROM chunks WHERE path=?1 ORDER BY ord")?;
    let rows = stmt.query_map([path], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
    Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
}

/// Changes whenever another connection commits; stable across this connection's own writes.
pub(crate) fn data_version(conn: &Connection) -> Result<i64> {
    Ok(conn.query_row("PRAGMA data_version", [], |r| r.get(0))?)
}

pub(crate) fn cached_context(conn: &Connection, key: &str) -> Result<Option<String>> {
    Ok(conn
        .query_row("SELECT context FROM contexts WHERE key=?1", [key], |r| {
            r.get(0)
        })
        .optional()?)
}

/// Saved outside the build transaction on purpose: an interrupted build keeps its contexts.
pub(crate) fn cache_context(conn: &Connection, key: &str, context: &str) -> Result<()> {
    conn.execute(
        "INSERT OR REPLACE INTO contexts(key, context) VALUES (?1, ?2)",
        params![key, context],
    )?;
    Ok(())
}

/// Files, chunks and skipped files; `IndexStats` reports all three.
pub(crate) fn counts(conn: &Connection) -> Result<(i64, i64, i64)> {
    Ok((
        conn.query_row("SELECT count(*) FROM files", [], |r| r.get(0))?,
        conn.query_row("SELECT count(*) FROM chunks", [], |r| r.get(0))?,
        conn.query_row("SELECT count(*) FROM skipped", [], |r| r.get(0))?,
    ))
}

/// Rewrite the skipped list from this build: files present in the source that did not index,
/// each with the reason it was skipped. A file that now indexes, or that is gone, drops out.
pub(crate) fn replace_skipped(tx: &Transaction, skipped: &[(String, String)]) -> Result<()> {
    tx.execute("DELETE FROM skipped", [])?;
    let mut stmt = tx.prepare("INSERT INTO skipped(path, reason) VALUES (?1, ?2)")?;
    for (path, reason) in skipped {
        stmt.execute(params![path, reason])?;
    }
    Ok(())
}

/// One file's row as `file_statuses` reads it: `(path, indexed, chunks, chars, reason)`.
type FileStatusRow = (String, bool, i64, i64, Option<String>);

/// Per-file status sorted by path: indexed files carry their chunk count and total body
/// characters, skipped files carry their reason.
pub(crate) fn file_statuses(conn: &Connection) -> Result<Vec<FileStatusRow>> {
    let mut stmt = conn.prepare(
        "SELECT path, 1, (SELECT count(*) FROM chunks c WHERE c.path = f.path), \
                (SELECT COALESCE(SUM(LENGTH(c.body)), 0) FROM chunks c WHERE c.path = f.path), \
                NULL FROM files f \
         UNION ALL \
         SELECT path, 0, 0, 0, reason FROM skipped \
         ORDER BY 1",
    )?;
    let rows = stmt.query_map([], |r| {
        Ok((
            r.get(0)?,
            r.get::<_, i64>(1)? == 1,
            r.get(2)?,
            r.get(3)?,
            r.get(4)?,
        ))
    })?;
    Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
}

fn to_blob(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn from_blob(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
