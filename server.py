import asyncio
import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

import httpx
import lancedb
import pyarrow as pa
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

app = Server("rag-server")

# --- Config ---
OLLAMA_BASE = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
EMBED_DIM = 768
EMBED_BATCH_SIZE = 8

DATA_DIR = Path.home() / ".rag-mcp"
DB_DIR = DATA_DIR / "lancedb"
META_FILE = DATA_DIR / "file_meta.json"

CHUNK_SIZE = 600        # characters
CHUNK_OVERLAP = 90      # ~15%
CODE_CHUNK_SIZE = 1200  # larger chunks for code

CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".go", ".rs", ".c", ".cpp",
    ".h", ".hpp", ".cs", ".rb", ".php", ".swift", ".kt", ".scala", ".lua",
    ".r", ".m", ".sh", ".bash", ".zsh", ".ps1", ".sql"
}
TEXT_EXTENSIONS = {".txt", ".md", ".rst", ".org", ".csv", ".json", ".yaml", ".yml", ".toml", ".xml", ".html"}
PDF_EXTENSIONS = {".pdf"}


# --- Embedding ---
async def _embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts via Ollama /api/embed. Max 8 per call."""
    all_embeddings = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i:i + EMBED_BATCH_SIZE]
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(
                f"{OLLAMA_BASE}/api/embed",
                json={"model": EMBED_MODEL, "input": batch}
            )
            if resp.status_code != 200:
                raise RuntimeError(f"Ollama embed error {resp.status_code}: {resp.text[:200]}")
            all_embeddings.extend(resp.json()["embeddings"])
    return all_embeddings


async def _embed_query(text: str) -> list[float]:
    """Embed a single query with the search_query prefix."""
    result = await _embed_batch([f"search_query: {text}"])
    return result[0]


# --- File Metadata (hash tracking) ---
def _load_meta() -> dict:
    if META_FILE.exists():
        return json.loads(META_FILE.read_text())
    return {}


def _save_meta(meta: dict):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    META_FILE.write_text(json.dumps(meta, indent=2))


def _file_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


# --- Chunking ---
def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Recursive character text splitter."""
    separators = ["\n\n", "\n", ". ", " ", ""]
    return _recursive_split(text, separators, chunk_size, overlap)


def _recursive_split(text: str, separators: list[str], chunk_size: int, overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text.strip()] if text.strip() else []

    sep = separators[0] if separators else ""
    remaining_seps = separators[1:] if len(separators) > 1 else [""]

    if sep:
        parts = text.split(sep)
    else:
        # Last resort: character split
        chunks = []
        for i in range(0, len(text), chunk_size - overlap):
            chunk = text[i:i + chunk_size]
            if chunk.strip():
                chunks.append(chunk.strip())
        return chunks

    chunks = []
    current = ""
    for part in parts:
        candidate = current + sep + part if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current.strip():
                chunks.append(current.strip())
            if len(part) > chunk_size:
                chunks.extend(_recursive_split(part, remaining_seps, chunk_size, overlap))
                current = ""
            else:
                current = part

    if current.strip():
        chunks.append(current.strip())

    # Add overlap between chunks
    if overlap > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            prev_tail = chunks[i - 1][-overlap:]
            overlapped.append(prev_tail + " " + chunks[i])
        chunks = overlapped

    return chunks


# Code-aware patterns for splitting at function/class boundaries
_CODE_PATTERNS = {
    ".py": re.compile(r'^(?=(?:def |class |async def ))', re.MULTILINE),
    ".js": re.compile(r'^(?=(?:function |class |export (?:default )?(?:function |class )|const \w+ = (?:async )?\())', re.MULTILINE),
    ".ts": re.compile(r'^(?=(?:function |class |export (?:default )?(?:function |class )|const \w+ = (?:async )?\(|interface |type ))', re.MULTILINE),
    ".jsx": re.compile(r'^(?=(?:function |class |export (?:default )?(?:function |class )|const \w+ = (?:async )?\())', re.MULTILINE),
    ".tsx": re.compile(r'^(?=(?:function |class |export (?:default )?(?:function |class )|const \w+ = (?:async )?\(|interface |type ))', re.MULTILINE),
    ".java": re.compile(r'^(?=\s*(?:public |private |protected )?(?:static )?(?:class |interface |(?:\w+ )+\w+\s*\())', re.MULTILINE),
    ".go": re.compile(r'^(?=(?:func |type ))', re.MULTILINE),
    ".rs": re.compile(r'^(?=(?:fn |pub fn |impl |struct |enum |trait ))', re.MULTILINE),
    ".rb": re.compile(r'^(?=(?:def |class |module ))', re.MULTILINE),
}


def _chunk_code(text: str, ext: str) -> list[str]:
    """Split code at function/class boundaries, fall back to text chunking."""
    pattern = _CODE_PATTERNS.get(ext)
    if not pattern:
        return _chunk_text(text, CODE_CHUNK_SIZE, CHUNK_OVERLAP)

    splits = pattern.split(text)
    splits = [s for s in splits if s.strip()]

    if len(splits) <= 1:
        return _chunk_text(text, CODE_CHUNK_SIZE, CHUNK_OVERLAP)

    chunks = []
    for split in splits:
        if len(split) > CODE_CHUNK_SIZE:
            chunks.extend(_chunk_text(split, CODE_CHUNK_SIZE, CHUNK_OVERLAP))
        elif split.strip():
            chunks.append(split.strip())

    return chunks


def _chunk_markdown(text: str) -> list[str]:
    """Split markdown by headers first, then by paragraphs."""
    sections = re.split(r'^(#{1,6} .+)$', text, flags=re.MULTILINE)

    chunks = []
    current = ""
    for section in sections:
        candidate = current + "\n" + section if current else section
        if len(candidate) <= CHUNK_SIZE:
            current = candidate
        else:
            if current.strip():
                chunks.extend(_chunk_text(current, CHUNK_SIZE, CHUNK_OVERLAP))
            current = section

    if current.strip():
        chunks.extend(_chunk_text(current, CHUNK_SIZE, CHUNK_OVERLAP))

    return chunks


def _extract_pdf(path: str) -> str:
    """Extract text from a PDF file."""
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(path)
        text = ""
        for page in doc:
            text += page.get_text() + "\n\n"
        doc.close()
        return text
    except ImportError:
        raise RuntimeError("PyMuPDF not installed. Run: pip install pymupdf")


def _detect_function_name(chunk: str, ext: str) -> str:
    """Try to extract a function/class name from a code chunk."""
    patterns = [
        r'(?:def|async def)\s+(\w+)',
        r'class\s+(\w+)',
        r'function\s+(\w+)',
        r'(?:const|let|var)\s+(\w+)\s*=',
        r'fn\s+(\w+)',
        r'func\s+(\w+)',
    ]
    for pat in patterns:
        m = re.search(pat, chunk)
        if m:
            return m.group(1)
    return ""


# --- BM25 ---
def _tokenize(text: str) -> list[str]:
    """Simple tokenizer: lowercase, split on non-alphanumeric."""
    return re.findall(r'\w+', text.lower())


class BM25:
    """Minimal BM25 implementation for hybrid search."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus = []
        self.doc_freqs = Counter()
        self.doc_lens = []
        self.avgdl = 0
        self.n = 0

    def index(self, documents: list[str]):
        self.corpus = [_tokenize(doc) for doc in documents]
        self.n = len(self.corpus)
        self.doc_lens = [len(doc) for doc in self.corpus]
        self.avgdl = sum(self.doc_lens) / self.n if self.n > 0 else 1

        self.doc_freqs = Counter()
        for doc in self.corpus:
            unique_terms = set(doc)
            for term in unique_terms:
                self.doc_freqs[term] += 1

    def search(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        query_tokens = _tokenize(query)
        scores = []

        for idx, doc in enumerate(self.corpus):
            score = 0.0
            tf_counter = Counter(doc)
            dl = self.doc_lens[idx]

            for term in query_tokens:
                if term not in tf_counter:
                    continue
                tf = tf_counter[term]
                df = self.doc_freqs.get(term, 0)
                idf = math.log((self.n - df + 0.5) / (df + 0.5) + 1.0)
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                score += idf * numerator / denominator

            if score > 0:
                scores.append((idx, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


# --- Hybrid Search with RRF ---
def _reciprocal_rank_fusion(
    vector_results: list[tuple[int, float]],
    bm25_results: list[tuple[int, float]],
    k: int = 60
) -> list[tuple[int, float]]:
    """Merge vector and BM25 results using Reciprocal Rank Fusion."""
    scores = {}

    for rank, (idx, _) in enumerate(vector_results):
        scores[idx] = scores.get(idx, 0) + 1.0 / (k + rank + 1)

    for rank, (idx, _) in enumerate(bm25_results):
        scores[idx] = scores.get(idx, 0) + 1.0 / (k + rank + 1)

    merged = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return merged


# --- Database ---
def _get_db():
    DB_DIR.mkdir(parents=True, exist_ok=True)
    return lancedb.connect(str(DB_DIR))


def _get_table(db):
    try:
        return db.open_table("chunks")
    except Exception:
        return None


def _create_table(db, data: list[dict]):
    schema = pa.schema([
        pa.field("text", pa.string()),
        pa.field("vector", pa.list_(pa.float32(), EMBED_DIM)),
        pa.field("file_path", pa.string()),
        pa.field("file_name", pa.string()),
        pa.field("chunk_index", pa.int32()),
        pa.field("chunk_type", pa.string()),       # "code", "text", "markdown", "pdf"
        pa.field("language", pa.string()),          # file extension
        pa.field("symbol_name", pa.string()),       # function/class name if detected
        pa.field("line_start", pa.int32()),
    ])
    return db.create_table("chunks", data=data, schema=schema, mode="overwrite")


# --- Index a single file ---
async def _index_file(path: str) -> dict:
    """Index a single file: read, chunk, embed, return chunk dicts."""
    p = Path(path)
    ext = p.suffix.lower()

    if ext in PDF_EXTENSIONS:
        text = _extract_pdf(path)
        chunk_type = "pdf"
    elif ext in CODE_EXTENSIONS:
        text = p.read_text(encoding="utf-8", errors="replace")
        chunk_type = "code"
    elif ext in TEXT_EXTENSIONS or ext == "":
        text = p.read_text(encoding="utf-8", errors="replace")
        chunk_type = "markdown" if ext == ".md" else "text"
    else:
        text = p.read_text(encoding="utf-8", errors="replace")
        chunk_type = "text"

    if not text.strip():
        return {"file": path, "chunks": 0, "skipped": "empty file"}

    # Chunk
    if chunk_type == "code":
        chunks = _chunk_code(text, ext)
    elif chunk_type == "markdown":
        chunks = _chunk_markdown(text)
    else:
        chunks = _chunk_text(text)

    if not chunks:
        return {"file": path, "chunks": 0, "skipped": "no chunks produced"}

    # Add document prefix for embedding
    prefixed = [f"search_document: {c}" for c in chunks]

    # Embed
    embeddings = await _embed_batch(prefixed)

    # Estimate line starts
    lines = text.split("\n")
    line_map = []
    char_pos = 0
    for i, line in enumerate(lines):
        line_map.append((char_pos, i + 1))
        char_pos += len(line) + 1

    def _find_line(chunk_text):
        pos = text.find(chunk_text[:50])
        if pos == -1:
            return 0
        for cp, ln in reversed(line_map):
            if cp <= pos:
                return ln
        return 0

    # Build records
    records = []
    for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        records.append({
            "text": chunk,
            "vector": emb,
            "file_path": str(p.resolve()),
            "file_name": p.name,
            "chunk_index": i,
            "chunk_type": chunk_type,
            "language": ext,
            "symbol_name": _detect_function_name(chunk, ext) if chunk_type == "code" else "",
            "line_start": _find_line(chunk),
        })

    return {"file": str(p.resolve()), "chunks": len(records), "records": records}


# --- MCP Tools ---
@app.list_tools()
async def list_tools():
    return [
        Tool(
            name="rag_index",
            description=(
                "Index files or folders for RAG search. Reads files, chunks them intelligently "
                "(code-aware splitting for source files, section-based for markdown, page-based for PDFs), "
                "embeds with nomic-embed-text, and stores in a local vector database.\n\n"
                "Supports: Python, JS/TS, Java, Go, Rust, Ruby, C/C++, and more code files. "
                "Also: .txt, .md, .json, .yaml, .csv, .pdf\n\n"
                "Skips files that haven't changed since last indexing (tracks file hashes).\n"
                "Use this to index codebases, research papers, documentation, or any text files."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File or directory path to index. Directories are indexed recursively."
                    },
                    "glob_pattern": {
                        "type": "string",
                        "description": "Optional glob filter for directories (e.g. '*.py', '*.md'). Default: all supported files.",
                        "default": ""
                    }
                },
                "required": ["path"]
            }
        ),
        Tool(
            name="rag_search",
            description=(
                "Search indexed documents using hybrid search (vector similarity + keyword matching). "
                "Returns the most relevant chunks with file paths, line numbers, and similarity scores.\n\n"
                "Uses Reciprocal Rank Fusion to combine semantic search with BM25 keyword matching — "
                "catches both meaning-similar AND exact-match results.\n\n"
                "Use this to find relevant code, documentation, or research paper sections."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural language search query"
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results to return (default: 5, max: 20)",
                        "default": 5
                    },
                    "filter_path": {
                        "type": "string",
                        "description": "Optional: only search within files matching this substring (e.g. 'src/' or '.py')",
                        "default": ""
                    }
                },
                "required": ["query"]
            }
        ),
        Tool(
            name="rag_list",
            description="List all indexed files with chunk counts and file types.",
            inputSchema={
                "type": "object",
                "properties": {}
            }
        ),
        Tool(
            name="rag_delete",
            description="Remove a file or all files matching a path pattern from the index.",
            inputSchema={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path or substring to match. Use '*' to delete everything."
                    }
                },
                "required": ["path"]
            }
        ),
        Tool(
            name="rag_status",
            description="Show RAG index health: total chunks, files indexed, database size, Ollama connection status.",
            inputSchema={
                "type": "object",
                "properties": {}
            }
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict):

    if name == "rag_status":
        try:
            # Check Ollama
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{OLLAMA_BASE}/api/tags")
                models = [m["name"] for m in resp.json()["models"]]
                ollama_ok = EMBED_MODEL in models or any(EMBED_MODEL in m for m in models)
            ollama_status = f"Connected. {EMBED_MODEL} {'available' if ollama_ok else 'NOT FOUND — run: ollama pull ' + EMBED_MODEL}"
        except Exception as e:
            ollama_status = f"DISCONNECTED: {e}"

        # Check DB
        db = _get_db()
        table = _get_table(db)
        if table is None:
            return [TextContent(type="text", text=f"RAG Index: Empty (no documents indexed yet)\nOllama: {ollama_status}")]

        df = table.to_pandas()
        total_chunks = len(df)
        unique_files = df["file_path"].nunique()
        db_size_mb = sum(
            f.stat().st_size for f in DB_DIR.rglob("*") if f.is_file()
        ) / (1024 * 1024)

        meta = _load_meta()

        return [TextContent(type="text", text=(
            f"RAG Index Status:\n"
            f"  Chunks: {total_chunks}\n"
            f"  Files indexed: {unique_files}\n"
            f"  Files tracked: {len(meta)}\n"
            f"  Database size: {db_size_mb:.1f} MB\n"
            f"  Storage: {DB_DIR}\n"
            f"  Embed model: {EMBED_MODEL} ({EMBED_DIM}d)\n"
            f"  Ollama: {ollama_status}"
        ))]

    elif name == "rag_index":
        path = arguments["path"]
        glob_pattern = arguments.get("glob_pattern", "")

        p = Path(path)
        if not p.exists():
            return [TextContent(type="text", text=f"Path not found: {path}")]

        # Collect files
        all_supported = CODE_EXTENSIONS | TEXT_EXTENSIONS | PDF_EXTENSIONS
        if p.is_file():
            files = [p]
        else:
            if glob_pattern:
                files = list(p.rglob(glob_pattern))
            else:
                files = [f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in all_supported]
            # Skip hidden dirs, node_modules, venv, .git
            skip_dirs = {".git", "node_modules", "__pycache__", "venv", ".venv", ".next", "dist", "build"}
            files = [f for f in files if not any(d in f.parts for d in skip_dirs)]

        if not files:
            return [TextContent(type="text", text=f"No supported files found in {path}")]

        # Check hashes — skip unchanged files
        meta = _load_meta()
        to_index = []
        skipped = 0
        for f in files:
            fpath = str(f.resolve())
            current_hash = _file_hash(fpath)
            if meta.get(fpath, {}).get("hash") == current_hash:
                skipped += 1
                continue
            to_index.append(f)
            meta[fpath] = {"hash": current_hash}

        if not to_index and skipped > 0:
            return [TextContent(type="text", text=f"All {skipped} files unchanged since last index. Nothing to do.")]

        # Index files
        all_records = []
        results = []
        errors = []
        for f in to_index:
            try:
                result = await _index_file(str(f))
                if "records" in result:
                    all_records.extend(result["records"])
                results.append(f"{f.name}: {result['chunks']} chunks")
            except Exception as e:
                errors.append(f"{f.name}: {str(e)[:100]}")

        if not all_records:
            return [TextContent(type="text", text=f"No chunks produced.\nErrors: {errors}" if errors else "No chunks produced from any files.")]

        # Store in LanceDB
        db = _get_db()
        table = _get_table(db)

        if table is not None:
            # Delete old chunks from files being re-indexed
            reindexed_paths = {str(f.resolve()) for f in to_index}
            existing = table.to_pandas()
            keep_mask = ~existing["file_path"].isin(reindexed_paths)
            if keep_mask.any():
                keep_records = existing[keep_mask].to_dict("records")
                # Convert numpy arrays back to lists for LanceDB
                for r in keep_records:
                    if hasattr(r["vector"], "tolist"):
                        r["vector"] = r["vector"].tolist()
                all_records = keep_records + all_records

            _create_table(db, all_records)
        else:
            _create_table(db, all_records)

        _save_meta(meta)

        summary = f"Indexed {len(to_index)} files ({len(all_records)} total chunks in DB)"
        if skipped:
            summary += f"\nSkipped {skipped} unchanged files"
        if errors:
            summary += f"\nErrors ({len(errors)}):\n" + "\n".join(errors[:5])
        summary += "\n\nFiles indexed:\n" + "\n".join(results[:20])

        return [TextContent(type="text", text=summary)]

    elif name == "rag_search":
        query = arguments["query"]
        top_k = min(arguments.get("top_k", 5), 20)
        filter_path = arguments.get("filter_path", "")

        db = _get_db()
        table = _get_table(db)
        if table is None:
            return [TextContent(type="text", text="No documents indexed yet. Use rag_index first.")]

        df = table.to_pandas()

        if filter_path:
            mask = df["file_path"].str.contains(filter_path, case=False)
            if not mask.any():
                return [TextContent(type="text", text=f"No indexed files match filter: {filter_path}")]
            filtered_indices = df[mask].index.tolist()
        else:
            filtered_indices = list(range(len(df)))

        if not filtered_indices:
            return [TextContent(type="text", text="No chunks to search.")]

        # Vector search
        query_embedding = await _embed_query(query)
        search_results = (
            table.search(query_embedding)
            .limit(min(top_k * 4, 50))
            .to_list()
        )

        # Map vector results to indices in df
        vector_hits = []
        for r in search_results:
            matches = df[df["text"] == r["text"]]
            if not matches.empty:
                idx = matches.index[0]
                if idx in filtered_indices:
                    vector_hits.append((idx, r.get("_distance", 0)))

        # BM25 search
        corpus_texts = df.loc[filtered_indices, "text"].tolist()
        bm25 = BM25()
        bm25.index(corpus_texts)
        bm25_raw = bm25.search(query, top_k=top_k * 4)
        bm25_hits = [(filtered_indices[local_idx], score) for local_idx, score in bm25_raw]

        # Hybrid merge with RRF
        merged = _reciprocal_rank_fusion(vector_hits, bm25_hits)
        top_indices = [idx for idx, _ in merged[:top_k]]

        # Format results
        results = []
        for rank, idx in enumerate(top_indices):
            row = df.iloc[idx]
            result = {
                "rank": rank + 1,
                "file": row["file_path"],
                "line": int(row["line_start"]) if row["line_start"] else None,
                "type": row["chunk_type"],
                "symbol": row["symbol_name"] if row["symbol_name"] else None,
                "text": row["text"][:500],
            }
            results.append(result)

        if not results:
            return [TextContent(type="text", text=f"No results found for: {query}")]

        # Format as readable text
        output = f"Found {len(results)} results for: \"{query}\"\n\n"
        for r in results:
            loc = f"{r['file']}:{r['line']}" if r['line'] else r['file']
            symbol = f" ({r['symbol']})" if r.get('symbol') else ""
            output += f"--- [{r['rank']}] {loc}{symbol} [{r['type']}] ---\n{r['text']}\n\n"

        return [TextContent(type="text", text=output)]

    elif name == "rag_list":
        db = _get_db()
        table = _get_table(db)
        if table is None:
            return [TextContent(type="text", text="No documents indexed yet.")]

        df = table.to_pandas()
        grouped = df.groupby("file_path").agg(
            chunks=("chunk_index", "count"),
            type=("chunk_type", "first"),
            language=("language", "first"),
        ).reset_index()

        lines = [f"Indexed {len(grouped)} files ({len(df)} total chunks):\n"]
        for _, row in grouped.iterrows():
            lines.append(f"  {row['file_path']} — {row['chunks']} chunks [{row['type']}/{row['language']}]")

        return [TextContent(type="text", text="\n".join(lines))]

    elif name == "rag_delete":
        path = arguments["path"]

        if path == "*":
            # Delete everything
            db = _get_db()
            try:
                db.drop_table("chunks")
            except Exception:
                pass
            _save_meta({})
            return [TextContent(type="text", text="Deleted all indexed documents.")]

        db = _get_db()
        table = _get_table(db)
        if table is None:
            return [TextContent(type="text", text="No documents indexed.")]

        df = table.to_pandas()
        match_mask = df["file_path"].str.contains(path, case=False)
        matched_files = df[match_mask]["file_path"].unique().tolist()

        if not matched_files:
            return [TextContent(type="text", text=f"No indexed files match: {path}")]

        keep = df[~match_mask]
        if len(keep) == 0:
            db.drop_table("chunks")
        else:
            keep_records = keep.to_dict("records")
            for r in keep_records:
                if hasattr(r["vector"], "tolist"):
                    r["vector"] = r["vector"].tolist()
            _create_table(db, keep_records)

        # Update meta
        meta = _load_meta()
        for fp in matched_files:
            meta.pop(fp, None)
        _save_meta(meta)

        return [TextContent(type="text", text=f"Deleted {len(matched_files)} files ({match_mask.sum()} chunks):\n" + "\n".join(matched_files[:20]))]


async def main():
    # Ensure data dir exists
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    async with stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream, write_stream,
            app.create_initialization_options()
        )


if __name__ == "__main__":
    asyncio.run(main())
