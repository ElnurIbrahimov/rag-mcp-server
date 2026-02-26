# RAG MCP Server — Local Knowledge Base for Claude Code

An MCP server that gives Claude Code a persistent, searchable knowledge base. Index your codebases, research papers, documentation — then search them instantly with hybrid vector + keyword matching.

**Fully local. Zero API costs. Uses Ollama's nomic-embed-text for embeddings and LanceDB for storage.**

## How It Works

```
You: "What does the BroadMind attention mechanism do?"
          |
          v
Claude Code ---> [rag_search] ---> Hybrid Search
                                      |
                      +---------------+---------------+
                      |                               |
                Vector Search                    BM25 Keywords
            (semantic similarity)             (exact term matching)
                      |                               |
                      +----------- RRF Merge ---------+
                                      |
                                  Top-K chunks
                                      |
                                      v
                        Claude reads the chunks,
                        gives an informed answer
```

Index once, search forever. Claude automatically uses `rag_search` when it needs information from your indexed files.

## Features

- **Hybrid search** — Vector similarity + BM25 keyword matching merged with Reciprocal Rank Fusion. Catches both semantic matches AND exact identifiers (function names, variable names, specific terms).
- **Code-aware chunking** — Splits code at function/class boundaries (not mid-line). Supports Python, JS/TS, Java, Go, Rust, Ruby, C/C++, and more.
- **Smart text chunking** — Markdown splits by headers, general text by paragraphs, with 15% overlap.
- **PDF support** — Extracts text from PDFs via PyMuPDF.
- **Incremental indexing** — Tracks file hashes. Re-indexing skips unchanged files.
- **Metadata** — Stores file path, language, function/class names, line numbers alongside every chunk.
- **Zero config storage** — LanceDB stores everything as local files in `~/.rag-mcp/`. No database server needed.

## Tools

| Tool | What It Does |
|------|-------------|
| **`rag_index`** | Index a file or folder (recursively). Chunks, embeds, stores. |
| **`rag_search`** | Hybrid search across all indexed documents. Returns top-k relevant chunks. |
| **`rag_list`** | List all indexed files with chunk counts. |
| **`rag_delete`** | Remove files from the index. Use `*` to clear everything. |
| **`rag_status`** | Health check — chunk count, DB size, Ollama connection status. |

## Setup

### Prerequisites

- [Ollama](https://ollama.com/download) installed and running (`ollama serve`)
- [Claude Code](https://docs.anthropic.com/en/docs/claude-code) CLI installed
- Python 3.10+
- `nomic-embed-text` model pulled:
  ```bash
  ollama pull nomic-embed-text
  ```

### 1. Clone this repo

```bash
git clone https://github.com/ElnurIbrahimov/rag-mcp-server.git
cd rag-mcp-server
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Register with Claude Code

```bash
claude mcp add rag-server -- python /full/path/to/rag-mcp-server/server.py
```

On Windows:
```bash
claude mcp add rag-server -- python C:/Users/yourname/rag-mcp-server/server.py
```

### 4. Restart Claude Code

The RAG tools will be available in your next session.

## Usage Examples

### Index a codebase
```
"Index my project at C:/Users/me/Desktop/MyProject"
```
Claude calls `rag_index` with the path. It recursively finds all supported files, chunks them intelligently, embeds them, and stores in the local vector DB.

### Index only Python files
```
"Index only the Python files in my project"
```
Claude uses the `glob_pattern` parameter: `*.py`

### Search for code
```
"Search my indexed code for how authentication works"
```
Claude calls `rag_search` — hybrid search finds both semantically similar chunks AND exact keyword matches.

### Search research papers
```
"What does my FluxMind paper say about meta-learning convergence?"
```
If you've indexed the PDF, Claude finds the relevant sections and quotes them.

### Filter search to specific files
```
"Search for attention mechanism but only in .py files"
```
Uses the `filter_path` parameter to narrow results.

## Technical Details

### Embedding
- Model: `nomic-embed-text` (768 dimensions, 8K token context)
- API: Ollama `/api/embed` (L2-normalized output)
- Prefixes: `search_document:` for chunks, `search_query:` for queries (required by nomic)
- Batch size: 8 (Ollama quality degrades above 16)

### Chunking

| File Type | Strategy | Chunk Size |
|-----------|----------|-----------|
| Code (.py, .js, etc.) | Split at function/class boundaries via regex | 1200 chars |
| Markdown (.md) | Split by headers, then paragraphs | 600 chars |
| Text (.txt, .csv, etc.) | Recursive character splitting | 600 chars |
| PDF (.pdf) | PyMuPDF extraction + recursive splitting | 600 chars |

All chunking uses 15% overlap to preserve context across boundaries.

### Search
1. **Vector search** — Embed the query, find top-50 similar chunks in LanceDB
2. **BM25 search** — Keyword-based scoring on all indexed chunks
3. **RRF merge** — Reciprocal Rank Fusion (k=60) combines both result sets
4. **Return top-k** — Default 5, max 20

### Storage
- Location: `~/.rag-mcp/lancedb/` (vector data) + `~/.rag-mcp/file_meta.json` (file hashes)
- Format: LanceDB (Lance columnar format, Rust-based)
- Persistence: Automatic, survives restarts

## Companion: Ollama Bridge MCP

This server pairs well with [ollama-bridge-mcp](https://github.com/ElnurIbrahimov/ollama-bridge-mcp) — use both together and Claude Code gets 27 AI model brains PLUS a persistent knowledge base. The bridge handles model delegation, the RAG server handles document retrieval.

## Troubleshooting

| Issue | Fix |
|-------|-----|
| "Cannot connect to Ollama" | Make sure Ollama is running: `ollama serve` |
| "nomic-embed-text NOT FOUND" | Run: `ollama pull nomic-embed-text` |
| Slow indexing | Large files take time to embed. ~50-100ms per chunk on CPU. |
| No results | Check `rag_list` to see what's indexed. Check `rag_status` for health. |
| Stale results | Re-index — only changed files get re-processed. |

## License

MIT
