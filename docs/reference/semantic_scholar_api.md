# Semantic Scholar API Reference (Spec-Verified)

Compiled directly from the official Semantic Scholar OpenAPI/Swagger specifications (`https://api.semanticscholar.org/api-docs/graph`, `https://api.semanticscholar.org/api-docs/recommendations`, `https://api.semanticscholar.org/api-docs/datasets`) and the official tutorial (`https://www.semanticscholar.org/product/api/tutorial`).

---

## 1. Authentication & Rate Limits

- **Header:** `x-api-key: <SEMANTIC_SCHOLAR_API_KEY>` (case-sensitive header; never pass as query parameter).
- **Rate Limit (Authenticated):** **1 request per second cumulative across ALL endpoints** (Graph + Recommendations + Datasets combined).
- **Pipeline Pacing Rule:** `litpipe.rate_limit.GlobalRateLimiter` enforces `min_interval_sec = 1.15` (~0.87 req/s) across threads and processes using `fcntl.flock`, plus automatic exponential backoff with jitter and `Retry-After` handling on HTTP `429`, `500`, `502`, `503`, `504`.
- **Supported Paper ID Formats:** S2 40-char SHA `paperId`, `CorpusId:<int>`, `DOI:<doi>`, `ARXIV:<id>`, `MAG:<id>`, `ACL:<id>`, `PMID:<id>`, `PMCID:<id>`, `URL:<url>`.

---

## 2. Service 1: Academic Graph API (`https://api.semanticscholar.org/graph/v1`)

### Paper Endpoints
| Method & Path | Purpose | Key Parameters | Limits & Quirks |
| :--- | :--- | :--- | :--- |
| `GET /paper/search` | Relevance-ranked search | `query`, `fields`, `publicationTypes`, `openAccessPdf` (val-less flag), `minCitationCount`, `publicationDateOrYear`, `year`, `venue`, `fieldsOfStudy`, `offset`, `limit` | Max `limit=100`, max `offset+limit <= 1000`. |
| `GET /paper/search/bulk` | High-recall boolean search | `query`, `token`, `fields`, `sort` (`paperId`, `publicationDate`, `citationCount` with `:asc`/`:desc`), `publicationTypes`, `openAccessPdf`, `minCitationCount`, `publicationDateOrYear`, `year`, `venue`, `fieldsOfStudy` | Up to **1,000 papers/call**; NO `limit` param; paginate with `token` until `token` is `None`. **Does NOT support `tldr` or `embedding.specter_v2`** (use `/paper/batch` for enrichment). Boolean syntax: `+` (AND), `\|` (OR), `-` (NOT), `""` (phrase), `()` (grouping). |
| `GET /paper/search/match` | Single best title match | `query`, `fields`, filters | Returns single top match + `matchScore`, or HTTP `404` if not found. |
| `GET /paper/autocomplete` | Prefix query completion | `query` | Lightweight autocomplete suggestions. |
| `GET /paper/{paper_id}` | Single paper details | `paper_id`, `fields` | Supports `tldr`, `embedding.specter_v2`, `citationStyles`, `openAccessPdf`, `externalIds`, etc. |
| `POST /paper/batch` | Batch paper lookup | `fields` (query param!), JSON body `{"ids": [...]}` | Max **500 IDs/request** and **10 MB response cap**. When requesting `embedding.specter_v2` (768 floats/paper), chunk to **<= 100 IDs/request** to stay safely under 10 MB. |
| `GET /paper/{paper_id}/citations` | Forward citations | `paper_id`, `fields`, `publicationDateOrYear`, `offset`, `limit` | Returns `data[].citingPaper` + `contexts`, `intents`, `isInfluential`, `contextsWithIntent`. |
| `GET /paper/{paper_id}/references` | Backward references | `paper_id`, `fields`, `offset`, `limit` | Returns `data[].citedPaper` + `contexts`, `intents`, `isInfluential`, `contextsWithIntent`. |
| `GET /paper/{paper_id}/authors` | Paper authors | `paper_id`, `fields`, `offset`, `limit` | Returns author details for a paper. |

### Full-Text Snippet Endpoint
| Method & Path | Purpose | Key Parameters | Limits & Quirks |
| :--- | :--- | :--- | :--- |
| `GET /snippet/search` | Passage-level (~500-word) full-text search across title, abstract, body | `query` (plain text, no boolean operators), `fields` (e.g. `snippet.text,snippet.snippetKind,snippet.section`), `paperIds` (camelCase), `authors`, `minCitationCount`, `insertedBefore`, `publicationDateOrYear`, `year`, `venue`, `fieldsOfStudy`, `limit` (default 10, max 1000) | Returns `data[].snippet`, `data[].score`, and `data[].paper` (identified by `corpusId`, resolvable via `CorpusId:<id>` in `/paper/batch`). |

### Author Endpoints
| Method & Path | Purpose | Key Parameters | Limits & Quirks |
| :--- | :--- | :--- | :--- |
| `GET /author/search` | Author search by name | `query`, `fields`, `offset`, `limit` | Paginated author matches. |
| `GET /author/{author_id}` | Author metadata | `author_id`, `fields` | Supports `hIndex`, `citationCount`, `paperCount`, `affiliations`. |
| `GET /author/{author_id}/papers` | Author's papers | `author_id`, `fields`, `publicationDateOrYear`, `offset`, `limit` | Paginated papers by author. |
| `POST /author/batch` | Batch author lookup | `fields` (query param), JSON body `{"ids": [...]}` | Max **1,000 IDs/request**. |

### Patent Endpoints (Present in Graph v1 Spec)
- `GET /patent/search`, `GET /patent/{ucid}`, `GET /patent/outbound-citations/{paper_id}` — available for future IP/patent landscape analysis.

### Recommended Field Presets
- **Bulk / Search Safe Fields:**
  `paperId,corpusId,externalIds,url,title,abstract,venue,publicationVenue,year,referenceCount,citationCount,influentialCitationCount,isOpenAccess,openAccessPdf,fieldsOfStudy,s2FieldsOfStudy,publicationTypes,publicationDate,journal,authors`
- **Batch Enrichment Fields:**
  Above + `,tldr,embedding.specter_v2,citationStyles`
- **Citation / Reference Edge Fields:**
  `contexts,intents,isInfluential,contextsWithIntent,paperId,corpusId,externalIds,title,year,citationCount,influentialCitationCount,isOpenAccess,openAccessPdf,venue,authors`

---

## 3. Service 2: Recommendations API (`https://api.semanticscholar.org/recommendations/v1`)

| Method & Path | Purpose | Key Parameters | Limits & Quirks |
| :--- | :--- | :--- | :--- |
| `POST /papers/` | Multi-seed SPECTER2 recommendations | `fields`, `limit` (default 100, max 500), JSON body `{"positivePaperIds": [...], "negativePaperIds": [...]}` | All seed IDs must be valid resolved S2 IDs (unresolved IDs can fail the call). Ideal for pillar-specific snowballing while steering away from off-topic papers. |
| `GET /papers/forpaper/{paper_id}` | Single-seed recommendations | `paper_id`, `from` (`"recent"` or `"all-cs"`), `limit` (max 500), `fields` | Fast single-paper similarity expansion. |

---

## 4. Service 3: Datasets API (`https://api.semanticscholar.org/datasets/v1`)

| Method & Path | Purpose | Key Parameters |
| :--- | :--- | :--- |
| `GET /release/` | List all available bulk release IDs | *(none)* |
| `GET /release/{release_id}` | List datasets in a release (supports `"latest"`) | `release_id` |
| `GET /release/{release_id}/dataset/{dataset_name}` | Pre-signed download links for a dataset (e.g., `papers`, `abstracts`, `citations`, `embeddings-specter_v2`, `s2orc`, `tldrs`) | `release_id`, `dataset_name` |
| `GET /diffs/{start_release_id}/to/{end_release_id}/{dataset_name}` | Incremental diff links between two releases | `start_release_id`, `end_release_id`, `dataset_name` |
