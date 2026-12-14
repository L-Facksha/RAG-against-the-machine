*This project has been created as part of the 42 curriculum by azebahad.*

# RAG against the machine

## Description

This project builds a local Retrieval-Augmented Generation (RAG) system for
answering questions about a codebase. It indexes source files, retrieves
relevant file ranges for a question, and can pass those ranges to a local
language model to generate a grounded answer.

The CLI supports TF-IDF retrieval by default, with optional semantic and
hybrid retrieval. It also supports searching question datasets, generating
answers for those datasets, and evaluating retrieval recall.

## Architecture

The pipeline has these stages:

1. **Indexing:** Read supported files under `data/raw/`, split them into
   chunks, and create the selected retrieval indexes.
2. **Retrieval:** Transform a question and rank indexed chunks using TF-IDF,
   semantic similarity, or both.
3. **Answering:** Recover selected source text, add it to a prompt, and
   generate an answer with `Qwen/Qwen3-0.6B`.
4. **Evaluation:** Compare retrieved file paths and character ranges with
   ground-truth sources and report recall at several values of *k*.

The index is saved to `data/processed/index.joblib`. Pydantic models validate
questions, sources, search results, and answer results as they move between
stages.

## Chunking and indexing

Python files use a Python-aware `RecursiveCharacterTextSplitter`. Markdown
and text files use `MarkdownTextSplitter`. Chunks do not overlap, and the
maximum chunk size is configurable; the default is 2,000 characters. Each
indexed chunk records its repository-relative file path and inclusive start
and end character offsets. The indexer currently includes `.py`, `.md`, and
`.txt` files.

For lexical retrieval, the project combines word TF-IDF features with
character n-gram TF-IDF features. Identifier expansion retains original
identifiers while also adding searchable words split from snake_case and
camelCase names.

Semantic indexing uses
[`sentence-transformers/all-MiniLM-L6-v2`](https://www.sbert.net/). Hybrid
retrieval combines lexical and semantic rankings using the existing weighted
reciprocal-rank fusion implementation.

## Retrieval results

Search results contain question IDs, questions, and source metadata:
`file_path`, `first_character_index`, and `last_character_index`. Dataset
search writes a `StudentSearchResults` JSON document. Dataset answer generation
writes `StudentSearchResultsAndAnswer` JSON.

The source path must match the indexed corpus path exactly. Character offsets
refer to the original source file, and retrieved ranges must remain within the
configured chunk limit.

## Installation

Requirements: Python 3.10 or later and [uv](https://docs.astral.sh/uv/).

Install and synchronize the project environment:

```bash
uv sync
```

Run the test suite with:

```bash
uv run pytest tests/
```

Place the source corpus under `data/raw/`. Build a TF-IDF index with:

```bash
uv run python -m src index --max_chunk_size 2000
```

To build a semantic or hybrid index, choose its retrieval type:

```bash
uv run python -m src index --max_chunk_size 2000 --retrieval_type semantic
uv run python -m src index --max_chunk_size 2000 --retrieval_type hybrid
```

Semantic indexing downloads/loads model weights and requires additional disk
space. The index command supports incremental updates with `--incremental`.

## Usage

Search one question:

```bash
uv run python -m src search \
  "How does the OpenAI-compatible server start?" \
  --k 5 \
  --retrieval_type tfidf
```

Search all questions in a dataset and save the result JSON:

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/datasets_public/public/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions \
  --retrieval_type tfidf
```

Generate one answer, or answer a saved search dataset:

```bash
uv run python -m src answer \
  "How does the OpenAI-compatible server start?" \
  --k 5

uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer
```

Evaluate saved search results against an answered dataset:

```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/dataset_docs_public.json \
  --dataset_path data/datasets/datasets_public/public/AnsweredQuestions/dataset_docs_public.json
```

The CLI accepts configurable dataset and output paths. The `Makefile` also
provides `install`, `run`, `debug`, `clean`, `lint`, `lint-strict`, and `api`
targets. For example:

```bash
make run ARGS="index --max_chunk_size 2000"
make lint
make api
```

The optional HTTP API runs locally at `http://127.0.0.1:8000`; its interactive
OpenAPI page is available at `/docs`.

## Design decisions and challenges

- File paths and character offsets are part of the retrieval result, not just
  display metadata: the evaluator compares them with the original corpus.
- Python and prose use different chunking strategies so code structure and
  Markdown sections are handled appropriately.
- TF-IDF is the default retrieval method because it does not require loading
  embedding model weights at query time. Semantic and hybrid modes remain
  available when a compatible semantic index has been built.
- Dataset search batches query transformation, embedding, and similarity
  computation. Hybrid ranking reuses the same fusion method as single-query
  hybrid search.
- The current hybrid answer path returns chunk metadata without recovering
  source text, so generated hybrid answers may receive an empty context. Do not
  treat hybrid answer generation as fully grounded until that path is fixed.
- One practical challenge is balancing retrieval recall with throughput.
  Performance must be measured on the examination corpus; a code-level
  optimization alone does not establish that the examination threshold is met.

## Performance analysis

The latest examination results reported during development were:

| Metric | Reported result | Requirement | Result |
|---|---:|---:|---|
| Indexing | 107 seconds | at most 300 seconds | Pass |
| Docs dataset search (100 questions) | 92 seconds | — | — |
| Code dataset search (100 questions) | 77 seconds | — | — |
| Total retrieval (200 questions) | 169 seconds | at most 90 seconds | Fail |
| Docs Recall@5 | 0.820 | at least 0.80 | Pass |
| Code Recall@5 | 0.680 | at least 0.50 | Pass |

These are the last results reported before the batched dataset-search
implementation was added. The batched version has not yet been confirmed by
a new examination run, so no passing retrieval-time result is claimed here.

## Resources

- [Retrieval-Augmented Generation overview](https://arxiv.org/abs/2005.11401)
- [scikit-learn TF-IDF vectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [LangChain text splitters](https://python.langchain.com/docs/concepts/text_splitters/)
- [Sentence Transformers documentation](https://www.sbert.net/)
- [Qwen3-0.6B model](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Python Fire](https://github.com/google/python-fire)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [FastAPI documentation](https://fastapi.tiangolo.com/)
- The repository also contains an [interactive RAG explainer](https://l-facksha.github.io/RAG-against-the-machine/how-rag-works.html).

