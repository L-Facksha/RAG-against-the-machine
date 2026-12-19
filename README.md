*This project has been created as part of the 42 curriculum by azebahad.*

# RAG against the machine

## Description

RAG against the machine is a local Retrieval-Augmented Generation system for
answering questions about a codebase.

Given the vLLM source files and technical documentation, the project:

1. splits source files into searchable chunks;
2. builds a lexical, semantic, or hybrid retrieval index;
3. finds the source spans that best match a question; and
4. sends that context to `Qwen/Qwen3-0.6B` to create a grounded answer.

The result of retrieval is not a list of guesses. It is structured metadata:
the repository-relative file path and an inclusive character range. This is
important because the project is evaluated on source locations, not only on
the final wording of an answer.

The system provides a Python Fire CLI and a small FastAPI HTTP interface.

## System architecture

The pipeline is made up of four stages:

```text
Source files
    |
    v
Chunking and indexing
    |
    v
Question -> retrieval -> top-k source spans
                              |
                              v
                    Context augmentation
                              |
                              v
                     Qwen3 answer generation
```

### 1. Indexing

The `index` command reads supported files from `data/raw/`. It creates chunks,
recovers their original text, and stores the resulting index in
`data/processed/index.joblib`.

The implementation supports these file types:

- `.py`: Python source code
- `.md`: Markdown documentation
- `.txt`: plain-text files

The saved index contains the TF-IDF vectorizer and matrix, chunk metadata,
optional embeddings, and file hashes used by incremental indexing.

### 2. Retrieval

The project implements three retrieval modes:

- **TF-IDF:** the default lexical method;
- **Semantic:** dense embeddings produced with `all-MiniLM-L6-v2`;
- **Hybrid:** combines lexical and semantic rankings.

For each question, retrieval returns at most `k` source locations.

### 3. Augmentation

The retrieved source text is combined with the user's question into a prompt.
The prompt instructs the model to answer from the supplied context and to avoid
claiming information that is not present.

### 4. Generation

The default answer model is `Qwen/Qwen3-0.6B`. The first call may download the
model and tokenizer; later calls can reuse local Hugging Face caches.

Dataset answers are stored in Pydantic-validated structures before they are
written to JSON.

## Chunking strategy

The project uses two chunking strategies because code and prose have different
structure.

Python files are split with LangChain's Python-aware
`RecursiveCharacterTextSplitter`. Markdown and text files are split with
`MarkdownTextSplitter`.

Both strategies:

- use `--max_chunk_size` as the requested maximum chunk size;
- default to 2,000 characters;
- use no chunk overlap; and
- preserve the original character offsets.

A chunk's inclusive offsets are calculated from the original source file:

```text
first_character_index
last_character_index
```

The inclusive range must not contain more than the configured chunk limit.
Keeping the span in the source file makes the output directly usable by the
evaluator.

## Retrieval method

The default TF-IDF index is a combination of two feature representations:

- word 1--2 grams;
- character 3--5 grams.

Before indexing or querying, identifier names are expanded. For example, a name
such as `OpenAICompatibleServer` can also be searched using text components such
as `Open AI Compatible Server`. This improves matches between natural-language
questions and code identifiers.

TF-IDF vectors are compared with cosine similarity, and chunks are ranked from
the highest score to the lowest. The semantic mode uses the same chunk list with
sentence embeddings. Hybrid mode fuses the lexical and semantic rankings.

The main ranking implementation is shared by single-query and dataset-search
flows so the same retrieval behavior is used in both cases.

## Data models

Pydantic models validate the structures exchanged between the pipeline stages:

- `MinimalSource`: file path and character range;
- `RagDataset`: answered or unanswered questions;
- `MinimalSearchResults`: one question and its retrieved sources;
- `StudentSearchResults`: dataset search output;
- `MinimalAnswer`: a search result with a generated answer;
- `StudentSearchResultsAndAnswer`: answer-generation output.

Search JSON is written as `StudentSearchResults`. Answer JSON is written as
`StudentSearchResultsAndAnswer`.

## Requirements

- Python 3.10 or later
- [uv](https://docs.astral.sh/uv/) for dependency management
- a sufficiently large disk cache for Hugging Face models
- internet access for the first download of Qwen or the embedding model

Install the dependencies from the repository root:

```bash
uv sync
```

Run the project from the repository root so relative `data/` paths resolve
correctly.

## Project layout

```text
src/
  __main__.py             Python Fire entry point
  cache.py                Persistent answer and result cache
  api/                    FastAPI application
  chunking/               Python and Markdown chunkers
  generation/             Prompting and Qwen answer generation
  indexing/               Index creation and incremental updates
  retrieval/              TF-IDF, semantic, and hybrid retrieval
  models/                 Pydantic data models
  evaluation/             Local recall evaluation
data/
  raw/                    Source corpus
  processed/              Saved index and cache
  datasets/               Question JSON datasets
  output/                 Generated search and answer files
```

Place the vLLM corpus in `data/raw/` before indexing. The project preserves
repository-relative paths such as:

```text
data/raw/vllm-0.10.1/docs/features/lora.md
```

## Instructions

All commands start with:

```bash
uv run python -m src <command> [options]
```

### Build the index

Build the default TF-IDF index:

```bash
uv run python -m src index --max_chunk_size 2000
```

Build a semantic or hybrid index:

```bash
uv run python -m src index --max_chunk_size 2000 --retrieval_type semantic
uv run python -m src index --max_chunk_size 2000 --retrieval_type hybrid
```

Update an existing index incrementally:

```bash
uv run python -m src index --max_chunk_size 2000 --incremental true
```

An index must exist before search or answer commands are run.

### Search one question

```bash
uv run python -m src search \
  "How does the OpenAI-compatible server start?" \
  --k 5 \
  --retrieval_type tfidf
```

The command prints a `StudentSearchResults` object containing the ranked source
locations.

### Search a dataset

Keep separate output directories for the docs and code datasets:

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions \
  --retrieval_type tfidf
```

If `--save_directory` is a directory, the input dataset filename is reused in
that directory.

### Generate answers

Answer one question:

```bash
uv run python -m src answer \
  "How does the OpenAI-compatible server start?" \
  --k 5 \
  --retrieval_type tfidf
```

Answer every question in a saved search dataset:

```bash
uv run python -m src answer_dataset \
  --student_search_results_path \
    data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory \
    data/output/search_results_and_answer/UnansweredQuestions
```

### Evaluate locally

```bash
uv run python -m src evaluate \
  --student_search_results_path \
    data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path \
    data/datasets/AnsweredQuestions/dataset_docs_public.json
```

The local evaluator is useful for iteration. The official defense score is
calculated by the moulinette, not by this project.

## Makefile

The Makefile exposes common project operations:

```bash
make install
make run ARGS="index --max_chunk_size 2000"
make debug ARGS="search 'Your question' --k 5"
make clean
make lint
make api
```

`make run` forwards everything in `ARGS` to `python -m src`.

## HTTP API

Start the API with:

```bash
make api
```

It listens on `http://127.0.0.1:8000`. Interactive documentation is available
at `/docs`.

Available endpoints:

- `GET /health`
- `POST /search`
- `POST /answer`

Example search request:

```bash
curl -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query":"How is LoRA configured?","k":5,"retrieval_type":"tfidf"}'
```

## Caching

Persistent caching is implemented with `diskcache` under
`data/processed/answer_cache`.

Cache keys include:

- the question text;
- `k`;
- the retrieval mode;
- dataset contents and paths for dataset operations.

Building a new index clears the persistent query cache. This prevents old
retrieval results from being reused after the corpus or chunk size changes.

## Performance analysis

The subject requires the following performance targets:

- index the full corpus in at most five minutes;
- search 200 questions in at most 90 seconds; and
- achieve at least 80% Recall@5 on docs questions and 50% on code questions.

Final recall scores depend on the examination datasets and the selected chunk
size. This README does not invent a score: the project should be measured with
the provided datasets and the official moulinette for a meaningful report.

Chunk size is a trade-off. Smaller chunks have a better chance of staying inside
a relevant section, but can split context across multiple chunks. Larger chunks
preserve more context but may lower precision and can exceed the official
2,000-character limit. Keep retrieval spans within the configured limit and test
several chunk sizes with the real datasets.

## Design decisions

- TF-IDF is the default because it is fast, transparent, and works without a
  heavy embedding model.
- Word and character n-grams both participate in lexical retrieval. Character
  n-grams help with partial identifiers and uncommon code terms.
- Identifier expansion is shared by indexing and querying to avoid inconsistent
  preprocessing.
- Source spans are stored instead of copied chunk text in search JSON. This
  keeps the output compliant with the required Pydantic models and makes the
  file and line location directly verifiable.
- Semantic and hybrid modes are optional and build on the saved chunk metadata.
- Disk caching avoids repeated retrieval or generation for unchanged queries.
- The HTTP API uses the same retrieval and generation services as the CLI.

## Challenges faced

The main difficulty is matching code and prose. Questions often paraphrase
documentation while source code uses exact identifiers. Combining word and
character features, while expanding camel-case and snake_case names, gives the
lexical index both semantic and identifier-level matching opportunities.

Character offsets also need to be exact. A retrieved range that points outside
the original file, uses the wrong path prefix, or exceeds the configured chunk
size will be rejected or fail recall matching.

Another challenge is answer grounding. The language model has limited reasoning
capacity and can produce unsupported details if the prompt is too broad. The
augmentation step limits the model to the retrieved snippets and is designed to
return an insufficient-context response when no useful text was retrieved.

Semantic indexing and answer generation also increase memory use and startup
time. Keeping TF-IDF as the default allows the core search workflow to run
without loading embedding or generation models.

## Bonus features

The repository also contains implementations of the project bonuses:

- semantic embeddings;
- hybrid retrieval;
- incremental indexing;
- persistent caching; and
- a local HTTP API.

Semantic and hybrid indexing may require model downloads and additional disk
and memory.

## Example end-to-end workflow

```bash
# 1. Prepare dependencies
uv sync

# 2. Build the index
uv run python -m src index --max_chunk_size 2000

# 3. Search the docs dataset
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions

# 4. Generate answers
uv run python -m src answer_dataset \
  --student_search_results_path \
    data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory \
    data/output/search_results_and_answer/UnansweredQuestions
```

For a full official evaluation, run the moulinette after dataset search using
the generated search JSON and the corresponding `AnsweredQuestions` dataset.

## Resources

- [The original RAG paper](https://arxiv.org/abs/2005.11401)
- [LangChain text splitters](https://python.langchain.com/docs/concepts/text_splitters/)
- [Sentence Transformers](https://www.sbert.net/)
- [scikit-learn TF-IDF and cosine similarity](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Pydantic](https://docs.pydantic.dev/)
- [Python Fire](https://github.com/google/python-fire)
- [FastAPI](https://fastapi.tiangolo.com/)
- [diskcache](https://grantjenks.com/docs/diskcache/)
- The repository also contains an [interactive RAG explainer](https://l-facksha.github.io/RAG-against-the-machine/how-rag-works.html).

## AI use

AI tools were used as a development aid to examine the existing code,
summarize module behavior, identify indexing and retrieval issues, draft
documentation, and suggest test scenarios.

All generated code and documentation should be reviewed against the repository
and the project subject. The implementation decisions, test results, and final
peer-reviewed behavior must remain understandable to the project author.
