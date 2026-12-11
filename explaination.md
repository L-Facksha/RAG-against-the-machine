# How This RAG Project Works

This document explains the current source code in `src/`: how execution starts,
how the files call one another, what each module does, and which libraries and
models are involved. It describes the code as it currently exists in this
repository.

## 1. The big picture

RAG means Retrieval-Augmented Generation. This project has two related flows:

1. **Indexing and retrieval:** turn source files into searchable chunks, then
   find the best chunks for a question.
2. **Answer generation:** optionally give retrieved chunks to a language model
   and generate an answer based on that context.

The usual command-line entry point is:

```bash
uv run python -m src <command> [options]
```

Python runs the `src` package as a module. This executes `src/__main__.py`,
which creates a Python Fire CLI and dispatches the requested command to a
method of the `CLI` class.

The main data flow is:

```text
index command
  -> dump_index.save_index
  -> vectorizer.vectorize_data
  -> preparation.preparation_data
  -> indexer.python_indexer
  -> chunking.python_chunker / markdown_chunker
  -> TF-IDF FeatureUnion
  -> data/processed/index.joblib

search command
  -> load saved index
  -> expand query identifiers
  -> transform query with saved TF-IDF vectorizer
  -> cosine similarity
  -> descending ranking
  -> recover top-k text and source offsets

search_dataset command
  -> load and validate dataset
  -> repeat retrieval for each question
  -> save StudentSearchResults JSON

answer_dataset command
  -> load StudentSearchResults JSON
  -> recover each retrieved text
  -> construct grounded prompt
  -> Qwen/Qwen3-0.6B generation
  -> save StudentSearchResultsAndAnswer JSON

evaluate command
  -> load student results and ground-truth dataset
  -> compare file paths and overlapping character spans
  -> calculate and print average Recall@k
```

## 2. What happens when a command starts

### `src/__init__.py`

This marks `src` as a Python package and exposes the package version string.
It contains no pipeline logic.

### `src/__main__.py`

This is the program entry point for `python -m src`.

1. It imports the command implementations and retrieval functions.
2. It defines `CLI`, whose methods become commands that Fire can call.
3. The final `if __name__ == "__main__": fire.Fire(CLI)` starts Fire.
4. Fire interprets the words and options from the terminal and calls the
   matching method.

Commands currently exposed by this class:

- `index`: builds the index.
- `search`: retrieves sources for one question.
- `search_dataset`: searches all questions in a dataset.
- `answer`: returns a single-query response object. In the current CLI code,
  this assembles a short response from retrieved context; it does not call
  `generate_answer`.
- `answer_dataset`: uses the dataset answer-generation module and model.
- `evaluate`: computes the local recall metric.

The CLI validates some inputs such as empty queries and `k <= 0`. Search
commands require that an index was built first.

## 3. Indexing: turning files into a searchable index

Start with:

```bash
uv run python -m src index --max_chunk_size 2000
```

### `src/indexing/dump_index.py`

The CLI's `index` method calls `save_index`.

- `_extract_archives_if_needed` checks `data/raw/*.zip`. If an archive's
  extracted directory is not present, it extracts the archive into `data/raw`.
- `save_index` calls `vectorize_data` to get the sparse document matrix, fitted
  vectorizer, and chunk metadata.
- It stores those objects in a dictionary and serializes the dictionary using
  `joblib.dump` to `data/processed/index.joblib`.

`joblib` is used because the index contains Python objects such as a fitted
scikit-learn vectorizer and a SciPy sparse matrix, not just plain JSON values.

### `src/indexing/indexer.py`

`python_indexer` walks all descendants of the raw corpus directory using
`Path.rglob("*")`.

- `.py` files are sent to `python_chunker`.
- `.md` files and `.txt` files are sent to `markdown_chunker`.
- Other file extensions are ignored.

It returns a list of chunk source locations.

### `src/chunking/chuncker.py`

This module defines `Chunk`, `python_chunker`, and `markdown_chunker`.
`Chunk` extends the Pydantic `MinimalSource` model with optional `name` and
`parent` fields; the current chunking functions primarily populate the source
path and character boundaries.

For Python files, `python_chunker` uses LangChain's
`RecursiveCharacterTextSplitter.from_language(Language.PYTHON, ...)`.
This splitter tries Python-aware separators before falling back to smaller
separators. For Markdown and text, `markdown_chunker` uses
`MarkdownTextSplitter`.

Both use:

- the requested `max_size` as the target maximum chunk size;
- `chunk_overlap=0`, so adjacent chunks are not intentionally duplicated;
- `add_start_index=True`, so splitter metadata supplies the original start
  offset.

Each chunk records a path relative to the project root and inclusive character
indices: `first_character_index` and `last_character_index`. The last index is
computed as `start + chunk length - 1`. These offsets allow retrieval to point
back to the original corpus file.

The splitters may trim separator whitespace while constructing chunk text.
Consequently, a chunk's source offsets and recovered original text are what
matter for output; the chunk does not store a separate text field.

### `src/indexing/preparation.py`

`preparation_data` orchestrates chunk creation and text recovery:

1. Calls `python_indexer` to get all chunk locations.
2. For every location, calls `recover_data`.
3. Returns two parallel lists: recovered chunk strings and their `Chunk`
   metadata.

The strings train the text vectorizer; the chunk metadata preserves the mapping
from each vector row back to its file and span.

### `src/indexing/recover.py`

`recover_data(path, first_index, last_index)` resolves a source path relative
to the repository root, reads the file as UTF-8, and returns the inclusive
slice:

```python
source[first_index:last_index + 1]
```

It is used during indexing to collect chunk text and during retrieval/answering
to reproduce the text corresponding to a source location.

### `src/indexing/vectorizer.py`

`vectorize_data` creates the searchable text for every chunk. It combines the
relative source path and recovered content, then calls `expand_identifiers` on
the combined text.

It creates a scikit-learn `FeatureUnion` with two TF-IDF representations:

1. **Word TF-IDF:** word unigrams and bigrams (`ngram_range=(1, 2)`), with
   sublinear term frequency and extremely common terms filtered by `max_df`.
2. **Character TF-IDF:** character-boundary n-grams of sizes 3 through 5,
   capped at 250,000 features. This can match partial identifiers and spelling
   variations.

The union combines the resulting feature matrices. The word branch has weight
`1.0`; the character branch has weight `0.45`. `fit_transform` learns
vocabulary and inverse-document-frequency weights from all chunks and returns
a sparse matrix. A sparse matrix stores mostly non-zero values efficiently,
which is useful for text features where each chunk uses only a small portion of
the full vocabulary.

### `src/indexing/recovery.py`

`load_index` deserializes `data/processed/index.joblib` with `joblib.load`.
If the file is absent, it prints a message asking for indexing and returns
`None`. Retrieval commands use this function to load the vectorizer, sparse
matrix, and chunk list.

### Other indexing files

- `src/indexing/main.py` is a small standalone development helper. It calls
  `preparation_data` on `data/raw` and prints whether the recovered-text count
  matches the chunk count. The normal Fire CLI index command uses
  `dump_index.save_index`, not this helper.
- `src/indexing/__init__.py` is empty and contains no behavior.
- `src/chunking/__init__.py` is also an empty package marker file.

## 4. How query text is prepared and ranked

### `src/retrieval/text.py`

`expand_identifiers` keeps the original query or document text and appends
components extracted from identifier-like words.

Examples:

- `load_lora_adapter` also contributes `load lora adapter`.
- `OpenAICompatibleServer` can also contribute `Open AI Compatible Server`.

The regular expressions split underscores and common camel-case boundaries.
This helps lexical search match natural-language wording to code identifiers
while retaining the original spelling for exact matches.

### `src/retrieval/query.py`

`vectorize_query` applies the same identifier expansion used during indexing,
then asks the fitted `TfidfVectorizer`/`FeatureUnion` to `transform` the query.
`transform` uses the index's existing vocabulary and weights; it does not
retrain the vectorizer.

### `src/retrieval/similarity.py`

`calculate_similarity` uses scikit-learn's `cosine_similarity` to compare the
query vector with every indexed chunk vector.

Cosine similarity compares the direction of two vectors. For TF-IDF vectors,
this provides a lexical relevance score: chunks sharing more informative
terms or features with the question tend to score higher.

`rank_documents` takes the scores for the single query and uses NumPy's
`argsort` in reverse order to return chunk indices from highest score to
lowest.

### `src/retrieval/ranking.py`

`ranking_similarity` is a general helper that sorts a one-dimensional or
one-query/two-dimensional similarity array in descending order. The current
CLI and dataset-search paths call `rank_documents` in `similarity.py` instead.

### `src/retrieval/retriever.py`

`retrieve_top_k(k, ranked_indices, chunks)`:

1. Returns empty lists if `k` is not positive.
2. Selects at most `k` indices, bounded by the number of chunks.
3. Looks up each selected chunk.
4. Calls `recover_data` to read the exact source text for each chunk.
5. Returns a pair: retrieved text and corresponding chunk metadata.

Some imports in this module are leftovers from earlier experiments; the
essential function for retrieval is `retrieve_top_k`.

### `src/retrieval/search_dataset.py`

`search_dataset(path_dataset, k, saved_path)` implements batch search:

1. Rejects non-positive `k`.
2. Uses `resolve_dataset_path` to locate the input JSON.
3. Loads JSON and validates it as a `RagDataset`.
4. Loads the saved index.
5. For each question, shows progress with `tqdm`, transforms the query, ranks
   all chunks, and selects the top `k`.
6. Builds a `MinimalSearchResults` object for each question.
7. Builds a `StudentSearchResults` object and writes JSON to the requested
   path. If the save path is a directory rather than a filename, it uses the
   input dataset's filename within that directory.

The JSON retains each question ID, which allows evaluation to match results to
the corresponding ground-truth question.

`src/retrieval/__init__.py` is empty and contains no behavior.

## 5. Pydantic data models

### `src/models/models.py`

Pydantic validates the data structures passed between stages and serialized to
JSON.

- `MinimalSource`: file path and inclusive character span.
- `UnansweredQuestion`: question ID (generated with Python's `uuid`) and
  question text.
- `AnsweredQuestion`: an unanswered question plus ground-truth `sources` and
  an answer.
- `RagDataset`: a list of answered or unanswered questions.
- `MinimalSearchResults`: question ID/text and retrieved sources.
- `MinimalAnswer`: search result data plus generated answer.
- `StudentSearchResults`: list of search results and requested `k`.
- `StudentSearchResultsAndAnswer`: list of answers and requested `k`.

`src/models/__init__.py` re-exports these model classes for convenient imports.

## 6. Dataset path resolution

### `src/dataset_utils.py`

`resolve_dataset_path` first checks the path supplied by the user. If it is not
present, it searches under `data/raw` for an extracted file with the requested
filename and dataset scope. It also checks ZIP archives in `data/raw`; a
matching dataset member is copied under `data/datasets/<scope>/`.

If it cannot find a unique match, it raises a clear error instead of silently
choosing a different dataset.

## 7. Recall evaluation

### `src/evaluation/evaluation.py`

The local evaluator compares student search results with the answered
ground-truth dataset.

`is_relevant(ground_truth, retrieved)` returns true only when:

1. Both source locations have the same `file_path`.
2. Their character spans overlap.
3. Intersection over Union (IoU) is at least `0.05`.

IoU is:

```text
overlap length / (ground-truth span length
                  + retrieved span length
                  - overlap length)
```

`recall_at_k` checks only the first `k` retrieved sources. It counts the share
of ground-truth sources that match at least one of those retrieved spans.

`evaluate_search_results` matches questions by ID, calculates recall for each
student result, and averages the question scores. `evaluate_dataset` loads and
validates both JSON files, resolving the ground-truth path through
`resolve_dataset_path`.

The `evaluate` CLI command uses this local implementation. The assignment's
official moulinette evaluator is separate and may apply its own validation and
reporting.

## 8. Answer generation

Answer generation is separate from measuring retrieval recall.

### `src/generation/augmentation.py`

`augment_prompt(question, retrieved_text)` joins retrieved snippets and wraps
them in instructions for a technical assistant. The prompt tells the model to
use only the retrieved context, preserve technical details, and admit when the
context does not support an answer.

This file currently has imports from earlier retrieval experiments that are
not needed by `augment_prompt`; the active function builds and returns the
prompt string.

### `src/generation/generation.py`

`generate_answer(prompt)` uses Hugging Face Transformers:

- `AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")` loads the tokenizer.
- `AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B")` loads the
  causal language model.
- The tokenizer converts the prompt to PyTorch tensors.
- `model.generate(..., max_new_tokens=100)` produces continuation tokens.
- The input prompt tokens are sliced off and the generated tokens are decoded
  back to text.

The first call may download model files unless already cached. This is a
generative language model, not the TF-IDF retrieval model. The current function
loads model and tokenizer inside each call, so dataset answer generation may
reload them repeatedly.

Expected loading/inference errors are caught and produce a fallback answer.

### `src/generation/answer_dataset.py`

This module loads and validates student search results, recovers the source
text for every retrieved source, builds a prompt, calls `generate_answer`, and
creates `MinimalAnswer` records. A `tqdm` progress bar shows the per-question
work. The final Pydantic result is saved as JSON, using the input filename if
the output argument is a directory.

`src/generation/__init__.py` is empty and contains no behavior.

## 9. Libraries used

### Python standard library

- `pathlib.Path`: filesystem paths, directory traversal, path joining.
- `json`: read and write dataset/result JSON.
- `zipfile`: inspect and extract bundled archives.
- `re`: find identifiers and camel-case boundaries.
- `uuid`: create unique question IDs.
- `typing`: type annotations such as `List` and `Optional`.

### Project dependencies

- **Fire (`fire`)**: exposes methods on `CLI` as terminal commands.
- **Pydantic (`pydantic`)**: validates dataset, source, and result models.
- **LangChain text splitters (`langchain-text-splitters`)**: Python-aware and
  Markdown-aware text chunking.
- **scikit-learn (`scikit-learn`)**:
  - `TfidfVectorizer`: converts text to TF-IDF features.
  - `FeatureUnion`: combines word and character feature branches.
  - `cosine_similarity`: scores query-to-chunk similarity.
  - `FeatureUnion` is used as the type annotation for the combined transformer.
- **SciPy (`scipy`)**: sparse matrix representation for text vectors.
- **NumPy (`numpy`)**: ordering similarity scores and handling index arrays.
- **Joblib (`joblib`)**: persist and load the fitted vectorizer and index.
- **tqdm (`tqdm`)**: show progress for dataset searches and answer generation.
- **Transformers (`transformers`)**: load Qwen's tokenizer and language model.
- **PyTorch (`torch`)**: tensor representation and model inference used by
  Transformers.

The index is TF-IDF-based. The current source tree does not contain an active
embedding-based retriever; a previous SVD experiment was removed.

## 10. Helpful execution recipes

Build the index once after changing the corpus or retrieval feature settings:

```bash
uv run python -m src index --max_chunk_size 2000
```

Retrieve sources for one question:

```bash
uv run python -m src search "How do I configure the server?" --k 5
```

Search a dataset and save the locations:

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 5 \
  --save_directory data/output/search_results/UnansweredQuestions
```

Evaluate the saved retrieval results against the answered dataset:

```bash
uv run python -m src evaluate \
  --student_search_results_path \
    data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

Generate answers from an existing search-results JSON:

```bash
uv run python -m src answer_dataset \
  --student_search_results_path \
    data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

Always run dataset search again after rebuilding the index. Evaluation reads the
saved results file; it does not run retrieval itself.
