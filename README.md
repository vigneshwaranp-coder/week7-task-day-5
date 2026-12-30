# Week 7 Day 5 - Enterprise Knowledge Assistant

## Assessment sections
- **Week 7 Day 5 First Half - Task 1:** Corpus and Indexing
- **Week 7 Day 5 First Half - Task 2:** Hybrid Search and Reranker
- **Week 7 Day 5 Second Half - Task 1:** Citations and API
- **Week 7 Day 5 Second Half - Task 2:** Evaluate and Improve

## Corpus
Includes 50+ synthetic company training documents across PDF, Word (`.docx`) and CSV formats. `sources.md` lists every file. All examples are synthetic and are not actual company policy.

## Setup
1. Create/activate your Python environment.
2. `pip install -r requirements.txt`
3. Open `Week7_Day5_Enterprise_Knowledge_Assistant.ipynb` and run all cells.
4. The first ingestion indexes files; the second ingestion demonstrates unchanged-file skipping.

## Git branch
Create the required branch: `git switch -c feature/knowledge-assistant`. Commit and push this branch, open a Pull Request to `main`, and merge after review.

## API demo
Set `RAG_API_KEY` in your environment (the sample default is for local demo only), then run from the project root:
`uvicorn src.api:app --reload`
Open `http://127.0.0.1:8000/docs` for Swagger or `/` for the simple form. `GET /health` is public. `POST /ask` requires `X-API-Key`.

## Tests
Run `pytest -q`. Six API tests use a mocked LLM; pipeline tests cover RRF, configuration and incremental ingestion.

## Optional models and evaluation
Install `optional_requirements.txt` only when you choose to download the Hugging Face cross-encoder or run hosted RAGAS. The cross-encoder model download is free but uses bandwidth and disk. Hosted RAGAS with OpenAI judge/embedding models can incur API charges. Neither is enabled by default.

## Evaluation and limits
The notebook includes 10-question configuration ablation and a 20-question golden set. Local deterministic metrics are labelled proxies. Official RAGAS judge scoring is optional and disabled by default because hosted judge/embedding calls may incur usage costs. No API key or subscription is required for the local workflow.

## 7-minute demo outline
1. (1 min) Show corpus inventory and sources list.
2. (1 min) Run ingestion twice and show skip summary.
3. (1.5 min) Compare four retrieval configurations and default.
4. (1 min) Show citation-grounded POST `/ask` in Swagger.
5. (1 min) Show six mocked API tests.
6. (1 min) Show golden evaluation, experiment log and limitations.
