# Internet-assisted detection (initial implementation)

## Scope

The Internet search mode is manual and separate from local reference-library analysis.
The first implementation adds source discovery for:

- Academic metadata: OpenAlex and Semantic Scholar; Crossref is optional.
- General web pages: Brave Search API (requires `BRAVE_SEARCH_API_KEY`).

## Privacy

Only selected sentence excerpts (maximum 280 characters each) are sent as search
queries. The complete uploaded essay is not sent to a provider. Users should still
review provider terms and institutional data policies before enabling Internet search.

## Important limitations

Search results are candidate sources, not proof of plagiarism. OpenAlex, Semantic
Scholar, and Crossref may return metadata/abstracts rather than full text. Brave
returns page metadata/snippets. This initial stage does not download or compare full
source documents and does not calculate an Internet plagiarism percentage.

The next stage must retrieve only publicly and legally accessible full text, preserve
source URLs and attribution, and feed extracted passages into a bounded comparison
pipeline. Paywalled or inaccessible sources must be labelled as metadata/snippet-only.

## Configuration

Copy `.env.example` to `.env` and configure keys. Load environment variables with
your preferred deployment configuration (for local development, install
`python-dotenv` and call `load_dotenv()`, or export variables in the shell).
Never commit real API keys.

## Offline tests

Run:

```bash
python -m unittest tests.test_online_search -v
```

## Offline tests

Run `python -m unittest tests.test_online_search tests.test_web_comparison -v`.
