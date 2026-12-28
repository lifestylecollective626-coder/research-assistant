# AI Research Assistant

Searches Wikipedia and arXiv, then uses an OpenAI model to write a cited answer.
Needs Python 3.10+.

```bash
pip install -r requirements.txt
export OPENAI_API_KEY="..."          # PowerShell: $env:OPENAI_API_KEY="..."
python research_assistant.py "What is quantum error correction?"
python research_assistant.py --json "What is quantum error correction?"
python -m unittest                   # offline tests, no key needed
```

Set `OPENAI_MODEL` to use a different model (default: `gpt-4o-mini`).

## Flow
validate question → LLM makes search keywords → search both sources →
LLM synthesizes JSON → citation numbers are checked → print.

## Limitations
- Citation checks confirm each number refers to a retrieved source, not that the
  source supports the claim. Open the links to verify.
- Uses Wikipedia introductions and arXiv abstracts, not full text.
- If arXiv returns fewer than 3 papers, the last keyword is dropped and the search\n  runs again, so later papers may be less specific.\n- arXiv results are ranked by relevance, so they may not be the newest work.
- arXiv papers may not be peer reviewed.
