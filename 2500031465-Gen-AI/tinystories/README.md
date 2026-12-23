# TinyStories Corpus (Original Starter Edition)

This is a small, original English story corpus created for experimentation with generative-AI projects.

## Files
- `tinystories.jsonl`: one JSON object per line; fields are `id`, `title`, `text`, `theme`, and `language`.
- `tinystories.txt`: plain-text version, one story per numbered entry.

## Dataset facts
- Number of stories: 50
- Language: English
- Content: short, child-friendly fictional stories
- Themes: kindness, nature, patience, curiosity, teamwork, creativity, and related topics
- Provenance: newly written synthetic/original examples; not the official TinyStories dataset and not copied from it.

## Suggested uses
- Text generation experiments
- Prompting and few-shot examples
- Tokenization and preprocessing practice
- Small-scale fine-tuning experiments (with appropriate validation)
- Retrieval-augmented generation with `tinystories_rag.py`

## Important limitations
This starter corpus is intentionally small. It is not sufficient by itself to train a capable language model from scratch. For fine-tuning, split examples into train/validation/test sets, inspect quality, deduplicate, and check the model and platform's data-format requirements.
