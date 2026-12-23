import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "tinystories" / "tinystories.jsonl"
ENV_FILE = ROOT / "samplellm" / ".env"


class BM25:
    def __init__(self, documents: list[str]):
        self.documents = [tokenize(document) for document in documents]
        self.document_count = len(documents)
        self.average_length = (
            sum(len(document) for document in self.documents) / self.document_count
            if self.document_count
            else 0
        )
        self.document_frequency = {}
        for document in self.documents:
            for term in set(document):
                self.document_frequency[term] = self.document_frequency.get(term, 0) + 1

    def search(self, query: str, limit: int = 3) -> list[tuple[int, float]]:
        query_terms = tokenize(query)
        scores = []
        for index, document in enumerate(self.documents):
            term_counts = {}
            for term in document:
                term_counts[term] = term_counts.get(term, 0) + 1

            score = 0.0
            document_length = len(document)
            for term in set(query_terms):
                frequency = term_counts.get(term, 0)
                if frequency == 0:
                    continue
                document_frequency = self.document_frequency.get(term, 0)
                inverse_document_frequency = math.log(
                    1
                    + (
                        (self.document_count - document_frequency + 0.5)
                        / (document_frequency + 0.5)
                    )
                )
                normalization = 1.2 * (
                    1 - 0.75 + 0.75 * document_length / max(self.average_length, 1)
                )
                score += inverse_document_frequency * (
                    frequency * 2.2 / (frequency + normalization)
                )

            if score > 0:
                scores.append((index, score))

        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:limit]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def load_stories(dataset_path: Path) -> list[dict]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    stories = []
    with dataset_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                story = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {dataset_path}: {error}"
                ) from error

            missing_fields = {"id", "title", "text", "theme", "language"} - story.keys()
            if missing_fields:
                raise ValueError(
                    f"Story on line {line_number} is missing fields: "
                    f"{', '.join(sorted(missing_fields))}"
                )
            stories.append(story)

    if not stories:
        raise ValueError(f"Dataset contains no stories: {dataset_path}")
    return stories


def retrieve(stories: list[dict], index: BM25, query: str, top_k: int) -> list[dict]:
    return [
        {"story": stories[index], "score": score}
        for index, score in index.search(query, top_k)
    ]


def build_prompt(query: str, matches: list[dict]) -> str:
    context = "\n\n".join(
        (
            f"[Story {position}] ID: {match['story']['id']}\n"
            f"Title: {match['story']['title']}\n"
            f"Theme: {match['story']['theme']}\n"
            f"Text: {match['story']['text']}"
        )
        for position, match in enumerate(matches, start=1)
    )
    return (
        "Answer the user's question using only the provided stories. "
        "If the stories do not contain enough information, say that clearly. "
        "Keep the answer child-friendly and concise. Cite supporting stories "
        "by title and ID.\n\n"
        f"Retrieved context:\n{context}\n\n"
        f"Question: {query}"
    )


def answer_query(client: genai.Client, model: str, query: str, matches: list[dict]) -> str:
    response = client.models.generate_content(
        model=model,
        contents=build_prompt(query, matches),
    )
    return response.text or ""


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ask questions about the TinyStories corpus with RAG."
    )
    parser.add_argument("question", nargs="*", help="Question to answer")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--model", default=os.getenv("RAG_MODEL", "gemini-3.5-flash-lite"))
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    load_dotenv(ENV_FILE)
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print(
            f"[!] GEMINI_API_KEY was not found. Add it to {ENV_FILE}",
            file=sys.stderr,
        )
        return 1

    stories = load_stories(args.dataset)
    searchable_text = [
        f"{story['title']} {story['theme']} {story['text']}" for story in stories
    ]
    index = BM25(searchable_text)
    client = genai.Client(api_key=api_key)

    question = " ".join(args.question).strip()
    while not question:
        try:
            question = input("Question: ").strip()
        except EOFError:
            return 0

    matches = retrieve(stories, index, question, args.top_k)
    if not matches:
        print("No relevant stories were found.")
        return 0

    print("\nRetrieved stories:")
    for position, match in enumerate(matches, start=1):
        story = match["story"]
        print(f"{position}. {story['title']} ({story['id']})")

    print("\nAnswer:")
    try:
        print(answer_query(client, args.model, question, matches))
    except Exception as error:
        print(f"[!] Gemini request failed: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
