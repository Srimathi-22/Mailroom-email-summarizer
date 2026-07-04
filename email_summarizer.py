"""
Email Summarizer - Two Agent System
-------------------------------------
Agent 1 (Summarizer): Uses TextRank (graph-based unsupervised ML algorithm)
                       to rank sentences by importance and pick the best summary.
Agent 2 (Critic):      Uses sentence embeddings to check if the summary covers
                       the key content of the original email. If coverage is
                       too low, it asks the Summarizer to include more sentences.

This shows two distinct ML techniques working together:
  - TextRank (graph ranking, like Google's PageRank applied to sentences)
  - Embedding similarity (semantic search / faithfulness scoring)
"""

import re
import numpy as np
import networkx as nx
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ---------- Helper: split email into sentences ----------
def split_sentences(text):
    # Remove common email headers like "Subject:" line, keep rest
    text = re.sub(r"^Subject:.*\n", "", text, flags=re.MULTILINE)
    # Basic sentence splitter (handles ., !, ? followed by space/newline)
    sentences = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
    sentences = [s.strip() for s in sentences if len(s.strip()) > 15]
    return sentences


# ---------- Agent 1: Summarizer (TextRank) ----------
class SummarizerAgent:
    def __init__(self, model):
        self.model = model

    def summarize(self, sentences, num_sentences=3):
        if len(sentences) <= num_sentences:
            return sentences

        # Embed each sentence
        embeddings = self.model.encode(sentences, convert_to_numpy=True, normalize_embeddings=True)

        # Build similarity graph between sentences
        sim_matrix = cosine_similarity(embeddings)
        np.fill_diagonal(sim_matrix, 0)  # a sentence isn't similar to itself for ranking purposes

        graph = nx.from_numpy_array(sim_matrix)
        scores = nx.pagerank(graph)  # TextRank = PageRank applied to sentence similarity graph

        # Rank sentences by score, but keep original order in final summary
        ranked_idx = sorted(scores, key=scores.get, reverse=True)[:num_sentences]
        ranked_idx = sorted(ranked_idx)  # restore original order for readability

        summary = [sentences[i] for i in ranked_idx]
        return summary


# ---------- Agent 2: Critic (faithfulness / coverage checker) ----------
class CriticAgent:
    def __init__(self, model, threshold=0.55):
        self.model = model
        self.threshold = threshold

    def score(self, original_sentences, summary_sentences):
        """
        For each original sentence, check if ANY summary sentence covers it well
        (high embedding similarity). Coverage = fraction of original sentences
        that are 'represented' in the summary.
        """
        orig_emb = self.model.encode(original_sentences, convert_to_numpy=True, normalize_embeddings=True)
        summ_emb = self.model.encode(summary_sentences, convert_to_numpy=True, normalize_embeddings=True)

        sim_matrix = cosine_similarity(orig_emb, summ_emb)
        best_match_per_sentence = sim_matrix.max(axis=1)  # best coverage score per original sentence

        coverage_score = float(np.mean(best_match_per_sentence))
        return coverage_score

    def review(self, original_sentences, summary_sentences):
        coverage = self.score(original_sentences, summary_sentences)
        passed = coverage >= self.threshold
        return passed, coverage


# ---------- Orchestration: Summarizer + Critic loop ----------
def run_pipeline(email_text, model, max_sentences=3, max_retries=2):
    sentences = split_sentences(email_text)
    summarizer = SummarizerAgent(model)
    critic = CriticAgent(model)

    num_sentences = max_sentences
    for attempt in range(1, max_retries + 2):
        summary = summarizer.summarize(sentences, num_sentences=num_sentences)
        passed, coverage = critic.review(sentences, summary)

        print(f"\nAttempt {attempt}: {num_sentences} sentences -> coverage score = {coverage:.3f}")

        if passed or attempt == max_retries + 1:
            return summary, coverage, passed

        # Critic rejected it - ask summarizer to include more sentences next round
        num_sentences += 2

    return summary, coverage, passed


def main():
    with open("sample_email.txt", "r", encoding="utf-8") as f:
        email_text = f.read()

    print("Loading embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("\nRunning Summarizer + Critic pipeline...")
    summary, coverage, passed = run_pipeline(email_text, model)

    print("\n" + "=" * 50)
    print("FINAL SUMMARY:")
    print("=" * 50)
    for i, s in enumerate(summary, 1):
        print(f"{i}. {s}")

    print(f"\nCritic verdict: {'APPROVED' if passed else 'BEST EFFORT (did not fully pass threshold)'}")
    print(f"Faithfulness/coverage score: {coverage:.3f}")


if __name__ == "__main__":
    main()
