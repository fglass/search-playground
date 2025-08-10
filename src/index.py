"""
- Index `product.csv` into local Solr instance
"""

import pandas as pd
from pathlib import Path
from usearch.index import Index, Matches, BatchMatches

from src import modern_bert


INDEX_PATH = Path("data/index/product.usearch")


def _index(n: int = 50, persist: bool = False) -> tuple[Index, dict[int, str]]:
    index = Index(
        ndim=768,
        metric="cos",
        dtype="f32",
        path=INDEX_PATH,
        # connectivity=16,  # How frequent should the connections in the graph be, optional
        # expansion_add=128,  # Control the recall of indexing, optional
        # expansion_search=64,  # Control the quality of search, optional
    )

    product_df = pd.read_csv("data/WANDS/product.csv", sep="\t")
    print(f"Loaded {len(product_df)} products")

    product_df["text"] = (
        product_df["product_name"].fillna("")
        + " - "
        + product_df["product_description"].fillna("")
    )

    doc_mapping = dict(zip(product_df["product_id"], product_df["text"]))

    texts = list(doc_mapping.values())
    texts = texts[:n]

    if len(index) == 0:
        embeddings = modern_bert.encode(texts)
        print(f"Encoded {len(texts)} texts")

        index.add(keys=list(doc_mapping.keys())[:n], vectors=embeddings)
        print(f"Indexed {len(texts)} texts")

    print("Loaded index of size:", len(index))

    if persist:
        index.save()
        print(f"Index saved to `{INDEX_PATH}`")

    return index, doc_mapping


def _search(
    index: Index, doc_mapping: dict[int, str], query: str
) -> Matches | BatchMatches:
    query_embedding = modern_bert.encode([query])[0]

    matches = index.search(query_embedding, count=10)

    print(f"Found {len(matches)} matches for '{query}':")

    for i, match in enumerate(matches):
        parts = doc_mapping[match.key].split(" - ")
        name = parts[0]
        description = " - ".join(parts[1:]) if len(parts) > 2 else parts[1]

        print(f"\t{i + 1}: {name}, Score: {1 - match.distance:.3f}")
        if description:
            print(f"\t\t{description}")

    return matches


if __name__ == "__main__":
    idx, doc_mapping = _index(persist=False)
    _search(idx, doc_mapping, "bird")
