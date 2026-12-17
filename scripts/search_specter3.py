import argparse
import json
from pathlib import Path

DEFAULT_CORPUS = Path("data/processed/epo_english_v1/patents_search.parquet")


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Search a local corpus with SPECTER3 Small.")
    parser.add_argument("--query", required=True, help="Query text to rank patents against.")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=_positive_int, default=4)
    parser.add_argument("--limit", type=_positive_int, default=32, help="Documents to encode.")
    parser.add_argument("--top-k", type=_positive_int, default=5, help="Results to return.")
    args = parser.parse_args(argv)
    query = args.query.strip()
    if not query:
        parser.error("--query must contain text")

    import polars as pl

    patents = (
        pl.scan_parquet(args.corpus)
        .select("publication_id", "title", "abstract")
        .head(args.limit)
        .collect()
        .to_dicts()
    )
    if not patents:
        print("[]")
        return

    from src.ml.specter3 import DEFAULT_MODEL_PATH, Specter3Small

    encoder = Specter3Small(
        args.model_path or DEFAULT_MODEL_PATH, device=args.device, batch_size=args.batch_size
    )
    query_vector = encoder.encode_queries([query])[0]
    documents = [(patent["title"], patent["abstract"]) for patent in patents]
    scores = encoder.encode_documents(documents) @ query_vector
    ranked = sorted(range(len(patents)), key=lambda index: -scores[index])[: args.top_k]
    print(
        json.dumps(
            [
                {
                    "publication_id": patents[index]["publication_id"],
                    "title": patents[index]["title"],
                    "score": float(scores[index]),
                }
                for index in ranked
            ],
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
