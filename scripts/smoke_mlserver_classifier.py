import argparse

import httpx
import numpy as np


def string_tensor(name: str, values: list[str]) -> dict[str, str | list[int] | list[str]]:
    return {"name": name, "datatype": "BYTES", "shape": [len(values)], "data": values}


def infer(
    client: httpx.Client,
    model: str,
    inputs: list[dict],
    output_name: str,
    shape: list[int],
) -> np.ndarray:
    response = client.post(f"/v2/models/{model}/infer", json={"inputs": inputs})
    response.raise_for_status()
    (output,) = response.json()["outputs"]
    if (
        output["name"] != output_name
        or output["datatype"] != "FP32"
        or output["shape"] != shape
        or len(output["data"]) != np.prod(shape)
    ):
        raise ValueError(f"Unexpected {model} output schema")
    values = np.asarray(output["data"], dtype=np.float32)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError(f"Expected flat finite values from {model}")
    return values.reshape(shape)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check SPECTER3 and Ettin on the MLServer V2 API.")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    args = parser.parse_args()
    with httpx.Client(base_url=args.url, timeout=120, trust_env=False) as client:
        for name in ("specter3-small", "ettin-reranker-32m"):
            client.get(f"/v2/models/{name}/ready").raise_for_status()
        query = "Methods for recycling spent lithium-ion batteries"
        embeddings = infer(
            client,
            "specter3-small",
            [string_tensor("text", [query, "Wind turbine blade design"])],
            "embeddings",
            [2, 640],
        )
        if not np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5):
            raise ValueError("Expected normalized SPECTER3 embeddings")
        scores = infer(
            client,
            "ettin-reranker-32m",
            [
                string_tensor("query", [query, query]),
                string_tensor("title", ["Battery recycling", "Wind turbine blade design"]),
                string_tensor(
                    "abstract",
                    [
                        "Recovery of lithium and nickel from spent batteries.",
                        "A wind turbine with carbon fibre blades.",
                    ],
                ),
            ],
            "scores",
            [2],
        )
        print(f"SPECTER3 embeddings: {embeddings.shape}")
        print(f"Ettin raw scores: {scores.tolist()}")


if __name__ == "__main__":
    main()
