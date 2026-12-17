import shutil
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock
from mlflow.artifacts import download_artifacts


def cached_model_path(cache_dir: Path, tracking_uri: str, version_uri: str) -> Path:
    key = sha256(f"{tracking_uri}\0{version_uri}".encode()).hexdigest()
    cache_dir = cache_dir.resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / key
    with FileLock(cache_dir / f"{key}.lock"):
        if (target / "MLmodel").is_file():
            return target

        prefix = f".download-{key}-"
        for stale in cache_dir.glob(f"{prefix}*"):
            shutil.rmtree(stale)
        with TemporaryDirectory(prefix=prefix, dir=cache_dir) as temporary:
            downloaded = Path(
                download_artifacts(
                    artifact_uri=version_uri, dst_path=temporary, tracking_uri=tracking_uri
                )
            ).resolve()
            if not downloaded.is_relative_to(temporary) or not (downloaded / "MLmodel").is_file():
                raise ValueError("MLflow download did not produce the expected model directory")
            if target.exists():
                shutil.rmtree(target)
            downloaded.rename(target)
    return target
