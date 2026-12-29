"""Helper para baixar um arquivo de pesos de um repositório do Hugging Face Hub.

O projeto não baixa pesos sozinho. O padrão de configs/default.yaml é
weights/footballdetm2.pt, que não vem no repositório: coloque o arquivo nesse caminho ou
aponte detection.model_path para outro arquivo. Este script só baixa o que for pedido com
--hf-repo e --filename, para --dest (padrão weights/). Ele não baixa pesos de keypoints do
campo (calibration.keypoints_model_path).
"""

from __future__ import annotations

import argparse
from pathlib import Path


def download_from_huggingface(repo_id: str, filename: str, dest_dir: Path) -> Path:
    """Download a model weight file from Hugging Face Hub."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Install optional weights dependencies first: pip install -e '.[weights]'"
        ) from exc

    dest_dir.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(dest_dir),
    )
    return Path(downloaded)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download custom football model weights.")
    parser.add_argument("--hf-repo", help="Hugging Face repo ID (e.g. user/football-yolo)")
    parser.add_argument("--filename", default="best.pt", help="Weight filename inside the repo")
    parser.add_argument("--dest", default="weights", help="Destination directory")
    args = parser.parse_args()

    if not args.hf_repo:
        parser.print_help()
        print("\nExemplo de uso:")
        print("  python scripts/download_weights.py --hf-repo <org/repo> --filename best.pt")
        return

    out = download_from_huggingface(args.hf_repo, args.filename, Path(args.dest))
    print(f"Peso salvo em: {out}")


if __name__ == "__main__":
    main()
