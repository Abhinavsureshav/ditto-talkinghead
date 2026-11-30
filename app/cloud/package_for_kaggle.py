"""Create a lightweight upload bundle (~2 MB) for Kaggle without checkpoints or .venv."""

from __future__ import annotations

from pathlib import Path
import zipfile


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    out_zip = repo_root / "tmp" / "ditto_cloud_bundle.zip"
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    include_files: list[Path] = []
    for p in (repo_root / "app").rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts and p.name != ".env":
            include_files.append(p)

    for rel in (
        "example/custom_character.jpg",
        "example/realistic_avatar.png",
        "example/realistic_example.png",
        "example/new_avatar.png",
        "example/voice-preview.wav",
    ):
        p = repo_root / rel
        if p.is_file():
            include_files.append(p)

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in include_files:
            arcname = file_path.relative_to(repo_root).as_posix()
            zf.write(file_path, arcname)

    size_mb = out_zip.stat().st_size / (1024**2)
    print(f"Created {out_zip} ({len(include_files)} files, {size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
