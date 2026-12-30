from __future__ import annotations
import csv, hashlib, json, re, time
from pathlib import Path
from typing import Any
from pypdf import PdfReader
from docx import Document

SUPPORTED = {".pdf", ".docx", ".csv"}

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def _text_chunks(text: str, max_words: int = 180, overlap: int = 25):
    words = text.split()
    if not words:
        return []
    result, start = [], 0
    while start < len(words):
        end = min(start + max_words, len(words))
        part = " ".join(words[start:end]).strip()
        if part:
            result.append(part)
        if end == len(words):
            break
        start = max(start + 1, end - overlap)
    return result

def extract_file(path: Path, metadata: dict[str, Any]):
    rows = []
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            for chunk_number, chunk in enumerate(_text_chunks(text)):
                rows.append((page_number, None, chunk_number, chunk))
    elif suffix == ".docx":
        document = Document(str(path))
        text = "\n".join(p.text for p in document.paragraphs if p.text.strip())
        for chunk_number, chunk in enumerate(_text_chunks(text)):
            rows.append((1, None, chunk_number, chunk))
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row_number, row in enumerate(csv.DictReader(handle), start=2):
                text = "; ".join(f"{key}: {value}" for key, value in row.items() if value not in (None, ""))
                rows.append((1, row_number, row_number - 2, text))
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    output = []
    for page, row_number, chunk_number, text in rows:
        locator = f"{path.name}|{page}|{row_number}|{chunk_number}|{text}"
        stable_id = hashlib.sha256(locator.encode("utf-8")).hexdigest()[:24]
        output.append({
            "id": stable_id,
            "text": text,
            "metadata": {
                **metadata,
                "source": path.name,
                "page": page,
                "row_number": row_number,
                "chunk_number": chunk_number,
                "file_hash": metadata["file_hash"],
                "doc_type": suffix.lstrip("."),
            },
        })
    return output

def ingest_corpus(data_dir: str | Path, index_dir: str | Path):
    started = time.perf_counter()
    data_dir, index_dir = Path(data_dir), Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    manifest_path, chunks_path = index_dir / "manifest.json", index_dir / "chunks.jsonl"
    old_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    old_chunks = {}
    if chunks_path.exists():
        for line in chunks_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                old_chunks.setdefault(item["metadata"]["source"], []).append(item)
    catalog_path = data_dir / "document_catalog.json"
    catalog = {item["file"]: item for item in json.loads(catalog_path.read_text(encoding="utf-8"))} if catalog_path.exists() else {}
    current_files = sorted(p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)
    new_manifest, all_chunks = {}, []
    skipped, reindexed, skipped_names = 0, 0, []
    for path in current_files:
        rel = path.relative_to(data_dir).as_posix()
        file_hash = sha256_file(path)
        previous = old_manifest.get(rel)
        if previous and previous.get("file_hash") == file_hash and rel in old_chunks:
            file_chunks = old_chunks[rel]
            skipped += 1
            skipped_names.append(rel)
        else:
            meta = catalog.get(path.name, {})
            meta = {**meta, "file_hash": file_hash}
            file_chunks = extract_file(path, meta)
            reindexed += 1
        all_chunks.extend(file_chunks)
        new_manifest[rel] = {"file_hash": file_hash, "chunk_ids": [c["id"] for c in file_chunks], "chunks": len(file_chunks)}
    # Atomically replace index artifacts.
    tmp_chunks = chunks_path.with_suffix(".tmp")
    tmp_chunks.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in all_chunks), encoding="utf-8")
    tmp_chunks.replace(chunks_path)
    tmp_manifest = manifest_path.with_suffix(".tmp")
    tmp_manifest.write_text(json.dumps(new_manifest, indent=2), encoding="utf-8")
    tmp_manifest.replace(manifest_path)
    return {
        "files": len(current_files), "chunks": len(all_chunks), "skipped": skipped,
        "reindexed": reindexed, "skipped_files": skipped_names,
        "seconds": round(time.perf_counter() - started, 4),
        "manifest_path": str(manifest_path), "chunks_path": str(chunks_path),
    }

def load_chunks(index_dir: str | Path):
    path = Path(index_dir) / "chunks.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
