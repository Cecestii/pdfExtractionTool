"""Sequential, isolated model comparisons on identical PDF pages."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean
from tempfile import mkdtemp
from urllib.parse import urlsplit
from urllib.request import urlopen

from .dependencies import fitz
from .inference import process_page
from .loading import timed_model
from .metrics import compare
from .pdf import ConversionSession, document_directory


def validate_local_models(base_url: str, models) -> None:
    """Check vision metadata on local LM Studio servers when available."""
    url = urlsplit(base_url)
    if url.hostname not in {"localhost", "127.0.0.1", "::1"} or url.path.rstrip("/") != "/v1":
        return
    endpoint = url._replace(path="/api/v1/models", query="", fragment="").geturl()
    try:
        with urlopen(endpoint, timeout=3) as response:
            catalog = json.load(response)["models"]
    except (OSError, ValueError, KeyError, TypeError):
        print("Capacità visive non verificabili tramite LM Studio.")
        return
    if not isinstance(catalog, list):
        return
    for entry in catalog:
        if not isinstance(entry, dict) or entry.get("key") not in models:
            continue
        capabilities = entry.get("capabilities") or {}
        if entry.get("type") == "embedding" or capabilities.get("vision") is False:
            raise ValueError(f"{entry['key']} non supporta immagini. Scegli un VLM.")


def benchmark(pdf: Path, pages: range, models, config, client, output: Path, reference_dir=None, measure_load=False):
    references = {}
    with fitz.open(pdf) as doc:
        for page in pages:
            if reference_dir is None:
                text = doc[page - 1].get_text()
                text = "\n".join(line for line in text.splitlines() if not any(
                    term.lower() in line.lower() for term in config.ignore_patterns))
            else:
                text = (reference_dir / f"{page}.md").read_text(encoding="utf-8")
            references[page] = text

        root = output / "benchmarks" / document_directory(output, pdf).name
        root.mkdir(parents=True, exist_ok=True)
        run = Path(mkdtemp(prefix="run-", dir=root))
        settings = asdict(config)
        settings.pop("model_id")
        report = {
            "reference": "markdown" if reference_dir else "pdf_text",
            "settings": settings,
            "models": [],
        }
        success = True
        for index, model in enumerate(models, 1):
            folder = run / str(index)
            folder.mkdir()
            session = ConversionSession()
            with timed_model(client, model, measure_load) as (identifier, load_seconds):
                model_config = replace(config, model_id=identifier)
                rows = []
                for page in pages:
                    row = {"page": page, "similarity": None}
                    requests = []
                    start = time.perf_counter()
                    try:
                        markdown = process_page(doc, page - 1, folder, client, model_config, session,
                                                request_times=requests)
                    except Exception as exc:
                        row["error"] = type(exc).__name__
                        print(f"{model}, pagina {page}: {exc}")
                        success = False
                    row["seconds"] = time.perf_counter() - start
                    row["request_seconds"] = sum(requests)
                    row["attempts"] = len(requests)
                    if "error" not in row:
                        (folder / f"{page}.md").write_text(markdown, encoding="utf-8")
                        row.update(compare(references[page], markdown, reference_dir is not None))
                    rows.append(row)

            elapsed = sum(row["seconds"] for row in rows)
            completed = sum("error" not in row for row in rows)
            scores = [row["similarity"] for row in rows if row["similarity"] is not None]
            maths = [r["formula_similarity"] for r in rows if r.get("formula_similarity") is not None]
            result = {
                "load_seconds": load_seconds,
                "request_seconds": sum(r["request_seconds"] for r in rows),
                "mean_formula_similarity": mean(maths) if maths else None,
                "formula_pages": len(maths),
                "model": model, "directory": folder.name, "pages": rows,
                "completed": completed, "failed": len(rows) - completed,
                "seconds": elapsed, "pages_per_minute": 60 * completed / elapsed if elapsed else 0,
                "scored": len(scores), "mean_similarity": mean(scores) if scores else None,
            }
            report["models"].append(result)
            score = f"{mean(scores):.1%}" if scores else "n/d"
            print(f"{model} | {completed}/{len(rows)} pagine | "
                  f"{result['pages_per_minute']:.2f} pag/min | similarità {score} ({len(scores)} pagine)")
            if maths:
                print(f"Formule: {mean(maths):.1%} su {len(maths)} pagine")
            if load_seconds is not None:
                print(f"Caricamento: {load_seconds:.2f} s")
            print(f"Richieste VLM: {result['request_seconds']:.2f} s")
            path = run / "report.json"
            path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Report: {path}")
        return success
