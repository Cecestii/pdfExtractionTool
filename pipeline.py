from __future__ import annotations

import argparse
import concurrent.futures
import sys
import time
from dataclasses import replace
from pathlib import Path

from converter.config import (
    ConversionConfig, DEFAULT_API_KEY, DEFAULT_DPI_RENDER, DEFAULT_IGNORE_PATTERNS,
    DEFAULT_LM_STUDIO_URL, DEFAULT_MAX_DIM, DEFAULT_MAX_TOKENS, DEFAULT_MODEL_ID,
    DEFAULT_OUTPUT_DIR, DEFAULT_RETRIES, DEFAULT_TIMEOUT, DEFAULT_WORKERS,
    MAX_CONSECUTIVE_FAILURES, SYSTEM_PROMPT,
)
from converter.dependencies import Image, OpenAI, fitz, tqdm
from converter.inference import (
    check_lm_studio_connection, is_transient_error, process_page,
    resolve_active_lm_studio_url, worker_task,
)
from converter.markdown import (
    _write_page_record, clean_markdown_fences, consolidate_markdown_pages,
    convert_to_obsidian_callouts, fix_image_links, get_processed_pages,
    repair_markdown_directory,
)
from converter.pdf import ConversionSession, document_directory
from embed_images import embed_file


def parse_arguments(argv: list[str] | None = None):
    """Supporta sia flag moderni sia argomenti posizionali legacy."""
    parser = argparse.ArgumentParser(
        description="Estrae testo, formule LaTeX e immagini da slide PDF usando Qwen 3-VL (8B) via LM Studio."
    )
    parser.add_argument("pdf", type=str, nargs="?", default=None, help="Percorso del file PDF da elaborare.")
    parser.add_argument("start", type=int, nargs="?", default=None, help="Pagina iniziale (opzionale).")
    parser.add_argument("end", type=int, nargs="?", default=None, help="Pagina finale (opzionale).")
    parser.add_argument("--start-page", type=int, dest="flag_start", default=None, help="Pagina iniziale.")
    parser.add_argument("--end-page", type=int, dest="flag_end", default=None, help="Pagina finale.")
    parser.add_argument("--output-dir", "-o", type=str, default=DEFAULT_OUTPUT_DIR, help="Cartella radice di destinazione (default: ./output_markdown).")
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI_RENDER, help="DPI di render (default: 140).")
    parser.add_argument("--max-dim", type=int, default=DEFAULT_MAX_DIM, help="Tetto massimo pixel lato lungo (default: 1280).")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Limite massimo token per pagina generata (default: 2500).")
    parser.add_argument("--workers", "-w", type=int, default=DEFAULT_WORKERS, help="Numero richieste concorrenti (default: 2 per 16GB Mac).")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, help="Timeout in secondi per richiesta API (default: 90).")
    parser.add_argument("--retries", type=int, default=DEFAULT_RETRIES, help="Tentativi di retry su errore transitorio (default: 2).")
    parser.add_argument("--format", type=str, choices=["gfm", "obsidian"], default="gfm", help="Formato Markdown output: 'gfm' o 'obsidian' (callout nativi).")
    parser.add_argument("--ignore-text", type=str, default="", help="Testi o parole chiave addizionali da ignorare nei footer/header (separati da virgola).")
    parser.add_argument("--repair", type=str, default=None, metavar="PATH", help="Ripara file Markdown ed estensioni immagini in una cartella di output.")
    parser.add_argument("--url", type=str, default=DEFAULT_LM_STUDIO_URL, help="URL endpoint OpenAI/LM Studio.")
    parser.add_argument("--api-key", type=str, default=DEFAULT_API_KEY, help="API key per endpoint remoto (default: env LM_STUDIO_API_KEY / OPENAI_API_KEY o 'lm-studio').")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_ID, help="Nome modello (default: qwen3-vl-8b-instruct).")
    parser.add_argument("--force", action="store_true", help="Rielabora anche le pagine già presenti nel file di output.")

    parser.add_argument("--embed-images", action="store_true", help="Crea anche una copia .embedded.md con immagini incorporate.")
    parser.add_argument("--benchmark", nargs="+", metavar="MODEL", help="Confronta i modelli indicati sulle stesse pagine.")
    parser.add_argument("--reference-dir", type=Path, help="Trascrizioni di riferimento 1.md, 2.md, ... per il benchmark.")
    parser.add_argument("--measure-load", action="store_true", help="Cronometra il caricamento di un VLM locale non in memoria (LM Studio, contesto 4096).")
    args = parser.parse_args(argv)
    if args.measure_load and not args.benchmark:
        parser.error("--measure-load richiede --benchmark")
    if args.reference_dir and not args.benchmark:
        parser.error("--reference-dir richiede --benchmark")
    if args.benchmark and (args.embed_images or args.force or args.repair):
        parser.error("--benchmark non è compatibile con --embed-images, --force o --repair")
    if args.workers < 1 or args.retries < 0:
        parser.error("--workers deve essere positivo e --retries non negativo")
    return parser, args


def export_images(path: Path) -> int:
    result = embed_file(path, images=path.parent / "images", restricted=True)
    return int(bool(result.missing))


def main():
    parser, args = parse_arguments()

    if args.repair:
        repair_markdown_directory(Path(args.repair))
        sys.exit(0)

    if not args.pdf:
        parser.print_help()
        sys.exit(1)

    if any(m is None for m in (fitz, OpenAI, Image, tqdm)):
        print("Errore: dipendenze mancanti. Installa le dipendenze con:", file=sys.stderr)
        print("  pip install -r requirements.txt", file=sys.stderr)
        sys.exit(1)

    start_wall_time = time.time()
    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"Errore: il file PDF '{pdf_path}' non esiste.", file=sys.stderr)
        sys.exit(1)

    doc_probe = fitz.open(pdf_path)
    total_pages = len(doc_probe)
    doc_probe.close()

    start_p = args.flag_start if args.flag_start is not None else (args.start if args.start is not None else 1)
    end_p = args.flag_end if args.flag_end is not None else (args.end if args.end is not None else total_pages)

    start_p = max(1, start_p)
    end_p = min(total_pages, end_p)

    if start_p > end_p:
        print(f"Errore: pagina iniziale ({start_p}) maggiore della finale ({end_p}).", file=sys.stderr)
        sys.exit(1)

    ignore_list = list(DEFAULT_IGNORE_PATTERNS)
    if args.ignore_text:
        ignore_list.extend(p.strip() for p in args.ignore_text.split(",") if p.strip())

    print("=" * 65)
    print(f"Elaborazione PDF: {pdf_path.name}")
    print(f"Pagine da elaborare: da {start_p} a {end_p} (totale: {end_p - start_p + 1} su {total_pages})")
    workers = 1 if args.benchmark else args.workers
    print(f"Concorrenza: {workers} workers | Formato: {args.format.upper()} | Retry: {args.retries}")
    print(f"DPI: {args.dpi} | Max Dim: {args.max_dim}px | Max Tokens: {args.max_tokens} | Timeout: {args.timeout}s")
    models = ", ".join(args.benchmark or [args.model])
    print(f"Modello: {models} | Endpoint: {args.url}")
    print("=" * 65)

    config = ConversionConfig(
        model_id=args.model,
        dpi=args.dpi,
        max_dim=args.max_dim,
        timeout=args.timeout,
        retries=args.retries,
        max_tokens=args.max_tokens,
        output_format=args.format,
        ignore_patterns=tuple(ignore_list),
    )

    if args.benchmark:
        from converter.benchmark import benchmark, validate_local_models
        active_url = resolve_active_lm_studio_url(args.url)
        try:
            validate_local_models(active_url, args.benchmark)
            client = OpenAI(base_url=active_url, api_key=args.api_key, max_retries=0)
            ok = benchmark(pdf_path, range(start_p, end_p + 1), args.benchmark, config,
                           client, Path(args.output_dir), args.reference_dir, args.measure_load)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        return 0 if ok else 1

    book_folder_name = pdf_path.stem
    book_dir = document_directory(Path(args.output_dir), pdf_path)
    book_dir.mkdir(parents=True, exist_ok=True)
    out_file = book_dir / f"{book_folder_name}_estratto.md"

    had_existing_file = out_file.exists()
    processed_pages = get_processed_pages(out_file)
    if processed_pages and not args.force:
        print(f"ℹ Trovate {len(processed_pages)} pagine già presenti in '{out_file.name}'.")
        print("  Le pagine già elaborate verranno saltate (usa --force per rielaborare tutto).")

    session = ConversionSession(hash_cache_file=book_dir / ".seen_hashes", reset_cache=args.force)

    print(f"\nDestinazione: {out_file}\n")

    pages_to_process = [
        p + 1 for p in range(start_p - 1, end_p)
        if (p + 1 not in processed_pages) or args.force
    ]
    pages_skipped = (end_p - start_p + 1) - len(pages_to_process)

    if not pages_to_process:
        print("✓ Tutte le pagine richieste risultano già elaborate nel file di destinazione!")
        return export_images(out_file) if args.embed_images else 0

    active_url = resolve_active_lm_studio_url(args.url)
    client = OpenAI(base_url=active_url, api_key=args.api_key)

    config = replace(config, model_id=check_lm_studio_connection(active_url, args.model, client))
    print(f"Avvio elaborazione concorrente su {len(pages_to_process)} pagine rimanenti...\n")

    pages_done = 0
    pages_failed = 0
    consecutive_failures = 0

    active_futures: dict[concurrent.futures.Future, int] = {}
    completed_results: dict[int, tuple[bool, str]] = {}
    next_submit_idx = 0
    next_write_idx = 0
    max_window_distance = max(args.workers * 3, 4)

    def submit_next(executor_pool: concurrent.futures.ThreadPoolExecutor) -> bool:
        nonlocal next_submit_idx
        if next_submit_idx >= len(pages_to_process):
            return False
        if (next_submit_idx - next_write_idx) >= max_window_distance:
            return False
        p_num = pages_to_process[next_submit_idx]
        next_submit_idx += 1
        fut = executor_pool.submit(worker_task, pdf_path, p_num - 1, book_dir, client, config, session)
        active_futures[fut] = p_num
        return True

    pbar = tqdm(
        total=len(pages_to_process),
        desc="Elaborazione pagine",
        unit="pag",
        dynamic_ncols=True,
    )

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=args.workers)
    interrupted = False
    try:
        with open(out_file, "a", encoding="utf-8") as md_out:
            for _ in range(min(args.workers * 2, len(pages_to_process))):
                submit_next(executor)

            while active_futures or (
                next_write_idx < len(pages_to_process)
                and pages_to_process[next_write_idx] in completed_results
            ):
                if next_write_idx < len(pages_to_process):
                    target_page = pages_to_process[next_write_idx]
                    if target_page in completed_results:
                        is_success, res_md = completed_results.pop(target_page)
                        _write_page_record(md_out, target_page, is_success, res_md)
                        if is_success:
                            pbar.write(f"✓ [Salvata] Pagina {target_page}/{total_pages} completata.")
                            pages_done += 1
                        else:
                            pbar.write(f"✗ [Registrata con errore] Pagina {target_page}/{total_pages} (sarà ritentata al prossimo avvio).")
                            pages_failed += 1
                        pbar.update(1)
                        next_write_idx += 1
                        # Riempi la sliding window ora che la testa è avanzata
                        while len(active_futures) < args.workers * 2 and submit_next(executor):
                            pass
                        continue

                if not active_futures:
                    break

                done, _ = concurrent.futures.wait(
                    active_futures.keys(),
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )

                for fut in done:
                    p_num = active_futures.pop(fut)
                    try:
                        _, res_md = fut.result()
                        completed_results[p_num] = (True, res_md)
                        consecutive_failures = 0
                        pbar.write(f"  -> [Inferenza completata] Pagina {p_num}")
                    except Exception as e:
                        consecutive_failures += 1
                        pbar.write(f"✗ Errore su pagina {p_num}: {e}")
                        completed_results[p_num] = (False, f"> **[ERRORE ELABORAZIONE PAGINA {p_num}]**: {e}")

                    if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                        pbar.write(
                            f"\n[!] Circuit Breaker aperto: {consecutive_failures} errori consecutivi. "
                            "Arresto preventivo per evitare stallo su server non raggiungibile."
                        )
                        for pending_fut in list(active_futures.keys()):
                            pending_fut.cancel()
                        active_futures.clear()
                        break

                    submit_next(executor)

    except KeyboardInterrupt:
        interrupted = True
        pbar.write("\n[!] Ricevuto segnale di interruzione (Ctrl+C). Arresto immediato...")
    finally:
        executor.shutdown(wait=not interrupted, cancel_futures=interrupted)
        pbar.close()

    # Se è una ripresa o un --force su file esistente, riordina e ripulisce i vecchi FAILED
    if had_existing_file and (pages_done > 0 or pages_failed > 0):
        consolidate_markdown_pages(out_file)

    elapsed = time.time() - start_wall_time
    sec_per_page = (elapsed / pages_done) if pages_done > 0 else 0
    pages_per_min = (pages_done / (elapsed / 60.0)) if elapsed > 0 else 0

    print("\n" + "=" * 65)
    print("📊 RIEPILOGO ELABORAZIONE")
    print(f"- Pagine elaborate con successo: {pages_done}")
    print(f"- Pagine saltate (già presenti): {pages_skipped}")
    print(f"- Pagine con errori:            {pages_failed}")
    print(f"- Tempo totale trascorso:       {elapsed:.1f}s")
    if pages_done > 0:
        print(f"- Velocità media:               {sec_per_page:.1f} s/pagina (~{pages_per_min:.1f} pag/min)")
    print(f"- File di output:               {out_file}")
    print("=" * 65)

    if interrupted:
        return 130
    if args.embed_images and export_images(out_file):
        return 1
    return int(pages_done != len(pages_to_process))


if __name__ == "__main__":
    sys.exit(main())
