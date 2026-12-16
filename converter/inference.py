from __future__ import annotations

import random
import sys
import time
from pathlib import Path

from .config import ConversionConfig, SYSTEM_PROMPT
from .dependencies import OpenAI, fitz
from .markdown import clean_markdown_fences, convert_to_obsidian_callouts
from .pdf import ConversionSession, extract_individual_images, render_full_page_base64


def is_transient_error(exc: Exception) -> bool:
    """Distingue errori transitori (timeout, rete, 429, 5xx) da errori permanenti (400, 401, 404)."""
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code in (408, 429) or status_code >= 500
    exc_name = type(exc).__name__.lower()
    if any(k in exc_name for k in ("timeout", "connection", "ratelimit", "internalserver", "apiconnection")):
        return True
    msg = str(exc).lower()
    return any(k in msg for k in ("timed out", "timeout", "connection", "502", "503", "504", "429", "reset by peer"))


class EmptyResponseError(ValueError):
    """Il modello non ha restituito Markdown utilizzabile."""


def process_page(
    doc: fitz.Document,
    page_idx: int,
    book_dir: Path,
    client: OpenAI,
    config: ConversionConfig,
    session: ConversionSession | None = None,
    *, request_times: list[float] | None = None,
) -> str:
    """Elabora una singola pagina PDF inviandola al VLM con retry selettivo (Full Jitter) ed export GFM/Obsidian."""
    page_num = page_idx + 1
    page = doc.load_page(page_idx)

    images_dir = book_dir / "images"
    # Una pagina fallita può avere già registrato le figure nella cache globale.
    extracted_imgs = []
    if session is not None and session.reuse_images:
        extracted_imgs = sorted(path.name for path in images_dir.glob(f"pag_{page_num}_fig_*.png"))
    if not extracted_imgs:
        extracted_imgs = extract_individual_images(page, page_num, images_dir, session)
    base64_img = render_full_page_base64(page, config.dpi, config.max_dim)

    if extracted_imgs:
        figure_list_str = "\n".join(f"- images/{fn}" for fn in extracted_imgs)
        figure_clause = (
            f"FIGURE DISPONIBILI PER QUESTA SLIDE ({len(extracted_imgs)} file estratti):\n"
            f"{figure_list_str}\n"
            "Usa ESCLUSIVAMENTE questi percorsi esatti nei tag ![...](images/nome_file.png). "
            "Associa ciascuna figura al punto corrispondente del testo."
        )
    else:
        figure_clause = (
            "FIGURE DISPONIBILI: Nessuna immagine raster estratta per questa slide. "
            "NON generare alcun tag ![...](images/...). Se sono presenti diagrammi o schemi nella slide, "
            "descrivili a parole nel testo o con un blocco '> **Schema grafico:**'."
        )

    text_hint = ""
    raw_text = page.get_text("text").strip()
    if raw_text:
        clean_raw_lines = [
            line.strip()
            for line in raw_text.splitlines()
            if line.strip() and not any(p.lower() in line.lower() for p in config.ignore_patterns)
        ]
        clean_raw_text = "\n".join(clean_raw_lines)
        if clean_raw_text:
            text_hint = (
                "TESTO DIGITALE ESTRATTO DAL PDF (traccia OCR di supporto; "
                "dai priorità visiva all'immagine in caso di formule ambigue):\n"
                f"\"\"\"\n{clean_raw_text}\n\"\"\""
            )

    # Inserimento parti dinamiche nel messaggio utente per mantenere invariante SYSTEM_PROMPT (KV Prefix Cache)
    user_text_parts = [f"Trascrivi integralmente e con rigore ingegneristico la slide {page_num}:", figure_clause]
    if text_hint:
        user_text_parts.append(text_hint)
    user_prompt_text = "\n\n".join(user_text_parts)

    last_error: Exception | None = None
    for attempt in range(1 + config.retries):
        try:
            started = time.perf_counter()
            try:
                response = client.chat.completions.create(
                    model=config.model_id,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": user_prompt_text},
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_img}"}},
                            ],
                        },
                    ],
                    temperature=0.0,
                    max_tokens=config.max_tokens,
                    timeout=config.timeout,
                )
            finally:
                if request_times is not None:
                    request_times.append(time.perf_counter() - started)
            if not response.choices:
                raise EmptyResponseError("Nessuna risposta dal modello")
            choice = response.choices[0]
            if getattr(choice, "finish_reason", None) == "length":
                raise ValueError("Risposta troncata. Aumenta --max-tokens e riprova.")
            raw_md = choice.message.content or ""
            clean_md = clean_markdown_fences(raw_md)

            if not clean_md:
                raise EmptyResponseError("Risposta vuota dopo la pulizia del Markdown")

            missing_imgs = [fn for fn in extracted_imgs if f"images/{fn}" not in clean_md]
            if missing_imgs:
                clean_md += "\n\n### Schemi e figure della slide:\n"
                for m_img in missing_imgs:
                    clean_md += f"\n![Figura tecnica](images/{m_img})\n"

            if config.output_format == "obsidian":
                clean_md = convert_to_obsidian_callouts(clean_md)

            return clean_md
        except Exception as e:
            last_error = e
            if attempt < config.retries and (isinstance(e, EmptyResponseError) or is_transient_error(e)):
                cap = min(30.0, (2 ** attempt) + random.uniform(0.0, 1.0))
                time.sleep(random.uniform(0.5, max(0.5, cap)))
            else:
                raise last_error

    raise ValueError("--retries deve essere non negativo")


def worker_task(
    pdf_path: Path,
    page_idx: int,
    book_dir: Path,
    client: OpenAI,
    config: ConversionConfig,
    session: ConversionSession,
) -> tuple[int, str]:
    """Task eseguito in parallelo dal ThreadPool: apre un proprio handle fitz thread-safe."""
    page_num = page_idx + 1
    doc = fitz.open(pdf_path)
    try:
        res = process_page(doc, page_idx, book_dir, client, config, session)
        return page_num, res
    finally:
        doc.close()


def resolve_active_lm_studio_url(requested_url: str) -> str:
    """Se l'URL predefinito non risponde, tenta automaticamente porte comuni (1234, 1235)."""
    import urllib.request
    candidate_urls = [requested_url]
    if "1234" in requested_url:
        candidate_urls.append(requested_url.replace("1234", "1235"))
    elif "1235" in requested_url:
        candidate_urls.append(requested_url.replace("1235", "1234"))

    for u in candidate_urls:
        try:
            req = urllib.request.Request(f"{u.rstrip('/')}/models", headers={"User-Agent": "pipeline"})
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                if resp.status == 200:
                    return u
        except Exception:
            continue
    return requested_url


def check_lm_studio_connection(url: str, model_id: str, client: OpenAI) -> str:
    """Verifica rapida della connessione a LM Studio prima di avviare il processo e valida il modello."""
    try:
        models = client.models.list()
        avail_ids = [m.id for m in models.data]
        if model_id in avail_ids:
            print(f"✓ Connessione a LM Studio OK (Modello: {model_id})")
            return model_id
        matching = [m_id for m_id in avail_ids if "qwen3" in m_id.lower() or "vl" in m_id.lower()]
        if matching:
            print(f"[i] Modello esatto '{model_id}' non nell'elenco, selezionato automaticamente '{matching[0]}'")
            return matching[0]

        print(f"[!] Attenzione: Il modello '{model_id}' non risulta caricato in LM Studio.", file=sys.stderr)
        print(f"    Modelli rilevati: {avail_ids}", file=sys.stderr)
        print(f"    Proseguo ugualmente con '{model_id}'.", file=sys.stderr)
        return model_id
    except Exception as e:
        print(f"[!] Errore connessione a LM Studio ({url}): {e}", file=sys.stderr)
        print("    Assicurati che LM Studio sia aperto e con il server locale avviato (porta 1234 o 1235).", file=sys.stderr)
        return model_id
