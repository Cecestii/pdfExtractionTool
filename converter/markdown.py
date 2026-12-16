from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path

from .dependencies import Image


def clean_markdown_fences(text: str) -> str:
    """Rimuove eventuali blocchi di pensiero (<think>...</think>) e wrapper di codice spuri (```markdown) generati dal VLM."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    lines = text.strip().splitlines()
    if not lines:
        return ""
    filtered = []
    for line in lines:
        if line.strip() in ("```markdown", "```md"):
            continue
        filtered.append(line)
    if filtered and filtered[0].strip() == "```":
        filtered = filtered[1:]
    if filtered and filtered[-1].strip() == "```":
        filtered = filtered[:-1]
    return "\n".join(filtered).strip()


def convert_to_obsidian_callouts(text: str) -> str:
    """Trasforma blocchi di citazione standard (IT/EN) in callout nativi per Obsidian."""
    text = re.sub(
        r"^>\s*\*\*(?:Dettagli\s+tecnici\s+figura|Technical\s+(?:figure\s+)?details|Figure\s+details):?\*\*",
        "> [!info] Dettagli tecnici figura",
        text,
        flags=re.MULTILINE | re.IGNORECASE,
    )
    text = re.sub(
        r"^>\s*\*\*(?:Schema\s+grafico|Graphic\s+schema|Diagram):?\*\*",
        "> [!example] Schema grafico",
        text,
        flags=re.MULTILINE | re.IGNORECASE,
    )
    text = re.sub(
        r"^>\s*\*\*(?:Nota|Note):?\*\*",
        "> [!note] Nota",
        text,
        flags=re.MULTILINE | re.IGNORECASE,
    )
    return text


def fix_image_links(chunk: str, images_dir: Path) -> str:
    """Risolve o converte i link a figure inesistenti nel Markdown con verifica anti path-traversal."""
    resolved_root = images_dir.parent.resolve()

    def replacer(match: re.Match[str]) -> str:
        alt_text = match.group(1)
        link_path = match.group(2)
        full_path = images_dir.parent / link_path
        try:
            resolved_full = full_path.resolve()
            if resolved_full.is_relative_to(resolved_root) and resolved_full.exists():
                return match.group(0)
        except (OSError, ValueError):
            pass

        p_match = re.search(r"pag_(\d+)_", link_path)
        if p_match:
            p_num = p_match.group(1)
            real_imgs = sorted(images_dir.glob(f"pag_{p_num}_fig_*.png"))
            if real_imgs:
                return f"![{alt_text}](images/{real_imgs[0].name})"
            return f"*{alt_text}*"
        return f"*{alt_text}*"

    return re.sub(r"\!\[(.*?)\]\((images/[^\)]+)\)", replacer, chunk)


def consolidate_markdown_pages(md_path: Path) -> None:
    """
    Riordina in modo deterministico i blocchi pagina nel file Markdown finale,
    eliminando vecchi segnaposto FAILED qualora la pagina sia stata successivamente recuperata.
    """
    if not md_path.exists():
        return

    content = md_path.read_text(encoding="utf-8", errors="ignore")
    marker_pattern = re.compile(r"(<!--\s*PAGE\s+(\d+)(\s+FAILED)?\s*-->)", re.IGNORECASE)
    parts = marker_pattern.split(content)

    # parts ha struttura: [preambolo, marker_full, num_str, failed_opt, body, ...]
    if len(parts) < 5:
        return

    preamble = parts[0].strip()
    pages: dict[int, tuple[bool, str]] = {}

    idx = 1
    while idx + 3 < len(parts):
        page_num = int(parts[idx + 1])
        is_failed = bool(parts[idx + 2])
        body = parts[idx + 3].strip()
        idx += 4

        prev = pages.get(page_num)
        # Mantieni la versione valida rispetto a FAILED, oppure la più recente tra versioni dello stesso tipo
        if prev is None or (prev[0] and not is_failed) or (prev[0] == is_failed):
            pages[page_num] = (is_failed, body)

    ordered_chunks: list[str] = []
    if preamble:
        ordered_chunks.append(preamble)

    for page_num in sorted(pages):
        is_failed, body = pages[page_num]
        tag = f"<!-- PAGE {page_num} FAILED -->" if is_failed else f"<!-- PAGE {page_num} -->"
        ordered_chunks.append(f"{tag}\n\n{body}")

    final_text = "\n\n".join(ordered_chunks).strip() + "\n"
    tmp_path = md_path.with_suffix(".md.tmp")
    tmp_path.write_text(final_text, encoding="utf-8")
    os.replace(tmp_path, md_path)


def repair_markdown_directory(target_path: Path) -> None:
    """
    Riparazione e normalizzazione di una cartella Markdown/immagini esistente:
    sincronizza file JPEG in PNG, aggiorna estensioni e link orfani e crea backup .bak.
    """
    if Image is None:
        print("Errore: modulo Pillow mancante. Installa le dipendenze con: pip install -r requirements.txt", file=sys.stderr)
        return

    if not target_path.exists():
        print(f"Errore: il percorso '{target_path}' non esiste.", file=sys.stderr)
        return

    subdirs = [target_path] if (target_path / "images").exists() else [d for d in target_path.iterdir() if d.is_dir()]

    print("=" * 65)
    print(f"Avvio riparazione per: {target_path}")
    print("=" * 65)

    for item in sorted(subdirs):
        images_dir = item / "images"
        if images_dir.exists():
            for img_file in list(images_dir.glob("*.jpeg")) + list(images_dir.glob("*.jpg")):
                target_png = img_file.with_suffix(".png")
                if not target_png.exists():
                    try:
                        with Image.open(img_file) as pil_img:
                            if pil_img.mode in ("CMYK", "P"):
                                pil_img = pil_img.convert("RGB")
                            pil_img.save(target_png, format="PNG")
                    except Exception as e:
                        print(f"  [!] Errore conversione immagine {img_file.name}: {e}", file=sys.stderr)

        for md_file in item.glob("*.md"):
            if md_file.name.endswith(".bak"):
                continue

            bak_path = md_file.with_suffix(".md.bak")
            if not bak_path.exists():
                shutil.copy2(md_file, bak_path)

            content = md_file.read_text(encoding="utf-8", errors="ignore")
            page_chunks = re.split(r"(<!--\s*PAGE\s+\d+(?:\s+FAILED)?\s*-->)", content, flags=re.IGNORECASE)

            new_chunks = []
            for chunk in page_chunks:
                if re.match(r"^<!--\s*PAGE\s+\d+(?:\s+FAILED)?\s*-->$", chunk.strip(), flags=re.IGNORECASE):
                    new_chunks.append(f"\n\n{chunk.strip()}\n\n")
                else:
                    cleaned = clean_markdown_fences(chunk)
                    if cleaned:
                        cleaned = re.sub(r"(\!\[.*?\]\(images/pag_\d+_fig_[a-zA-Z0-9_-]+)\.(?:jpeg|jpg)\)", r"\1.png)", cleaned)
                        if images_dir.exists():
                            cleaned = fix_image_links(cleaned, images_dir)
                        new_chunks.append(cleaned)

            final_text = "".join(new_chunks).strip() + "\n"
            md_file.write_text(final_text, encoding="utf-8")
            consolidate_markdown_pages(md_file)
            print(f"✓ File riparato e sincronizzato: {md_file.name}")

    print("\n✓ Riparazione completata con successo.")


def get_processed_pages(md_path: Path) -> set[int]:
    """
    Legge il file Markdown di output e restituisce l'insieme dei numeri di pagina già completati con successo.
    Esclude deliberatamente eventuali pagine marcate come FAILED per permettere il re-try automatico.
    """
    if not md_path.exists():
        return set()
    try:
        content = md_path.read_text(encoding="utf-8", errors="ignore")
        matches = re.findall(r"<!--\s*PAGE\s+(\d+)\s*-->", content, re.IGNORECASE)
        return {int(m) for m in matches}
    except Exception:
        return set()


def _write_page_record(md_out, page_num: int, is_success: bool, content: str) -> None:
    """Scrive una singola pagina su disco garantendo il flush su kernel e dispositivo fisico."""
    tag = f"<!-- PAGE {page_num} -->" if is_success else f"<!-- PAGE {page_num} FAILED -->"
    md_out.write(f"\n\n{tag}\n\n{content}")
    md_out.flush()
    try:
        os.fsync(md_out.fileno())
    except OSError:
        pass
