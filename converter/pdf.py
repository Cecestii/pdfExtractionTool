from __future__ import annotations

import base64
import hashlib
import io
import sys
import threading
from pathlib import Path

from .dependencies import Image, fitz


class ConversionSession:
    """Stato thread-safe isolato per singola esecuzione (nessuno stato globale condiviso)."""

    def __init__(self, hash_cache_file: Path | None = None, reset_cache: bool = False):
        self._seen_hashes: set[str] = set()
        self._lock = threading.Lock()
        self.reuse_images = hash_cache_file is not None and not reset_cache
        self._cache_file = hash_cache_file
        if self._cache_file is not None:
            if reset_cache:
                self._cache_file.unlink(missing_ok=True)
            elif self._cache_file.exists():
                self._load_hashes()

    def _load_hashes(self) -> None:
        if self._cache_file is None:
            return
        try:
            lines = self._cache_file.read_text(encoding="utf-8", errors="ignore").splitlines()
            self._seen_hashes.update(h.strip() for h in lines if h.strip())
        except OSError:
            pass

    def register_if_new(self, image_bytes: bytes) -> bool:
        """Registra l'hash SHA-256 in modo atomico; restituisce True se l'immagine non è duplicata."""
        img_hash = hashlib.sha256(image_bytes).hexdigest()
        with self._lock:
            if img_hash in self._seen_hashes:
                return False
            self._seen_hashes.add(img_hash)
            if self._cache_file is not None:
                try:
                    self._cache_file.parent.mkdir(parents=True, exist_ok=True)
                    with open(self._cache_file, "a", encoding="utf-8") as hf:
                        hf.write(f"{img_hash}\n")
                except OSError:
                    pass
            return True


def _cluster_vector_rects(
    rects: list[fitz.Rect], margin: float = 25.0, min_shapes: int = 3
) -> list[fitz.Rect]:
    """Raggruppa primitive vettoriali contigue in cluster separati per estrarre schemi multipli."""
    clusters: list[tuple[fitz.Rect, int]] = []
    for r in rects:
        expanded = fitz.Rect(r.x0 - margin, r.y0 - margin, r.x1 + margin, r.y1 + margin)
        merged_idx = None
        for idx, (c_rect, c_count) in enumerate(clusters):
            if c_rect.intersects(expanded):
                c_rect.include_rect(r)
                clusters[idx] = (c_rect, c_count + 1)
                merged_idx = idx
                break
        if merged_idx is None:
            clusters.append((fitz.Rect(r), 1))

    changed = True
    while changed:
        changed = False
        new_clusters: list[tuple[fitz.Rect, int]] = []
        for c_rect, c_count in clusters:
            c_exp = fitz.Rect(c_rect.x0 - margin, c_rect.y0 - margin, c_rect.x1 + margin, c_rect.y1 + margin)
            merged = False
            for idx, (n_rect, n_count) in enumerate(new_clusters):
                if n_rect.intersects(c_exp):
                    n_rect.include_rect(c_rect)
                    new_clusters[idx] = (n_rect, n_count + c_count)
                    merged = True
                    changed = True
                    break
            if not merged:
                new_clusters.append((c_rect, c_count))
        clusters = new_clusters

    valid = [
        c_rect for c_rect, c_count in clusters
        if c_count >= min_shapes and not c_rect.is_empty and c_rect.width > 60 and c_rect.height > 60
    ]
    valid.sort(key=lambda b: (round(b.y0 / 40), b.x0))
    return valid


def extract_individual_images(
    page: fitz.Page,
    page_num: int,
    images_dir: Path,
    session: ConversionSession | None = None,
) -> list[str]:
    """
    Estrae le immagini raster dalla pagina, deduplica loghi e sfondi con hash SHA-256
    e le salva SEMPRE in formato PNG. In assenza di bitmap, raggruppa ed estrae schemi vettoriali.
    """
    active_session = session or ConversionSession()
    images_dir.mkdir(parents=True, exist_ok=True)
    image_list = page.get_images(full=True)
    saved_images: list[str] = []

    valid_img_idx = 1
    for img_info in image_list:
        xref = img_info[0]
        base_image = page.parent.extract_image(xref)
        image_bytes = base_image["image"]

        if base_image["width"] < 50 or base_image["height"] < 50:
            continue

        if not active_session.register_if_new(image_bytes):
            continue

        file_name = f"pag_{page_num}_fig_{valid_img_idx}.png"
        image_path = images_dir / file_name

        try:
            with Image.open(io.BytesIO(image_bytes)) as pil_img:
                if pil_img.mode in ("CMYK", "P"):
                    pil_img = pil_img.convert("RGB")
                pil_img.save(image_path, format="PNG")
        except Exception:
            try:
                pix = fitz.Pixmap(page.parent, xref)
                if pix.n >= 5:
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                pix.save(str(image_path))
            except Exception as e:
                print(f"    [!] Errore salvataggio immagine {file_name}: {e}", file=sys.stderr)
                continue

        saved_images.append(file_name)
        valid_img_idx += 1

    if not saved_images:
        drawings = page.get_drawings()
        pw, ph = page.rect.width, page.rect.height
        valid_rects = []
        for d in drawings:
            r = d["rect"]
            if r.width >= pw * 0.95 and r.height >= ph * 0.95:
                continue
            if r.x1 <= 85 or r.y1 <= 40 or r.y0 >= ph - 25:
                continue
            valid_rects.append(r)

        for idx, bbox in enumerate(_cluster_vector_rects(valid_rects), start=1):
            crop_rect = fitz.Rect(
                max(85, bbox.x0 - 15),
                max(35, bbox.y0 - 15),
                min(pw, bbox.x1 + 15),
                min(ph - 25, bbox.y1 + 15),
            )
            pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0), clip=crop_rect)
            file_name = f"pag_{page_num}_fig_{idx}.png"
            pix.save(str(images_dir / file_name))
            saved_images.append(file_name)

    return saved_images


def render_full_page_base64(page: fitz.Page, dpi: int, max_dim: int) -> str:
    """
    Renderizza la pagina PDF direttamente alla scala target in MuPDF (zero-copy, senza Pillow)
    e restituisce la stringa Base64 PNG. Previene allocazioni oversize su PDF ad alta risoluzione.
    """
    rect = page.rect
    raw_scale = dpi / 72.0
    max_side = max(rect.width, rect.height)
    scale = min(raw_scale, max_dim / max_side) if max_side > 0 and max_dim > 0 else raw_scale

    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    return base64.b64encode(pix.tobytes("png")).decode("ascii")


def document_directory(output_dir: Path, pdf_path: Path) -> Path:
    """Isola la ripresa per contenuto senza caricare tutto il PDF in memoria."""
    digest = hashlib.sha256()
    with pdf_path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return output_dir / f"{pdf_path.stem}-{digest.hexdigest()[:24]}"
