#!/usr/bin/env python3
"""Incorpora le immagini locali di un .md come data URI base64 -> .md autonomo.

Gestisce:  ![alt](path)   ![[file.png|300]] (Obsidian)   <img src="path">
Uso:       python embed_images.py nota.md [-i cartella_img] [-o out.md]
           [--max-dim 1600] [--jpeg 85]
Pillow e' opzionale (serve solo per --max-dim / --jpeg).
"""
import argparse
import base64
import io
import mimetypes
import re
import sys
from pathlib import Path
from urllib.parse import unquote

MD_IMG = re.compile(r'!\[([^\]]*)\]\(\s*(<[^>]+>|[^)\s]+)((?:\s+"[^"]*")?)\s*\)')
WIKI_IMG = re.compile(r'!\[\[([^\]|]+)(?:\|([^\]]*))?\]\]')
HTML_IMG = re.compile(r'(<img\b[^>]*?\bsrc=)(["\'])(.*?)\2', re.I)
REMOTE = ("http://", "https://", "data:", "//")
RASTER = {"image/png", "image/jpeg", "image/webp", "image/bmp", "image/gif"}


class Embedder:
    def __init__(self, md_dir, img_dir, max_dim, jpeg_q, restricted=False):
        self.restricted = restricted
        self.md_dir, self.img_dir = md_dir, img_dir
        self.max_dim, self.jpeg_q = max_dim, jpeg_q
        self.cache, self.missing, self.done = {}, [], 0

    def resolve(self, ref):
        ref = unquote(ref.strip().strip("<>"))
        if ref.startswith(REMOTE):
            return None
        if self.restricted:
            # Generated Markdown may contain arbitrary paths supplied by the VLM.
            name = Path(ref).name
            if not re.fullmatch(r"pag_\d+_fig_\d+\.png", name) or ref not in (name, f"images/{name}"):
                return False
            candidate = self.img_dir / name
            if self.img_dir.is_symlink() or candidate.is_symlink():
                return False
            return candidate if candidate.is_file() else False
        for base in (self.md_dir, self.img_dir):
            p = (base / ref)
            if p.is_file():
                return p
        name = Path(ref).name  # fallback: cerca per nome (wikilink Obsidian)
        for base in (self.img_dir, self.md_dir):
            hit = next(base.rglob(name), None)
            if hit and hit.is_file():
                return hit
        return False

    def uri(self, path):
        if path in self.cache:
            return self.cache[path]
        data = path.read_bytes()
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if (self.max_dim or self.jpeg_q) and mime in RASTER:
            try:
                from PIL import Image
                img = Image.open(io.BytesIO(data))
                if self.max_dim and max(img.size) > self.max_dim:
                    img.thumbnail((self.max_dim, self.max_dim))
                buf = io.BytesIO()
                if self.jpeg_q:
                    if img.mode in ("RGBA", "LA", "P"):
                        img = img.convert("RGBA")
                        bg = Image.new("RGB", img.size, "white")
                        bg.paste(img, mask=img.split()[-1])
                        img = bg
                    img.convert("RGB").save(buf, "JPEG", quality=self.jpeg_q, optimize=True)
                    mime = "image/jpeg"
                else:
                    img.save(buf, img.format or "PNG", optimize=True)
                data = buf.getvalue()
            except ImportError:
                sys.exit("Pillow mancante: pip install pillow")
        out = f"data:{mime};base64,{base64.b64encode(data).decode()}"
        self.cache[path] = out
        return out

    def lookup(self, ref):
        p = self.resolve(ref)
        if p is None:
            return None
        if p is False:
            self.missing.append(ref)
            return None
        self.done += 1
        return self.uri(p)

    def run(self, text):
        def md(m):
            u = self.lookup(m.group(2))
            return m.group(0) if u is None else f"![{m.group(1)}]({u}{m.group(3)})"

        def wiki(m):
            u = self.lookup(m.group(1))
            if u is None:
                return m.group(0)
            size = (m.group(2) or "").strip()
            if size.isdigit():
                return f'<img src="{u}" width="{size}">'
            return f"![{size}]({u})"

        def html(m):
            u = self.lookup(m.group(3))
            return m.group(0) if u is None else f"{m.group(1)}{m.group(2)}{u}{m.group(2)}"

        text = MD_IMG.sub(md, text)
        text = WIKI_IMG.sub(wiki, text)
        return HTML_IMG.sub(html, text)


def embed_file(md, images=None, output=None, max_dim=0, jpeg=0, *, restricted=False):
    md_path = md.resolve()
    out = output or md_path.with_suffix(".embedded.md")
    emb = Embedder(md_path.parent, images or md_path.parent, max_dim, jpeg, restricted)
    out.write_text(emb.run(md_path.read_text(encoding="utf-8")), encoding="utf-8")

    print(f"{emb.done} immagini incorporate ({len(emb.cache)} uniche) -> {out} "
          f"[{out.stat().st_size / 1e6:.1f} MB]")
    for m in sorted(set(emb.missing)):
        print(f"  MANCANTE: {m}", file=sys.stderr)
    return emb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("md", type=Path)
    ap.add_argument("-i", "--images", type=Path, help="cartella immagini (default: cartella del .md)")
    ap.add_argument("-o", "--output", type=Path, help="default: <nome>.embedded.md")
    ap.add_argument("--max-dim", type=int, default=0, help="ridimensiona il lato maggiore (px)")
    ap.add_argument("--jpeg", type=int, default=0, metavar="Q", help="ricodifica in JPEG qualita' Q (es. 85)")
    a = ap.parse_args()

    emb = embed_file(a.md, a.images, a.output, a.max_dim, a.jpeg)
    sys.exit(1 if emb.missing else 0)


if __name__ == "__main__":
    main()
