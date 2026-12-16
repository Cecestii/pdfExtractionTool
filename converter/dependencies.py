"""Optional imports keep CLI help available before installation."""

try:
    import fitz  # PyMuPDF
    from openai import OpenAI
    from PIL import Image
    from tqdm import tqdm
except ImportError:
    fitz = None
    OpenAI = None
    Image = None
    tqdm = None
