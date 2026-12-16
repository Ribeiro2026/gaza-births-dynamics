"""Browser smoke test for the published snapshot, served at a Pages-like subpath."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from tempfile import TemporaryDirectory
import shutil
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
with TemporaryDirectory() as tmp:
    site = Path(tmp) / "gaza-births-dynamics"
    site.mkdir()
    for name in ("index.html", "research-notes.html"):
        shutil.copy2(ROOT / name, site / name)
    shutil.copytree(ROOT / "data", site / "data")
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=tmp))
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_port}/gaza-births-dynamics/"
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            for width in (1280, 390):
                page = browser.new_page(viewport={"width":width,"height":900})
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.goto(base, wait_until="domcontentloaded")
                page.wait_for_function("document.querySelector('#root')?.textContent?.trim().length > 100", timeout=30000)
                page.get_by_role("link", name="Read evidence and reproducibility notes").click()
                page.wait_for_url("**/research-notes.html")
                assert page.get_by_role("heading", name="Research notes and interpretation").is_visible()
                assert page.request.get(base+"data/gaza-monthly-birth-counts-2025-2026-assumed.csv").ok
                assert not errors, errors
                page.close()
            browser.close()
        print("Desktop and mobile-width Chromium smoke checks passed")
    finally:
        server.shutdown()
