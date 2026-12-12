"""Automatización de navegador con Playwright (Nivel 2).

Usa un único hilo dedicado para Playwright Sync API, evitando errores de
hilos en Flask y manteniendo la sesión del navegador abierta entre turnos.
"""
import atexit
import logging
import os
import queue
import threading
import uuid
from urllib.parse import urlparse

import config

logger = logging.getLogger("aika.browser")


class BrowserAutomation:
    def __init__(self):
        self._queue = queue.Queue()
        self._thread = None
        self._lock = threading.Lock()
        atexit.register(self.close)

    def _ensure_worker(self):
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._worker_loop, daemon=True, name="playwright-worker"
            )
            self._thread.start()

    def _worker_loop(self):
        playwright_ctx = None
        browser = None
        page = None

        def ensure_page():
            nonlocal playwright_ctx, browser, page
            if page is not None and not page.is_closed():
                return page
            from playwright.sync_api import sync_playwright

            if playwright_ctx is None:
                playwright_ctx = sync_playwright().start()
            if browser is None or not browser.is_connected():
                browser = playwright_ctx.chromium.launch(headless=config.BROWSER_HEADLESS)
            context = browser.contexts[0] if browser.contexts else browser.new_context(
                viewport={"width": 1280, "height": 800}
            )
            page = context.new_page()
            return page

        def close_all():
            nonlocal playwright_ctx, browser, page
            for obj, method in ((page, "close"), (browser, "close"), (playwright_ctx, "stop")):
                if obj is not None:
                    try:
                        getattr(obj, method)()
                    except Exception:
                        pass
            page = None
            browser = None
            playwright_ctx = None

        while True:
            item = self._queue.get()
            if item is None:
                close_all()
                break
            fn, reply_q = item
            try:
                reply_q.put(("ok", fn(ensure_page, close_all)))
            except ImportError:
                reply_q.put(("err", {
                    "success": False,
                    "error": "Playwright no está instalado. Ejecuta: pip install playwright && playwright install chromium",
                }))
            except Exception as exc:
                logger.exception("Error ejecutando acción en Playwright")
                reply_q.put(("err", {"success": False, "error": str(exc)}))

    def _dispatch(self, fn, timeout=30):
        self._ensure_worker()
        reply_q = queue.Queue(maxsize=1)
        self._queue.put((fn, reply_q))
        status, payload = reply_q.get(timeout=timeout)
        return payload

    def run_action(self, action, url=None, selector=None, text=None, key=None):
        """Ejecuta una acción de navegador: goto, click, fill, press, get_text, summary, screenshot, close."""
        act = (action or "").strip().lower()
        if act not in ("goto", "click", "fill", "press", "get_text", "summary", "screenshot", "close"):
            return {"success": False, "error": f"Acción de navegador no válida: {action}"}

        if act == "goto":
            raw_url = (url or "").strip()
            parsed = urlparse(raw_url)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                return {"success": False, "error": "URL inválida: solo se permite http:// o https://"}

            def _goto(ensure_page, _close):
                p = ensure_page()
                p.goto(raw_url, wait_until="domcontentloaded", timeout=20000)
                return {"success": True, "url": p.url, "title": p.title()}

            return self._dispatch(_goto)

        if act == "click":
            target = (selector or text or "").strip()
            if not target:
                return {"success": False, "error": "Indica selector o texto para hacer clic"}

            def _click(ensure_page, _close):
                p = ensure_page()
                try:
                    p.locator(target).first.click(timeout=5000)
                except Exception:
                    p.get_by_text(target, exact=False).first.click(timeout=5000)
                return {"success": True, "url": p.url, "title": p.title()}

            return self._dispatch(_click)

        if act == "fill":
            if not selector:
                return {"success": False, "error": "Indica selector para rellenar texto"}

            def _fill(ensure_page, _close):
                p = ensure_page()
                p.locator(selector).first.fill("" if text is None else str(text), timeout=5000)
                return {"success": True, "selector": selector}

            return self._dispatch(_fill)

        if act == "press":
            target_key = (key or "Enter").strip()

            def _press(ensure_page, _close):
                p = ensure_page()
                if selector:
                    p.locator(selector).first.press(target_key, timeout=5000)
                else:
                    p.keyboard.press(target_key)
                return {"success": True, "key": target_key, "url": p.url}

            return self._dispatch(_press)

        if act == "get_text":
            def _get_text(ensure_page, _close):
                p = ensure_page()
                loc = p.locator(selector).first if selector else p.locator("body")
                content = loc.inner_text(timeout=5000)
                return {"success": True, "url": p.url, "text": content[:4000]}

            return self._dispatch(_get_text)

        if act == "summary":
            def _summary(ensure_page, _close):
                p = ensure_page()
                info = p.evaluate("""() => {
                    const take = (sel, mapFn) => Array.from(document.querySelectorAll(sel))
                        .slice(0, 15).map(mapFn).filter(Boolean);
                    return {
                        title: document.title,
                        url: location.href,
                        inputs: take('input, textarea', el => ({
                            name: el.name || el.id || el.placeholder || el.type,
                            placeholder: el.placeholder || ''
                        })),
                        buttons: take('button, [role="button"]', el => (el.innerText || '').trim()).filter(Boolean),
                        links: take('a[href]', el => ({
                            text: (el.innerText || '').trim().slice(0, 60),
                            href: el.href
                        })).filter(x => x.text)
                    };
                }""")
                return {"success": True, **info}

            return self._dispatch(_summary)

        if act == "screenshot":
            def _shot(ensure_page, _close):
                p = ensure_page()
                os.makedirs(config.TEMP_DIR, exist_ok=True)
                path = os.path.join(config.TEMP_DIR, f"browser_{uuid.uuid4().hex[:8]}.png")
                p.screenshot(path=path)
                return {"success": True, "path": path, "url": p.url}

            return self._dispatch(_shot)

        # act == "close"
        def _close_browser(_ensure_page, close_all):
            close_all()
            return {"success": True, "message": "Navegador cerrado"}

        return self._dispatch(_close_browser)

    def close(self):
        if self._thread is not None and self._thread.is_alive():
            self._queue.put(None)
            self._thread.join(timeout=2)


browser_automation = BrowserAutomation()
