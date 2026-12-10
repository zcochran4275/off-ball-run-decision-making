"""
Serve the run viewer locally (no dependencies beyond the standard library).

    python viewer/serve.py [--port 8000] [--page moments.html]

Opens http://localhost:8000/<page>. moments.html (common moments per player; data in viewer/moments_data, committed
for the test matches) is the default; index.html is the run viewer (data from scripts/export_viewer_data.py).
"""
import argparse
import functools
import http.server
import os
import webbrowser


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):        # keep the terminal quiet
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no_browser", action="store_true")
    ap.add_argument("--page", default="moments.html", help="moments.html or index.html")
    a = ap.parse_args()
    root = os.path.dirname(os.path.abspath(__file__))
    handler = functools.partial(Handler, directory=root)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), handler)
    url = f"http://localhost:{a.port}/{a.page}"
    print(f"serving {root} at {url}  (Ctrl-C to stop)")
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
