"""Serve a read-only camera preview on the Pi's local network."""

from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread


PAGE = b'''<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Raspbot camera preview</title>
<style>
  body { margin: 1rem; font: 1rem system-ui; color: #e9edf3; background: #161b22; }
  img { width: 100%; max-width: 1150px; height: auto; display: block; }
</style>
<h1>Raspbot camera preview</h1>
<p id="status" role="status">Waiting for camera</p>
<img id="preview" alt="Forward camera and 32 by 32 model input side by side">
<script>
const status = document.querySelector('#status');
const preview = document.querySelector('#preview');
let url;
async function update() {
  try {
    const response = await fetch('/frame.jpg', {cache: 'no-store'});
    if (!response.ok) throw new Error();
    const next = URL.createObjectURL(await response.blob());
    preview.src = next;
    if (url) URL.revokeObjectURL(url);
    url = next;
    status.textContent = 'Live';
  } catch {
    status.textContent = 'Waiting for camera';
  }
  setTimeout(update, 200);
}
update();
</script>'''


class NetworkPreview:
    def __init__(self, port, snapshot, compose, cv2):
        class Handler(BaseHTTPRequestHandler):
            def setup(self):
                self.request.settimeout(2)
                super().setup()

            def do_GET(self):
                try:
                    if self.path == '/':
                        self.send_data(200, 'text/html; charset=utf-8', PAGE)
                    elif self.path == '/frame.jpg':
                        frames, native = snapshot()
                        if not frames or native is None:
                            self.send_data(503, 'text/plain', b'Waiting for camera')
                            return
                        ok, jpg = cv2.imencode('.jpg', compose(cv2, native, frames[-1][1]),
                                               [cv2.IMWRITE_JPEG_QUALITY, 75])
                        if ok:
                            self.send_data(200, 'image/jpeg', jpg.tobytes())
                        else:
                            self.send_data(503, 'text/plain', b'Could not encode frame')
                    else:
                        self.send_data(404, 'text/plain', b'Not found')
                except OSError:
                    # A viewer may close its tab between requesting a frame and receiving it.
                    pass

            def send_data(self, status, content_type, data):
                self.send_response(status)
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(len(data)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(('0.0.0.0', port), Handler)
        self.thread = Thread(target=self.server.serve_forever, kwargs={'poll_interval': 0.1}, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
