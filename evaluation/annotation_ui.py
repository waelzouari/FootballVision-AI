"""Local-only web UI server for manual FootballVision annotations."""

from __future__ import annotations

import argparse
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse


UI_DIR = Path(__file__).with_name("annotation_ui")
CLASSES = {"player", "referee", "ball"}
TEAMS = {"A", "B", "unknown"}


def validate_manifest(payload: Any, pack_dir: Path) -> dict[str, Any]:
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("manifest schema_version must be 1")
    frames = payload.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("manifest frames must be a non-empty list")
    seen: set[int] = set()
    for frame in frames:
        if not isinstance(frame, dict):
            raise ValueError("each frame must be an object")
        index = frame.get("frame_index")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0 or index in seen:
            raise ValueError("frame_index values must be unique nonnegative integers")
        seen.add(index)
        filename = frame.get("file")
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError(f"frame {index} has an unsafe filename")
        if not (pack_dir / filename).is_file():
            raise ValueError(f"frame image is missing: {filename}")
        width, height = frame.get("width"), frame.get("height")
        if not isinstance(width, int) or not isinstance(height, int) or width < 1 or height < 1:
            raise ValueError(f"frame {index} has invalid dimensions")
        annotations = frame.get("annotations")
        if not isinstance(annotations, list):
            raise ValueError(f"frame {index} annotations must be a list")
        for annotation in annotations:
            _validate_annotation(annotation, width, height, index)
    return payload


def _validate_annotation(annotation: Any, width: int, height: int, frame_index: int) -> None:
    if not isinstance(annotation, dict):
        raise ValueError(f"frame {frame_index} annotation must be an object")
    object_class = annotation.get("object_class")
    if object_class not in CLASSES:
        raise ValueError(f"frame {frame_index} has invalid object_class")
    box = annotation.get("bbox_xyxy")
    if not isinstance(box, list) or len(box) != 4 or not all(
        isinstance(value, (int, float)) and not isinstance(value, bool) for value in box
    ):
        raise ValueError(f"frame {frame_index} bbox_xyxy must contain four numbers")
    left, top, right, bottom = (float(value) for value in box)
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(f"frame {frame_index} bbox_xyxy is outside the image")
    if not isinstance(annotation.get("ignore"), bool):
        raise ValueError(f"frame {frame_index} ignore must be boolean")
    track_id = annotation.get("track_id")
    if track_id is not None and (
        isinstance(track_id, bool) or not isinstance(track_id, int) or track_id < 0
    ):
        raise ValueError(f"frame {frame_index} track_id must be null or nonnegative integer")
    team = annotation.get("team")
    if team not in TEAMS:
        raise ValueError(f"frame {frame_index} has invalid team")
    if object_class != "player" and team != "unknown":
        raise ValueError(f"frame {frame_index} non-player team must be unknown")


def save_manifest_atomic(pack_dir: Path, payload: dict[str, Any]) -> Path:
    manifest_path = pack_dir / "manifest.json"
    validate_manifest(payload, pack_dir)
    if manifest_path.exists():
        (pack_dir / "manifest.backup.json").write_bytes(manifest_path.read_bytes())
    temporary = pack_dir / "manifest.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, manifest_path)
    return manifest_path


def make_handler(pack_dir: Path) -> type[BaseHTTPRequestHandler]:
    class AnnotationHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/api/manifest":
                self._send_file(pack_dir / "manifest.json", "application/json; charset=utf-8")
            elif path == "/api/suggestions":
                self._send_file(pack_dir / "suggestions.json", "application/json; charset=utf-8")
            elif path.startswith("/frames/"):
                filename = unquote(path.removeprefix("/frames/"))
                if Path(filename).name != filename:
                    self.send_error(HTTPStatus.BAD_REQUEST)
                else:
                    self._send_file(pack_dir / filename, "image/jpeg")
            elif path in {"/", "/index.html"}:
                self._send_file(UI_DIR / "index.html", "text/html; charset=utf-8")
            elif path == "/app.css":
                self._send_file(UI_DIR / "app.css", "text/css; charset=utf-8")
            elif path == "/app.js":
                self._send_file(UI_DIR / "app.js", "text/javascript; charset=utf-8")
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_PUT(self) -> None:  # noqa: N802
            if urlparse(self.path).path != "/api/manifest":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 2 or length > 10_000_000:
                    raise ValueError("invalid request size")
                payload = json.loads(self.rfile.read(length))
                save_manifest_atomic(pack_dir, payload)
            except (json.JSONDecodeError, OSError, ValueError) as error:
                self._send_json({"ok": False, "error": str(error)}, HTTPStatus.BAD_REQUEST)
                return
            self._send_json({"ok": True})

        def _send_file(self, path: Path, content_type: str) -> None:
            if not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            body = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(
            self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK
        ) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    return AnnotationHandler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack_dir", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    pack_dir = args.pack_dir.resolve()
    try:
        manifest = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
        validate_manifest(manifest, pack_dir)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        parser.error(str(error))
    server = ThreadingHTTPServer((args.host, args.port), make_handler(pack_dir))
    print(f"FootballVision annotation UI: http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
