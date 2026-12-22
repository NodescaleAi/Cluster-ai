"""Local web chat server for the Cluster AI checkpoint (stdlib HTTP server)."""
from __future__ import annotations
import argparse, json, threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
import torch
from cluster_ai.checkpointing import load_checkpoint
from cluster_ai.model import ClusterLanguageModel
from cluster_ai.tokenizer import ByteTokenizer
from chat import generate_reply
from cluster_ai.research import deep_search

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
MAX_BODY_BYTES, MAX_MESSAGES, MAX_MESSAGE_CHARS = 16_384, 8, 2_000

def validate_messages(payload: Any) -> list[dict[str, str]]:
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages or len(messages) > MAX_MESSAGES:
        raise ValueError(f"messages must contain between 1 and {MAX_MESSAGES} entries.")
    cleaned = []
    for index, item in enumerate(messages):
        if not isinstance(item, dict) or item.get("role") not in {"user", "assistant"}:
            raise ValueError(f"messages[{index}] has an invalid role.")
        content = item.get("content")
        if not isinstance(content, str) or not content.strip() or len(content) > MAX_MESSAGE_CHARS:
            raise ValueError(f"messages[{index}].content must be 1–{MAX_MESSAGE_CHARS} characters.")
        cleaned.append({"role": item["role"], "content": content.strip()})
    if cleaned[-1]["role"] != "user":
        raise ValueError("The latest message must be from the user.")
    return cleaned

class ChatEngine:
    def __init__(self, checkpoint_path: Path, *, cpu: bool = False):
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}. Run native training and place its checkpoint at this path.")
        self.device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
        checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
        self.tokenizer = ByteTokenizer.from_dict(checkpoint["tokenizer"])
        self.model = ClusterLanguageModel(**checkpoint["model_config"])
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.to(self.device).eval()
        self.lock = threading.Lock()
        self.step = checkpoint.get("step", "unknown")
        sft = checkpoint.get("sft")
        self.stage = sft.get("stage") if isinstance(sft, dict) else "byte_pretraining"

    def reply(self, messages):
        with self.lock, torch.inference_mode():
            return generate_reply(self.model, self.tokenizer, messages, self.device,
                                  max_new_tokens=160, temperature=0.8, top_k=40)

def make_handler(engine: ChatEngine):
    class Handler(SimpleHTTPRequestHandler):
        server_version = "ClusterAIWeb/1.0"
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(WEB_DIR), **kwargs)
        def _json(self, status, value):
            encoded = json.dumps(value, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(encoded)
        def do_GET(self):
            if self.path == "/api/health":
                self._json(200, {"ok": True, "model": "Cluster AI", "stage": engine.stage,
                                 "checkpoint_step": engine.step, "device": str(engine.device)})
                return
            if self.path == "/":
                self.path = "/index.html"
            super().do_GET()
        def do_POST(self):
            if self.path not in {"/api/chat", "/api/research"}:
                self._json(404, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1 or length > MAX_BODY_BYTES:
                    raise ValueError("Request body is empty or too large.")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/api/research":
                    query = payload.get("query") if isinstance(payload, dict) else None
                    if not isinstance(query, str) or not query.strip() or len(query) > 500:
                        raise ValueError("query must contain 1–500 characters.")
                    sources = deep_search(query)
                    if not sources:
                        self._json(502, {"error": "No search results were returned. Try a more specific query."})
                        return
                    context = "\n".join(
                        "[{}] {} ({})\n{}\n{}".format(
                            i + 1, item["title"], item["domain"], (item.get("page_text") or item["snippet"]), item["url"]
                        ) for i, item in enumerate(sources)
                    )
                    messages = [
                        {"role": "system", "content": "Answer using the web research notes below. Distinguish facts from uncertainty. Do not invent details or citations. Cite sources as [1], [2], etc. If the notes do not answer something, say so.\n\n" + context},
                        {"role": "user", "content": query.strip()},
                    ]
                    answer = engine.reply(messages)
                    self._json(200, {"reply": answer, "sources": sources, "stage": engine.stage,
                                     "notice": "Search preview: verify important claims against linked sources."})
                    return
                messages = validate_messages(payload)
                answer = engine.reply(messages)
                self._json(200, {"reply": answer, "stage": engine.stage,
                                 "notice": "Research preview: responses may be incomplete or incoherent."})
            except (ValueError, UnicodeError, json.JSONDecodeError) as exc:
                self._json(400, {"error": str(exc)})
            except Exception:
                self._json(500, {"error": "Generation failed. Check the server terminal logs."})
        def log_message(self, fmt, *args):
            # Do not log request bodies or user prompts.
            super().log_message(fmt, *args)
    return Handler

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts/native_pretrain/cluster_ai.pt")
    parser.add_argument("--host", default="127.0.0.1", help="Localhost by default; public exposure requires authentication and HTTPS.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    engine = ChatEngine(args.checkpoint, cpu=args.cpu)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"Cluster AI web chat: http://{args.host}:{args.port}")
    print(f"Checkpoint step: {engine.step} | stage: {engine.stage} | device: {engine.device}")
    print("Local-only by default. Do not bind to 0.0.0.0 on an untrusted network.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Cluster AI web server.")
    finally:
        server.server_close()

if __name__ == "__main__":
    main()
