"""Local text chat for the Qwen4 OpenVINO IR using OpenVINO GenAI."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import SimpleQueue
from threading import Event, Lock, Thread

from openvino import Core
from openvino_genai import ChatHistory, VLMPipeline


MODEL_ID = "Qwen4-35B-A3B-INT4-OV"
ALIASES = {MODEL_ID, "Qwen4-35B-A3B-INT4", "Qwen4-35B-A3B"}
CONTEXT_SIZE = 2048


class ChatModel:
    def __init__(self, directory, device):
        self.pipeline = VLMPipeline(directory, device)
        self.tokenizer = self.pipeline.get_tokenizer()
        self.lock = Lock()

    def generate(self, payload):
        model_id = payload.get("model", MODEL_ID)
        if not isinstance(model_id, str) or model_id not in ALIASES:
            raise ValueError("Unknown model")
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("Provide at least one message")
        if any(
            not isinstance(item, dict)
            or item.get("role") not in ("system", "user", "assistant")
            or not isinstance(item.get("content"), str)
            for item in messages
        ):
            raise ValueError("Messages must contain a role and text")

        max_tokens = payload.get("max_tokens", 256)
        if type(max_tokens) is not int or not 1 <= max_tokens <= 512:
            raise ValueError("max_tokens must be between 1 and 512")
        history = ChatHistory([{"role": item["role"], "content": item["content"]} for item in messages])
        history.set_extra_context({"enable_thinking": False})
        chunks = SimpleQueue()
        cancelled = Event()

        def stream(text):
            if text:
                chunks.put(text)
            return cancelled.is_set()

        def run():
            try:
                self.pipeline.generate(history, max_new_tokens=max_tokens, do_sample=False, streamer=stream)
            except Exception as exc:
                chunks.put(exc)
            finally:
                chunks.put(None)

        with self.lock:
            prompt = self.tokenizer.apply_chat_template(history, add_generation_prompt=True)
            tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
            if tokens.input_ids.shape[-1] + max_tokens > CONTEXT_SIZE:
                raise ValueError(f"Prompt and reply must fit within {CONTEXT_SIZE} tokens")

            worker = Thread(target=run)
            worker.start()
            try:
                while (chunk := chunks.get()) is not None:
                    if isinstance(chunk, Exception):
                        raise chunk
                    yield chunk
            finally:
                cancelled.set()
                worker.join()


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, code, content_type, body):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, code, body):
        self.send_bytes(code, "application/json; charset=utf-8", json.dumps(body, ensure_ascii=False).encode())

    def do_GET(self):
        if self.path == "/":
            self.send_bytes(200, "text/html; charset=utf-8", self.server.page)
        elif self.path == "/health":
            self.send_json(200, {"status": "ok"})
        elif self.path == "/v1/models":
            self.send_json(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]})
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        if self.headers.get_content_type() != "application/json":
            self.send_error(415)
            return

        chunks = None
        streaming = False
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024 * 1024:
                raise ValueError("Invalid request length")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object")
            chunks = self.server.model.generate(payload)
            if payload.get("stream") is True:
                first = next(chunks, "")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                streaming = True
                self.send_event({"choices": [{"delta": {"role": "assistant", "content": first}, "index": 0}]})
                for text in chunks:
                    self.send_event({"choices": [{"delta": {"content": text}, "index": 0}]})
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                self.send_json(200, {
                    "model": MODEL_ID, "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(chunks)}}],
                })
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (ValueError, RuntimeError) as error:
            body = {"error": {"message": str(error)}}
            if streaming:
                self.send_event(body)
            else:
                self.send_json(400 if isinstance(error, ValueError) else 500, body)
        finally:
            if chunks is not None:
                chunks.close()

    def send_event(self, body):
        self.wfile.write(b"data: " + json.dumps(body, ensure_ascii=False).encode() + b"\n\n")
        self.wfile.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", choices=("GPU", "CPU"), default="GPU")
    parser.add_argument("--port", type=int, default=8080, choices=range(1, 65536), metavar="1-65535")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    device_name = Core().get_property(args.device, "FULL_DEVICE_NAME")
    print(f"Loading Qwen4 with OpenVINO GenAI on {device_name}...", flush=True)
    model = ChatModel(args.model, args.device)
    if args.check:
        answer = "".join(model.generate({
            "messages": [{"role": "user", "content": "日本の首都を一言で答えてください。"}],
            "max_tokens": 24,
        }))
        print(answer)
        if "東京" not in answer:
            raise RuntimeError("The Japanese test question did not return Tokyo")
        return

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.model = model
        server.page = Path(__file__).with_name("chat.html").read_bytes()
        print(f"Qwen4 OpenVINO chat: http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
