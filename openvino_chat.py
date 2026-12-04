"""Local text chat for the Qwen4 OpenVINO IR."""

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread

from optimum.intel import OVModelForVisualCausalLM
from transformers import AutoProcessor, TextIteratorStreamer


MODEL_ID = "Qwen4-35B-A3B-INT4-OV"
ALIASES = {MODEL_ID, "Qwen4-35B-A3B-INT4", "Qwen4-35B-A3B"}
CONTEXT_SIZE = 2048


class ChatModel:
    def __init__(self, directory):
        self.processor = AutoProcessor.from_pretrained(directory, local_files_only=True)
        self.model = OVModelForVisualCausalLM.from_pretrained(
            directory, device="GPU", compile=False, local_files_only=True
        )
        # The stateful OpenVINO model has one inference request and one chat cache.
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
        inputs = self.processor.apply_chat_template(
            [{"role": item["role"], "content": [{"type": "text", "text": item["content"]}]} for item in messages],
            add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            enable_thinking=False,
        )
        if inputs["input_ids"].shape[-1] + max_tokens > CONTEXT_SIZE:
            raise ValueError(f"Prompt and reply must fit within {CONTEXT_SIZE} tokens")

        streamer = TextIteratorStreamer(self.processor.tokenizer, skip_prompt=True, skip_special_tokens=True)
        failures = []

        def run():
            try:
                self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, streamer=streamer)
            except Exception as exc:
                failures.append(exc)
                streamer.end()

        with self.lock:
            worker = Thread(target=run)
            worker.start()
            try:
                yield from streamer
            finally:
                worker.join()
            if failures:
                raise failures[0]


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
    parser.add_argument("--port", type=int, default=8080, choices=range(1, 65536), metavar="1-65535")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    model = ChatModel(args.model)
    if args.check:
        answer = "".join(model.generate({
            "messages": [{"role": "user", "content": "日本の首都を一言で答えてください。"}],
            "max_tokens": 24,
        }))
        print(answer)
        if "東京" not in answer:
            raise RuntimeError("The Japanese test question did not return Tokyo")
        language = model.model.language_model.request.get_compiled_model()
        ngram = model.model.ngram_embeddings.request
        print("OpenVINO language model:", language.get_property("EXECUTION_DEVICES"))
        print("OpenVINO n-gram embeddings:", ngram.get_property("EXECUTION_DEVICES"))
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
