"""Run the DeepSeek connection separately from generated feature evaluation."""

import argparse
import concurrent.futures
import getpass
import http.client
import json
from pathlib import Path
from time import sleep


HOST = "api.deepseek.com"
MODEL = "deepseek-v4-pro"


def request(key, method, path, payload=None):
    connection = http.client.HTTPSConnection(HOST, timeout=80)
    try:
        connection.request(
            method, path, None if payload is None else json.dumps(payload),
            {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()


def complete(key, source):
    destination = source.with_suffix(".response")
    prompt = json.loads(source.read_text(encoding="utf-8"))
    messages = [{"role": "user", "content": prompt["user"]}]
    if prompt["system"]:
        messages.insert(0, {"role": "system", "content": prompt["system"]})
    payload = {
        "model": MODEL, "messages": messages, "temperature": prompt["temperature"],
        "thinking": {"type": "disabled"}, "max_tokens": 1800,
    }
    for attempt in range(4):
        try:
            status, body = request(key, "POST", "/v1/chat/completions", payload)
            if status == 200:
                reply = {"content": body["choices"][0]["message"]["content"]}
                break
            if status != 429 and status < 500:
                reply = {"error": f"DeepSeek HTTP {status}"}
                break
            error = f"DeepSeek HTTP {status}"
        except (OSError, ValueError, KeyError, http.client.HTTPException) as exc:
            error = type(exc).__name__
        sleep(1 + attempt * 2)
    else:
        reply = {"error": error}
    pending = destination.with_suffix(".pending")
    pending.write_text(json.dumps(reply), encoding="utf-8")
    pending.replace(destination)


