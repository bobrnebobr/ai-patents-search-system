"""Check whether an OpenAI-compatible chat endpoint completes a tool call."""

import argparse
import json
import os
from getpass import getpass
from uuid import uuid4

import httpx


class ProbeError(RuntimeError):
    pass


def get_message(response: httpx.Response) -> dict:
    response.raise_for_status()
    try:
        message = response.json()["choices"][0]["message"]
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise ProbeError("Unexpected Chat Completions response format") from error
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise ProbeError("Expected an assistant message")
    return message


def check_tool_call(client: httpx.Client, endpoint: str, model: str) -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "probe",
                "description": "Returns a verification code.",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        }
    ]
    messages = [
        {"role": "user", "content": "Call probe once. Then repeat its verification code verbatim."}
    ]
    first = get_message(
        client.post(
            endpoint,
            json={"model": model, "messages": messages, "tools": tools, "tool_choice": "auto"},
        )
    )
    calls = first.get("tool_calls")
    if not isinstance(calls, list) or len(calls) != 1:
        raise ProbeError("Expected exactly one tool call with tool_choice=auto")
    try:
        call = calls[0]
        function = call["function"]
        call_id = call["id"]
        valid = (
            call["type"] == "function"
            and function["name"] == "probe"
            and isinstance(call_id, str)
            and bool(call_id)
            and json.loads(function["arguments"]) == {}
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ProbeError("Malformed probe tool call") from error
    if not valid:
        raise ProbeError("Unexpected probe tool call")

    code = uuid4().hex[:12]
    messages.extend(
        [
            {"role": "assistant", "content": first.get("content"), "tool_calls": calls},
            {"role": "tool", "tool_call_id": call_id, "content": code},
        ]
    )
    final = get_message(
        client.post(
            endpoint,
            json={"model": model, "messages": messages, "tools": tools, "tool_choice": "auto"},
        )
    )
    content = final.get("content")
    if final.get("tool_calls") or not isinstance(content, str) or code not in content:
        raise ProbeError("The model did not return the verification code from the tool result")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.getenv("AGENT_LLM_BASE_URL"))
    parser.add_argument("--model", default=os.getenv("AGENT_LLM_MODEL"))
    args = parser.parse_args()
    if not args.base_url or not args.model:
        parser.error("Set --base-url and --model or the corresponding AGENT_LLM_* variables")
    base_url = httpx.URL(args.base_url)
    if (
        base_url.scheme not in {"http", "https"}
        or not base_url.host
        or base_url.query
        or base_url.fragment
    ):
        parser.error("The base URL must be an HTTP(S) API root, without a query or fragment")
    key = os.getenv("AGENT_LLM_API_KEY") or getpass("LLM API key: ")
    if not key.strip():
        parser.error("An API key is required")

    try:
        with httpx.Client(headers={"Authorization": f"Bearer {key}"}, timeout=30) as client:
            check_tool_call(client, str(base_url).rstrip("/") + "/chat/completions", args.model)
    except httpx.HTTPStatusError as error:
        parser.exit(1, f"LLM endpoint returned HTTP {error.response.status_code}\n")
    except httpx.RequestError as error:
        parser.exit(1, f"LLM request failed ({type(error).__name__})\n")
    except ProbeError as error:
        parser.exit(1, f"Tool-call check failed: {error}\n")
    print("OK: the model requested a tool and used its result in the final answer.")


if __name__ == "__main__":
    main()
