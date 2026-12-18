"""Interactive terminal chat: python -m agent.cli [--model NAME]"""
import argparse

import ollama
from prometheus_client import start_http_server

from . import config, policy, tools
from .core import NoModelError, pick_model, run_agent


def main():
    parser = argparse.ArgumentParser(description="Local Ollama agent (terminal)")
    parser.add_argument("--model", help="Ollama model (default: auto-detect)")
    parser.add_argument("--readonly", action="store_true", help="block everything that changes anything")
    parser.add_argument("--strict", action="store_true", help="ask before every action, even reads")
    args = parser.parse_args()
    if args.model:
        config.MODEL = args.model
    if args.readonly:
        config.MODE = "readonly"
    if args.strict:
        config.MODE = "strict"
    try:
        policy.check_config()
    except policy.ConfigError as e:
        raise SystemExit(f"Refusing to start: {e}")
    for warning in policy.startup_warnings():
        print(f"[security] {warning}")

    # In the terminal you can approve risky actions (writes, non-read-only commands).
    tools.set_confirmer(lambda msg: input(f"\n  [confirm] {msg}? [y/N] ").strip().lower() == "y")

    try:
        start_http_server(config.METRICS_PORT, addr=config.METRICS_ADDR)
        print(f"[metrics] serving on http://{config.METRICS_ADDR}:{config.METRICS_PORT}/metrics")
    except OSError:
        print(f"[metrics] port {config.METRICS_PORT} is busy (is the API server running?). "
              "This session's usage will not be exported.")

    try:
        model = pick_model()
    except (NoModelError, ConnectionError) as e:
        raise SystemExit(f"Error: {e}")

    print(f"Agent ready (model: {model}, workdir: {config.WORKDIR}). Type 'exit' to quit.\n")
    messages = [{"role": "system", "content": config.SYSTEM_PROMPT}]

    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in {"exit", "quit"}:
            break
        if not text:
            continue
        try:
            result = run_agent(
                messages, text, model,
                on_tool=lambda t: print(f"  -> {t.name}({t.arguments}) [{t.status}, {t.duration_ms}ms]"),
            )
            print(f"\nagent> {result.reply}")
            print(f"       ({result.steps} step(s), {result.input_tokens} in / "
                  f"{result.output_tokens} out tokens, {result.duration_s:.1f}s)\n")
        except ollama.ResponseError as e:
            print(f"\nOllama error: {e.error}\n")
        except ConnectionError:
            print("\nCannot reach Ollama. Try: systemctl status ollama\n")


if __name__ == "__main__":
    main()
