"""Command-line interface.

    insightpilot init-data                 build the demo database
    insightpilot check                     verify the LLM provider + key work
    insightpilot models                    list models the provider offers
    insightpilot status                    readiness of every provider in the chain
    insightpilot setup-ollama              start Ollama + download the fallback model
    insightpilot ask "Why did North region revenue drop in 2026?"
"""

from __future__ import annotations

import argparse
import logging
import sys

from insightpilot.llm import SetupError


def _ask(question: str, verbose: bool) -> None:
    from insightpilot.orchestrator import Orchestrator

    icons = {"plan": "[plan]", "analyze": "[analyze]", "sql": "  [sql]", "finding": "  [finding]",
             "chart": "  [chart]", "review": "[review]", "revise": "[revise]",
             "report": "[report]", "tool_error": "  [retry]", "tool": "  [tool]",
             "fallback": "[failover]", "done": "[done]"}

    def on_event(stage: str, message: str) -> None:
        print(f"{icons.get(stage, stage)} {message}", flush=True)

    report = Orchestrator().run(question, on_event=on_event)
    print("\n" + "=" * 72 + "\n")
    print(report.report_markdown)
    u = report.usage
    cost = f"~${u.estimated_cost_usd}" if u.estimated_cost_usd is not None else "free tier"
    print("\n" + "-" * 72)
    print(f"run {report.run_id} | {u.model} | {report.duration_s}s | {len(report.queries)} "
          f"queries | {u.llm_calls} LLM calls | {u.input_tokens + u.output_tokens:,} tokens | "
          f"{cost}")
    if verbose and report.review:
        print(f"review: approved={report.review.approved} - {report.review.summary}")


def _check() -> None:
    from insightpilot.config import get_settings
    from insightpilot.providers import describe_chain, make_llm, missing_setup, provider_chain

    settings = get_settings()
    llm = make_llm(settings)
    # A FallbackLLM knows its active provider; a single backend is the first configured one
    # (unconfigured providers such as Gemini without a key are skipped by make_llm).
    active = getattr(llm, "active_provider", None) or next(
        (s.provider for s in provider_chain(settings) if not missing_setup(s)), settings.provider)
    print(f"chain: {describe_chain(settings)}")
    print(f"using: {active} ({llm.model}) - sending a test request...")
    reply = llm.complete(system="Reply with exactly: OK",
                         messages=[{"role": "user", "content": "ping"}])
    text = " ".join(b.text for b in reply.content if b.type == "text").strip()
    print(f"Model replied: {text!r}. Provider is working.")


def _status() -> None:
    from insightpilot.config import get_settings
    from insightpilot.providers import provider_status

    rows = provider_status(get_settings())
    for i, row in enumerate(rows):
        role = "primary " if i == 0 else "fallback"
        mark = "OK " if row["ready"] else "!! "
        print(f"{mark} {role}  {row['provider']:<10} {row['model'] or '-':<22} {row['detail']}")
    if not any(r["ready"] for r in rows):
        sys.exit("No provider is ready - fix one of the items above.")


def _setup_ollama() -> None:
    from insightpilot import ollama
    from insightpilot.config import get_settings
    from insightpilot.providers import provider_chain, resolved_model

    models = [resolved_model(s) for s in provider_chain(get_settings())
              if s.provider == "ollama"] or ["qwen3:4b"]
    if not ollama.ensure_running():
        sys.exit("Could not start Ollama. Install it from https://ollama.com/download")
    for model in models:
        if ollama.has_model(model):
            print(f"{model} is already downloaded.")
        elif ollama.pull(model) != 0:
            sys.exit(f"Download of {model} failed.")
    print("Ollama fallback is ready.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="insightpilot", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init-data", help="Generate the demo e-commerce database")
    sub.add_parser("check", help="Verify the configured LLM provider works")
    sub.add_parser("models", help="List models available from the configured provider")
    sub.add_parser("status", help="Show readiness of every provider in the failover chain")
    sub.add_parser("setup-ollama", help="Start Ollama and download the fallback model")
    ask = sub.add_parser("ask", help="Ask a business question")
    ask.add_argument("question")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles

    try:
        if args.command == "init-data":
            from insightpilot.config import get_settings
            from insightpilot.data.generate import generate

            db_path = get_settings().db_path
            print(f"Database written to {db_path}: {generate(db_path)}")
        elif args.command == "check":
            _check()
        elif args.command == "models":
            from insightpilot.config import get_settings
            from insightpilot.providers import list_models

            print("\n".join(list_models(get_settings())))
        elif args.command == "status":
            _status()
        elif args.command == "setup-ollama":
            _setup_ollama()
        elif args.command == "ask":
            _ask(args.question, args.verbose)
    except SetupError as exc:
        sys.exit(f"Setup needed: {exc}")
    except Exception as exc:
        import openai

        if isinstance(exc, openai.APIConnectionError):
            sys.exit(f"Could not reach the LLM provider ({exc}). If you use Ollama, make sure "
                     "it is running (`ollama serve`) and the model is pulled.")
        raise


if __name__ == "__main__":
    main()
