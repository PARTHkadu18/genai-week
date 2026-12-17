"""End-to-end demo runner for the Day 6 multi-agent A2A + LangGraph workflow."""

from __future__ import annotations

import argparse
import os
import sys

from dotenv import load_dotenv

from orchestrator import (
    DEFAULT_RESEARCHER_URL,
    MaxStepsExceededError,
    ResearcherServiceError,
    run_workflow,
)

load_dotenv()

DEFAULT_TOPIC = (
    "How the Agent2Agent (A2A) protocol complements MCP in supervisor multi-agent systems"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Day 6 multi-agent orchestrator demo."
    )
    parser.add_argument(
        "--topic",
        default=DEFAULT_TOPIC,
        help="Research topic / request for the supervisor workflow.",
    )
    parser.add_argument(
        "--researcher-url",
        default=os.getenv("RESEARCHER_URL", DEFAULT_RESEARCHER_URL),
        help="Base URL of the running researcher A2A service.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    print(f"Request: {args.topic}")
    print(f"Researcher A2A URL: {args.researcher_url}")

    try:
        final_state = run_workflow(
            request=args.topic,
            researcher_url=args.researcher_url,
            print_output=True,
        )
    except ResearcherServiceError as exc:
        print(f"\n[FAILURE] Remote researcher service error: {exc}", file=sys.stderr)
        return 1
    except MaxStepsExceededError as exc:
        print(f"\n[FAILURE] Orchestrator stopped: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"\n[FAILURE] Workflow failed unexpectedly: {exc}", file=sys.stderr)
        return 1

    report = final_state.get("report", "").strip()
    print("\n=== Final Report ===")
    print(report)
    print(f"\n(Word count: {len(report.split())} words)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
