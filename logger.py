"""
Structured logging via structlog.

  - TTY (local terminal) → coloured human-readable output
  - Piped / Railway      → JSON one-liner per line

Axiom ingestion is handled by a Railway log drain (no SDK needed).
Configure in: Railway service → Settings → Observability → Log Drains

Usage:
    from logger import get_logger
    log = get_logger("agent")
    log.info("tool_start", tool="get_benefit_status", owner_id="abc")
"""
import logging
import os
import sys

import structlog


def configure_logging(service: str | None = None) -> None:
    """Call once at service startup before importing anything else that logs."""
    service_name = service or os.getenv("SERVICE_NAME", "agent")
    is_tty = sys.stdout.isatty()

    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso" if not is_tty else "%H:%M:%S"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.ExceptionRenderer(),
        lambda _, __, event_dict: {**event_dict, "service": service_name},
    ]

    renderer = structlog.dev.ConsoleRenderer() if is_tty else structlog.processors.JSONRenderer()

    structlog.configure(
        processors=[*shared_processors, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        processor=renderer,
        foreign_pre_chain=shared_processors,
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(logging.INFO)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)
