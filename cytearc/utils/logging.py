import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import loguru._defaults
from loguru import logger as _loguru_logger

# The record extra that names the library whose output a record is part of.
# scarf marks its records with the same key, so each library's sink shows only
# its own.
_LIBRARY_EXTRA = "emitting_library"
# The record extra of every record that CyteArc logs, whichever library's
# output it is part of.
_LOGGED_EXTRA = "cytearc"

# The library whose output CyteArc's records are part of in this context, and
# whether progress bars show, or None where CyteArc's own setting decides.
_HOST: ContextVar[tuple[str, bool | None]] = ContextVar(
    "cytearc_output_host",
    default=("cytearc", None),
)


def _mark(record: Any) -> None:
    """Mark a record that CyteArc logs, once loguru has stored the call's keywords."""
    library, _ = _HOST.get()
    record["extra"].update({_LOGGED_EXTRA: True, _LIBRARY_EXTRA: library})


logger = _loguru_logger.patch(_mark)
"""Loguru's logger, marking each record that CyteArc logs through it."""


STDLIB_LOGGER_NAME = "cytearc"
"""The standard-library logger that receives CyteArc's records when bridged."""

# The record extras that name the pipeline run and stage a record came from.
RUN_ID_EXTRA = "cytearc_run_id"
STAGE_EXTRA = "cytearc_stage"
# A record with this extra set, such as a host callback's failure, is shown
# but never collected into a stage's warnings.
UNCOLLECTED_EXTRA = "cytearc_uncollected"


@dataclass(slots=True)
class _OutputConfig:
    level: str = "INFO"
    progress: bool = True
    timestamps: bool = False
    filepath: str | None = None
    stdlib: bool = False


_config = _OutputConfig()
_handler_id: int | None = None


def _flushing_stdout_sink(message: Any) -> None:
    sys.stdout.write(str(message))
    sys.stdout.flush()


def _stdlib_sink(message: Any) -> None:
    """Forward one CyteArc record to the standard-library ``cytearc`` logger.

    The forwarded record keeps the level number and name, such as
    ``SUCCESS``, and the module, file, line, and function that logged it. A
    record logged during a pipeline stage carries the run and stage as the
    ``cytearc_run_id`` and ``cytearc_stage`` attributes, so a host's handlers
    can route it.
    """
    import logging

    record = message.record
    target = logging.getLogger(STDLIB_LOGGER_NAME)
    level = record["level"].no
    if not target.isEnabledFor(level):
        return
    exception = record["exception"]
    forwarded = target.makeRecord(
        STDLIB_LOGGER_NAME,
        level,
        record["file"].path,
        record["line"],
        record["message"],
        (),
        (
            None
            if exception is None
            else (exception.type, exception.value, exception.traceback)
        ),
        func=record["function"],
        extra={
            RUN_ID_EXTRA: record["extra"].get(RUN_ID_EXTRA),
            STAGE_EXTRA: record["extra"].get(STAGE_EXTRA),
        },
    )
    forwarded.levelname = record["level"].name
    target.handle(forwarded)


def _log_format() -> str:
    if _config.timestamps:
        return "{time:YYYY-MM-DDTHH:mm:ss.SSSZ} | <level>{level}</level> | {message}"
    return "<level>{level}</level>: {message}"


def _cytearc_output(record: Any) -> bool:
    """Return whether ``record`` is part of CyteArc's own output, which its sink shows."""
    return bool(record["extra"].get(_LIBRARY_EXTRA) == "cytearc")


def _remove_cytearc_handler() -> None:
    global _handler_id
    if _handler_id is None:
        return
    try:
        logger.remove(_handler_id)
    except ValueError:
        pass
    _handler_id = None


def _install_cytearc_handler() -> None:
    global _handler_id
    _remove_cytearc_handler()
    if _config.stdlib:
        _handler_id = logger.add(
            _stdlib_sink,
            colorize=False,
            format="{message}",
            level=_config.level,
            filter=_cytearc_output,
        )
        return
    if _config.filepath is None:
        _handler_id = logger.add(
            _flushing_stdout_sink,
            colorize=None,
            format=_log_format(),
            level=_config.level,
            filter=_cytearc_output,
        )
        return
    _handler_id = logger.add(
        _config.filepath,
        colorize=False,
        format=_log_format(),
        level=_config.level,
        filter=_cytearc_output,
    )


def _leave_library_records_out_of_loguru_default() -> None:
    """Keep libraries' records out of loguru's default handler, which other code keeps.

    Loguru prints every record on stderr through its default handler 0 until
    an application removes it. CyteArc shows its own records on stdout, and
    scarf shows its records through its own sink, so that handler would print
    them a second time. It gets a filter that leaves out every record marked
    with an ``emitting_library`` extra, beside the filter that it has from
    ``LOGURU_FILTER``, and keeps everything else. Loguru has no public way to
    do this, so pyproject.toml limits loguru to the versions checked.
    """
    default = _loguru_logger._core.handlers.get(0)  # type: ignore[attr-defined]
    # Loguru adds the handler under these conditions. Otherwise an application's
    # own first sink has the number 0.
    if (
        default is None
        or not loguru._defaults.LOGURU_AUTOINIT
        or sys.__stderr__ is None
    ):
        return
    keeps = default._filter
    default._filter = lambda record: (
        _LIBRARY_EXTRA not in record["extra"] and (keeps is None or keeps(record))
    )


def _resolve_level(level: str | None) -> str:
    if level is None:
        raise ValueError("Please provide a value for level recognized by Loguru")
    try:
        return logger.level(level).name
    except ValueError as error:
        raise ValueError(
            f"Please provide a value for level recognized by Loguru: {level!r}"
        ) from error


_leave_library_records_out_of_loguru_default()
_install_cytearc_handler()


def progress_enabled() -> bool:
    """Return whether CyteArc shows progress bars in this context."""
    _, progress = _HOST.get()
    return _config.progress if progress is None else progress


@contextmanager
def host_output(library: str, *, progress: bool) -> Iterator[None]:
    """Make CyteArc's output part of the calling library's, within a block.

    Each record that CyteArc logs in the block, in this thread or asyncio task
    and in the threads that CyteArc starts for it, carries
    ``emitting_library=library`` in loguru's ``extra`` mapping in place of
    ``emitting_library="cytearc"``. A loguru sink of ``library`` whose filter
    keeps the records with its name then shows them, at its own level and in
    its own file, and CyteArc's sink does not. Blocks nest, and the end of a
    block restores what held before it, also after an error. Hold a block around
    calls to CyteArc, not across a ``yield``: a generator that pauses inside it
    leaves the block open for the code that reads the generator.

    Args:
        library: Name that marks the calling library's records, such as
            ``"scarf"``.
        progress: Whether CyteArc shows progress bars in the block, whatever
            :func:`cytearc.configure_output` set.
    """
    # Imported when called, so this module still loads alone from its file.
    from cytearc.utils.arguments import bool_argument

    progress = bool_argument(progress, "progress")
    if not isinstance(library, str) or not library:
        raise TypeError("library must be a non-empty string")
    token = _HOST.set((library, progress))
    try:
        yield
    finally:
        _HOST.reset(token)


# The warnings that CyteArc logs or issues in the current context, while a
# caller collects them.
_WARNINGS: ContextVar[list[str] | None] = ContextVar(
    "cytearc_collected_warnings",
    default=None,
)


def note_warning(message: str) -> None:
    """Add ``message`` to the warnings that the current context collects."""
    collected = _WARNINGS.get()
    if collected is not None:
        collected.append(str(message))


@contextmanager
def collect_warnings() -> Iterator[list[str]]:
    """Collect the warnings that CyteArc logs or issues in this context.

    The list gains each WARNING or higher record that CyteArc logs, and each
    warning that it issues with :func:`cytearc.utils.warnings.warn`, from this
    thread or asyncio task, so concurrent work elsewhere is not collected.
    Display is unchanged.
    """
    collected: list[str] = []
    token = _WARNINGS.set(collected)

    def collecting(record: Any) -> bool:
        return (
            record["extra"].get(_LOGGED_EXTRA) is True
            and not record["extra"].get(UNCOLLECTED_EXTRA)
            and _WARNINGS.get() is collected
        )

    handler = logger.add(
        lambda message: collected.append(message.record["message"]),
        level="WARNING",
        filter=collecting,
        format="{message}",
        catch=True,
    )
    try:
        yield collected
    finally:
        try:
            logger.remove(handler)
        except ValueError:
            pass
        _WARNINGS.reset(token)


def configure_output(
    *,
    level: str | None = None,
    progress: bool | None = None,
    timestamps: bool | None = None,
    stdlib: bool | None = None,
) -> None:
    """Configure CyteArc's logging and progress output.

    Unspecified settings retain their current values. The level and
    timestamps apply to CyteArc's own log sink, which shows only the records
    logged through ``cytearc.logger``, so other code's loguru output keeps its
    own handlers and levels.

    Args:
        level: The lowest level that CyteArc's sink shows, such as
            ``"WARNING"``.
        progress: Whether to display progress bars. Pipeline progress events
            are emitted either way.
        timestamps: Whether log lines start with a timestamp.
        stdlib: True sends CyteArc's records, at or above ``level``, to the
            standard-library logger named ``"cytearc"`` instead of stdout or
            the file that ``set_verbosity`` chose, for an application that
            configures ``logging``. A forwarded record keeps the details of
            the call that logged it: its ``module``, ``pathname``, ``lineno``,
            and ``funcName``, and loguru's level name, such as ``SUCCESS``, as
            its ``levelname``. A record logged during a pipeline stage carries
            the run and stage as its ``cytearc_run_id`` and ``cytearc_stage``
            attributes. False restores the stdout sink, or the file that
            ``set_verbosity`` chose.
    """
    # Imported when called, so this module still loads alone from its file.
    from cytearc.utils.arguments import optional_bool_argument

    progress = optional_bool_argument(progress, "progress")
    timestamps = optional_bool_argument(timestamps, "timestamps")
    stdlib = optional_bool_argument(stdlib, "stdlib")
    update_handler = False
    if level is not None:
        _config.level = _resolve_level(level)
        update_handler = True
    if progress is not None:
        _config.progress = progress
    if timestamps is not None:
        _config.timestamps = timestamps
        update_handler = True
    if stdlib is not None:
        _config.stdlib = stdlib
        update_handler = True
    if update_handler:
        _install_cytearc_handler()


def set_verbosity(level: str | None = None, filepath: str | None = None) -> None:
    """Set CyteArc's logging level and optional output file.

    Like :func:`configure_output`, this changes only CyteArc's own sink. It
    selects stdout or the file, so it also ends a ``stdlib`` bridge.
    """
    _config.level = _resolve_level(level)
    _config.filepath = filepath
    _config.stdlib = False
    _install_cytearc_handler()
