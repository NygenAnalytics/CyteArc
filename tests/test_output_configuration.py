import asyncio
import inspect
import io
import json
import os
import re
import subprocess
import sys
import threading
from collections.abc import Iterator
from importlib.metadata import version

import pytest
from loguru import logger as host_logger

from cytearc.storage.parallel import _imap_ordered
from cytearc.utils import configure_output, host_output, logger, set_verbosity, tqdmbar
from cytearc.utils.logging import (
    _config,
    _OutputConfig,
    collect_warnings,
    progress_enabled,
)
from tests.conftest import quiet_cytearc_output


@pytest.fixture(autouse=True)
def _restore_output_configuration():
    yield
    quiet_cytearc_output()


def test_import_defaults_are_notebook_first_in_isolated_process():
    code = """
import json
import cytearc
from cytearc.utils.logging import _config, progress_enabled

cytearc.logger.info("default output")
print(json.dumps({"level": _config.level, "progress": progress_enabled()}))
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    lines = result.stdout.splitlines()

    assert lines[0] == "INFO: default output"
    assert json.loads(lines[-1]) == {"level": "INFO", "progress": True}
    assert "\x1b" not in result.stdout


def test_configure_output_updates_settings_independently(capsys):
    configure_output(level="WARNING", progress=True)
    configure_output(timestamps=True)
    logger.warning("timestamped")
    output = capsys.readouterr().out

    assert _config.level == "WARNING"
    assert progress_enabled()
    assert re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}"
        r"[+-]\d{2}:\d{2} \| WARNING \| timestamped\n",
        output,
    )


def test_set_verbosity_file_output_has_no_ansi_codes(tmp_path):
    path = tmp_path / "cytearc.log"
    set_verbosity("INFO", str(path))
    logger.warning("file output")
    output = path.read_text(encoding="utf-8")

    assert output == "WARNING: file output\n"
    assert "\x1b" not in output


def test_reconfiguration_preserves_caller_sink_and_configured_level():
    captured: list[str] = []
    sink = logger.add(
        lambda message: captured.append(message.record["message"]),
        level="TRACE",
    )
    try:
        configure_output(level="WARNING")
        logger.debug("caller only")
        logger.warning("visible warning")
    finally:
        logger.remove(sink)

    assert captured == ["caller only", "visible warning"]
    assert _config.level == "WARNING"


def test_reconfiguration_tolerates_a_stale_cytearc_handler(capsys):
    logger.remove()
    configure_output(level="DEBUG")
    logger.debug("restored")

    assert capsys.readouterr().out == "DEBUG: restored\n"


def test_quieting_the_output_keeps_only_errors_on_stderr(tmp_path, monkeypatch):
    log_file = tmp_path / "cytearc.log"
    set_verbosity("DEBUG", str(log_file))
    configure_output(progress=True, timestamps=True)
    # Streams that stay open after the test, unlike those of capsys, since
    # the handler keeps the stderr that it is added with.
    stdout, stderr = io.StringIO(), io.StringIO()
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)

    quiet_cytearc_output()
    logger.info("an INFO line")
    logger.warning("a warning")
    logger.error("an error")

    assert stdout.getvalue() == ""
    assert stderr.getvalue().endswith(" - an error\n")
    assert "an INFO line" not in stderr.getvalue()
    assert "a warning" not in stderr.getvalue()
    assert log_file.read_text(encoding="utf-8") == ""
    assert _config == _OutputConfig(progress=False)


@pytest.mark.parametrize("setting", ["progress", "timestamps"])
def test_configure_output_requires_boolean_settings(setting):
    with pytest.raises(TypeError, match=f"^{setting} must be a boolean or None$"):
        configure_output(**{setting: 1})


@pytest.fixture
def host_lines() -> Iterator[list[str]]:
    """The lines of a host library's sink, which shows its own records from WARNING."""
    lines: list[str] = []
    sink = host_logger.add(
        lambda message: lines.append(str(message).rstrip("\n")),
        level="WARNING",
        format="{level}: {message}",
        filter=lambda record: record["extra"].get("emitting_library") == "host",
    )
    yield lines
    host_logger.remove(sink)


def test_host_output_gives_records_to_the_sink_of_the_calling_library(
    host_lines, capsys
):
    configure_output(level="DEBUG")

    logger.info("before")
    with host_output("host", progress=False):
        logger.info("below the host's level")
        logger.warning("in the block")
    logger.warning("after")

    assert host_lines == ["WARNING: in the block"]
    assert capsys.readouterr().out.splitlines() == ["INFO: before", "WARNING: after"]


@pytest.mark.parametrize("sink", ["stdout", "file", "standard logging"])
def test_no_sink_of_cytearc_shows_the_output_of_a_host(
    sink, host_lines, capsys, caplog, tmp_path
):
    log_file = tmp_path / "cytearc.log"
    set_verbosity("INFO", str(log_file) if sink == "file" else None)
    configure_output(stdlib=sink == "standard logging")
    caplog.set_level("INFO", logger="cytearc")

    logger.warning("before")
    with host_output("host", progress=False):
        logger.warning("in the block")
    logger.warning("after")

    shown = {
        "stdout": capsys.readouterr().out.splitlines(),
        "file": log_file.read_text().splitlines() if sink == "file" else [],
        "standard logging": [
            f"{record.levelname}: {record.message}" for record in caplog.records
        ],
    }
    expected = {"stdout": [], "file": [], "standard logging": []}
    expected[sink] = ["WARNING: before", "WARNING: after"]
    assert shown == expected
    assert host_lines == ["WARNING: in the block"]


def test_host_output_restores_what_held_before_also_after_an_error(host_lines, capsys):
    configure_output(level="INFO", progress=True)

    with pytest.raises(RuntimeError, match="in a nested block"):
        with host_output("host", progress=False):
            with host_output("another", progress=True):
                logger.warning("to another library")
                assert progress_enabled()
            logger.warning("to the host again")
            assert not progress_enabled()
            raise RuntimeError("in a nested block")
    logger.warning("to CyteArc again")

    assert progress_enabled()
    assert host_lines == ["WARNING: to the host again"]
    assert capsys.readouterr().out == "WARNING: to CyteArc again\n"


@pytest.mark.parametrize("own", [True, False])
@pytest.mark.parametrize("hosts", [True, False])
def test_the_host_decides_on_progress_bars(own, hosts):
    configure_output(progress=own)

    with host_output("host", progress=hosts):
        with tqdmbar(total=1, file=io.StringIO()) as bar:
            assert bar.disable is not hosts
    with tqdmbar(total=1, file=io.StringIO()) as bar:
        assert bar.disable is not own
    assert _config.progress is own


def test_host_output_holds_in_its_own_thread_and_the_workers_of_its_calls(
    host_lines, capsys
):
    configure_output(level="INFO")
    entered, logged = threading.Event(), threading.Event()

    def beside():
        entered.wait(10)
        logger.warning("another thread")
        logged.set()

    other = threading.Thread(target=beside)
    other.start()
    with host_output("host", progress=False):
        entered.set()
        assert logged.wait(10)
        list(
            _imap_ordered(range(3), lambda k: logger.warning(f"worker {k}"), workers=2)
        )
    other.join()

    assert sorted(host_lines) == [f"WARNING: worker {k}" for k in range(3)]
    assert capsys.readouterr().out == "WARNING: another thread\n"


def test_host_output_holds_in_its_own_task(host_lines, capsys):
    configure_output(level="INFO")

    async def call(name, library=None):
        if library is None:
            await asyncio.sleep(0)
            logger.warning(name)
            return
        with host_output(library, progress=False):
            await asyncio.sleep(0)
            logger.warning(name)

    async def both():
        await asyncio.gather(call("the host's", "host"), call("CyteArc's"))

    asyncio.run(both())

    assert host_lines == ["WARNING: the host's"]
    assert capsys.readouterr().out == "WARNING: CyteArc's\n"


def test_a_format_keyword_does_not_change_whose_output_a_record_is(host_lines, capsys):
    configure_output(level="INFO")

    logger.warning("{emitting_library} {cytearc}", emitting_library="host", cytearc=0)
    with host_output("host", progress=False):
        logger.warning("{emitting_library}", emitting_library="cytearc")

    assert capsys.readouterr().out == "WARNING: host 0\n"
    assert host_lines == ["WARNING: cytearc"]


def test_the_warnings_of_cytearc_are_collected_in_the_output_of_a_host(host_lines):
    # A pipeline stage keeps the warnings that CyteArc logs, and not those of a host's
    # own code, such as a function that the host passes to CyteArc.
    with host_output("host", progress=False), collect_warnings() as collected:
        logger.warning("from CyteArc")
        host_logger.bind(emitting_library="host").warning("from the host")

    assert collected == ["from CyteArc"]
    assert host_lines == ["WARNING: from CyteArc", "WARNING: from the host"]


@pytest.mark.parametrize("library", [None, "", 7])
def test_host_output_requires_the_name_of_a_library(library):
    with pytest.raises(TypeError, match="^library must be a non-empty string$"):
        with host_output(library, progress=True):
            pass


def test_host_output_requires_a_choice_on_progress_bars():
    # A function of CyteArc checks its flags before its other arguments.
    with pytest.raises(TypeError, match="^progress must be a boolean$"):
        with host_output(None, progress=None):
            pass


def test_libraries_call_host_output_by_this_signature_through_cytearc_1():
    parameters = inspect.signature(host_output).parameters
    assert [(p.name, p.kind.name, p.default) for p in parameters.values()] == [
        ("library", "POSITIONAL_OR_KEYWORD", inspect.Parameter.empty),
        ("progress", "KEYWORD_ONLY", inspect.Parameter.empty),
    ]


def test_loading_tolerates_an_already_removed_default_handler():
    import importlib.util

    import cytearc.utils.logging as cytearc_logging

    # An application, like this test session, may remove Loguru's default
    # handler 0 before CyteArc's logging module loads.
    with pytest.raises(ValueError, match="^There is no existing handler with id 0$"):
        logger.remove(0)
    spec = importlib.util.spec_from_file_location(
        "cytearc_logging_copy", cytearc_logging.__file__
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module._config == module._OutputConfig()
    assert module._handler_id is not None
    # Removing the copy's handler succeeds only because loading installed it.
    logger.remove(module._handler_id)


def _environment(**changes: str) -> dict[str, str]:
    """This process's environment, without what makes a child write to its stderr."""
    # A coverage run measures subprocesses through these variables, and its
    # messages would join the child's stderr.
    inherited = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("COVERAGE_", "COV_CORE_"))
    }
    return {**inherited, **changes}


def _run_isolated(code: str, **environment: str) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh interpreter whose stderr holds only its own output."""
    return subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        env=_environment(**environment),
    )


# Loguru colors its default handler on CI services and in PyCharm even when
# stderr is a pipe, so other code's records are compared without the colors.
_ANSI_COLOR = re.compile(r"\x1b\[[0-9;]*m")


def _stderr_lines(result: subprocess.CompletedProcess) -> list[str]:
    """Return the lines of ``result``'s stderr without terminal colors."""
    return _ANSI_COLOR.sub("", result.stderr).splitlines()


def test_host_loguru_output_keeps_its_default_handler_and_level():
    code = """
from loguru import logger
import cytearc
import cytearc.utils.logging

logger.debug("host debug")
cytearc.logger.info("cytearc info")
cytearc.configure_output(level="ERROR")
logger.warning("host warning")
cytearc.logger.warning("cytearc warning")
cytearc.logger.error("cytearc error")
"""
    result = _run_isolated(code)
    errors = _stderr_lines(result)

    # CyteArc's records appear once, on stdout, in CyteArc's format.
    assert result.stdout.splitlines() == ["INFO: cytearc info", "ERROR: cytearc error"]
    # Other code keeps loguru's default stderr handler, its DEBUG level, and
    # its format, and CyteArc's level setting does not silence it.
    assert len(errors) == 2
    assert "| DEBUG    | __main__:<module>:6 - host debug" in errors[0]
    assert "| WARNING  | __main__:<module>:9 - host warning" in errors[1]


def test_an_application_that_configured_loguru_keeps_its_handlers():
    code = """
import sys
from loguru import logger

logger.remove()
host = logger.add(sys.stdout, format="HOST {level} {message}", level="DEBUG")
import cytearc
import cytearc.utils.logging

logger.info("host first")
logger.debug("host debug")
cytearc.configure_output(level="ERROR")
logger.info("host info")
logger.remove(host)
"""
    result = _run_isolated(code)

    # CyteArc's own sink shows none of the application's records, and the
    # application's handler prints each of them once, below CyteArc's level too.
    assert result.stdout.splitlines() == [
        "HOST INFO host first",
        "HOST DEBUG host debug",
        "HOST INFO host info",
    ]
    assert result.stderr == ""


def test_the_default_handler_keeps_the_filter_of_loguru_filter():
    # The logging module is imported before the host logs; cytearc's lazy facade
    # alone would load it only at the first use of cytearc.logger.
    code = """
from loguru import logger
import cytearc.utils.logging

logger.patch(lambda record: record.update(name="hostapp.sub")).info("kept")
logger.patch(lambda record: record.update(name="hostapplication")).info("other")
logger.info("main module")
cytearc.logger.info("cytearc")
"""
    result = _run_isolated(code, LOGURU_FILTER="hostapp")
    errors = _stderr_lines(result)

    assert len(errors) == 1 and errors[0].endswith(" - kept")
    assert result.stdout.splitlines() == ["INFO: cytearc"]


def test_the_default_handler_leaves_out_the_records_of_libraries():
    # scarf shows its records through its own sink, and filters loguru's handler as
    # CyteArc does, so the handler may get the filter twice.
    code = """
from loguru import logger
import cytearc.utils.logging

cytearc.utils.logging._leave_library_records_out_of_loguru_default()
logger.bind(emitting_library="scarf").warning("scarf warning")
cytearc.logger.warning("cytearc warning")
logger.warning("host warning for {library}", library="RNA")
"""
    result = _run_isolated(code)
    errors = _stderr_lines(result)

    # The host's record stays, though loguru keeps its library keyword as an extra.
    assert len(errors) == 1 and errors[0].endswith(" - host warning for RNA")
    assert result.stdout.splitlines() == ["WARNING: cytearc warning"]


def test_an_application_removes_the_default_handler_by_its_number():
    code = """
import sys
from loguru import logger
import cytearc.utils.logging

logger.remove(0)
logger.add(sys.stdout, format="HOST {message}")
logger.warning("host warning")
"""
    result = _run_isolated(code)

    assert result.stdout.splitlines() == ["HOST host warning"]
    assert result.stderr == ""


def test_an_import_with_stderr_redirected_loses_no_later_message():
    code = """
import contextlib
import io
from loguru import logger

with contextlib.redirect_stderr(io.StringIO()):
    import cytearc.utils.logging
logger.warning("host warning")
"""
    errors = _stderr_lines(_run_isolated(code))

    assert len(errors) == 1 and errors[0].endswith(" - host warning")


# Without a handler of loguru's own, the first sink that an application adds is
# number 0, and it receives every record.
_OWN_FIRST_SINK = """
import sys
from loguru import logger

assert logger.add(sys.stdout, format="HOST {message}") == 0
import cytearc.utils.logging

logger.warning("host warning")
cytearc.logger.warning("cytearc warning")
"""
_WITHOUT_STDERR = f"""
import os
import sys

os.close(2)
os.execv(sys.executable, [sys.executable, "-c", {_OWN_FIRST_SINK!r}])
"""


@pytest.mark.parametrize(
    ("code", "environment"),
    [(_OWN_FIRST_SINK, {"LOGURU_AUTOINIT": "False"}), (_WITHOUT_STDERR, {})],
    ids=["autoinit-off", "no-stderr"],
)
def test_the_first_sink_of_an_application_is_left_as_it_is(code, environment):
    result = _run_isolated(code, **environment)

    assert result.stdout.splitlines() == [
        "HOST host warning",
        "HOST cytearc warning",
        "WARNING: cytearc warning",
    ]


def test_a_notebook_shows_each_record_once():
    # In a kernel, sys.stderr is a stream of IPython's, not the process's own. An import
    # whose output is captured must leave the notebook's later messages in place.
    from jupyter_client.manager import start_new_kernel

    streams: dict[str, str] = {"stdout": "", "stderr": ""}

    def keep(message):
        if message["msg_type"] == "stream":
            streams[message["content"]["name"]] += message["content"]["text"]

    manager, client = start_new_kernel(env=_environment())
    try:
        for cell in (
            "from loguru import logger",
            "%%capture\nimport cytearc.utils.logging",
            "cytearc.logger.warning('cytearc warning')\n"
            "logger.bind(emitting_library='scarf').warning('scarf warning')\n"
            "logger.warning('notebook warning')",
        ):
            reply = client.execute_interactive(cell, timeout=60, output_hook=keep)
            assert reply["content"]["status"] == "ok", reply["content"]
    finally:
        client.stop_channels()
        manager.shutdown_kernel(now=True)

    assert streams["stdout"].splitlines() == ["WARNING: cytearc warning"]
    errors = _ANSI_COLOR.sub("", streams["stderr"]).splitlines()
    assert len(errors) == 1 and errors[0].endswith(" - notebook warning")


def test_loguru_has_the_private_names_that_the_filter_of_its_handler_uses():
    code = """
from loguru import logger
try:
    from loguru import _defaults
except ImportError:
    _defaults = None

handlers = getattr(getattr(logger, "_core", None), "handlers", {})
found = {
    "Logger._core.handlers": 0 in handlers,
    "Handler._filter": hasattr(handlers.get(0), "_filter"),
    "_defaults.LOGURU_AUTOINIT": hasattr(_defaults, "LOGURU_AUTOINIT"),
}
print(", ".join(name for name in found if not found[name]))
"""
    renamed = _run_isolated(code).stdout.strip()

    assert not renamed, (
        f"loguru {version('loguru')} no longer has {renamed}; change "
        "_leave_library_records_out_of_loguru_default in cytearc/utils/logging.py, and "
        "the versions of loguru that pyproject.toml allows"
    )


def test_a_sink_shows_only_the_output_of_its_library():
    import cytearc.utils.logging as cytearc_logging

    def record(name: str, **extra: object) -> dict[str, object]:
        return {"name": name, "extra": extra}

    is_cytearc = cytearc_logging._cytearc_output
    assert is_cytearc(record("anything", emitting_library="cytearc"))
    assert not is_cytearc(record("cytearc", emitting_library="scarf"))
    assert not is_cytearc(record("cytearc.storage"))
