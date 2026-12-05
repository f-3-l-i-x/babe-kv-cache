"""pytest configuration of the crosscheck (docs/plan.md 13.8 item 1).

CTest passes BABE_KV_HOST_LIB (libbabe_kv_host.so) and, if the CMake cache
variable BABE_KV_GGML_LIB_DIR is set, BABE_KV_GGML_LIB_DIR. Without the
babe library, numpy or the ggml libraries every test is skipped; a run in
which every test was skipped exits with 77, which CTest reports as
"skipped" (SKIP_RETURN_CODE) instead of "passed".
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import xcheck  # noqa: E402

SKIP_EXIT_CODE = 77


@pytest.fixture(scope="session")
def np():
    return pytest.importorskip("numpy")


@pytest.fixture(scope="session")
def babe():
    path = os.environ.get("BABE_KV_HOST_LIB")
    if not path:
        pytest.skip("BABE_KV_HOST_LIB is not set (configure with -DBABE_KV_CROSSCHECK=ON "
                    "and run through ctest -L crosscheck)")
    return xcheck.Babe(path)


@pytest.fixture(scope="session")
def ggml():
    lib_dir = xcheck.ggml_lib_dir()
    if lib_dir is None:
        pytest.skip("libggml-base.so / libggml-cpu.so not found (install llama-cpp-python "
                    "or set BABE_KV_GGML_LIB_DIR)")
    g = xcheck.Ggml(lib_dir)
    print(f"\nggml libraries: {lib_dir} (llama-cpp-python {xcheck.llama_cpp_python_version()})")
    return g


def pytest_sessionfinish(session, exitstatus):
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is None or exitstatus != 0:
        return
    stats = reporter.stats
    ran = sum(len(stats.get(k, [])) for k in ("passed", "failed", "error", "xfailed", "xpassed"))
    if ran == 0 and stats.get("skipped"):
        session.exitstatus = SKIP_EXIT_CODE
