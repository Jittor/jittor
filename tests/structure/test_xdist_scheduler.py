"""Worker recovery must conclude every item and retain the crash failure."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from _helpers.child_process import run_python_child


TEST_ROOT = Path(__file__).resolve().parents[1]


class _Config:
    def __init__(self, workers):
        self.workers = workers

    def getvalue(self, name):
        assert name == "tx"
        return ["%d*popen" % self.workers]


class _Node:
    def __init__(self, name):
        self.gateway = SimpleNamespace(id=name)
        self.shutting_down = False
        self.queue = []
        self.batches = []

    def send_runtest_some(self, indices):
        self.batches.append(list(indices))
        self.queue.extend(indices)

    def shutdown(self):
        self.shutting_down = True


def _scheduler(workers):
    pytest.importorskip("xdist", reason="pytest-xdist is not installed")
    from _helpers.xdist_scheduler import RestartSafeLoadGroupScheduling

    return RestartSafeLoadGroupScheduling(_Config(workers))


def _register(scheduler, node, collection):
    scheduler.add_node(node)
    scheduler.add_node_collection(node, collection)


def _advance(scheduler, node, completed):
    # remote.run_one_test requires a next index or SHUTDOWN before starting.
    if node.queue and (len(node.queue) >= 2 or node.shutting_down):
        index = node.queue.pop(0)
        completed.append(index)
        scheduler.mark_test_complete(node, index)
        return True
    return False


@pytest.mark.parametrize("crash", [False, True])
def test_two_hundred_groups_finish_with_and_without_worker_replacement(crash):
    scheduler = _scheduler(4)
    collection = ["test_demo.py::test_%03d" % i for i in range(200)]
    nodes = [_Node("gw%d" % i) for i in range(4)]
    for node in nodes:
        _register(scheduler, node, collection)
    scheduler.schedule()
    completed = []
    for _ in range(15):
        for node in nodes:
            assert _advance(scheduler, node, completed)
    if crash:
        dead = nodes.pop()
        failed_index = dead.queue[0]
        assert scheduler.remove_node(dead) == collection[failed_index]
        replacement = _Node("gw4")
        nodes.append(replacement)
        _register(scheduler, replacement, collection)
        scheduler.schedule()
    for _ in range(200):
        progress = [_advance(scheduler, node, completed) for node in nodes]
        if not any(progress):
            break
    assert sorted(completed) == list(range(200))
    assert scheduler.tests_finished and not scheduler.has_pending
    assert not scheduler.workqueue
    assert all(node.shutting_down and not node.queue for node in nodes)
    assert all(batch for node in nodes for batch in node.batches)


def test_partly_completed_group_preserves_flags_and_crash_identity():
    scheduler = _scheduler(1)
    node = _Node("gw0")
    collection = ["test_a.py::test_%d@shared" % i for i in range(3)]
    collection.append("test_b.py::test_done")
    _register(scheduler, node, collection)
    scheduler.schedule()
    scheduler.mark_test_complete(node, 0)
    scheduler.mark_test_complete(node, 3)
    original = scheduler.assigned_work[node]["shared"]
    assert scheduler.remove_node(node) == collection[1]
    assert list(scheduler.workqueue) == ["shared"]
    assert scheduler.workqueue["shared"] is original
    assert original == {collection[0]: True, collection[1]: False, collection[2]: False}


def test_replacement_waits_for_collection_and_receives_lookahead():
    scheduler = _scheduler(1)
    collection = ["test_demo.py::test_%d" % i for i in range(4)]
    dead = _Node("gw0")
    _register(scheduler, dead, collection)
    scheduler.schedule()
    replacement = _Node("gw1")
    scheduler.add_node(replacement)
    assert scheduler.remove_node(dead) == collection[0]
    assert replacement.queue == []
    scheduler.add_node_collection(replacement, collection)
    scheduler.schedule()
    assert len(replacement.queue) >= 2
    completed = []
    while _advance(scheduler, replacement, completed):
        pass
    assert sorted(completed) == list(range(4))
    assert scheduler.tests_finished


@pytest.mark.parametrize("remaining", [0, 1, 2])
def test_replacement_drains_short_or_empty_tail(remaining):
    scheduler = _scheduler(1)
    collection = ["test_demo.py::test_%d" % i for i in range(remaining + 1)]
    dead = _Node("gw0")
    _register(scheduler, dead, collection)
    scheduler.schedule()
    scheduler.mark_test_complete(dead, 0)
    replacement = _Node("gw1")
    scheduler.add_node(replacement)
    expected_crash = collection[1] if remaining else None
    assert scheduler.remove_node(dead) == expected_crash
    assert replacement.queue == []
    scheduler.add_node_collection(replacement, collection)
    scheduler.schedule()
    assert replacement.queue == list(range(1, remaining + 1))
    assert replacement.shutting_down or len(replacement.queue) >= 2
    completed = []
    while _advance(scheduler, replacement, completed):
        pass
    assert completed == list(range(1, remaining + 1))
    assert replacement.shutting_down and not replacement.queue
    assert scheduler.tests_finished and not scheduler.has_pending
    assert not scheduler.workqueue
    assert all(replacement.batches)


def test_other_distribution_modes_keep_their_original_scheduler():
    from _helpers.pytest_policy import pytest_xdist_make_scheduler

    for mode in ("load", "loadfile", "loadscope", "worksteal", "no"):
        assert (
            pytest_xdist_make_scheduler(SimpleNamespace(getvalue=lambda name: mode), None) is None
        )


@pytest.mark.parametrize("workers", [1, 4])
def test_real_worker_exit_finishes_and_preserves_failure(tmp_path, workers):
    pytest.importorskip("xdist", reason="pytest-xdist is not installed")
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    # Exercise the shared policy's real scheduler hook without activating the
    # rest of the monorepo policy in this product-free fixture suite.
    (tmp_path / "conftest.py").write_text(
        "from _helpers.pytest_policy import pytest_xdist_make_scheduler\n", encoding="utf-8"
    )
    (tmp_path / "test_recovery.py").write_text(
        "import os\nfrom pathlib import Path\nimport pytest\n"
        "@pytest.mark.parametrize('index', range(40))\n"
        "def test_item(index):\n"
        "    if index == 16 and not Path('crashed').exists():\n"
        "        Path('crashed').write_text('worker exit 1')\n"
        "        os._exit(1)\n"
        "    path = Path('passed_%d' % index)\n"
        "    assert not path.exists(), 'completed item ran twice'\n"
        "    path.write_text('passed')\n",
        encoding="utf-8",
    )
    completed = run_python_child(
        [
            "-m",
            "pytest",
            "-c",
            str(tmp_path / "pytest.ini"),
            "-p",
            "no:cacheprovider",
            "-n",
            str(workers),
            "--dist",
            "loadgroup",
            "--max-worker-restart",
            "1",
            "-q",
            str(tmp_path / "test_recovery.py"),
        ],
        cwd=tmp_path,
        env={"PYTHONPATH": os.pathsep.join([str(TEST_ROOT), os.environ.get("PYTHONPATH", "")])},
        without_torch_mode=True,
        crash_isolated=True,
        merge_stderr=True,
        timeout=90,
    )
    (tmp_path / "pytest.log").write_text(completed.stdout, encoding="utf-8")
    assert completed.returncode == 1, completed.stdout
    assert "1 failed, 40 passed" in completed.stdout, completed.stdout
    assert (tmp_path / "crashed").read_text() == "worker exit 1"
    assert sorted(int(p.name.split("_")[1]) for p in tmp_path.glob("passed_*")) == list(range(40))
