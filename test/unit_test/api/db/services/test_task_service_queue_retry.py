#
#  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#
from types import SimpleNamespace

import pytest

from api.db import FileType
from api.db.services import document_service, task_service


class _FlakyRedis:
    """queue_product that fails the given number of times per task before it succeeds (-1: never)."""

    def __init__(self, failures_by_call: dict[int, int] | None = None, default_failures: int = 0):
        self.failures_by_call = failures_by_call or {}
        self.default_failures = default_failures
        self.attempts: dict[str, int] = {}
        self.queued: list[dict] = []

    def queue_product(self, _queue, message):
        task_id = message["id"]
        attempt = self.attempts.get(task_id, 0)
        self.attempts[task_id] = attempt + 1
        call_index = len(self.attempts) - 1
        failures = self.failures_by_call.get(call_index, self.default_failures)
        if failures < 0 or attempt < failures:
            return False
        self.queued.append(message)
        return True


def _queue_tasks(monkeypatch, redis, pages=20, task_page_size=5, seed_ok=True):
    """Drive queue_tasks over a PDF that splits into ceil(pages / task_page_size) tasks."""
    inserted_tasks = []
    progress_updates = []
    aborted = []
    monkeypatch.setattr(task_service.settings, "STORAGE_IMPL", SimpleNamespace(get=lambda *_args: b"pdf"))
    monkeypatch.setattr(task_service.PdfParser, "total_page_number", lambda *_args: pages)
    monkeypatch.setattr(task_service.DocumentService, "get_chunking_config", lambda *_args: {})
    monkeypatch.setattr(task_service.TaskService, "get_tasks", lambda *_args: [])
    monkeypatch.setattr(task_service.DocumentService, "update_by_id", lambda *_args: None)
    monkeypatch.setattr(task_service, "bulk_insert_into_db", lambda _model, tasks, _replace: inserted_tasks.extend(tasks))
    monkeypatch.setattr(task_service.DocumentService, "begin2parse", lambda *_args: None)
    monkeypatch.setattr(task_service, "seed_doc_chunking_counter", lambda *_args: seed_ok)
    monkeypatch.setattr(task_service, "abort_doc_chunking_counter", lambda doc_id: aborted.append(doc_id))
    monkeypatch.setattr(task_service.REDIS_CONN, "queue_product", redis.queue_product)
    monkeypatch.setattr(task_service.TaskService, "update_progress", lambda task_id, info: progress_updates.append((task_id, info)))
    monkeypatch.setattr(task_service.time, "sleep", lambda _seconds: None)

    error = None
    try:
        task_service.queue_tasks(
            {
                "id": "doc-id",
                "name": "manual.pdf",
                "type": FileType.PDF.value,
                "parser_id": "naive",
                "parser_config": {"pages": [[1, pages]], "task_page_size": task_page_size},
            },
            "bucket",
            "manual.pdf",
            0,
        )
    except AssertionError as e:
        error = e
    return SimpleNamespace(inserted=inserted_tasks, progress_updates=progress_updates, aborted=aborted, error=error)


@pytest.mark.p2
def test_queue_tasks_rides_out_a_short_redis_outage(monkeypatch):
    redis = _FlakyRedis(default_failures=2)

    result = _queue_tasks(monkeypatch, redis)

    assert result.error is None
    assert [m["id"] for m in redis.queued] == [t["id"] for t in result.inserted]
    assert result.progress_updates == []
    assert result.aborted == []


@pytest.mark.p2
def test_queue_tasks_never_queues_a_message_twice(monkeypatch):
    # The second task's first write fails; only that write is retried.
    redis = _FlakyRedis(failures_by_call={1: 1})

    result = _queue_tasks(monkeypatch, redis)

    queued_ids = [m["id"] for m in redis.queued]
    assert result.error is None
    assert queued_ids == [t["id"] for t in result.inserted]
    assert len(queued_ids) == len(set(queued_ids))
    assert redis.attempts[result.inserted[0]["id"]] == 1
    assert redis.attempts[result.inserted[1]["id"]] == 2


@pytest.mark.p2
def test_queue_tasks_fails_the_unqueued_tasks_when_redis_stays_down(monkeypatch):
    monkeypatch.setattr(task_service, "TASK_QUEUE_RETRY_SECONDS", 0.0)
    # The first task gets into the queue, the rest never do.
    redis = _FlakyRedis(failures_by_call={0: 0}, default_failures=-1)

    result = _queue_tasks(monkeypatch, redis)

    assert isinstance(result.error, AssertionError)
    assert str(result.error) == task_service.REDIS_UNAVAILABLE_MSG
    assert [m["id"] for m in redis.queued] == [result.inserted[0]["id"]]
    failed_ids = [task_id for task_id, _ in result.progress_updates]
    assert failed_ids == [t["id"] for t in result.inserted[1:]]
    for _, info in result.progress_updates:
        assert info["progress"] == -1
        assert "[ERROR]Failed to queue the task" in info["progress_msg"]
    assert result.aborted == ["doc-id"]


@pytest.mark.p2
def test_queue_tasks_fails_every_task_when_the_counter_cannot_be_seeded(monkeypatch):
    monkeypatch.setattr(task_service, "TASK_QUEUE_RETRY_SECONDS", 0.0)
    redis = _FlakyRedis()

    result = _queue_tasks(monkeypatch, redis, seed_ok=False)

    assert isinstance(result.error, AssertionError)
    assert redis.queued == []
    assert [task_id for task_id, _ in result.progress_updates] == [t["id"] for t in result.inserted]
    assert result.aborted == ["doc-id"]


@pytest.mark.p2
def test_retry_redis_write_backs_off_until_the_deadline(monkeypatch):
    now = [0.0]
    sleeps = []
    monkeypatch.setattr(task_service.time, "monotonic", lambda: now[0])

    def fake_sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(task_service.time, "sleep", fake_sleep)
    monkeypatch.setattr(task_service, "TASK_QUEUE_RETRY_SECONDS", 15.0)

    assert task_service.retry_redis_write(lambda: False, "write") is False
    assert sleeps == [0.5, 1.0, 2.0, 4.0, 4.0, 3.5]
    assert sum(sleeps) == 15.0


@pytest.mark.p2
def test_retry_redis_write_returns_on_the_first_success(monkeypatch):
    results = iter([False, False, True])
    sleeps = []
    monkeypatch.setattr(task_service.time, "sleep", lambda seconds: sleeps.append(seconds))

    assert task_service.retry_redis_write(lambda: next(results), "write") is True
    assert sleeps == [0.5, 1.0]


@pytest.mark.p2
def test_queue_dataflow_fails_its_task_when_redis_stays_down(monkeypatch):
    progress_updates = []
    monkeypatch.setattr(task_service, "TASK_QUEUE_RETRY_SECONDS", 0.0)
    monkeypatch.setattr(task_service.TaskService.model, "delete", lambda: SimpleNamespace(where=lambda *_a: SimpleNamespace(execute=lambda: 0)))
    monkeypatch.setattr(task_service.DocumentService, "begin2parse", lambda *_args: None)
    monkeypatch.setattr(task_service, "bulk_insert_into_db", lambda **_kwargs: None)
    monkeypatch.setattr(task_service.DocumentService, "get_knowledgebase_id", lambda *_args: "kb-id")
    monkeypatch.setattr(task_service.REDIS_CONN, "queue_product", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(task_service.TaskService, "update_progress", lambda task_id, info: progress_updates.append((task_id, info)))

    ok, msg = task_service.queue_dataflow("tenant-id", "flow-id", "task-id", doc_id="doc-id")

    assert (ok, msg) == (False, task_service.REDIS_UNAVAILABLE_MSG)
    assert [task_id for task_id, _ in progress_updates] == ["task-id"]
    assert progress_updates[0][1]["progress"] == -1


@pytest.mark.p2
def test_queue_raptor_o_graphrag_tasks_fails_its_task_when_redis_stays_down(monkeypatch):
    progress_updates = []
    monkeypatch.setattr(task_service, "TASK_QUEUE_RETRY_SECONDS", 0.0)
    monkeypatch.setattr(document_service.DocumentService, "get_chunking_config", lambda *_args: {})
    monkeypatch.setattr(document_service, "bulk_insert_into_db", lambda *_args: None)
    monkeypatch.setattr(document_service.DocumentService, "begin2parse", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(document_service.REDIS_CONN, "queue_product", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(task_service.TaskService, "update_progress", lambda task_id, info: progress_updates.append((task_id, info)))

    with pytest.raises(AssertionError, match="Can't access Redis"):
        document_service.queue_raptor_o_graphrag_tasks({"id": "doc-id"}, "raptor", 0, fake_doc_id=task_service.GRAPH_RAPTOR_FAKE_DOC_ID)

    assert len(progress_updates) == 1
    assert progress_updates[0][1]["progress"] == -1
