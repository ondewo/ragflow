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
"""The SDK parse endpoint (``POST /datasets/<id>/chunks``) does its work off the event loop.

Queueing a document's tasks retries its Redis writes for up to
``TASK_QUEUE_RETRY_SECONDS`` and goes through blocking database and
document-store calls. Run on the event loop, that stalls every request of the
server process, so ``parse`` hands the per-document work to
``thread_pool_exec``. The chunk_api import chain is stubbed as in
``test_add_chunk_order.py``.
"""

import asyncio
import importlib.util
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import common.doc_store.doc_store_base as _real_doc_store_base


class _PassthroughManager:
    def route(self, *_args, **_kwargs):
        return lambda func: func


def _stub(monkeypatch, name, **attrs):
    mod = ModuleType(name)
    if name == "common.doc_store.doc_store_base":
        mod.__dict__.update({k: v for k, v in vars(_real_doc_store_base).items() if not k.startswith("__")})
    for key, value in attrs.items():
        setattr(mod, key, value)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def _load_chunk_api(monkeypatch, *, document_ids, run_threads):
    """Load chunk_api.py with its import chain stubbed; ``run_threads`` collects the thread of every DocumentService.run."""

    async def _get_request_json():
        return {"document_ids": list(document_ids)}

    async def _thread_pool_exec(func, *args, **kwargs):
        return await asyncio.to_thread(func, *args, **kwargs)

    def _run(*_args, **_kwargs):
        run_threads.append(threading.get_ident())

    documents = {doc_id: SimpleNamespace(id=doc_id, kb_id="kb-1", to_dict=lambda doc_id=doc_id: {"id": doc_id, "kb_id": "kb-1"}) for doc_id in document_ids}

    _stub(monkeypatch, "api.apps", current_user=SimpleNamespace(id="tenant-1"), login_required=lambda func: func)
    _stub(monkeypatch, "api.apps.services", structure_graph_common=SimpleNamespace())
    _stub(monkeypatch, "api.apps.services.structure_graph_common")
    _stub(monkeypatch, "api.db.db_models", Document=MagicMock(), Task=MagicMock())
    _stub(
        monkeypatch,
        "api.db.joint_services.tenant_model_service",
        get_tenant_default_model_by_type=lambda *_a, **_k: {},
        resolve_model_config=lambda *_a, **_k: {},
    )
    _stub(monkeypatch, "api.db.services.doc_metadata_service", DocMetadataService=SimpleNamespace)
    _stub(monkeypatch, "api.db.services.document_counter_service", release_reparse_counters=lambda *_a, **_k: None)
    _stub(
        monkeypatch,
        "api.db.services.document_service",
        DocumentService=SimpleNamespace(
            query=lambda id, kb_id: [documents[id]],
            filter_update=lambda *_a, **_k: 1,
            get_by_id=lambda doc_id: (True, documents[doc_id]),
            run=_run,
        ),
    )
    _stub(
        monkeypatch,
        "api.db.services.knowledgebase_service",
        KnowledgebaseService=SimpleNamespace(
            accessible=lambda **_kwargs: True,
            get_by_id=lambda *_a, **_k: (True, SimpleNamespace(tenant_id="tenant-1", pipeline_id="")),
        ),
        validate_dataset_embedding_models=lambda *_a, **_k: None,
    )
    _stub(monkeypatch, "api.db.services.llm_service", LLMBundle=SimpleNamespace)
    _stub(monkeypatch, "api.db.services.search_service", SearchService=SimpleNamespace)
    _stub(
        monkeypatch,
        "api.db.services.task_service",
        TaskService=SimpleNamespace(filter_delete=lambda *_a, **_k: None),
        cancel_all_task_of=lambda *_a, **_k: None,
    )
    _stub(monkeypatch, "api.db.services.tenant_llm_service", TenantLLMService=SimpleNamespace)
    _stub(
        monkeypatch,
        "api.utils.api_utils",
        add_tenant_id_to_kwargs=lambda func: func,
        check_duplicate_ids=lambda ids, _kind: (ids, []),
        construct_json_result=lambda code=0, message="", data=None: {"code": code, "message": message, "data": data},
        get_error_data_result=lambda message="Sorry", code=100: {"code": code, "message": message},
        get_request_json=_get_request_json,
        get_result=lambda code=0, message="", data=None: {"code": code, "message": message, "data": data},
        server_error_response=lambda exc: {"code": 500, "message": str(exc)},
    )
    _stub(
        monkeypatch,
        "api.utils.image_utils",
        IMAGE_UPDATE_MODE_REMOVE="remove",
        IMAGE_UPDATE_MODES=("append", "replace", "remove"),
        remove_chunk_image=lambda *_a, **_k: None,
        store_chunk_image=lambda *_a, **_k: None,
    )
    _stub(
        monkeypatch,
        "api.utils.pagination_utils",
        DEFAULT_PAGE=1,
        DEFAULT_PAGE_SIZE=30,
        validate_rest_api_ids=lambda *_a, **_k: None,
        validate_rest_api_page=lambda *_a, **_k: 1,
        validate_rest_api_page_size=lambda *_a, **_k: 30,
    )
    _stub(
        monkeypatch,
        "api.utils.reference_metadata_utils",
        enrich_chunks_with_document_metadata=lambda *_a, **_k: None,
        resolve_reference_metadata_preferences=lambda *_a, **_k: [],
    )
    _stub(monkeypatch, "common", settings=SimpleNamespace(docStoreConn=SimpleNamespace(index_exist=lambda *_a: True, delete=lambda *_a: 0)))
    _stub(
        monkeypatch,
        "common.constants",
        LLMType=SimpleNamespace(EMBEDDING=SimpleNamespace(value="embedding")),
        ParserType=SimpleNamespace(TABLE=SimpleNamespace(value="table")),
        RetCode=SimpleNamespace(SUCCESS=0, EXCEPTION_ERROR=100, DATA_ERROR=102, SERVER_ERROR=500, ARGUMENT_ERROR=101),
        TaskStatus=SimpleNamespace(RUNNING=SimpleNamespace(value="1")),
    )
    _stub(monkeypatch, "common.doc_store.doc_store_base", OrderByExpr=SimpleNamespace)
    _stub(
        monkeypatch,
        "common.llm_request_context",
        normalize_llm_user_id=lambda user_id=None: user_id,
        reset_llm_request_context=lambda _token=None: None,
        set_llm_request_context=lambda **_kwargs: None,
    )
    _stub(
        monkeypatch,
        "common.metadata_utils",
        apply_meta_data_filter=lambda *_a, **_k: None,
        convert_conditions=lambda *_a, **_k: None,
        filter_doc_ids_by_metadata=lambda *_a, **_k: [],
    )
    _stub(monkeypatch, "common.misc_utils", thread_pool_exec=_thread_pool_exec)
    _stub(monkeypatch, "common.string_utils", is_content_empty=lambda value: not value, remove_redundant_spaces=lambda value: value)
    _stub(monkeypatch, "common.tag_feature_utils", validate_tag_features=lambda value: value)
    _stub(monkeypatch, "rag.app.tag", label_question=lambda *_a, **_k: None)
    _stub(
        monkeypatch,
        "rag.nlp",
        search=SimpleNamespace(index_name=lambda tenant_id: f"ragflow_{tenant_id}"),
        rag_tokenizer=SimpleNamespace(tokenize=lambda text: text, fine_grained_tokenize=lambda text: text),
    )
    _stub(monkeypatch, "rag.prompts.generator", cross_languages=lambda *_a, **_k: None, keyword_extraction=lambda *_a, **_k: None)
    _stub(monkeypatch, "quart", request=SimpleNamespace())

    repo_root = Path(__file__).resolve().parents[5]
    module_path = repo_root / "api" / "apps" / "restful_apis" / "chunk_api.py"
    spec = importlib.util.spec_from_file_location("test_parse_off_event_loop_chunk_api", module_path)
    module = importlib.util.module_from_spec(spec)
    module.manager = _PassthroughManager()
    monkeypatch.setitem(sys.modules, "test_parse_off_event_loop_chunk_api", module)
    spec.loader.exec_module(module)
    return module


def test_parse_queues_documents_off_the_event_loop(monkeypatch):
    document_ids = ["doc-1", "doc-2"]
    run_threads = []
    chunk_api = _load_chunk_api(monkeypatch, document_ids=document_ids, run_threads=run_threads)

    async def _parse():
        return threading.get_ident(), await chunk_api.parse("tenant-1", "kb-1")

    loop_thread, result = asyncio.run(_parse())

    assert result["code"] == 0
    assert len(run_threads) == len(document_ids)
    assert loop_thread not in run_threads
