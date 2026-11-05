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

from api.db.joint_services import tenant_model_service as tms

TENANT_ID = "tenant-1"
CHAT_MODEL = "chat-model@instance@Provider"
OTHER_CHAT_MODEL = "other-chat-model@instance@Provider"
NOT_A_CHAT_MODEL = "embedding-model@instance@Provider"
CHAT_MODEL_ID = "chat-model-id"
OTHER_CHAT_MODEL_ID = "other-chat-model-id"


def _patch_tenant(monkeypatch, **stored_models):
    defaults = {"llm_id": "", "embd_id": "", "rerank_id": "", "asr_id": "", "img2txt_id": "", "tts_id": None}
    monkeypatch.setattr(
        tms.TenantService,
        "get_by_id",
        lambda tenant_id: (True, SimpleNamespace(id=tenant_id, **{**defaults, **stored_models})),
    )


def _patch_resolve_model_id(monkeypatch):
    model_ids = {CHAT_MODEL: CHAT_MODEL_ID, OTHER_CHAT_MODEL: OTHER_CHAT_MODEL_ID}

    def _resolve_model_id(tenant_id, model_type, model_name):
        if model_name not in model_ids:
            raise LookupError(f"Model {model_name} not found for type {model_type}.")
        return model_ids[model_name]

    monkeypatch.setattr(tms, "resolve_model_id", _resolve_model_id)


@pytest.mark.p1
def test_changed_default_model_gets_its_id(monkeypatch):
    _patch_tenant(monkeypatch)
    _patch_resolve_model_id(monkeypatch)

    params = tms.ensure_tenant_default_model_ids(TENANT_ID, {"llm_id": CHAT_MODEL})

    assert params == {"llm_id": CHAT_MODEL, "tenant_llm_id": CHAT_MODEL_ID}


@pytest.mark.p1
def test_changed_default_model_that_cannot_be_resolved_is_refused(monkeypatch):
    _patch_tenant(monkeypatch, llm_id=CHAT_MODEL)
    _patch_resolve_model_id(monkeypatch)

    with pytest.raises(LookupError, match=NOT_A_CHAT_MODEL):
        tms.ensure_tenant_default_model_ids(TENANT_ID, {"llm_id": NOT_A_CHAT_MODEL})


@pytest.mark.p1
def test_stored_default_model_that_cannot_be_resolved_is_not_refused(monkeypatch):
    _patch_tenant(monkeypatch, embd_id=NOT_A_CHAT_MODEL)
    _patch_resolve_model_id(monkeypatch)

    params = tms.ensure_tenant_default_model_ids(TENANT_ID, {"llm_id": CHAT_MODEL, "embd_id": NOT_A_CHAT_MODEL})

    assert params == {"llm_id": CHAT_MODEL, "tenant_llm_id": CHAT_MODEL_ID, "embd_id": NOT_A_CHAT_MODEL}


@pytest.mark.p1
def test_empty_default_model_clears_its_id(monkeypatch):
    _patch_tenant(monkeypatch, llm_id=CHAT_MODEL)
    _patch_resolve_model_id(monkeypatch)

    params = tms.ensure_tenant_default_model_ids(TENANT_ID, {"llm_id": ""})

    assert params == {"llm_id": "", "tenant_llm_id": None}


@pytest.mark.p1
def test_explicit_id_is_kept(monkeypatch):
    _patch_tenant(monkeypatch)
    _patch_resolve_model_id(monkeypatch)

    params = tms.ensure_tenant_default_model_ids(TENANT_ID, {"llm_id": CHAT_MODEL, "tenant_llm_id": OTHER_CHAT_MODEL_ID})

    assert params == {"llm_id": CHAT_MODEL, "tenant_llm_id": OTHER_CHAT_MODEL_ID}


@pytest.mark.p1
def test_unknown_tenant_is_refused(monkeypatch):
    monkeypatch.setattr(tms.TenantService, "get_by_id", lambda tenant_id: (False, None))

    with pytest.raises(LookupError, match="Tenant not found"):
        tms.ensure_tenant_default_model_ids(TENANT_ID, {"llm_id": CHAT_MODEL})
