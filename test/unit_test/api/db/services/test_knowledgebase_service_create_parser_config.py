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

from api.db.services import knowledgebase_service as kbs

TENANT_ID = "tenant-1"
DATASET_NAME = "dataset"
TENANT_DEFAULT_MODEL = "tenant-default@instance@Provider"
REQUESTED_MODEL = "requested@instance@Provider"
# the function without its database connection decorator
_create_with_name = kbs.KnowledgebaseService.create_with_name.__func__.__wrapped__


@pytest.fixture
def _tenant_with_a_default_model(monkeypatch):
    monkeypatch.setattr(kbs.TenantService, "get_by_id", lambda tenant_id: (True, SimpleNamespace(id=tenant_id, llm_id=TENANT_DEFAULT_MODEL)))
    monkeypatch.setattr(kbs, "duplicate_name", lambda query_func, **kwargs: kwargs["name"])


@pytest.mark.p1
@pytest.mark.usefixtures("_tenant_with_a_default_model")
def test_new_dataset_stores_no_model_so_that_parsing_follows_the_tenant_default():
    ok, payload = _create_with_name(kbs.KnowledgebaseService, name=DATASET_NAME, tenant_id=TENANT_ID)

    assert ok is True
    assert "llm_id" not in payload["parser_config"]


@pytest.mark.p1
@pytest.mark.usefixtures("_tenant_with_a_default_model")
def test_new_dataset_keeps_a_model_the_request_names():
    ok, payload = _create_with_name(
        kbs.KnowledgebaseService,
        name=DATASET_NAME,
        tenant_id=TENANT_ID,
        parser_config={"llm_id": REQUESTED_MODEL},
    )

    assert ok is True
    assert payload["parser_config"]["llm_id"] == REQUESTED_MODEL
