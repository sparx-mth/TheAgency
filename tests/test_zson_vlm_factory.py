from unittest.mock import Mock

import pytest

from sparx_agency.core.mapping.topology.llm_client import LLMConfig
from sparx_agency.core.planning.objnav.errors import ObjNavInternalError
from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.llm import create_vlm


@pytest.mark.parametrize('backend', ['ollama', 'openai', 'openai-compat'])
def test_factory_forwards_visual_prompt(backend):
    config = LLMConfig(backend=backend, model='vision', reasoning_model='vision')
    adapter = create_vlm(config, expected_digest='revision-a')
    adapter.client.sess.get = Mock()
    adapter.client.sess.get.return_value.json.return_value = (
        {'models': [{'name': 'vision', 'digest': 'revision-a'}]} if backend == 'ollama'
        else {'data': [{'id': 'vision', 'digest': 'revision-a'}]})
    adapter.client.chat_json = Mock(return_value={'probability': 0.5})
    assert adapter.chat_json('system', 'chair', image_jpeg=b'image') == {'probability': 0.5}
    adapter.client.chat_json.assert_called_once_with('system', 'chair', image_jpeg=b'image')


@pytest.mark.parametrize('digest', [None, 'revision-b'])
def test_pin_rejects_missing_or_different_weights_before_prompt(digest):
    adapter = create_vlm(LLMConfig(backend='ollama', model='vision', reasoning_model='vision'),
                         expected_digest='revision-a')
    adapter.client.sess.get = Mock()
    adapter.client.sess.get.return_value.json.return_value = {'models': [{'name': 'vision', 'digest': digest}]}
    adapter.client.chat_json = Mock()
    with pytest.raises(ObjNavInternalError, match='digest'):
        adapter.chat_json('system', 'chair', image_jpeg=b'image')
    adapter.client.chat_json.assert_not_called()
