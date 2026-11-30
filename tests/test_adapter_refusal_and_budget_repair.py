"""Offline regression tests for adapter refusal fidelity (AQA-02) and native_artifact_over_budget repair (#7)."""
from dataclasses import replace
import json

import pytest

from tare_tools_agent_runtime import ModelFailure
from compute_plane import native_anthropic, native_responses
from compute_plane.native_models import (
    DELIVERY_TOOL,
    ModelProfile,
    NativeModelAdapter,
    REPAIRABLE_DELIVERY_ISSUES,
)
from tests.test_native_models import Client, SPECS, execution, request, response


def _client(prof, replies):
    c = Client(replies)
    c.endpoint = prof.endpoint
    return c


def test_anthropic_refusal_and_pause_turn_are_never_mislabeled_as_length_or_truncated_tool_call():
    refusal_raw = {
        'id': 'msg_refusal_1',
        'type': 'message',
        'role': 'assistant',
        'model': 'claude-fable-5-2',
        'stop_reason': 'refusal',
        'content': [
            {'type': 'text', 'text': 'I cannot comply.'},
            {'type': 'tool_use', 'id': 'tu_1', 'name': 'read', 'input': {'path': 'a.py'}},
        ],
        'usage': {'input_tokens': 10, 'output_tokens': 5, 'cache_read_input_tokens': 0, 'cache_creation_input_tokens': 0},
    }
    chat = native_anthropic.to_chat(refusal_raw)
    assert chat['choices'][0]['finish_reason'] == 'anthropic:refusal'

    pause_raw = {**refusal_raw, 'id': 'msg_pause_1', 'stop_reason': 'pause_turn', 'content': [{'type': 'text', 'text': 'Paused.'}]}
    assert native_anthropic.to_chat(pause_raw)['choices'][0]['finish_reason'] == 'anthropic:pause_turn'

    # Through NativeModelAdapter: refusal with tool_use must NOT become TRUNCATED_TOOL_CALL or complete=True.
    prof = ModelProfile('anthropic-messages', 'claude-fable-5-2', 32768, 1024, 'fixture', 'https://api.anthropic.com/v1')
    adapter = NativeModelAdapter(prof, _client(prof, [refusal_raw]), system='Stable', tool_specs_json=SPECS, text_completes_turn=True)
    reply = adapter.generate(replace(request(), remaining_model_calls=5), execution())
    meta = json.loads(reply.metadata_json)
    assert reply.complete is False
    assert reply.proposes_delivery is False
    assert reply.tool_calls == ()
    assert meta['provider_stop_reason'] == 'anthropic:refusal'
    assert meta['provider_refusal'] is True
    assert 'recovery' not in meta


def test_responses_refusal_part_stays_incomplete_and_never_becomes_text_delivery():
    raw = {
        'model': 'gpt-6.1-sol',
        'status': 'completed',
        'output': [{
            'id': 'msg_1',
            'type': 'message',
            'role': 'assistant',
            'status': 'completed',
            'content': [{'type': 'refusal', 'refusal': 'Sorry, I cannot help with that.'}],
        }],
        'usage': {'input_tokens': 20, 'output_tokens': 8, 'total_tokens': 28},
    }
    chat = native_responses.to_chat(raw)
    assert chat['choices'][0]['finish_reason'] == 'responses:refusal'
    assert chat['choices'][0]['message']['refusal'] == 'Sorry, I cannot help with that.'
    assert chat['choices'][0]['message']['content'] == ''

    prof = ModelProfile('openai-responses', 'gpt-6.1-sol', 32768, 1024, 'fixture', 'https://api.openai.com/v1')
    adapter = NativeModelAdapter(prof, _client(prof, [raw]), system='Stable', tool_specs_json=SPECS, text_completes_turn=True)
    reply = adapter.generate(replace(request(), remaining_model_calls=5), execution())
    meta = json.loads(reply.metadata_json)
    assert reply.complete is False
    assert reply.proposes_delivery is False
    assert reply.text == 'Sorry, I cannot help with that.'
    assert meta['provider_stop_reason'] == 'responses:refusal'
    assert meta['provider_refusal'] is True
    assert 'text_completes_turn' not in meta


def test_native_artifact_over_budget_gets_one_compact_recovery_turn_then_fails():
    assert 'native_artifact_over_budget' in REPAIRABLE_DELIVERY_ISSUES

    schema = json.dumps({'type': 'object', 'properties': {'summary': {'type': 'string'}}, 'required': ['summary']})

    def validator(args):
        if len(json.dumps(args).encode('utf-8')) > 100:
            raise ValueError('native_artifact_over_budget')
        return args

    big_payload = {'summary': 'x' * 200}
    small_payload = {'summary': 'compact fix'}
    prof = ModelProfile('openai-chat', 'fixture-model', 32768, 1024, 'fixture', 'http://127.0.0.1:8080/v1')

    # Turn 1 exceeds budget -> returns recovery turn with compact guidance (not DeliveryRejected).
    client = _client(prof, [
        response('openai-chat', DELIVERY_TOOL, big_payload),
        response('openai-chat', DELIVERY_TOOL, small_payload),
    ])
    adapter = NativeModelAdapter(prof, client, system='Stable', tool_specs_json=SPECS,
                                 delivery_schema_json=schema, validate_delivery=validator)
    reply1 = adapter.generate(replace(request(), call_id='s1/m1', remaining_model_calls=4), execution())
    meta1 = json.loads(reply1.metadata_json)
    assert reply1.proposes_delivery is False
    assert meta1['recovery']['code'] == 'INVALID_DELIVERY'
    assert meta1['recovery']['issues'] == [{'field': 'delivery', 'code': 'native_artifact_over_budget'}]
    assert '32 KiB artifact budget' in meta1['recovery']['message']

    # Turn 2 sends compact payload -> accepted!
    reply2 = adapter.generate(replace(request(), call_id='s1/m2', remaining_model_calls=3), execution())
    assert reply2.proposes_delivery is True
    assert reply2.text == 'compact fix'

    # A second over-budget rejection in the same session raises ModelFailure('INVALID_DELIVERY') (only one repair turn).
    client_fail = _client(prof, [
        response('openai-chat', DELIVERY_TOOL, big_payload),
        response('openai-chat', DELIVERY_TOOL, big_payload),
    ])
    observed = []
    adapter2 = NativeModelAdapter(prof, client_fail, system='Stable', tool_specs_json=SPECS,
                                  observe=observed.append, delivery_schema_json=schema, validate_delivery=validator)
    adapter2.generate(replace(request(), call_id='s2/m1', remaining_model_calls=4), execution())
    with pytest.raises(ModelFailure, match='INVALID_DELIVERY'):
        adapter2.generate(replace(request(), call_id='s2/m2', remaining_model_calls=3), execution())
    assert observed[-1]['delivery_validation']['issues'] == [{'field': 'delivery', 'code': 'native_artifact_over_budget'}]
