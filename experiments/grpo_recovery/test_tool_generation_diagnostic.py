"""Decoder instrumentation must preserve tokens/text and remain planning-only by default."""
import json
from pathlib import Path
import subprocess
import sys

from diagnose_tool_generation import capture_decoder


def test_chat_eos_is_not_lost_when_model_generation_config_differs():
    from types import SimpleNamespace
    from hf_eval_service import generation_eos_ids
    tokenizer = SimpleNamespace(eos_token_id=248046)
    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=248044))
    assert generation_eos_ids(tokenizer, model) == [248044, 248046]
    model.generation_config.eos_token_id = [248046, 248044, 248046]
    assert generation_eos_ids(tokenizer, model) == [248044, 248046]


def test_missing_chat_eos_cannot_silently_pass():
    from types import SimpleNamespace
    from hf_eval_service import generation_eos_ids
    import pytest
    with pytest.raises(ValueError):
        generation_eos_ids(SimpleNamespace(eos_token_id=None), SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=248044)))


def test_valid_wire_history_is_normalized_without_mutating_it():
    from hf_eval_service import template_messages
    original = [{'role': 'assistant', 'tool_calls': [{'id': 'c', 'type': 'function', 'function': {
        'name': 'search_products', 'arguments': '{"query":"枕头"}'}}]},
        {'role': 'tool', 'tool_call_id': 'c', 'content': '{"page_type":"search_results"}'}]
    converted = template_messages(original)
    assert converted[0]['tool_calls'][0]['function']['arguments'] == {'query': '枕头'}
    assert original[0]['tool_calls'][0]['function']['arguments'] == '{"query":"枕头"}'
    assert converted[1] == original[1]


def test_invalid_history_arguments_fail_instead_of_fabricating_parameters():
    import pytest
    from hf_eval_service import template_messages
    for invalid in ('not JSON', '[]'):
        with pytest.raises(ValueError, match='valid JSON object'):
            template_messages([{'role': 'assistant', 'tool_calls': [{'function': {'arguments': invalid}}]}])


def test_decoder_instrumentation_changes_neither_arguments_nor_returned_text():
    calls = []
    class Tokenizer:
        eos_token_id = 9
        def decode(self, ids, *args, **kw):
            calls.append((ids, args, kw))
            return '<tool_call>complete</tool_call><tool_response>hallucinated</tool_response>'
    tokenizer = Tokenizer(); records = []
    original = capture_decoder(tokenizer, records)
    ids = [1, 2, 9]
    actual = tokenizer.decode(ids, skip_special_tokens=False)
    assert actual == original(ids, skip_special_tokens=False)
    assert calls == [(ids, (), {'skip_special_tokens': False})] * 2
    assert records[0]['token_ids'] == ids and records[0]['eos_positions'] == [2]
    assert records[0]['complete_tool_marker'] and records[0]['generated_tool_response_marker']


def test_diagnostic_plan_needs_no_model_files_or_ml_imports(tmp_path):
    script = Path(__file__).with_name('diagnose_tool_generation.py')
    output = tmp_path / 'not-created.json'
    runner = "import builtins,runpy,sys; old=builtins.__import__; exec(\"def guarded(n,*a,**kw):\\n if n.split('.')[0] in {'torch','transformers','vllm','verl','peft','pyarrow'}: raise AssertionError(n)\\n return old(n,*a,**kw)\"); builtins.__import__=guarded; sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')"
    p = subprocess.run([sys.executable, '-c', runner, str(script), '--bundle', str(tmp_path / 'missing bundle'),
                        '--receipt', str(tmp_path / 'missing receipt'), '--output', str(output)],
                       capture_output=True, text=True, encoding='utf-8', timeout=15)
    assert p.returncode == 0, p.stderr
    r = json.loads(p.stdout)
    assert r['status'] == 'PLANNED' and r['max_tokens'] == 256 and r['model_load'] == 'NOT_RUN'
    assert not output.exists()
