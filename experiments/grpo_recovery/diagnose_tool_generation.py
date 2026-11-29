"""Capture raw generated tokens under the frozen HF/PEFT recipe; never score a task.

This records the decoder output BEFORE the existing veRL parser without changing
generation settings, token limits, EOS or the parser. It cannot turn a truncated
response into an accepted action. Default mode only prints a plan.
"""
import argparse
import json
from pathlib import Path
import sys
import time


def capture_decoder(tokenizer, records):
    original = tokenizer.decode
    def decode(ids, *args, **kwargs):
        text = original(ids, *args, **kwargs)
        tokens = [int(value) for value in ids]
        records.append({'token_ids': tokens, 'raw_text': text,
                        'eos_positions': [i for i, value in enumerate(tokens) if value == tokenizer.eos_token_id],
                        'complete_tool_marker': '</tool_call>' in text,
                        'generated_tool_response_marker': '<tool_response>' in text})
        return text
    tokenizer.decode = decode
    return original


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    if not a.execute:
        print(json.dumps({'status': 'PLANNED', 'receipt': str(a.receipt), 'scope': 'raw-generation diagnostic only',
                          'model_load': 'NOT_RUN', 'training': 'NOT_RUN', 'max_tokens': 256}))
        return
    if a.output.exists():
        p.error('use a new diagnostic output path; existing attempts are preserved')
    evaluation = a.bundle / 'eval_workspace/experiments/grpo_recovery'
    sys.path.insert(0, str(evaluation))
    from model_receipts import read
    from hf_eval_service import HfPeftBackend
    import pyarrow.parquet as pq
    receipt = read(a.receipt)
    protocol = read(evaluation / 'evaluation/protocol.json')
    row = pq.read_table(a.bundle / 'data/smoke.parquet').to_pylist()[0]
    payload = {'model': receipt['alias'], 'messages': row['prompt'], 'tools': protocol['common']['tools'],
               **protocol['common']['decode']}
    started = time.monotonic()
    backend = HfPeftBackend(receipt)
    loaded = time.monotonic()
    records = []
    capture_decoder(backend.tokenizer, records)
    response = backend.complete(payload)
    result = {'status': 'DIAGNOSTIC_COMPLETED_RESPONSE_RETURNED', 'identity': backend.identity,
              'loading_seconds': loaded - started, 'generation_seconds': time.monotonic() - loaded,
              'response': response, 'decoder_records': records, 'scope': 'one training-smoke initial prompt; no environment action or task score',
              'tokenizer_eos_token_id': backend.tokenizer.eos_token_id,
              'model_eos_token_id': backend.model.generation_config.eos_token_id,
              'process_peak_allocated_bytes': backend.torch.cuda.max_memory_allocated(),
              'training_updates_added': 0, 'generation_settings_changed': False}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps({'status': result['status'], 'output': str(a.output), 'loading_seconds': result['loading_seconds'],
                      'generation_seconds': result['generation_seconds'], 'finish_reason': response['choices'][0]['finish_reason'],
                      'adapter_tensors_verified': backend.identity['verified_adapter_tensors'], 'task_score': 'NOT_RUN'}))


if __name__ == '__main__':
    main()
