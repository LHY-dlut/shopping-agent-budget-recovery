"""Regression coverage for explicit assistant-message supervision."""
import json
from pathlib import Path
import tempfile
import unittest

from shopping_grpo.training.sft.dataset import IGNORE_INDEX, inspect_supervised_example, load_supervised_examples
from tests.test_sft_training import CharacterTokenizer


class MessageMaskTest(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharacterTokenizer()
        self.messages = [
            {"role": "system", "content": "rules"},
            {"role": "user", "content": "request"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "search_products", "arguments": '{"query":"cup"}'}}]},
            {"role": "tool", "content": "result"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "open_product", "arguments": '{"asin":"one"}'}}]},
            {"role": "tool", "content": "quoted price"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "finish_without_purchase", "arguments": '{"reason":"no_suitable_product"}'}}]},
        ]

    def inspect(self, **kwargs):
        return inspect_supervised_example(self.messages, [], self.tokenizer, 4096, **kwargs)

    def test_selected_message_changes_only_labels(self):
        full = self.inspect()["example"]
        selected = self.inspect(supervised_message_indices=[6])["example"]
        self.assertEqual(full["input_ids"], selected["input_ids"])
        self.assertEqual(full["attention_mask"], selected["attention_mask"])
        text = self.tokenizer.decode(v for v in selected["labels"] if v != IGNORE_INDEX)
        self.assertIn("[tool=finish_without_purchase]", text)
        self.assertNotIn("search_products", text)
        self.assertNotIn("open_product", text)
        self.assertNotIn("quoted price", text)
        for old, new in zip(full["labels"], selected["labels"]):
            self.assertTrue(new == IGNORE_INDEX or new == old)

    def test_explicit_all_messages_preserves_legacy_labels(self):
        legacy = self.inspect()["example"]
        explicit = self.inspect(supervised_message_indices=[6, 2, 4])["example"]
        self.assertEqual(legacy, explicit)

    def test_bad_indices_never_expand_supervision(self):
        for bad in (None, [], [0], [3], [-1], [7], [6, 6], [True], [6.0], "6", [2, 99]):
            with self.subTest(indices=bad):
                result = self.inspect(supervised_message_indices=bad)
                self.assertEqual(result["reason"], "invalid_supervised_message_indices")
                self.assertIsNone(result["example"])

    def test_jsonl_normal_entry_point_uses_mask_and_retains_legacy_rows(self):
        rows = [
            {"task_id": 1, "messages": self.messages, "supervised_message_indices": [6]},
            {"task_id": 2, "messages": self.messages},
            {"task_id": 3, "messages": self.messages, "supervised_message_indices": None},
        ]
        with tempfile.TemporaryDirectory(prefix="中文 路径 ") as tmp:
            source = Path(tmp) / "samples.jsonl"
            source.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            examples, stats = load_supervised_examples(source, self.tokenizer, 4096)
        self.assertEqual(stats, {"total": 3, "kept": 2, "dropped": 1})
        self.assertEqual(examples[0]["labels"], self.inspect(supervised_message_indices=[6])["example"]["labels"])
        self.assertEqual(examples[1]["labels"], self.inspect()["example"]["labels"])
        self.assertEqual(examples[0]["supervised_message_indices"], [6])
        self.assertNotIn("supervised_message_indices", examples[1])

    def test_selected_message_still_rejects_incomplete_tool_arguments_and_overlength(self):
        self.messages[-1]["tool_calls"][0]["function"]["arguments"] = "broken"
        self.assertEqual(self.inspect(supervised_message_indices=[6])["reason"], "invalid_tool_arguments")
        self.messages[-1]["tool_calls"][0]["function"]["arguments"] = "{}"
        result = inspect_supervised_example(self.messages, [], self.tokenizer, 5, supervised_message_indices=[6])
        self.assertEqual(result["reason"], "over_length")

    def test_cpu_causal_loss_and_collation_keep_context_gradients_masked(self):
        import torch
        from scripts.train_lora_sft import _collate, _torch_dataset
        selected = self.inspect(supervised_message_indices=[6])["example"]
        data = _torch_dataset([selected], torch)
        batch = _collate([data[0]], 0, torch)
        self.assertEqual(batch["labels"][0].tolist(), selected["labels"])
        torch.manual_seed(42)
        logits = torch.randn(1, len(selected["labels"]), 128, requires_grad=True)
        targets = batch["labels"][:, 1:]
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 128), targets.reshape(-1))
        loss.backward()
        gradient = logits.grad[:, :-1]
        self.assertEqual(float(gradient[targets == IGNORE_INDEX].abs().sum()), 0.0)
        self.assertGreater(float(gradient[targets != IGNORE_INDEX].abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
