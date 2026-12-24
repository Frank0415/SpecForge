"""Tests for multimodal tie_word_embeddings resolution and native writer dtype validation."""

import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from huggingface_hub.utils import filter_repo_objects
from safetensors.torch import save_file
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

from specforge.checkpoint import save_draft
from specforge.checkpoint.formats.native.writer import export_native
from specforge.checkpoint.formats.sglang.converters import serving_weights
from specforge.checkpoint.formats.sglang.models.qwen3_5 import (
    convert_config as convert_qwen3_5_config,
)
from specforge.checkpoint.resolve import target_configuration
from specforge.checkpoint.tensors import TensorStore
from specforge.export.model import export_draft
from specforge.modeling import build_draft_model
from tests.test_checkpoint.test_native_presets import native_configs


def _write_multimodal_target(
    root: Path, config, model, *, outer_tie=True, inner_tie=None
):
    target = root / "target"
    target.mkdir()
    dtype = torch.bfloat16
    weights = {
        f"mtp.{k}": v.to(dtype)
        for k, v in serving_weights(config, model.state_dict()).items()
    }
    embed = torch.randn(config.vocab_size, config.hidden_size, dtype=dtype)
    weights["model.language_model.embed_tokens.weight"] = embed
    text_config = convert_qwen3_5_config(config) | {
        "model_type": "qwen3_5_text",
        "dtype": "bfloat16",
    }
    text_config.pop("tie_word_embeddings", None)
    if inner_tie is not None:
        text_config["tie_word_embeddings"] = inner_tie
    payload = {"model_type": "qwen3_5", "text_config": text_config}
    if outer_tie is not None:
        payload["tie_word_embeddings"] = outer_tie
    (target / "config.json").write_text(json.dumps(payload))
    save_file(weights, target / "model.safetensors")
    return target, embed


class NativeWriterTest(unittest.TestCase):
    def test_target_configuration_tie_word_embeddings_precedence(self):
        cases = (
            (True, None, True),
            (True, False, True),
            (False, True, False),
            (None, True, True),
            (None, False, False),
            (None, None, None),
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for outer, inner, expected in cases:
                with self.subTest(outer=outer, inner=inner):
                    text_cfg = {"model_type": "qwen3_5_text"}
                    if inner is not None:
                        text_cfg["tie_word_embeddings"] = inner
                    payload = {"model_type": "qwen3_5", "text_config": text_cfg}
                    if outer is not None:
                        payload["tie_word_embeddings"] = outer
                    (root / "config.json").write_text(json.dumps(payload))
                    self.assertIs(
                        target_configuration(root).get("tie_word_embeddings"), expected
                    )

    def test_multimodal_top_level_tie_word_embeddings_export(self):
        config = next(native_configs(small=True))
        model = build_draft_model(config)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            target, embed = _write_multimodal_target(
                root, config, model, outer_tie=True, inner_tie=False
            )
            state = {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}
            output = root / "exported"
            export_native(config, state, target, output, copy_target=True)
            exported = TensorStore(output)
            self.assertTrue(
                torch.equal(exported.read("mtp.embed_tokens.weight"), embed)
            )
            self.assertTrue(torch.equal(exported.read("mtp.lm_head.weight"), embed))
            self.assertTrue(
                all(
                    info.dtype == torch.bfloat16
                    for name, info in exported.metadata.items()
                    if name.startswith("mtp.")
                )
            )

    def test_native_hub_export_preserves_tokenizer_on_cold_cache(self):
        config = next(native_configs(small=True))
        model = build_draft_model(config)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            target, _ = _write_multimodal_target(root, config, model)
            save_draft(model.bfloat16(), root / "draft")
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(models.WordLevel({"hello": 0})),
                chat_template={
                    "default": "{{ messages[0].content }}",
                    "tool_use": "tools: {{ messages[0].content }}",
                },
            )
            saved = tokenizer.save_pretrained(target)
            (target / "chat_templates").mkdir(exist_ok=True)
            (target / "chat_templates/custom.jinja").write_text("{{ tools }}")
            (target / "merges.txt").write_text("a b")
            (target / "modeling_custom.py").touch()

            def download(repo_id, *, cache_dir, allow_patterns):
                snapshot = root / "snapshot"
                files = (
                    str(p.relative_to(target)) for p in target.rglob("*") if p.is_file()
                )
                for name in filter_repo_objects(files, allow_patterns=allow_patterns):
                    (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(target / name, snapshot / name)
                return str(snapshot)

            local, hub = root / "local", root / "hub"
            with patch("huggingface_hub.snapshot_download", side_effect=download):
                for source, output in [(target, local), ("org/target", hub)]:
                    export_draft(
                        root / "draft",
                        output,
                        export_mode="native",
                        target_model=source,
                        copy_target=True,
                    )

            self.assertFalse((hub / "modeling_custom.py").exists())
            for asset in (
                *(Path(path).relative_to(target) for path in saved),
                "chat_templates/custom.jinja",
                "merges.txt",
            ):
                self.assertEqual(
                    (hub / asset).read_bytes(), (local / asset).read_bytes()
                )
            for output in (local, hub):
                loaded = PreTrainedTokenizerFast.from_pretrained(
                    output, local_files_only=True
                )
                messages = [{"role": "user", "content": "hello"}]
                self.assertEqual(
                    loaded.apply_chat_template(messages, tokenize=False), "hello"
                )
                self.assertEqual(
                    loaded.apply_chat_template(
                        messages, chat_template="tool_use", tokenize=False
                    ),
                    "tools: hello",
                )

    def test_rejects_mismatched_non_floating_and_quantized_dtypes_before_reads(self):
        config = next(native_configs(small=True))
        model = build_draft_model(config)
        bf16 = {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}
        fc = bf16["fusion.fc.weight"]
        cases = (
            ("fp32_into_bf16", model.state_dict(), "dtype"),
            (
                "int8",
                bf16 | {"fusion.fc.weight": fc.to(torch.int8)},
                "unquantized floating",
            ),
            (
                "fp8",
                bf16 | {"fusion.fc.weight": fc.to(torch.float8_e4m3fn)},
                "unquantized floating",
            ),
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            target, _ = _write_multimodal_target(
                root, config, model, outer_tie=None, inner_tie=True
            )
            for label, state, pattern in cases:
                with self.subTest(case=label):
                    out = root / f"bad-{label}"
                    with (
                        patch.object(
                            TensorStore,
                            "read",
                            side_effect=AssertionError("read before preflight"),
                        ),
                        self.assertRaisesRegex(ValueError, pattern),
                    ):
                        export_native(config, state, target, out, copy_target=True)
                    self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
