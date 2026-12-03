import unittest
from types import SimpleNamespace

import torch
from torch import nn

from inkling_mol_hybrid import (
    aa1_extrapolate,
    adaptive_mol_hybrid_generate,
    clone_cache_shallow,
    message_gate_surgery,
    mol_hybrid_generate,
    transplant_deep_cache,
)


def config():
    return SimpleNamespace(loop_layer_index_start=6, loop_layer_index_end=18,
                           num_hidden_layers=24, loop_num_passes=3)


def make_cache(passes=3):
    slots = 24 + 12 * (passes - 1)
    return SimpleNamespace(layers=[SimpleNamespace(
        keys=torch.tensor([slot]), values=torch.tensor([-slot]),
        conv_states={name: torch.tensor([slot, idx]) for idx, name in enumerate(("q", "k", "v", "mlp"))},
        cumulative_length=0, cumulative_length_linear=torch.tensor(0),
    ) for slot in range(slots)])


class TinyInkling(nn.Module):
    def __init__(self, fail=False, confidence="high"):
        super().__init__()
        self.config = config()
        self.config.loop_num_passes = 7
        self.generation_config = SimpleNamespace(eos_token_id=6, pad_token_id=0)
        self.calls = []
        self.fail = fail
        self.confidence = confidence

    def forward(self, input_ids, attention_mask, use_cache, logits_to_keep, cache=None):
        passes = self.config.loop_num_passes
        prefill = cache is None
        if prefill:
            cache = make_cache(passes)
        lengths = tuple(layer.cumulative_length for layer in cache.layers)
        self.calls.append((passes, input_ids.clone(), attention_mask.clone(), lengths,
                           cache.layers[6].conv_states["q"].clone()))
        if self.fail and not prefill:
            raise RuntimeError("decode failed")

        active_layers = 24 + 12 * (passes - 1)
        for layer in cache.layers[:active_layers]:
            layer.keys.add_(1)
            layer.values.sub_(1)
            layer.cumulative_length += input_ids.shape[1]
            layer.cumulative_length_linear.add_(input_ids.shape[1])
            layer.conv_states["q"].add_(1)

        ids = (input_ids[:, -1] + 1).clamp(max=6)
        logits = torch.full((len(ids), 1, 7), -50.0)
        if not prefill and passes == 1 and (self.confidence == "low" or
                                           (self.confidence == "mixed" and lengths[0] > 2)):
            logits.zero_()
        else:
            logits.scatter_(2, ids[:, None, None], 50.0)
        return SimpleNamespace(logits=logits, past_key_values=cache)


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.Identity()
        self.down_proj = nn.Linear(4, 2, bias=False)
        self.forget_gate_proj = nn.Linear(2, 2, bias=False)
        self.message_gate_proj = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.down_proj.weight.copy_(torch.tensor([[0.2, -0.4, 0.6, 0.1], [0.5, 0.3, -0.7, 0.2]]))
            self.forget_gate_proj.weight.copy_(torch.eye(2))
            self.message_gate_proj.weight.copy_(-torch.eye(2))

    def forward(self, hidden_states, message):
        h, m = hidden_states.float(), message.float()
        features = self.down_proj(torch.cat((self.norm(h), self.norm(m)), dim=-1))
        return (1 - self.forget_gate_proj(features).tanh()) * h + self.message_gate_proj(features).tanh() * m


class CacheTests(unittest.TestCase):
    def test_transplant_pass3_and_explicit_pass2(self):
        for source, expected_start in ((None, 36), (2, 24)):
            with self.subTest(source_pass=source):
                cache = make_cache()
                original = cache.layers[:]
                self.assertIs(transplant_deep_cache(cache, config(), source), cache)
                self.assertEqual(len(cache.layers), 24)
                for idx, layer in enumerate(cache.layers[6:18], expected_start):
                    self.assertIs(layer, original[idx])
                    self.assertEqual(layer.keys.tolist(), [idx])
                    self.assertEqual(layer.values.tolist(), [-idx])
                    self.assertEqual(len(layer.conv_states), 4)
                    for channel_idx, channel in enumerate(("q", "k", "v", "mlp")):
                        self.assertEqual(layer.conv_states[channel].tolist(), [idx, channel_idx])
                self.assertIs(cache.layers[5], original[5])
                self.assertIs(cache.layers[18], original[18])

    def test_shallow_clone_isolates_mutable_tensors(self):
        cache = make_cache()
        original = cache.layers[0]
        original.flag = object()
        layer = clone_cache_shallow(cache).layers[0]
        self.assertIs(layer.flag, original.flag)
        for name in ("keys", "values", "cumulative_length_linear"):
            actual = getattr(layer, name)
            actual.add_(1)
            self.assertEqual(getattr(original, name).item(), 0)
        layer.conv_states["q"].add_(1)
        self.assertEqual(original.conv_states["q"].tolist(), [0, 0])


class GenerationTests(unittest.TestCase):
    def test_batched_left_padding_greedy_and_eos(self):
        model = TinyInkling()
        ids = torch.tensor([[0, 4], [1, 2]])
        mask = torch.tensor([[0, 1], [1, 1]])
        out = mol_hybrid_generate(model, ids, mask, max_new_tokens=9, eos_token_id=[6, 7])
        self.assertEqual(out.sequences.tolist(), [[0, 4, 5, 6, 0, 0], [1, 2, 3, 4, 5, 6]])
        self.assertEqual(out.generated_tokens, 6)
        self.assertEqual((out.cache_layers_before, out.cache_layers_after), (48, 24))
        self.assertEqual(model.calls[0][2].tolist(), mask.tolist())
        self.assertEqual(model.calls[2][1].tolist(), [[0], [4]])
        self.assertEqual(model.calls[2][2].tolist(), [[0, 1, 1, 1], [1, 1, 1, 1]])
        self.assertEqual(model.calls[1][4].tolist(), [37, 1])
        self.assertEqual([call[0] for call in model.calls], [3, 1, 1, 1])
        self.assertEqual(model.config.loop_num_passes, 7)

    def test_sampling_and_stop_string(self):
        model = TinyInkling()
        tokenizer = SimpleNamespace(batch_decode=lambda rows, **_: ["".join(map(str, row)) for row in rows])
        out = mol_hybrid_generate(model, torch.tensor([[1, 2]]), max_new_tokens=9, do_sample=True,
                                  temperature=0.6, top_p=0.9, stop_strings=["34"], tokenizer=tokenizer)
        self.assertEqual(out.sequences.tolist(), [[1, 2, 3, 4]])
        self.assertEqual(out.generated_tokens, 2)

    def test_sampling_can_choose_non_argmax(self):
        class SamplingModel(TinyInkling):
            def forward(self, *args, **kwargs):
                output = super().forward(*args, **kwargs)
                output.logits[:] = torch.tensor([0.5, 0.4, -50, -50, -50, -50, -50])
                return output

        with torch.random.fork_rng():
            torch.manual_seed(2026)
            out = mol_hybrid_generate(SamplingModel(), torch.ones((32, 1), dtype=torch.long),
                                      max_new_tokens=1, do_sample=True, temperature=0.6, top_p=0.95)
        self.assertEqual(set(out.sequences[:, -1].tolist()), {0, 1})

    def test_zero_tokens_does_not_call_model(self):
        model = TinyInkling()
        ids = torch.tensor([[1]])
        out = mol_hybrid_generate(model, ids, max_new_tokens=0)
        self.assertIs(out.sequences, ids)
        self.assertEqual(out.generated_tokens, 0)
        self.assertEqual(model.calls, [])

    def test_restores_loop_count_after_decode_failure(self):
        for generator in (mol_hybrid_generate, adaptive_mol_hybrid_generate):
            model = TinyInkling(fail=True)
            with self.assertRaisesRegex(RuntimeError, "decode failed"):
                generator(model, torch.tensor([[1, 2]]))
            self.assertEqual(model.config.loop_num_passes, 7)

    def test_adaptive_rolls_back_low_confidence_trial(self):
        model = TinyInkling(confidence="low")
        out = adaptive_mol_hybrid_generate(model, torch.tensor([[1, 2]]), max_new_tokens=3)
        self.assertEqual(out.sequences.tolist(), [[1, 2, 3, 4, 5]])
        self.assertEqual((out.fallback_steps, out.fallback_rate), (2, 1.0))
        self.assertEqual((out.cache_layers_before, out.cache_layers_after), (48, 48))
        self.assertEqual([call[0] for call in model.calls], [3, 1, 3, 1, 3])
        self.assertEqual(model.calls[2][3], (2,) * 48)
        self.assertEqual(model.calls[2][4].tolist(), [7, 1])
        self.assertEqual(model.config.loop_num_passes, 7)

    def test_adaptive_skips_fallback_at_high_confidence(self):
        model = TinyInkling()
        out = adaptive_mol_hybrid_generate(model, torch.tensor([[1, 2]]), max_new_tokens=3)
        self.assertEqual((out.fallback_steps, out.fallback_rate), (0, 0.0))
        self.assertEqual(out.sequences.tolist(), [[1, 2, 3, 4, 5]])
        self.assertEqual([call[0] for call in model.calls], [3, 1, 1])
        self.assertEqual(model.calls[-1][3], (3,) * 48)

    def test_adaptive_keeps_layers_aligned_across_fast_and_fallback_steps(self):
        model = TinyInkling(confidence="mixed")
        out = adaptive_mol_hybrid_generate(model, torch.tensor([[1, 2]]), max_new_tokens=3)
        self.assertEqual((out.fallback_steps, out.fallback_rate), (1, 0.5))
        self.assertEqual(model.calls[-1][3], (3,) * 48)
        self.assertEqual([call[0] for call in model.calls], [3, 1, 1, 3])

    def test_adaptive_disabled_threshold_and_batch_validation(self):
        model = TinyInkling(confidence="low")
        with self.assertRaisesRegex(AssertionError, "batch size 1"):
            adaptive_mol_hybrid_generate(model, torch.tensor([[1], [2]]))
        out = adaptive_mol_hybrid_generate(model, torch.tensor([[1]]), confidence_threshold=0, max_new_tokens=2)
        self.assertEqual((out.cache_layers_after, out.fallback_steps), (24, 0))


class GateTests(unittest.TestCase):
    def setUp(self):
        self.gate = Gate()
        first = SimpleNamespace(q_message_gate=self.gate)
        self.model = SimpleNamespace(model=SimpleNamespace(layers=[first]))
        self.h = torch.tensor([0.5, 1.5])
        self.m = torch.tensor([2.0, -0.5])
        self.options = dict(layers=(0,), channels=("q",))

    def test_message_gate_formula_and_native(self):
        features = self.gate.down_proj(torch.cat((self.h, self.m)))
        f = self.gate.forget_gate_proj(features).tanh()
        g = self.gate.message_gate_proj(features).tanh()
        native = self.gate(self.h, self.m)
        for gamma in (0.0, 0.5, 1.0):
            with self.subTest(gamma=gamma), message_gate_surgery(self.model, gamma=gamma, **self.options):
                actual = self.gate(hidden_states=self.h, message=self.m)
                torch.testing.assert_close(actual, (1 - f) * self.h + gamma * g * self.m)
                if gamma == 1.0:
                    torch.testing.assert_close(actual, native, rtol=0, atol=0)
        with message_gate_surgery(self.model, mode="native", **self.options):
            torch.testing.assert_close(self.gate(self.h, self.m), native)

    def test_bypass_and_cleanup_even_on_exception(self):
        original_hooks = tuple(self.gate._forward_hooks)
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with message_gate_surgery(self.model, mode="bypass_both", **self.options):
                torch.testing.assert_close(self.gate(self.h, self.m), self.h)
                raise RuntimeError("abort")
        self.assertEqual(tuple(self.gate._forward_hooks), original_hooks)
        with self.assertRaises(AttributeError):
            with message_gate_surgery(self.model, layers=(0,), channels=("q", "k")):
                self.fail("A missing gate should fail before entering the body")
        self.assertEqual(tuple(self.gate._forward_hooks), original_hooks)


class AndersonTests(unittest.TestCase):
    def test_exact_one_dimensional_fixed_point(self):
        states = [torch.tensor([7.0], dtype=torch.float64)]
        fixed = torch.tensor([3.0], dtype=torch.float64)
        for _ in range(2):
            states.append(fixed - 0.5 * (states[-1] - fixed))
        result, theta = aa1_extrapolate(*states)
        torch.testing.assert_close(result, fixed, atol=1e-12, rtol=0)
        self.assertAlmostEqual(theta.item(), 1 / 3)

    def test_joint_state_uses_hidden_and_loop_block_residuals(self):
        a, b, c = (torch.tensor([[value]]) for value in (7.0, 1.0, 4.0))
        blocks = [torch.tensor([[[value]]]) for value in (1.0, 4.0, 9.0)]
        (h, lbs), theta = aa1_extrapolate(*zip((a, b, c), blocks, strict=True))
        expected = torch.tensor([37.0 / 85])
        torch.testing.assert_close(theta, expected)
        torch.testing.assert_close(h, (1 - expected) * c + expected * b)
        torch.testing.assert_close(lbs, (1 - expected) * blocks[2] + expected * blocks[1])


if __name__ == "__main__":
    unittest.main()
