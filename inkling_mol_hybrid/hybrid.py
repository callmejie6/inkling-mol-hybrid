from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass
from time import perf_counter
from typing import Protocol, TypeVar

import torch
from torch import Tensor, nn

class LoopConfig(Protocol):
    loop_layer_index_start: int
    loop_layer_index_end: int
    num_hidden_layers: int
    loop_num_passes: int


class LayerCache(Protocol):
    layers: list


class StopTokenizer(Protocol):
    def batch_decode(
        self, sequences: list[list[int]], *, skip_special_tokens: bool, clean_up_tokenization_spaces: bool
    ) -> list[str]: ...


CacheT = TypeVar("CacheT", bound=LayerCache)
TokenIds = int | Sequence[int] | None


@dataclass(frozen=True)
class HybridGenerationOutput:
    """Generated sequences and timings; generated_tokens includes EOS but excludes fill padding."""

    sequences: Tensor
    generated_tokens: int
    prefill_time_s: float
    decode_time_s: float
    cache_layers_before: int
    cache_layers_after: int


@dataclass(frozen=True)
class AdaptiveHybridGenerationOutput(HybridGenerationOutput):
    fallback_rate: float
    fallback_steps: int


def _pass_slice(config: LoopConfig, pass_number: int) -> slice:
    start = config.loop_layer_index_start
    width = config.loop_layer_index_end - start
    offset = start if pass_number == 1 else config.num_hidden_layers + (pass_number - 2) * width
    return slice(offset, offset + width)


def _cache_size(config: LoopConfig, passes: int) -> int:
    return _pass_slice(config, passes).stop if passes > 1 else config.num_hidden_layers


def _select_pass(cache: LayerCache, config: LoopConfig, source: int, destination: int) -> None:
    slot = _pass_slice(config, source)
    if slot.stop > len(cache.layers):
        raise ValueError(f"Cache does not contain loop pass {source}")
    cache.layers[_pass_slice(config, destination)] = cache.layers[slot]


def transplant_deep_cache(cache: CacheT, config: LoopConfig, source_pass: int | None = None) -> CacheT:
    """Move a prefill pass's KV and convolution state into the first pass and trim extras in place."""
    source = config.loop_num_passes if source_pass is None else source_pass
    if not 1 <= source <= config.loop_num_passes:
        raise ValueError("source_pass must identify an executed prefill pass")
    _select_pass(cache, config, source, 1)
    cache.layers = cache.layers[:config.num_hidden_layers]
    return cache


def _clone_layer(layer):
    result = copy(layer)
    for name, value in vars(layer).items():
        if isinstance(value, dict):
            setattr(result, name, {key: state.clone() if isinstance(state, Tensor) else state
                                   for key, state in value.items()})
        elif isinstance(value, Tensor) and (name in {"keys", "values"} or name.startswith("cumulative_length")):
            setattr(result, name, value.clone())
    return result


def clone_cache_shallow(cache: CacheT) -> CacheT:
    """Copy the cache structure and mutable KV, convolution and length tensors, not model metadata."""
    result = copy(cache)
    result.layers = [_clone_layer(layer) for layer in cache.layers]
    return result


def _clock(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def _forward(model, input_ids, attention_mask, cache=None):
    options = {} if cache is None else {"cache": cache}
    output = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True,
                   logits_to_keep=1, **options)
    state = getattr(output, "cache", None)
    return output.logits[:, -1, :], output.past_key_values if state is None else state


def _stopping_ids(model, eos_token_id, pad_token_id):
    generation = getattr(model, "generation_config", model.config)
    eos = getattr(generation, "eos_token_id", None) if eos_token_id is None else eos_token_id
    eos = () if eos is None else (eos,) if isinstance(eos, int) else tuple(eos)
    pad = getattr(generation, "pad_token_id", None) if pad_token_id is None else pad_token_id
    return eos, (eos[0] if eos else 0) if pad is None else pad


def _next_token(logits, do_sample, temperature, top_p):
    if not do_sample:
        return logits.argmax(dim=-1, keepdim=True)
    ordered, indices = (logits.float() / temperature).sort(dim=-1, descending=True)
    probs = ordered.softmax(dim=-1)
    probs[:, 1:].masked_fill_(probs.cumsum(dim=-1)[:, :-1] > top_p, 0)
    return indices.gather(1, torch.multinomial(probs, 1))


def _generate(
    model, input_ids, attention_mask, *, prefill_passes, decode_passes, max_new_tokens,
    eos_token_id, pad_token_id, source_pass=None, do_sample=False, temperature=1.0,
    top_p=1.0, stop_strings=(), tokenizer=None, fallback_passes=None, confidence_threshold=0.0,
):
    config = model.config
    original_passes = config.loop_num_passes
    if input_ids.ndim != 2 or not all(input_ids.shape):
        raise ValueError("input_ids must be a nonempty [batch, sequence] tensor")
    if not 1 <= decode_passes <= prefill_passes or max_new_tokens < 0:
        raise ValueError("Require 1 <= decode passes <= prefill passes and nonnegative max_new_tokens")
    if source_pass is not None and not 1 <= source_pass <= prefill_passes:
        raise ValueError("source_pass must identify an executed prefill pass")
    if do_sample and not (temperature > 0 and 0 < top_p <= 1):
        raise ValueError("Sampling requires temperature > 0 and 0 < top_p <= 1")
    if stop_strings and (tokenizer is None or not all(stop_strings)):
        raise ValueError("Nonempty stop strings require a tokenizer")
    if max_new_tokens == 0:
        empty = HybridGenerationOutput(input_ids, 0, 0.0, 0.0, 0, 0)
        return empty, 0, 0

    mask = torch.ones_like(input_ids) if attention_mask is None else attention_mask
    mask = torch.nn.functional.pad(mask, (0, max_new_tokens - 1), value=1)
    width = input_ids.shape[1]
    eos, pad = _stopping_ids(model, eos_token_id, pad_token_id)
    eos = input_ids.new_tensor(eos)
    device = input_ids.device
    alive = torch.ones(input_ids.shape[0], dtype=torch.bool, device=device)
    lengths = torch.zeros_like(alive, dtype=torch.long)
    tokens = []
    fallback_steps = decode_steps = 0
    adaptive = fallback_passes is not None and confidence_threshold > 0 and fallback_passes > decode_passes
    try:
        config.loop_num_passes = prefill_passes
        started = _clock(device)
        logits, cache = _forward(model, input_ids, mask[:, :width])
        before = len(cache.layers)
        source = prefill_passes if source_pass is None else source_pass
        if not adaptive:
            if decode_passes == 1:
                transplant_deep_cache(cache, config, source)
            else:
                _select_pass(cache, config, source, decode_passes)
                cache.layers = cache.layers[:_cache_size(config, decode_passes)]
        prefill_s = _clock(device) - started
        started = _clock(device)
        last_pass = prefill_passes
        for step in range(max_new_tokens):
            picked = _next_token(logits, do_sample, temperature, top_p)
            lengths += alive
            tokens.append(picked.masked_fill(~alive[:, None], pad))
            stopped = (picked == eos).any(dim=-1)
            if stop_strings:
                rows = alive.nonzero().flatten()
                texts = tokenizer.batch_decode(torch.cat(tokens, dim=1)[rows].tolist(),
                                               skip_special_tokens=True, clean_up_tokenization_spaces=False)
                stopped[rows] |= torch.tensor([any(mark in text for mark in stop_strings) for text in texts],
                                              device=device, dtype=torch.bool)
            alive &= ~stopped
            if step + 1 == max_new_tokens or not alive.any():
                break
            next_ids = picked.masked_fill(~alive[:, None], pad)
            next_mask = mask[:, :width + step + 1]
            config.loop_num_passes = decode_passes
            decode_steps += 1
            if not adaptive:
                logits, cache = _forward(model, next_ids, next_mask, cache)
                continue

            trial = copy(cache)
            trial.layers = list(cache.layers)
            _select_pass(trial, config, last_pass, decode_passes)
            active_slots = _cache_size(config, decode_passes)
            trial.layers[:active_slots] = [_clone_layer(layer) for layer in trial.layers[:active_slots]]
            logits, trial = _forward(model, next_ids, next_mask, trial)
            if logits.float().softmax(dim=-1).max().item() < confidence_threshold:
                config.loop_num_passes = fallback_passes
                logits, cache = _forward(model, next_ids, next_mask, cache)
                last_pass = fallback_passes
                fallback_steps += 1
            else:
                cache = trial
                last_pass = decode_passes

            # Skipped passes carry the selected loop state so their cache positions stay aligned.
            selected = cache.layers[_pass_slice(config, last_pass)]
            for pass_number in range(last_pass + 1, prefill_passes + 1):
                cache.layers[_pass_slice(config, pass_number)] = [_clone_layer(layer) for layer in selected]
        decode_s = _clock(device) - started
        result = HybridGenerationOutput(torch.cat((input_ids, *tokens), dim=1), lengths.sum().item(),
                                        prefill_s, decode_s, before, len(cache.layers))
        return result, fallback_steps, decode_steps
    finally:
        config.loop_num_passes = original_passes


@torch.inference_mode()
def mol_hybrid_generate(
    model: nn.Module, input_ids: Tensor, attention_mask: Tensor | None = None, *,
    prefill_passes: int = 3, decode_passes: int = 1, max_new_tokens: int = 64,
    do_sample: bool = False, temperature: float = 1.0, top_p: float = 1.0,
    eos_token_id: TokenIds = None, pad_token_id: int | None = None,
    stop_strings: Sequence[str] | None = None, tokenizer: StopTokenizer | None = None,
    source_pass: int | None = None,
) -> HybridGenerationOutput:
    """Generate from left-padded prompts with deep prefill and a cheaper rolling cache."""
    result, _, _ = _generate(
        model, input_ids, attention_mask, prefill_passes=prefill_passes, decode_passes=decode_passes,
        max_new_tokens=max_new_tokens, eos_token_id=eos_token_id, pad_token_id=pad_token_id,
        source_pass=source_pass, do_sample=do_sample, temperature=temperature, top_p=top_p,
        stop_strings=(stop_strings,) if isinstance(stop_strings, str) else stop_strings or (), tokenizer=tokenizer,
    )
    return result


@torch.inference_mode()
def adaptive_mol_hybrid_generate(
    model: nn.Module, input_ids: Tensor, attention_mask: Tensor | None = None, *,
    prefill_passes: int = 3, fast_decode_passes: int = 1, fallback_passes: int = 3,
    confidence_threshold: float = 0.5, max_new_tokens: int = 64,
    eos_token_id: TokenIds = None, pad_token_id: int | None = None,
) -> AdaptiveHybridGenerationOutput:
    """Retry low-confidence steps at greater depth (batch size 1); the prefill token is not a retry."""
    assert input_ids.ndim == 2 and input_ids.shape[0] == 1, "Adaptive decode requires batch size 1"
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be in [0, 1]")
    if not 1 <= fast_decode_passes <= fallback_passes <= prefill_passes:
        raise ValueError("Require 1 <= fast decode passes <= fallback passes <= prefill passes")
    result, fallbacks, steps = _generate(
        model, input_ids, attention_mask, prefill_passes=prefill_passes, decode_passes=fast_decode_passes,
        max_new_tokens=max_new_tokens, eos_token_id=eos_token_id, pad_token_id=pad_token_id,
        fallback_passes=fallback_passes, confidence_threshold=confidence_threshold,
    )
    return AdaptiveHybridGenerationOutput(**vars(result), fallback_steps=fallbacks,
                                          fallback_rate=fallbacks / steps if steps else 0.0)
