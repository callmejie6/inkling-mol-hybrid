import argparse
import json
import random
import re
import string
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import NamedTuple

import torch

from inkling_mol_hybrid import aa1_extrapolate, message_gate_surgery, mol_hybrid_generate

MODEL = "thinkingmachines/TML-d24-varloop-research"
DATASETS = {
    "mmlu_pro": ("TIGER-Lab/MMLU-Pro", None, "test"),
    "triviaqa": ("mandarjoshi/trivia_qa", "rc.nocontext", "validation"),
    "hotpotqa": ("hotpotqa/hotpot_qa", "distractor", "validation"),
    "gsm8k": ("openai/gsm8k", "main", "test"),
}
LETTERS = string.ascii_uppercase[:10]
NUMBER = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
FINAL_NUMBER = re.compile(r"####\s*(" + NUMBER.pattern + r")")
PUNCTUATION = str.maketrans("", "", string.punctuation)
ARTICLES = re.compile(r"\b(?:a|an|the)\b")
TRIVIA_SHOTS = (
    "Q: What is the chemical symbol for tin?\nA: Sn",
    "Q: What instrument has 88 keys in its standard modern form?\nA: Piano",
    "Q: What is the name of the largest moon of Saturn?\nA: Titan",
)
HOTPOT_SHOTS = (
    "Context:\nPine House: Pine House is managed by Avery Chen.\n"
    "Avery Chen: Avery Chen grew up in Bristol.\n"
    "Q: In what city did the manager of Pine House grow up?\nA: Bristol",
    "Context:\nOak Bridge: Oak Bridge crosses the Vale near Bellwick.\n"
    "Moss Bridge: Moss Bridge crosses the Vale near Greyford.\n"
    "Q: Do Oak Bridge and Moss Bridge cross the same river?\nA: Yes",
)
GSM_SHOTS = (
    "Question: Lina has 5 trays with 8 cups each. She gives 13 cups away. How many are left?\n"
    "Answer: The trays hold 5 * 8 = 40 cups. After giving away 13, Lina has 40 - 13 = 27 cups.\n#### 27",
    "Question: Omar buys 4 notebooks at $3 each and pays with $20. How much change does he get?\n"
    "Answer: The notebooks cost 4 * 3 = 12 dollars. His change is 20 - 12 = 8 dollars.\n#### 8",
)


class GenerationArm(NamedTuple):
    name: str
    prefill: int
    decode: int
    gate: str = "native"
    samples: int = 1


ARMS = (
    GenerationArm("p1_base", 1, 1),
    GenerationArm("p3_base", 3, 3),
    GenerationArm("p3_no_msg_L9_11", 3, 3, "msg_scale"),
    GenerationArm("p3_bypass_L9_11", 3, 3, "bypass_both"),
    GenerationArm("mol_hybrid_3", 3, 1),
)
MAJ3 = GenerationArm("mol_hybrid_3_maj3", 3, 1, samples=3)


class LoopState(NamedTuple):
    hidden: torch.Tensor
    blocks: torch.Tensor
    loop_blocks: torch.Tensor


def tokenize(tok, prompts, device):
    return tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)


def batches(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def stratified_indices(categories, count, rng):
    groups = defaultdict(list)
    for i, category in enumerate(categories):
        groups[category].append(i)
    quotas = {k: divmod(len(indices) * count, len(categories)) for k, indices in groups.items()}
    remaining = count - sum(q for q, _ in quotas.values())
    bonus = set(sorted(groups, key=lambda k: (-quotas[k][1], k))[:remaining])
    indices = [i for key in sorted(groups) for i in rng.sample(groups[key], quotas[key][0] + (key in bonus))]
    rng.shuffle(indices)
    return indices


def mmlu_prompt(row):
    options = "\n".join(f"{letter}. {choice.strip()}" for letter, choice in zip(LETTERS, row["options"]))
    return f"Question: {row['question'].strip()}\n{options}\nAnswer:"


def mmlu_logits(model, inputs):
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        create_causal_mask,
        create_recurrent_attention_mask,
        create_sliding_window_causal_mask,
        get_relative_distance,
    )

    text = model.model
    initial = text.embed_tokens(inputs.input_ids)
    pos = torch.arange(initial.shape[1], device=initial.device).unsqueeze(0)
    mask_args = dict(config=text.config, inputs_embeds=initial, attention_mask=inputs.attention_mask,
                     cache=None, position_ids=pos)
    masks = {"full_attention": create_causal_mask(**mask_args),
             "sliding_attention": create_sliding_window_causal_mask(**mask_args),
             "linear_attention": create_recurrent_attention_mask(**mask_args)}
    distances = {"full_attention": get_relative_distance(initial, None, is_sliding=False),
                 "sliding_attention": get_relative_distance(initial, None, is_sliding=True)}
    start, end = text.config.loop_layer_index_start, text.config.loop_layer_index_end

    def run_layers(lo, hi, h, blocks, previous=None):
        for idx in range(lo, hi):
            layer = text.layers[idx]
            messages = () if previous is None else (text.message_input(previous.loop_blocks, previous.hidden, idx - lo),)
            next_h = layer(h, blocks, *messages, attention_mask=masks[layer.attention_type],
                           relative_distance=distances[layer.attention_type], conv_mask=masks["linear_attention"],
                           cache=None, position_ids=pos)
            if layer.is_block_boundary:
                blocks = torch.cat((blocks, h.unsqueeze(-2)), dim=-2)
            h = next_h
        return h, blocks

    pre_h, pre_blocks = run_layers(0, start, initial, initial.new_zeros(*initial.shape[:-1], 0, initial.shape[-1]))
    loop_blocks_start = pre_blocks.shape[-2] + 1

    def loop(previous=None):
        h, blocks = run_layers(start, end, pre_h, pre_blocks, previous)
        return LoopState(h, blocks, blocks[..., loop_blocks_start:, :])

    def readout(state):
        h, blocks = run_layers(end, len(text.layers), state.hidden, state.blocks)
        final = text.final_input(blocks[:, -1:], h[:, -1:])[0][:, -1]
        return model.logit_softcap(model.lm_head(text.norm(final).to(initial.dtype)).float())

    s1 = loop()
    s2 = loop(s1)
    s3 = loop(s2)
    s4 = loop(s3)
    for i, state in enumerate((s1, s2, s3, s4), 1):
        yield f"p{i}_base", readout(state)
    (h, lbs), _ = aa1_extrapolate(*((s.hidden, s.loop_blocks) for s in (s2, s3, s4)), beta=0.8)
    yield "p4_aa234_b0.8", readout(LoopState(h, torch.cat((s4.blocks[..., :loop_blocks_start, :], lbs), dim=-2), lbs))
    for mode, gamma, label in (("msg_scale", 0.0, "no_msg"), ("msg_scale", 0.5, "msg0.5"),
                               ("bypass_both", 0.0, "bypass")):
        with message_gate_surgery(model, mode=mode, gamma=gamma):
            state = loop(loop(s1))
            yield f"p3_{label}_L9_11", readout(state)
            if gamma != 0.5:
                yield f"p4_{label}_L9_11", readout(loop(state))


def paired(hits, baseline):
    return {"wins": sum(a > b for a, b in zip(hits, baseline, strict=True)),
            "losses": sum(a < b for a, b in zip(hits, baseline, strict=True))}


def run_mmlu(model, tok, rows, device):
    encoded = [tok.encode(" " + letter, add_special_tokens=False) for letter in LETTERS]
    if any(len(ids) != 1 for ids in encoded) or len({ids[0] for ids in encoded}) != len(LETTERS):
        raise ValueError("Tokenizer must have distinct single-token continuations for options A–J")
    option_ids = torch.tensor([ids[0] for ids in encoded], device=device)
    scores = defaultdict(list)
    for batch in batches(rows, 8):
        inputs = tokenize(tok, [mmlu_prompt(row) for row in batch], device)
        lengths = torch.tensor([len(row["options"]) for row in batch], device=device)
        gold = torch.tensor([row["answer_index"] for row in batch], device=device)
        valid = torch.arange(len(LETTERS), device=device) < lengths[:, None]
        for name, logits in mmlu_logits(model, inputs):
            choice = logits.index_select(1, option_ids).masked_fill(~valid, -torch.inf)
            gold_score = choice.gather(1, gold[:, None]).squeeze(1)
            scores[name].extend(torch.stack(((choice.argmax(dim=1) == gold).float(),
                                             gold_score - choice.logsumexp(dim=1),
                                             gold_score - logits.logsumexp(dim=1)), dim=1).tolist())
    baseline = [row[0] for row in scores["p3_base"]]
    arms = {}
    for name, entries in scores.items():
        hits, choice_lp, vocab_lp = zip(*entries)
        arms[name] = {"accuracy": mean(hits), "hits": int(sum(hits)),
                      "gold_logprob_options": mean(choice_lp), "gold_logprob_vocab": mean(vocab_lp),
                      "paired_vs_p3": paired(hits, baseline)}
    return arms


def hotpot_prompt(row, tok):
    supporting = set(row["supporting_facts"]["title"])
    paragraphs = [f"{title}: {' '.join(' '.join(sentences).split())}"
                  for title, sentences in zip(row["context"]["title"], row["context"]["sentences"], strict=True)
                  if title in supporting]

    def format_budget(remaining):
        parts = []
        for i, paragraph in enumerate(paragraphs):
            part = paragraph[:remaining // (len(paragraphs) - i)].rstrip()
            if part:
                parts.append(part)
                remaining -= len(part) + (remaining > len(part))
        return "\n\n".join((*HOTPOT_SHOTS, "Context:\n" + "\n".join(parts) + f"\nQ: {row['question'].strip()}\nA:"))

    best = format_budget(0)
    if len(tok.encode(best, add_special_tokens=False)) > 450:
        raise ValueError("HotpotQA question and shots exceed the prompt cap")
    lo, hi = 1, 1400
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = format_budget(mid)
        if len(tok.encode(candidate, add_special_tokens=False)) <= 450:
            best, lo = candidate, mid + 1
        else:
            hi = mid - 1
    return best


def normalize(value):
    return " ".join(ARTICLES.sub(" ", value.lower().translate(PUNCTUATION)).split())


def qa_score(text, answers, *, hotpot):
    pred = normalize(text)
    gold = {normalize(answer) for answer in answers}

    def f1(target):
        if pred == target:
            return 1.0
        if not pred or not target or (hotpot and {pred, target} & {"yes", "no", "noanswer"}):
            return 0.0
        p, t = pred.split(), target.split()
        return 2 * sum((Counter(p) & Counter(t)).values()) / (len(p) + len(t))

    return int(pred in gold), max(map(f1, gold))


def number_from(text):
    numbers = FINAL_NUMBER.findall(text) or NUMBER.findall(text)
    if not numbers:
        return None
    value = Decimal(numbers[-1].replace(",", ""))
    return format(value.normalize(), "f") if value else "0"


class FinalNumberStop:
    """Expose completed GSM8K number lines as the existing stop marker."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def batch_decode(self, *args, **kwargs):
        texts = self.tokenizer.batch_decode(*args, **kwargs)
        return ["\nQuestion:" if FINAL_NUMBER_LINE.search(text) else text for text in texts]


FINAL_NUMBER_LINE = re.compile(FINAL_NUMBER.pattern + r"[ \t]*\r?\n")


def generate_arm(model, tok, prompts, arm, batch_size, max_tokens, gsm, device):
    stop = "\nQuestion:" if gsm else "\n"
    end_tokenizer = FinalNumberStop(tok) if gsm else tok
    samples, tokens, decode_s, prefill_s = [], 0, 0.0, 0.0
    config_eos = model.generation_config.eos_token_id
    eos = (config_eos,) if isinstance(config_eos, int) else tuple(config_eos or ())
    if tok.eos_token_id is not None:
        eos = (*eos, tok.eos_token_id)
    with message_gate_surgery(model, mode=arm.gate):
        for _ in range(arm.samples):
            texts = []
            for batch in batches(prompts, batch_size):
                inputs = tokenize(tok, batch, device)
                out = mol_hybrid_generate(
                    model, inputs.input_ids, inputs.attention_mask, prefill_passes=arm.prefill, decode_passes=arm.decode,
                    max_new_tokens=max_tokens, stop_strings=(stop,), tokenizer=end_tokenizer,
                    pad_token_id=tok.pad_token_id, eos_token_id=eos, do_sample=arm.samples > 1,
                    temperature=0.6, top_p=0.95,
                )
                tokens += out.generated_tokens
                decode_s += out.decode_time_s
                prefill_s += out.prefill_time_s
                for text in tok.batch_decode(out.sequences[:, inputs.input_ids.shape[1]:],
                                             skip_special_tokens=True, clean_up_tokenization_spaces=False):
                    text = text.partition(stop)[0]
                    line = FINAL_NUMBER_LINE.search(text) if gsm else None
                    texts.append(text[:line.end()] if line else text)
            samples.append(texts)
    return samples, {"generated_tokens": tokens, "prefill_s": prefill_s, "decode_s": decode_s}


def run_generation(model, tok, rows, task, seed, device):
    gsm = task == "gsm8k"
    if gsm:
        prompts = ["\n\n".join((*GSM_SHOTS, f"Question: {r['question'].strip()}\nAnswer:")) for r in rows]
        gold = [number_from(r["answer"]) for r in rows]
        if None in gold:
            raise ValueError("GSM8K example is missing the gold number")
    elif task == "hotpotqa":
        prompts = [hotpot_prompt(row, tok) for row in rows]
        gold = [[row["answer"]] for row in rows]
    else:
        prompts = ["\n\n".join((*TRIVIA_SHOTS, f"Q: {r['question'].strip()}\nA:")) for r in rows]
        gold = [[*r["answer"]["normalized_aliases"], *r["answer"]["aliases"]] for r in rows]
    arms, per_item_hits = {}, {}
    for arm in ((*ARMS, MAJ3) if gsm else ARMS):
        torch.manual_seed(seed)
        started = perf_counter()
        samples, timing = generate_arm(model, tok, prompts, arm, 16 if task == "triviaqa" else 8,
                                       192 if gsm else 10, gsm, device)
        wall_s = perf_counter() - started
        result = {**timing, "wall_s": wall_s, "samples_per_item": arm.samples}
        if gsm:
            votes = [Counter(number for text in texts if (number := number_from(text)) is not None)
                     for texts in zip(*samples)]
            hits = [int(bool(v) and v.most_common(1)[0][0] == target) for v, target in zip(votes, gold, strict=True)]
            result["accuracy"] = mean(hits)
        else:
            scores = [qa_score(text, targets, hotpot=task == "hotpotqa")
                      for text, targets in zip(samples[0], gold, strict=True)]
            hits, f1 = zip(*scores)
            result.update(em=mean(hits), f1=mean(f1))
        arms[arm.name] = {**result, "hits": sum(hits)}
        per_item_hits[arm.name] = hits
    for name, result in arms.items():
        result["paired_vs_p3"] = paired(per_item_hits[name], per_item_hits["p3_base"])
        result["speedup_vs_p3"] = arms["p3_base"]["wall_s"] / result["wall_s"]
    return arms


def parse_args():
    parser = argparse.ArgumentParser(description="Run zero-training public Inkling 2 benchmarks.")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--benchmarks", nargs="+", choices=tuple(DATASETS), default=list(DATASETS))
    parser.add_argument("--n-mmlu", type=int, default=200)
    parser.add_argument("--n-trivia", type=int, default=160)
    parser.add_argument("--n-hotpot", type=int, default=120)
    parser.add_argument("--n-gsm8k", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    return parser.parse_args()


@torch.inference_mode()
def main():
    args = parse_args()
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = Inkling2LoopForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    sizes = dict(mmlu_pro=args.n_mmlu, triviaqa=args.n_trivia, hotpotqa=args.n_hotpot, gsm8k=args.n_gsm8k)
    results = {"model": args.model, "seed": args.seed, "device": device.type, "dtype": str(dtype), "benchmarks": {}}
    for task in args.benchmarks:
        repo, config, split = DATASETS[task]
        dataset = load_dataset(repo, config, split=split)
        count = sizes[task]
        if not 0 < count <= len(dataset):
            raise ValueError(f"{task} sample size must be in [1, {len(dataset)}]")
        rng = random.Random(args.seed)
        if task == "mmlu_pro":
            indices = stratified_indices(dataset["category"], count, rng)
            arms = run_mmlu(model, tok, list(dataset.select(indices)), device)
        else:
            indices = rng.sample(range(len(dataset)), count)
            arms = run_generation(model, tok, list(dataset.select(indices)), task, args.seed, device)
        results["benchmarks"][task] = {"dataset": repo, "config": config, "split": split, "n": count, "arms": arms}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"{task}: {count} examples across {len(arms)} arms", flush=True)


if __name__ == "__main__":
    main()
