"""Score essays under every condition and run. One process uses one GPU.

Results are appended to a JSONL file after each batch, so an interrupted job
continues from where it stopped.
"""
import argparse
import json
import time

import pandas as pd

from common import CONFIG, ROOT, build_messages, output_schema, parse_output

FILES = {"pilot": "ELLIPSE_Final_github_train.csv", "test": "ELLIPSE_Final_github_test.csv"}


def load_jobs(split, limit, shard, num_shards):
    ids = json.loads((ROOT / "data" / "sample_ids.json").read_text())[split][:limit]
    frame = pd.read_csv(ROOT / "data" / FILES[split], dtype={"text_id_kaggle": str})
    text = frame.set_index("text_id_kaggle")["full_text"]
    return [
        {"id": i, "condition": c, "run": r, "essay": text[i]}
        for i in ids[shard::num_shards]
        for r in range(len(CONFIG["run_seeds"]))
        for c in CONFIG["conditions"]
    ]


class VLLMEngine:
    def __init__(self):
        from vllm import LLM

        self.llm = LLM(
            model=CONFIG["model"],
            revision=CONFIG["revision"],
            tokenizer_revision=CONFIG["revision"],
            dtype=CONFIG["dtype"],
            max_model_len=CONFIG["max_model_len"],
            gpu_memory_utilization=CONFIG["gpu_memory_utilization"],
            seed=0,
            max_num_seqs=CONFIG["max_num_seqs"],
            guided_decoding_backend="xgrammar:disable-any-whitespace,no-fallback",
        )
        self.tokenizer = self.llm.get_tokenizer()

    def generate(self, jobs, seed_offset):
        from vllm import SamplingParams
        from vllm.sampling_params import GuidedDecodingParams

        prompts, params = [], []
        for job in jobs:
            messages = build_messages(job["essay"], job["condition"], job["run"])
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            n = len(self.tokenizer(prompt, add_special_tokens=False)["input_ids"])
            if n + CONFIG["max_tokens"] > CONFIG["max_model_len"]:
                raise ValueError(f"Essay {job['id']} does not fit; essays are never truncated")
            prompts.append(prompt)
            params.append(
                SamplingParams(
                    **CONFIG["sampling"],
                    max_tokens=CONFIG["max_tokens"],
                    seed=CONFIG["run_seeds"][job["run"]] + seed_offset,
                    guided_decoding=GuidedDecodingParams(json=output_schema()),
                )
            )
        outputs = self.llm.generate(prompts, params, use_tqdm=False)
        return [
            (o.outputs[0].text, len(o.prompt_token_ids), len(o.outputs[0].token_ids), o.outputs[0].finish_reason)
            for o in outputs
        ]


def run(engine, jobs, path, batch_size):
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done.add((row["id"], row["condition"], row["run"]))
    todo = [j for j in jobs if (j["id"], j["condition"], j["run"]) not in done]
    print(f"{len(done)} done, {len(todo)} to do", flush=True)
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        clock = time.time()
        rows = [None] * len(batch)
        pending = list(range(len(batch)))
        for attempt, offset in enumerate([0] + CONFIG["retry_seed_offsets"]):
            results = engine.generate([batch[k] for k in pending], offset)
            failed = []
            for k, (text, n_in, n_out, reason) in zip(pending, results):
                parsed = parse_output(text)
                job = batch[k]
                rows[k] = {
                    "id": job["id"], "condition": job["condition"], "run": job["run"],
                    "attempts": attempt + 1, "valid": parsed is not None, "result": parsed,
                    "raw": None if parsed else text, "tokens_in": n_in, "tokens_out": n_out, "finish": reason,
                }
                if parsed is None:
                    failed.append(k)
            pending = failed
            if not pending:
                break
        seconds = time.time() - clock
        with path.open("a", encoding="utf-8") as f:
            for row in rows:
                row["batch_seconds_per_item"] = round(seconds / len(batch), 4)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{start + len(batch)}/{len(todo)}  {seconds / len(batch):.2f} s/item", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=FILES, required=True)
    p.add_argument("--limit", type=int, required=True, help="number of essays from the fixed random order")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=270)
    p.add_argument("--out", default="results")
    a = p.parse_args()
    out = ROOT / a.out
    out.mkdir(exist_ok=True)
    jobs = load_jobs(a.split, a.limit, a.shard, a.num_shards)
    run(VLLMEngine(), jobs, out / f"{a.split}_shard{a.shard}of{a.num_shards}.jsonl", a.batch_size)


if __name__ == "__main__":
    main()
