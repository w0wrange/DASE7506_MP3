"""Train LoRA adapter (A/B matrices only) on Qwen/Qwen3-0.6B strictly from train data."""
import argparse
import json
import math
from pathlib import Path
import time

from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup


class SFTDataset(Dataset):
    def __init__(self, jsonl_path: Path, tokenizer, max_len: int = 1024):
        self.samples = []
        eos = "<|im_end|>"
        skipped = 0
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            prompt_ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
            target_ids = tokenizer.encode(row["target"] + eos, add_special_tokens=False)
            full_ids = prompt_ids + target_ids
            if len(full_ids) > max_len:
                # Truncate only if prompt slightly exceeds, keeping target intact
                keep_p = max_len - len(target_ids)
                if keep_p < 128:
                    skipped += 1
                    continue
                prompt_ids = prompt_ids[:keep_p]
                full_ids = prompt_ids + target_ids
            labels = [-100] * len(prompt_ids) + target_ids
            self.samples.append((full_ids, labels))
        print(f"Loaded {len(self.samples)} samples (skipped {skipped} overlength)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class LengthGroupedBatches:
    def __init__(self, dataset: SFTDataset, batch_size: int, seed: int):
        self.lengths = [len(ids) for ids, _ in dataset.samples]
        self.batch_size = batch_size
        self.random = torch.Generator().manual_seed(seed)

    def __len__(self):
        return math.ceil(len(self.lengths) / self.batch_size)

    def __iter__(self):
        order = torch.randperm(len(self.lengths), generator=self.random).tolist()
        window = 24 * self.batch_size
        batches = []
        for start in range(0, len(order), window):
            bucket = sorted(order[start:start + window], key=self.lengths.__getitem__)
            batches.extend(bucket[i:i + self.batch_size] for i in range(0, len(bucket), self.batch_size))
        for index in torch.randperm(len(batches), generator=self.random).tolist():
            yield batches[index]


def collate_fn(batch, pad_id: int):
    max_l = max(len(x[0]) for x in batch)
    input_ids, attn_masks, labels = [], [], []
    for ids, labs in batch:
        pad = max_l - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        attn_masks.append([1] * len(ids) + [0] * pad)
        labels.append(labs + [-100] * pad)
    return (
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(attn_masks, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


def verify_lora_only_tensors(adapter_dir: Path) -> dict:
    st_path = adapter_dir / "adapter_model.safetensors"
    tensors = load_file(str(st_path))
    bad_keys = [k for k in tensors if ("lora_A" not in k and "lora_B" not in k)]
    if bad_keys:
        raise ValueError(f"Non-LoRA tensors found in adapter: {bad_keys[:5]}")
    total_adapter_params = sum(t.numel() for t in tensors.values())
    return {
        "tensor_count": len(tensors),
        "adapter_params": total_adapter_params,
        "adapter_bytes": st_path.stat().st_size,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=7506)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    ap.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--length-grouped-batches", action="store_true")
    ap.add_argument("--checkpoint-every-updates", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        ap.error("Apple Metal is unavailable")
    if device == "cuda":
        major, _ = torch.cuda.get_device_capability(0)
        dtype = torch.bfloat16 if major >= 8 else torch.float16
    else:
        dtype = torch.bfloat16

    tok = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        torch_dtype=dtype,
    )
    base_params = sum(p.numel() for p in base.parameters())

    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank * 2,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lora_cfg).to(device)
    if args.gradient_checkpointing:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.print_trainable_parameters()
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    ds = SFTDataset(args.data, tok, max_len=args.max_len)
    batches = (
        {"batch_sampler": LengthGroupedBatches(ds, args.batch_size, args.seed)}
        if args.length_grouped_batches else {"batch_size": args.batch_size, "shuffle": True}
    )
    dl = DataLoader(ds, collate_fn=lambda b: collate_fn(b, tok.pad_token_id), **batches)

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = math.ceil(len(dl) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * total_steps)), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and dtype == torch.float16))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_records = []
    intermediate = []
    updates = 0
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        opt.zero_grad()
        for step_i, (inp, attn, labs) in enumerate(dl, 1):
            # Select supervised positions before the frozen vocabulary projection.
            # The answer masks are read on CPU, so this also avoids synchronizing
            # the training device to find the indices for every batch.
            token_rows, token_cols = torch.where(labs[:, 1:] != -100)
            supervised_targets = labs[token_rows, token_cols + 1].to(device)
            token_rows, token_cols = token_rows.to(device), token_cols.to(device)
            inp, attn = inp.to(device), attn.to(device)
            with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                qwen = model.get_base_model()
                hidden = qwen.model(input_ids=inp, attention_mask=attn).last_hidden_state
                if device == "mps":
                    # Metal's index backward requires float32 for this operation.
                    selected_hidden = hidden.float()[token_rows, token_cols].to(hidden.dtype)
                else:
                    selected_hidden = hidden[token_rows, token_cols]
                supervised_logits = qwen.lm_head(selected_hidden).float()
                loss_raw = F.cross_entropy(
                    supervised_logits, supervised_targets, label_smoothing=args.label_smoothing,
                )
                loss = loss_raw / args.grad_accum
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            ep_loss += float(loss_raw.item())
            n_batches += 1

            if step_i % args.grad_accum == 0 or step_i == len(dl):
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
                opt.zero_grad()
                updates += 1
                if args.checkpoint_every_updates and updates % args.checkpoint_every_updates == 0:
                    checkpoint = args.out_dir / f"step-{updates}"
                    model.save_pretrained(str(checkpoint), safe_serialization=True)
                    stats = verify_lora_only_tensors(checkpoint)
                    record = {"step": updates, "epoch": epoch, "batch": step_i,
                              "elapsed_s": round(time.perf_counter() - t_start, 2),
                              "loss": round(ep_loss / n_batches, 5), "adapter_stats": stats}
                    intermediate.append(record)
                    with (args.out_dir / "intermediate-checkpoints.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(record) + "\n")
                    print(f"  Saved {checkpoint}: {stats}", flush=True)
            if step_i % 100 == 0:
                print(f"Epoch {epoch}/{args.epochs} | batch {step_i}/{len(dl)} | avg_loss={ep_loss/n_batches:.4f}", flush=True)

        avg_loss = ep_loss / max(1, n_batches)
        elapsed = time.perf_counter() - t_start
        print(f"Epoch {epoch}/{args.epochs} | avg_loss={avg_loss:.4f} | elapsed={elapsed:.1f}s", flush=True)
        rec = {"epoch": epoch, "avg_loss": round(avg_loss, 5), "elapsed_s": round(elapsed, 2)}

        ckpt_dir = args.out_dir / f"epoch-{epoch}"
        model.save_pretrained(str(ckpt_dir), safe_serialization=True)
        stats = verify_lora_only_tensors(ckpt_dir)
        rec["adapter_stats"] = stats
        print(f"  Saved {ckpt_dir}: {stats}", flush=True)
        log_records.append(rec)

    peak_vram = torch.cuda.max_memory_allocated() if device == "cuda" else None
    summary = {
        "base_model": "Qwen/Qwen3-0.6B",
        "base_revision": "c1899de289a04d12100db370d81485cdf75e47ca",
        "base_params": base_params,
        "trainable_lora_params": trainable_params,
        "total_unmerged_params": base_params + trainable_params,
        "rank": args.rank,
        "lora_alpha": args.rank * 2,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "lora_dropout": args.lora_dropout,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "gradient_checkpointing": args.gradient_checkpointing,
        "length_grouped_batches": args.length_grouped_batches,
        "device": device,
        "dtype": str(dtype),
        "train_samples": len(ds),
        "peak_vram_bytes": peak_vram,
        "intermediate_checkpoints": intermediate,
        "history": log_records,
    }
    (args.out_dir / "training_log.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Training complete. Summary saved to", args.out_dir / "training_log.json")


if __name__ == "__main__":
    main()
