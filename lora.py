import argparse
import inspect
import json
import os
import random
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from utlis import load_jsonl


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def infer_eval_mode(row):
    eval_type = row.get("eval_type")
    if eval_type in {"pairwise", "pointwise"}:
        return eval_type
    label_text = str(row.get("label", "")).strip().lower()
    if label_text in {"a>b", "b>a", "model_a", "model_b", "response_a", "response_b", "a", "b"}:
        return "pairwise"
    if isinstance(row.get("model_response"), list) and len(row["model_response"]) == 2:
        return "pairwise"
    return "pointwise"


def build_chat_prompt(tokenizer, messages):
    apply_chat_template_params = inspect.signature(tokenizer.apply_chat_template).parameters
    kwargs = {
        "tokenize": False,
        "add_generation_prompt": False,
    }
    if "enable_thinking" in apply_chat_template_params:
        kwargs["enable_thinking"] = False
    return tokenizer.apply_chat_template(messages, **kwargs)


def normalize_pairwise_label(row):
    for key in ("label", "winner"):
        value = row.get(key)
        if value is None:
            continue
        text = str(value).strip().lower()
        mapping = {
            "a>b": "A",
            "model_a": "A",
            "response_a": "A",
            "a": "A",
            "b>a": "B",
            "model_b": "B",
            "response_b": "B",
            "b": "B",
        }
        if text in mapping:
            return mapping[text]
    return None


def normalize_pointwise_label(row):
    for key in ("label", "score", "winner"):
        value = row.get(key)
        if value is None or str(value).strip() == "":
            continue
        text = str(value).strip()
        try:
            float(text)
        except (TypeError, ValueError):
            continue
        return text
    return None


def get_label_text(row, eval_mode):
    if eval_mode == "pairwise":
        return normalize_pairwise_label(row)
    return normalize_pointwise_label(row)


def format_label_text(label_text, label_format):
    if label_format == "plain":
        return label_text
    if label_format == "result_tag":
        return f"[RESULT] {label_text}"
    if label_format == "result_colon":
        return f"Result: {label_text}"
    raise ValueError(f"Unsupported label format: {label_format}")


def build_assistant_parts(label_text, label_format, keep_feedback_prefix, feedback_placeholder):
    label_target = format_label_text(label_text, label_format)
    if keep_feedback_prefix:
        prefix = f"Feedback: {feedback_placeholder}\n" if feedback_placeholder else "Feedback:\n"
    else:
        prefix = ""
    return prefix, label_target


def build_messages(system_prompt, user_prompt, assistant_text):
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": assistant_text},
    ]


def get_default_target_modules(model):
    modules = []
    for name, _ in model.named_modules():
        leaf = name.split(".")[-1]
        if leaf in {"q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"}:
            modules.append(leaf)
    if modules:
        return sorted(set(modules))
    return ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]


class LabelOnlyDataset(Dataset):
    def __init__(
        self,
        data_path,
        num_variants_per_item=None,
        seed=42,
        label_format="result_tag",
        keep_feedback_prefix=True,
        feedback_placeholder="",
    ):
        self.raw_items = []
        self.samples = []
        self.seed = seed
        self.epoch = 0
        self.num_variants_per_item = num_variants_per_item
        self.label_format = label_format
        self.keep_feedback_prefix = keep_feedback_prefix
        self.feedback_placeholder = feedback_placeholder
        raw_data = load_jsonl(data_path)

        for row in raw_data:
            eval_mode = infer_eval_mode(row)
            label_text = get_label_text(row, eval_mode)
            if label_text is None:
                continue

            variants = []
            for variant in row.get("variants", []):
                if variant.get("system_prompt") and variant.get("user_prompt"):
                    variants.append({
                        "system_prompt": variant["system_prompt"],
                        "user_prompt": variant["user_prompt"],
                    })

            if not variants:
                continue

            self.raw_items.append({
                "variants": variants,
                "label_text": label_text,
            })

        self._rebuild_samples()

    def __len__(self):
        return len(self.samples)

    def set_epoch(self, epoch):
        self.epoch = epoch
        self._rebuild_samples()

    def _sample_variants(self, variants, index):
        if self.num_variants_per_item is None or len(variants) <= self.num_variants_per_item:
            return list(variants)
        rng = random.Random(self.seed + self.epoch * 1_000_003 + index)
        return rng.sample(variants, self.num_variants_per_item)

    def _rebuild_samples(self):
        samples = []
        for index, item in enumerate(self.raw_items):
            prefix, label_target = build_assistant_parts(
                item["label_text"],
                label_format=self.label_format,
                keep_feedback_prefix=self.keep_feedback_prefix,
                feedback_placeholder=self.feedback_placeholder,
            )

            for prompt_entry in self._sample_variants(item["variants"], index):
                samples.append({
                    "messages": build_messages(
                        prompt_entry["system_prompt"],
                        prompt_entry["user_prompt"],
                        prefix + label_target,
                    ),
                    "label_text": label_target,
                })
        self.samples = samples

    def __getitem__(self, index):
        return self.samples[index]

    def get_length_stats(self, tokenizer, max_length):
        stats = {
            "total_samples": 0,
            "full_exceeds_max_length": 0,
            "prompt_exceeds_max_length": 0,
            "label_exceeds_max_length": 0,
        }

        for item in self.samples:
            messages = item["messages"]
            prompt_text = build_chat_prompt(tokenizer, messages[:-1])
            full_text = build_chat_prompt(tokenizer, messages)

            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            full_ids = tokenizer.encode(full_text, add_special_tokens=False)
            label_ids = tokenizer.encode(item["label_text"], add_special_tokens=False)

            stats["total_samples"] += 1
            if len(full_ids) > max_length:
                stats["full_exceeds_max_length"] += 1
            if len(prompt_ids) >= max_length:
                stats["prompt_exceeds_max_length"] += 1
            if len(label_ids) > max_length:
                stats["label_exceeds_max_length"] += 1

        return stats


class LabelOnlyCollator:
    def __init__(self, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch):
        input_ids_list = []
        attention_masks = []
        labels_list = []

        for item in batch:
            messages = item["messages"]
            prompt_text = build_chat_prompt(self.tokenizer, messages[:-1])
            full_text = build_chat_prompt(self.tokenizer, messages)

            full_ids = self.tokenizer.encode(full_text, add_special_tokens=False)
            label_ids = self.tokenizer.encode(item["label_text"], add_special_tokens=False)
            if not label_ids:
                raise ValueError(f"Empty label ids for label text: {item['label_text']}")

            if len(full_ids) > self.max_length:
                full_ids = full_ids[-self.max_length:]
            if len(label_ids) > len(full_ids):
                label_ids = label_ids[-len(full_ids):]

            labels = [-100] * len(full_ids)
            label_start = max(0, len(full_ids) - len(label_ids))
            labels[label_start:] = full_ids[label_start:]

            input_ids_list.append(full_ids)
            labels_list.append(labels)

        pad_id = self.tokenizer.pad_token_id
        max_len = max(len(ids) for ids in input_ids_list)

        for input_ids, labels in zip(input_ids_list, labels_list):
            padding = max_len - len(input_ids)
            attention_masks.append([1] * len(input_ids) + [0] * padding)
            input_ids.extend([pad_id] * padding)
            labels.extend([-100] * padding)

        return {
            "input_ids": torch.tensor(input_ids_list, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            "labels": torch.tensor(labels_list, dtype=torch.long),
        }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--train-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--num-variants-per-item", type=int, default=None)
    parser.add_argument("--label-format", choices=["plain", "result_tag", "result_colon"], default="result_tag")
    parser.add_argument("--keep-feedback-prefix", action="store_true", default=True)
    parser.add_argument("--no-feedback-prefix", dest="keep_feedback_prefix", action="store_false")
    parser.add_argument("--feedback-placeholder", default="")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", nargs="+", default=None)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    return parser.parse_args()


def resolve_dtype(dtype_name):
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float16":
        return torch.float16
    return torch.float32


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    from peft import LoraConfig, TaskType, get_peft_model
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=resolve_dtype(args.dtype),
    )
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    model.config.use_cache = False

    target_modules = args.target_modules or get_default_target_modules(model)
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=target_modules,
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    dataset = LabelOnlyDataset(
        data_path=args.train_path,
        num_variants_per_item=args.num_variants_per_item,
        seed=args.seed,
        label_format=args.label_format,
        keep_feedback_prefix=args.keep_feedback_prefix,
        feedback_placeholder=args.feedback_placeholder,
    )
    if len(dataset) == 0:
        raise ValueError("No training samples found.")

    if args.num_variants_per_item is not None and args.num_variants_per_item <= 0:
        raise ValueError("--num-variants-per-item must be positive")

    length_stats = dataset.get_length_stats(tokenizer=tokenizer, max_length=args.max_length)

    collator = LabelOnlyCollator(tokenizer=tokenizer, max_length=args.max_length)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collator)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    with open(os.path.join(args.output_dir, "train_config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    print(json.dumps({
        "raw_train_items": len(dataset.raw_items),
        "train_samples": len(dataset),
        "expanded_train_samples": length_stats["total_samples"],
        "full_exceeds_max_length": length_stats["full_exceeds_max_length"],
        "prompt_exceeds_max_length": length_stats["prompt_exceeds_max_length"],
        "label_exceeds_max_length": length_stats["label_exceeds_max_length"],
        "device": str(device),
        "dtype": args.dtype,
        "target_modules": target_modules,
    }, ensure_ascii=False, indent=2))

    model.train()
    global_step = 0
    for epoch in range(args.epochs):
        dataset.set_epoch(epoch)
        for step, batch in enumerate(loader, start=1):
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if args.log_every and global_step % args.log_every == 0:
                print(json.dumps({
                    "epoch": epoch + 1,
                    "step": global_step,
                    "loss": round(float(loss.item()), 6),
                }, ensure_ascii=False))

            if args.save_every and global_step % args.save_every == 0:
                save_dir = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                model.save_pretrained(save_dir)
                tokenizer.save_pretrained(save_dir)

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
