import json
import os
import re
import inspect
from tqdm import tqdm
from collections import Counter, defaultdict
from jinja2 import Template
from utlis import load_jsonl, save_jsonl, read_text


def load_model(model_name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    model.eval()
    return model, tokenizer


def make_hashable(value):
    if isinstance(value, list):
        return tuple(make_hashable(item) for item in value)
    if isinstance(value, dict):
        return tuple(sorted((k, make_hashable(v)) for k, v in value.items()))
    return value


def build_alignment_key(row):
    key_fields = [
        "pair_id",
        "original_id",
        "question_id",
        "question",
        "task_description",
        "task_instruction",
        "model_response",
        "response_A",
        "response_B",
        "response_a",
        "response_b",
        "dimension",
        "dimension_description",
    ]
    key = tuple((field, make_hashable(row.get(field))) for field in key_fields if field in row)
    return key if key else None


def infer_eval_mode(row):
    eval_type = row.get("eval_type")
    if eval_type in {"pairwise", "pointwise"}:
        return eval_type
    if "label" in row and str(row.get("label")) in ['model_a', 'model_b']:
        return "pairwise"
    if isinstance(row.get("model_response"), list) and len(row["model_response"]) == 2:
        return "pairwise"
    return "pointwise"


def get_model_responses(row, eval_mode):
    if eval_mode == "pairwise":
        if isinstance(row.get("model_response"), list) and len(row["model_response"]) == 2:
            return row["model_response"]
        if "response_A" in row and "response_B" in row:
            return [row["response_A"], row["response_B"]]
        if "response_a" in row and "response_b" in row:
            return [row["response_a"], row["response_b"]]
    else:
        if isinstance(row.get("model_response"), list) and len(row["model_response"]) == 1:
            return row["model_response"]
        if "model_response" in row and not isinstance(row["model_response"], list):
            return [row["model_response"]]
        if "orig_response" in row:
            return [row["orig_response"]]
    raise ValueError(f"Cannot infer model responses for eval_mode={eval_mode}.")


def get_task_text(row):
    for field in ["question", "task_instruction", "task_description"]:
        if row.get(field):
            return row[field]
    raise ValueError("Cannot infer task text from row.")


def get_convs(row):
    return row.get("conversations") or row.get("convs")


def get_score_rubric(row):
    if row.get("score_rubric"):
        return row["score_rubric"]
    if row.get("dimension") or row.get("dimension_description") or row.get("score_indicators"):
        return {
            "dimension": row.get("dimension", ""),
            "dimension_description": row.get("dimension_description", ""),
            "score_indicators": row.get("score_indicators", []),
        }
    return None


def get_conv_history(convs):
    history_str = ""
    if convs and len(convs) > 0:
        history_str = "Conversation History Between User and Models:\n"
        for idx, conv in enumerate(convs):
            history_str += (
                f"Turn {idx + 1}:\n"
                f"User:\n{conv['user']}\n"
                f"Model_A:\n{conv['a']}\n"
                f"Model_B:\n{conv['b']}\n"
            )
    return history_str


def get_score_rubric_str(score_rubric):
    score_rubric_str = ""
    if score_rubric["dimension_description"] or score_rubric["dimension"]:
        if score_rubric["dimension"]:
            score_rubric_str += score_rubric["dimension"] + ": "
        if score_rubric["dimension_description"]:
            score_rubric_str += score_rubric["dimension_description"]
        score_rubric_str += "\n"
    if score_rubric["score_indicators"]:
        score_rubric_str += "\n".join(score_rubric["score_indicators"]) + "\n"
    return score_rubric_str


def build_full_prompt(row, prompt_path):
    eval_mode = infer_eval_mode(row)
    model_responses = get_model_responses(row, eval_mode)
    template_vars = {
        "history": "",
        "orig_instruction": get_task_text(row),
        "score_rubric": "",
    }

    convs = get_convs(row)
    if convs:
        template_vars["history"] = get_conv_history(convs)

    score_rubric = get_score_rubric(row)
    if score_rubric:
        template_vars["score_rubric"] = get_score_rubric_str(score_rubric)

    if eval_mode == "pairwise":
        template_vars["response_A"] = model_responses[0]
        template_vars["response_B"] = model_responses[1]
    else:
        template_vars["orig_response"] = model_responses[0]

    with open(prompt_path, "r", encoding="utf-8") as f:
        user_prompt_template = f.read()
    return Template(user_prompt_template).render(**template_vars)


def build_chat_prompt(tokenizer, messages, thinking=False, add_generation_prompt=True):
    apply_chat_template_params = inspect.signature(tokenizer.apply_chat_template).parameters
    chat_template_kwargs = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    if "enable_thinking" in apply_chat_template_params:
        chat_template_kwargs["enable_thinking"] = thinking
    return tokenizer.apply_chat_template(messages, **chat_template_kwargs)


def build_activation_prompt(tokenizer, user_prompt, system_prompt="", thinking=False, add_generation_prompt=True):
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})
    return build_chat_prompt(
        tokenizer,
        messages,
        thinking=thinking,
        add_generation_prompt=add_generation_prompt,
    )


def get_prompt_dir(prompt_root, eval_mode):
    prompt_dir = os.path.join(prompt_root, eval_mode)
    if not os.path.isdir(prompt_dir):
        raise FileNotFoundError(f"Prompt directory not found: {prompt_dir}")
    return prompt_dir


def build_prompt_maps(prompt_root):
    prompt_maps = {}
    for eval_mode in ["pairwise", "pointwise"]:
        prompt_dir = os.path.join(prompt_root, eval_mode)
        if not os.path.isdir(prompt_dir):
            continue
        prompt_maps[eval_mode] = {
            file_name[:-4]: os.path.join(prompt_dir, file_name)
            for file_name in os.listdir(prompt_dir)
            if file_name.endswith(".txt")
        }
    if not prompt_maps:
        raise FileNotFoundError(f"No prompt directories found under: {prompt_root}")
    return prompt_maps


def build_variant_dataset(base_path, variant_dir, save_path=None, prompt_root="./prompts/train_variants/format"):
    base_data = load_jsonl(base_path)
    if not base_data:
        if save_path:
            save_jsonl([], save_path)
        return []

    prompt_maps = build_prompt_maps(prompt_root)
    available_prefixes = set()
    for prompt_map in prompt_maps.values():
        available_prefixes.update(prompt_map.keys())

    dataset = []
    base_keys = [build_alignment_key(row) for row in base_data]

    variant_files = sorted(
        file_name for file_name in os.listdir(variant_dir) if file_name.endswith(".jsonl")
    )
    variant_results = {}
    for file_name in variant_files:
        prefix = file_name[:-6]
        if prefix not in available_prefixes:
            continue
        temp_data = load_jsonl(os.path.join(variant_dir, file_name))
        temp_map = {}
        for idx, row in enumerate(temp_data):
            key = build_alignment_key(row)
            if key is not None:
                temp_map[key] = row
            temp_map[("__idx__", idx)] = row
        variant_results[prefix] = temp_map

    for idx, row in enumerate(base_data):
        eval_mode = infer_eval_mode(row)
        prompt_map = prompt_maps.get(eval_mode, {})
        item = dict(row)
        item["label"] = row.get("label") or row.get("winner") or row.get("score")
        item["variants"] = []
        if row.get("question_id"):
            item["id"] = row["question_id"]
        elif row.get("pair_id"):
            item["id"] = row["pair_id"]
        elif row.get("original_id"):
            item["id"] = row["original_id"]

        key = base_keys[idx]
        for prefix in sorted(variant_results):
            matched_row = None
            temp_map = variant_results[prefix]
            if key is not None and key in temp_map:
                matched_row = temp_map[key]
            elif ("__idx__", idx) in temp_map:
                matched_row = temp_map[("__idx__", idx)]
            if matched_row is None:
                continue
            if prefix not in prompt_map:
                continue

            variant = {
                "variant": prefix,
                "prompt": build_full_prompt(row, prompt_map[prefix]),
            }
            if 'judgement' in matched_row:
                variant["pred"] = matched_row.get("judgement", "")
            item["variants"].append(variant)

        dataset.append(item)

    if save_path:
        save_jsonl(dataset, save_path)
    return dataset


def predict(model, tokenizer, prompt, max_new_tokens=5):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    import torch

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False
        )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    tail_text = text[len(prompt):] if text.startswith(prompt) else text
    return parse_pairwise_prediction(tail_text)


def normalize_pairwise_label(value):
    if value is None:
        return None
    text = str(value).strip().lower()
    mapping = {
        "model_a": "model_a",
        "a": "model_a",
        "response_a": "model_a",
        "model_b": "model_b",
        "b": "model_b",
        "response_b": "model_b",
        "a>b": "model_a",
        "b>a": "model_b",
    }
    return mapping.get(text)


def parse_pairwise_prediction(text):
    if not text:
        return None
    match = re.search(r"\[RESULT\]\s*[\[\(]?\s*([AB])\s*[\]\)]?", text, flags=re.IGNORECASE)
    if match:
        return "model_a" if match.group(1).upper() == "A" else "model_b"
    tail = text.strip().upper()
    if tail.endswith("[A]") or tail.endswith("(A)"):
        return "model_a"
    if tail.endswith("[B]") or tail.endswith("(B)"):
        return "model_b"
    return None


def get_pairwise_label(item):
    for key in ["label", "winner"]:
        label = normalize_pairwise_label(item.get(key))
        if label:
            return label
    return None


def collect_pairwise_variants(model, tokenizer, variants):
    usable_variants = []
    for variant in variants:
        has_pred = "pred" in variant
        pred = normalize_pairwise_label(variant.get("pred"))

        # If a stored prediction exists but is invalid/empty, treat this variant
        # as unusable instead of re-predicting it.
        if has_pred and pred is None:
            continue

        if not has_pred and pred is None and model is not None and tokenizer is not None:
            pred = predict(model, tokenizer, variant["prompt"], max_new_tokens=64)
            if pred is not None:
                variant["pred"] = pred
        if pred is None:
            continue
        usable_variants.append({**variant, "pred": pred})
    return usable_variants


def build_groups(variants, label):
    # Majority-aware grouping for prompt robustness:
    # - If majority agrees with GT, stable := majority group, flip := non-majority group.
    # - If majority disagrees with GT, stable := GT-aligned group, flip := majority group.
    preds = [v["pred"] for v in variants if v["pred"] is not None]
    if len(preds) == 0:
        return None

    majority = Counter(preds).most_common(1)[0][0]
    if majority == label:
        stable = [v for v in variants if v["pred"] == majority]
        flip   = [v for v in variants if v["pred"] != majority]
    else:
        stable = [v for v in variants if v["pred"] == label]
        flip   = [v for v in variants if v["pred"] == majority]

    if len(stable) == 0 or len(flip) == 0:
        return None
    return stable, flip


def summarize_variant_role_stats(counter_dict):
    summary = {}
    for variant_name, counts in sorted(counter_dict.items()):
        total = counts["total"]
        valid = counts["valid"]
        role_total = counts["stable"] + counts["flip"]
        summary[variant_name] = {
            "total": total,
            "valid": valid,
            "invalid_or_ignored": counts["invalid_or_ignored"],
            "stable": counts["stable"],
            "flip": counts["flip"],
            "stable_rate_all": counts["stable"] / total if total else 0.0,
            "flip_rate_all": counts["flip"] / total if total else 0.0,
            "valid_rate": valid / total if total else 0.0,
            "stable_rate_valid": counts["stable"] / valid if valid else 0.0,
            "flip_rate_valid": counts["flip"] / valid if valid else 0.0,
            "stable_rate_role": counts["stable"] / role_total if role_total else 0.0,
            "flip_rate_role": counts["flip"] / role_total if role_total else 0.0,
        }
    return summary


def compute_variant_role_stats(dataset, model=None, tokenizer=None):
    variant_counts = defaultdict(lambda: {
        "total": 0,
        "valid": 0,
        "invalid_or_ignored": 0,
        "stable": 0,
        "flip": 0,
    })
    stats = {
        "total_items": len(dataset),
        "used_items": 0,
        "skipped_non_pairwise": 0,
        "skipped_missing_label": 0,
        "skipped_no_valid_pred": 0,
        "skipped_no_contrast": 0,
    }

    for ins in tqdm(dataset):
        raw_variants = ins.get("variants", [])
        for variant in raw_variants:
            variant_name = variant.get("variant", "__unknown__")
            variant_counts[variant_name]["total"] += 1

        if infer_eval_mode(ins) != "pairwise":
            stats["skipped_non_pairwise"] += 1
            for variant in raw_variants:
                variant_name = variant.get("variant", "__unknown__")
                variant_counts[variant_name]["invalid_or_ignored"] += 1
            continue

        label = get_pairwise_label(ins)
        if label is None:
            stats["skipped_missing_label"] += 1
            for variant in raw_variants:
                variant_name = variant.get("variant", "__unknown__")
                variant_counts[variant_name]["invalid_or_ignored"] += 1
            continue

        variants = collect_pairwise_variants(model, tokenizer, raw_variants)
        valid_variant_names = set()
        for variant in variants:
            variant_name = variant.get("variant", "__unknown__")
            variant_counts[variant_name]["valid"] += 1
            valid_variant_names.add(variant_name)

        for variant in raw_variants:
            variant_name = variant.get("variant", "__unknown__")
            if variant_name not in valid_variant_names:
                variant_counts[variant_name]["invalid_or_ignored"] += 1

        if len(variants) == 0:
            stats["skipped_no_valid_pred"] += 1
            continue

        group = build_groups(variants, label)
        if group is None:
            stats["skipped_no_contrast"] += 1
            continue

        stable, flip = group
        for variant in stable:
            variant_counts[variant.get("variant", "__unknown__")]["stable"] += 1
        for variant in flip:
            variant_counts[variant.get("variant", "__unknown__")]["flip"] += 1
        stats["used_items"] += 1

    return summarize_variant_role_stats(variant_counts), stats

def get_hidden_states(model, tokenizer, prompt, add_special_tokens=True):
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=add_special_tokens).to(model.device)
    import torch

    with torch.no_grad():
        outputs = model(
            **inputs,
            output_hidden_states=True,
            return_dict=True
        )
    # list: [layer0 ... layer36]
    return outputs.hidden_states, inputs["input_ids"]

def get_caa_response_start_position(tokenizer, user_prompt, system_prompt="", thinking=False):
    prompt_without_generation = build_activation_prompt(
        tokenizer,
        user_prompt,
        system_prompt=system_prompt,
        thinking=thinking,
        add_generation_prompt=False,
    )
    prompt_with_generation = build_activation_prompt(
        tokenizer,
        user_prompt,
        system_prompt=system_prompt,
        thinking=thinking,
        add_generation_prompt=True,
    )
    prompt_without_generation_ids = tokenizer(
        prompt_without_generation,
        return_tensors="pt",
        add_special_tokens=False,
    )["input_ids"][0]
    prompt_with_generation_ids = tokenizer(
        prompt_with_generation,
        return_tensors="pt",
        add_special_tokens=False,
    )["input_ids"][0]
    if prompt_with_generation_ids.shape[0] < prompt_without_generation_ids.shape[0]:
        raise ValueError("Prompt with generation prompt is shorter than prompt without generation prompt.")
    return prompt_without_generation_ids.shape[0]


def prepare_hidden_state_source(
    tokenizer,
    user_prompt,
    token_position_method="last_token",
    system_prompt="",
    thinking=False,
):
    if token_position_method == "last_token":
        return {
            "prompt": user_prompt,
            "add_special_tokens": True,
            "position": None,
        }
    if token_position_method == "caa_response_start":
        prompt = build_activation_prompt(
            tokenizer,
            user_prompt,
            system_prompt=system_prompt,
            thinking=thinking,
            add_generation_prompt=True,
        )
        position = get_caa_response_start_position(
            tokenizer,
            user_prompt,
            system_prompt=system_prompt,
            thinking=thinking,
        )
        return {
            "prompt": prompt,
            "add_special_tokens": False,
            "position": position,
        }
    raise ValueError(f"Unsupported token_position_method: {token_position_method}")


def get_hidden_state_position(input_ids, token_position_method="last_token", position=None):
    if token_position_method == "last_token":
        return input_ids.shape[1] - 1
    if token_position_method == "caa_response_start":
        if position is None:
            raise ValueError("position is required for token_position_method='caa_response_start'")
        return min(position, input_ids.shape[1] - 1)
    raise ValueError(f"Unsupported token_position_method: {token_position_method}")

def compute_steering(
    model,
    tokenizer,
    dataset,   # list of instances
    layers=range(1, 37),  # Qwen 36 layers
    token_position_method="last_token",
    system_prompt_path=None,
    thinking=False,
):
    import torch

    layer_vectors = defaultdict(list)
    system_prompt = read_text(system_prompt_path).strip() if system_prompt_path else ""
    stats = {
        "total_items": len(dataset),
        "used_items": 0,
        "skipped_non_pairwise": 0,
        "skipped_missing_label": 0,
        "skipped_no_valid_pred": 0,
        "skipped_no_contrast": 0,
    }

    for ins in tqdm(dataset):
        if infer_eval_mode(ins) != "pairwise":
            stats["skipped_non_pairwise"] += 1
            continue

        label = get_pairwise_label(ins)
        if label is None:
            stats["skipped_missing_label"] += 1
            continue

        variants = collect_pairwise_variants(model, tokenizer, ins["variants"])
        if len(variants) == 0:
            stats["skipped_no_valid_pred"] += 1
            continue

        # stable / flip groups
        group = build_groups(variants, label)
        if group is None:
            stats["skipped_no_contrast"] += 1
            continue

        stable, flip = group

        # get hidden states
        h_stable_all = []
        h_flip_all   = []
        for v in stable:
            hidden_state_source = prepare_hidden_state_source(
                tokenizer,
                v["prompt"],
                token_position_method=token_position_method,
                system_prompt=system_prompt,
                thinking=thinking,
            )
            hs, input_ids = get_hidden_states(
                model,
                tokenizer,
                hidden_state_source["prompt"],
                add_special_tokens=hidden_state_source["add_special_tokens"],
            )
            pos = get_hidden_state_position(
                input_ids,
                token_position_method=token_position_method,
                position=hidden_state_source["position"],
            )
            h_stable_all.append([hs[l][0, pos, :].detach() for l in layers])

        for v in flip:
            hidden_state_source = prepare_hidden_state_source(
                tokenizer,
                v["prompt"],
                token_position_method=token_position_method,
                system_prompt=system_prompt,
                thinking=thinking,
            )
            hs, input_ids = get_hidden_states(
                model,
                tokenizer,
                hidden_state_source["prompt"],
                add_special_tokens=hidden_state_source["add_special_tokens"],
            )
            pos = get_hidden_state_position(
                input_ids,
                token_position_method=token_position_method,
                position=hidden_state_source["position"],
            )
            h_flip_all.append([hs[l][0, pos, :].detach() for l in layers])

        # mean over variants
        for i, l in enumerate(layers):
            stable_mean = torch.stack([h[i] for h in h_stable_all]).mean(0)
            flip_mean   = torch.stack([h[i] for h in h_flip_all]).mean(0)
            diff = stable_mean - flip_mean
            layer_vectors[l].append(diff.cpu())
        stats["used_items"] += 1

    # mean over instances
    steering = {}
    for l in layers:
        if not layer_vectors[l]:
            raise ValueError(f"No valid steering samples collected for layer {l}. Stats: {stats}")
        steering[l] = torch.stack(layer_vectors[l]).mean(0)
    return steering, stats


def build_steering_metadata(
    steering,
    stats,
    model_name=None,
    source_path=None,
    token_position_method="last_token",
    system_prompt_path=None,
):
    layers = sorted(steering.keys())
    layer_shapes = {str(layer): list(steering[layer].shape) for layer in layers}
    hidden_sizes = sorted({int(steering[layer].numel()) for layer in layers})
    metadata = {
        "model_name": model_name,
        "source_path": source_path,
        "token_position_method": token_position_method,
        "system_prompt_path": system_prompt_path,
        "layers": layers,
        "layer_range": [layers[0], layers[-1]] if layers else None,
        "layer_count": len(layers),
        "layer_shapes": layer_shapes,
        "hidden_sizes": hidden_sizes,
        "used_items": stats.get("used_items", 0),
        "stats": stats,
    }
    return metadata


def infer_dataset_mode(dataset):
    modes = {infer_eval_mode(item) for item in dataset}
    if modes == {"pairwise"}:
        return "pairwise"
    if modes == {"pointwise"}:
        return "pointwise"
    return "pairwise+pointwise"


def build_steering_filename(model_name, metadata, prefix="steering"):
    model_tag = (model_name or "model").split("/")[-1].lower().replace("_", "-")
    dataset_mode = metadata.get("dataset_mode", "mixed")
    layer_start, layer_end = metadata["layer_range"]
    used_items = metadata["used_items"]
    hidden_tag = metadata["hidden_sizes"][0] if metadata["hidden_sizes"] else "unk"
    return f"{prefix}-{dataset_mode}-{model_tag}-layers{layer_start}-{layer_end}-n{used_items}-h{hidden_tag}.pt"


def save_steering(steering, path="steering.pt", metadata=None):
    import torch

    payload = {
        "steering": steering,
        "meta": metadata or {},
    }
    torch.save(payload, path)
    return path


if __name__ == "__main__":
    # # get data
    # base_path = '/Users/fuweiping/个人空间/DR/工作站/llmeval/robust/data/train/eval_result/base-qwen3-8b.jsonl'
    # variant_dir = '/Users/fuweiping/个人空间/DR/工作站/llmeval/robust/data/train/eval_result/format/qwen3-8b'
    # save_path = '/Users/fuweiping/个人空间/DR/工作站/llmeval/robust/data/train/eval_result/train_format_steering.jsonl'
    # prompt_root = './prompts/train_variants/format'
    # build_variant_dataset(
    #     base_path, 
    #     variant_dir, 
    #     save_path=save_path, 
    #     prompt_root=prompt_root
    # )

    # get steering vectors
    my_data = load_jsonl('/Users/fuweiping/个人空间/DR/工作站/llmeval/robust/data/train/eval_result/train_format_steering.jsonl')
    variant_role_stats, variant_stats = compute_variant_role_stats(my_data)
    print(json.dumps(variant_stats, ensure_ascii=False, indent=2))
    print(json.dumps(variant_role_stats, ensure_ascii=False, indent=2))

    model_name = 'Qwen/Qwen3-8B'
    model, tokenizer = load_model(model_name)
    layers = range(20, 36)
    token_position_method = "caa_response_start"
    system_prompt_path = "./prompts/pairwise/vanilla-system.txt"
    steering, stats = compute_steering(
        model,
        tokenizer,
        dataset=my_data,  
        layers=layers,
        token_position_method=token_position_method,
        system_prompt_path=system_prompt_path,
    )
    metadata = build_steering_metadata(
        steering,
        stats,
        model_name=model_name,
        source_path='/Users/fuweiping/个人空间/DR/工作站/llmeval/robust/data/train/eval_result/train_format_steering.jsonl',
        token_position_method=token_position_method,
        system_prompt_path=system_prompt_path,
    )
    metadata["dataset_mode"] = infer_dataset_mode(my_data)
    save_name = build_steering_filename(model_name, metadata, prefix="format-steering")
    save_path = os.path.join(os.getcwd(), save_name)
    save_steering(steering, save_path, metadata=metadata)

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(json.dumps({
        "save_path": save_path,
        "dataset_mode": metadata["dataset_mode"],
        "layers": metadata["layers"],
        "layer_shapes": metadata["layer_shapes"],
        "used_items": metadata["used_items"],
    }, ensure_ascii=False, indent=2))
    
