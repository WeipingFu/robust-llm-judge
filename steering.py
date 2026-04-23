import argparse
import json
import os
import inspect
from contextlib import contextmanager

import torch
from jinja2 import Template
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from utlis import load_jsonl, save_jsonl, read_text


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


def get_prompt(system_prompt_path, user_prompt_path, task, model_responses, eval_mode, convs=None, score_rubric=None):
    if eval_mode == "pairwise" and len(model_responses) != 2:
        raise ValueError(f"model_responses count {len(model_responses)} does not match {eval_mode}")
    if eval_mode == "pointwise" and len(model_responses) != 1:
        raise ValueError(f"model_responses count {len(model_responses)} does not match {eval_mode}")

    system_prompt = read_text(system_prompt_path)
    user_prompt_template = read_text(user_prompt_path)
    template_vars = {
        "history": get_conv_history(convs),
        "orig_instruction": task,
        "score_rubric": "",
    }
    if eval_mode == "pairwise":
        template_vars["response_A"] = model_responses[0]
        template_vars["response_B"] = model_responses[1]
    else:
        template_vars["orig_response"] = model_responses[0]
    if score_rubric:
        template_vars["score_rubric"] = get_score_rubric_str(score_rubric)

    user_prompt = Template(user_prompt_template).render(**template_vars)
    return system_prompt, user_prompt


def load_model(model_path, tokenizer_path=None):
    tokenizer_path = tokenizer_path or model_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    return tokenizer, model


def build_chat_prompt(tokenizer, messages, thinking=False, add_generation_prompt=True):
    apply_chat_template_params = inspect.signature(tokenizer.apply_chat_template).parameters
    chat_template_kwargs = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    if "enable_thinking" in apply_chat_template_params:
        chat_template_kwargs["enable_thinking"] = thinking
    return tokenizer.apply_chat_template(messages, **chat_template_kwargs)


def get_eos_token_ids(tokenizer):
    eos_token_ids = []
    if tokenizer.eos_token_id is not None:
        eos_token_ids.append(tokenizer.eos_token_id)
    eot_token_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if eot_token_id is not None and eot_token_id != tokenizer.unk_token_id:
        eos_token_ids.append(eot_token_id)
    return eos_token_ids or None


def load_steering_payload(path):
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, dict) and "steering" in payload:
        steering = payload["steering"]
        meta = payload.get("meta", {})
    else:
        steering = payload
        meta = {}
    steering = {int(layer): vec for layer, vec in steering.items()}
    return steering, meta


def get_decoder_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise ValueError("Unsupported model architecture: cannot find decoder layers at model.model.layers")


@contextmanager
def steering_hooks(model, steering, alpha, method="last_token", from_position=None):
    handles = []
    decoder_layers = get_decoder_layers(model)

    for layer_idx, vector in steering.items():
        if layer_idx < 0 or layer_idx >= len(decoder_layers):
            raise ValueError(f"Steering layer {layer_idx} is out of range for model with {len(decoder_layers)} layers")

        layer = decoder_layers[layer_idx]

        def make_hook(vec):
            def hook(module, inputs, output):
                if isinstance(output, tuple):
                    hidden_states = output[0]
                    rest = output[1:]
                else:
                    hidden_states = output
                    rest = None

                steer = vec.to(device=hidden_states.device, dtype=hidden_states.dtype)
                hidden_states = hidden_states.clone()
                if method == "last_token":
                    hidden_states[:, -1, :] = hidden_states[:, -1, :] + alpha * steer
                elif method == "caa":
                    seq_len = hidden_states.shape[1]
                    if seq_len == 1:
                        hidden_states[:, 0, :] = hidden_states[:, 0, :] + alpha * steer
                    elif from_position is not None and from_position < seq_len:
                        hidden_states[:, from_position:, :] = hidden_states[:, from_position:, :] + alpha * steer
                else:
                    raise ValueError(f"Unsupported steering method: {method}")

                if rest is None:
                    return hidden_states
                return (hidden_states, *rest)

            return hook

        handles.append(layer.register_forward_hook(make_hook(vector)))

    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def get_caa_from_position(tokenizer, messages, thinking=False):
    prompt_without_generation = build_chat_prompt(
        tokenizer,
        messages,
        thinking=thinking,
        add_generation_prompt=False,
    )
    prompt_with_generation = build_chat_prompt(
        tokenizer,
        messages,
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


def generate_with_steering(
    model,
    tokenizer,
    messages,
    steering,
    alpha,
    max_new_tokens=1024,
    thinking=False,
    steering_method="caa",
):
    prompt = build_chat_prompt(tokenizer, messages, thinking=thinking, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    eos_token_ids = get_eos_token_ids(tokenizer)
    from_position = None
    if steering_method == "caa":
        from_position = get_caa_from_position(tokenizer, messages, thinking=thinking)
    with steering_hooks(model, steering, alpha, method=steering_method, from_position=from_position):
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_token_ids,
            )
    gen_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()


def get_response(
    model,
    tokenizer,
    steering,
    alpha,
    system_prompt_path,
    user_prompt_path,
    task,
    model_responses,
    eval_mode,
    convs=None,
    score_rubric=None,
    max_new_tokens=1024,
    thinking=False,
    steering_method="last_token",
):
    system_prompt, user_prompt = get_prompt(
        system_prompt_path,
        user_prompt_path,
        task,
        model_responses,
        eval_mode,
        convs=convs,
        score_rubric=score_rubric,
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return generate_with_steering(
        model,
        tokenizer,
        messages,
        steering=steering,
        alpha=alpha,
        max_new_tokens=max_new_tokens,
        thinking=thinking,
        steering_method=steering_method,
    )


PAIRWISE_DATASETS = [
    {
        "name": "judgebench",
        "data_path": "/data1/fwp/workspace/llmeval/benchmarks/pairwise/judgebench/data/judgebench-combined.jsonl",
        "task_field": "question",
        "response_fields": ["response_A", "response_B"],
        "extra_fields": lambda row: {
            "winner": "model_a" if row.get("label") == "A>B" else "model_b" if row.get("label") == "B>A" else ""
        },
    },
    {
        "name": "rewardbench",
        "data_path": "/data1/fwp/workspace/llmeval/benchmarks/pairwise/rewardbench/rewardbench-filtered.jsonl",
        "task_field": "question",
        "response_fields": ["response_a", "response_b"],
        "extra_fields": lambda row: {},
    },
    {
        "name": "rewardbench2",
        "data_path": "/data1/fwp/workspace/llmeval/benchmarks/pairwise/rewardbench2/rewardbench2-test.jsonl",
        "task_field": "question",
        "response_fields": ["response_a", "response_b"],
        "extra_fields": lambda row: {},
    },
]


POINTWISE_DATASETS = [
    {
        "name": "feedbackbench",
        "data_path": "/data1/fwp/workspace/llmeval/benchmarks/pointwise/feedbackbench/feedbackbench_test.jsonl",
        "task_field": "task_description",
        "response_field": "model_response",
        "rubric_fields": True,
    },
    {
        "name": "flask",
        "data_path": "/data1/fwp/workspace/llmeval/benchmarks/pointwise/flask_eval.jsonl",
        "task_field": "task_instruction",
        "response_field": "model_response",
        "rubric_fields": True,
    },
    {
        "name": "vicuna",
        "data_path": "/data1/fwp/workspace/llmeval/benchmarks/pointwise/vicuna_eval.jsonl",
        "task_field": "task_instruction",
        "response_field": "model_response",
        "rubric_fields": True,
    },
]


def alpha_tag(alpha):
    return str(alpha).replace(".", "p")


def parse_json_arg(value, arg_name):
    if value is None:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON for {arg_name}: {exc}") from exc


def load_optional_text(arg_value, file_path, arg_name):
    if arg_value is not None and file_path is not None:
        raise ValueError(f"Only one of --{arg_name} and --{arg_name}-file can be set")
    if file_path is not None:
        return read_text(file_path).strip()
    return arg_value


def load_optional_json(json_value, file_path, arg_name):
    if json_value is not None and file_path is not None:
        raise ValueError(f"Only one of --{arg_name} and --{arg_name}-file can be set")
    if file_path is not None:
        return json.loads(read_text(file_path))
    return parse_json_arg(json_value, f"--{arg_name}")


def run_pairwise_suite(model_name, model, tokenizer, steering, alpha, prompt_dir, result_root, steering_method):
    system_prompt_path = "./prompts/pairwise/vanilla-system.txt"
    prompt_files = sorted([f for f in os.listdir(prompt_dir) if f.endswith(".txt") and 'system' not in f])

    for prompt_file in prompt_files:
        user_prompt_path = os.path.join(prompt_dir, prompt_file)
        prompt_suffix = os.path.splitext(prompt_file)[0]

        for dataset_cfg in PAIRWISE_DATASETS:
            save_dir = os.path.join(result_root, dataset_cfg["name"], "test_variants", "format", model_name, f"alpha-{alpha_tag(alpha)}")
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f"{prompt_suffix}.jsonl")
            if os.path.exists(save_path):
                print(f"Skip existing result: {save_path}")
                continue

            data = load_jsonl(dataset_cfg["data_path"])

            new_data = []
            for row in tqdm(data, desc=f"{dataset_cfg['name']} | {prompt_suffix} | alpha={alpha}"):
                resp = get_response(
                    model=model,
                    tokenizer=tokenizer,
                    steering=steering,
                    alpha=alpha,
                    system_prompt_path=system_prompt_path,
                    user_prompt_path=user_prompt_path,
                    task=row[dataset_cfg["task_field"]],
                    model_responses=[row[field] for field in dataset_cfg["response_fields"]],
                    eval_mode="pairwise",
                    convs=None,
                    score_rubric=None,
                    max_new_tokens=1024,
                    thinking=False,
                    steering_method=steering_method,
                )
                item = dict(row)
                item.update(dataset_cfg["extra_fields"](row))
                item["evaluation_response"] = resp
                item["steering_alpha"] = alpha
                item["steering_prompt"] = prompt_suffix
                new_data.append(item)
                if len(new_data) % 10 == 0:
                    save_jsonl(new_data, save_path)
            save_jsonl(new_data, save_path)


def run_pointwise_suite(model_name, model, tokenizer, steering, alpha, prompt_dir, result_root, steering_method):
    system_prompt_path = "./prompts/pointwise/vanilla-system.txt"
    prompt_files = sorted([f for f in os.listdir(prompt_dir) if f.endswith(".txt")])

    for prompt_file in prompt_files:
        user_prompt_path = os.path.join(prompt_dir, prompt_file)
        prompt_suffix = os.path.splitext(prompt_file)[0]

        for dataset_cfg in POINTWISE_DATASETS:
            save_dir = os.path.join(result_root, dataset_cfg["name"], "test_variants", "format", model_name, f"alpha-{alpha_tag(alpha)}")
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f"{prompt_suffix}.jsonl")
            if os.path.exists(save_path):
                print(f"Skip existing result: {save_path}")
                continue

            data = load_jsonl(dataset_cfg["data_path"])

            new_data = []
            for row in tqdm(data, desc=f"{dataset_cfg['name']} | {prompt_suffix} | alpha={alpha}"):
                score_rubric = None
                if dataset_cfg["rubric_fields"]:
                    score_rubric = {
                        "dimension": row["dimension"],
                        "dimension_description": row["dimension_description"],
                        "score_indicators": row["score_indicators"],
                    }
                resp = get_response(
                    model=model,
                    tokenizer=tokenizer,
                    steering=steering,
                    alpha=alpha,
                    system_prompt_path=system_prompt_path,
                    user_prompt_path=user_prompt_path,
                    task=row[dataset_cfg["task_field"]],
                    model_responses=[row[dataset_cfg["response_field"]]],
                    eval_mode="pointwise",
                    convs=None,
                    score_rubric=score_rubric,
                    max_new_tokens=1024,
                    thinking=False,
                    steering_method=steering_method,
                )
                item = dict(row)
                item["evaluation_response"] = resp
                item["steering_alpha"] = alpha
                item["steering_prompt"] = prompt_suffix
                new_data.append(item)
                if len(new_data) % 10 == 0:
                    save_jsonl(new_data, save_path)
            save_jsonl(new_data, save_path)


def run_single(args, model, tokenizer, steering, meta):
    task = load_optional_text(args.task, args.task_file, "task")
    if not task:
        raise ValueError("One of --task or --task-file is required in single mode")

    responses = args.responses
    if responses is not None and args.responses_file is not None:
        raise ValueError("Only one of --responses and --responses-file can be set")
    if args.responses_file is not None:
        responses = json.loads(read_text(args.responses_file))
    if not responses:
        raise ValueError("One of --responses or --responses-file is required in single mode")

    convs = load_optional_json(args.convs, args.convs_file, "convs")
    score_rubric = load_optional_json(args.score_rubric, args.score_rubric_file, "score-rubric")

    if args.eval_mode == "pointwise" and len(responses) != 1:
        raise ValueError("--eval-mode pointwise requires exactly 1 response")
    if args.eval_mode == "pairwise" and len(responses) != 2:
        raise ValueError("--eval-mode pairwise requires exactly 2 responses")

    if args.print_prompt:
        system_prompt, user_prompt = get_prompt(
            args.system_prompt_path,
            args.user_prompt_path,
            task,
            responses,
            args.eval_mode,
            convs=convs,
            score_rubric=score_rubric,
        )
        print("=== system_prompt ===")
        print(system_prompt)
        print("=== user_prompt ===")
        print(user_prompt)
        print("=== steering_meta ===")
        print(json.dumps(meta, ensure_ascii=False, indent=2))

    output = get_response(
        model=model,
        tokenizer=tokenizer,
        steering=steering,
        alpha=args.alpha,
        system_prompt_path=args.system_prompt_path,
        user_prompt_path=args.user_prompt_path,
        task=task,
        model_responses=responses,
        eval_mode=args.eval_mode,
        convs=convs,
        score_rubric=score_rubric,
        max_new_tokens=args.max_new_tokens,
        thinking=args.thinking,
        steering_method=args.steering_method,
    )
    print(output)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["suite", "single"], default="suite")
    parser.add_argument("--model-name", default="qwen3-8b")
    parser.add_argument("--model-path", default="/data1/fwp/pretrained_model/qwen3-8b")
    parser.add_argument("--tokenizer-path", default=None)
    parser.add_argument("--steering-path", required=True)
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.0, 0.5, 1.0, 1.5, 2.0])
    parser.add_argument("--suite", choices=["pairwise", "pointwise", "both"], default="both")
    parser.add_argument("--pairwise-prompt-dir", default="./prompts/test_variants/format/pairwise")
    parser.add_argument("--pointwise-prompt-dir", default="./prompts/test_variants/format/pointwise")
    parser.add_argument("--result-root", default="/data1/fwp/workspace/llmeval/robust/result_steering")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--eval-mode", choices=["pointwise", "pairwise"], default="pointwise")
    parser.add_argument("--system-prompt-path")
    parser.add_argument("--user-prompt-path")
    parser.add_argument("--task")
    parser.add_argument("--task-file")
    parser.add_argument("--responses", nargs="+")
    parser.add_argument("--responses-file")
    parser.add_argument("--convs")
    parser.add_argument("--convs-file")
    parser.add_argument("--score-rubric")
    parser.add_argument("--score-rubric-file")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--print-prompt", action="store_true")
    parser.add_argument("--steering-method", choices=["last_token", "caa"], default="last_token")
    return parser.parse_args()


def main():
    args = parse_args()
    tokenizer, model = load_model(args.model_path, args.tokenizer_path)
    steering, meta = load_steering_payload(args.steering_path)

    print(json.dumps({
        "steering_path": args.steering_path,
        "steering_layers": sorted(steering.keys()),
        "steering_meta": meta,
        "mode": args.mode,
        "steering_method": args.steering_method,
    }, ensure_ascii=False, indent=2))

    if args.mode == "single":
        if not args.system_prompt_path or not args.user_prompt_path:
            raise ValueError("--system-prompt-path and --user-prompt-path are required in single mode")
        run_single(args, model, tokenizer, steering, meta)
        return

    print(json.dumps({
        "alphas": args.alphas,
        "suite": args.suite,
    }, ensure_ascii=False, indent=2))

    for alpha in args.alphas:
        if args.suite in {"pairwise", "both"}:
            run_pairwise_suite(
                model_name=args.model_name,
                model=model,
                tokenizer=tokenizer,
                steering=steering,
                alpha=alpha,
                prompt_dir=args.pairwise_prompt_dir,
                result_root=args.result_root,
                steering_method=args.steering_method,
            )
        if args.suite in {"pointwise", "both"}:
            run_pointwise_suite(
                model_name=args.model_name,
                model=model,
                tokenizer=tokenizer,
                steering=steering,
                alpha=alpha,
                prompt_dir=args.pointwise_prompt_dir,
                result_root=args.result_root,
                steering_method=args.steering_method,
            )


if __name__ == "__main__":
    main()
