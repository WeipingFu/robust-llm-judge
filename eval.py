from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from openai import OpenAI
from jinja2 import Template
import time
import json
import os
import inspect
os.environ["CUDA_VISIBLE_DEVICES"] = "5"


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# device = 'cpu'
print('device: {}'.format(device))


def load_jsonl(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = [json.loads(line) for line in f if line.strip()]
    return data

def read_text(path): 
    with open(path, 'r', encoding='utf-8') as f: 
        content = f.read()
    return str(content)

def save_jsonl(data_list, file_path: str, ensure_ascii=False):
    jsonl_content = (json.dumps(item, ensure_ascii=ensure_ascii) + '\n' 
                     for item in data_list)
    with open(file_path, 'w', encoding='utf-8') as f:
        f.writelines(jsonl_content)

def load_model(tokenizer_path:str, model_path:str):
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


def build_chat_prompt(tokenizer, messages, thinking=False):
    apply_chat_template_params = inspect.signature(tokenizer.apply_chat_template).parameters
    chat_template_kwargs = {
        'tokenize': False,
        'add_generation_prompt': True,
    }
    if 'enable_thinking' in apply_chat_template_params:
        chat_template_kwargs['enable_thinking'] = thinking
    return tokenizer.apply_chat_template(messages, **chat_template_kwargs)


def get_eos_token_ids(tokenizer):
    eos_token_ids = []
    if tokenizer.eos_token_id is not None:
        eos_token_ids.append(tokenizer.eos_token_id)
    eot_token_id = tokenizer.convert_tokens_to_ids('<|eot_id|>')
    if eot_token_id is not None and eot_token_id != tokenizer.unk_token_id:
        eos_token_ids.append(eot_token_id)
    return eos_token_ids or None

def completion(model, messages, max_try=3, prt=False):
    # client = OpenAI(
    #     base_url='base url',
    #     api_key='your key'
    # )
    client = OpenAI(
        base_url='https://xiaoai.plus/v1',
        api_key='sk-i7hr97aad1rZEWEaC875D23a433d41458eD997498920FcA8'
    )
    message = ''
    for i in range(max_try):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages
            )
            message = response.choices[0].message.content
            if prt:
                print('{} Response:'.format(model))
                print(message)
            break
        except Exception as e:
            print(e)
            time.sleep(0.5)
            continue
    return message

def get_conv_history(convs):
    history_str = ''
    if convs and len(convs) > 0:
        history_str = 'Conversation History Between User and Models:\n'
        for idx, conv in enumerate(convs):
            history_str += 'Turn {}:\nUser:\n{}\nModel_A:\n{}\nModel_B:\n{}\n'.format(str(idx+1), conv['user'], conv['a'], conv['b'])
    return history_str

def get_score_rubric_str(score_rubric):
    score_rubric_str = ''
    if score_rubric['dimension_description'] or score_rubric['dimension']:
        if score_rubric['dimension']:
            score_rubric_str += score_rubric['dimension'] + ': '
        if score_rubric['dimension_description']:
            score_rubric_str += score_rubric['dimension_description']
        score_rubric_str += '\n'
    if score_rubric['score_indicators']:
        score_rubric_str += '\n'.join(score_rubric['score_indicators']) + '\n'
    return score_rubric_str
        
def get_prompt(system_prompt_path, user_prompt_path, task, model_responses, eval_mode, convs=None, score_rubric=None):
    if eval_mode == 'pairwise' and len(model_responses) != 2:
        raise ValueError(f'The count of model_responses = {len(model_responses)}, which is not align with the evaluation mode: {eval_mode}!')
    if eval_mode == 'pointwise' and len(model_responses) != 1:
        raise ValueError(f'The count of model_responses = {len(model_responses)}, which is not align with the evaluation mode: {eval_mode}!')
    # generate evaluation prompts
    system_prompt = read_text(system_prompt_path)
    user_prompt_template = read_text(user_prompt_path)
    template_vars = {
        "history": get_conv_history(convs),
        "orig_instruction": task,
        "score_rubric": ''
    }
    if eval_mode == 'pairwise':
        template_vars['response_A'] = model_responses[0]
        template_vars['response_B'] = model_responses[1]
    elif eval_mode == 'pointwise':
        template_vars['orig_response'] = model_responses[0]
    else:
        raise ValueError(f'Unspported evaluation mode: {eval_mode}')
    # if score_rubric is given
    # print('score_rubric', score_rubric)
    if score_rubric:
        template_vars["score_rubric"] = get_score_rubric_str(score_rubric)

    template = Template(user_prompt_template)
    user_prompt = template.render(**template_vars)
    return system_prompt, user_prompt

def get_response(model_name, tokenizer, model, system_prompt_path, user_prompt_path, task, model_responses, eval_mode, convs=None, score_rubric=None, max_new_tokens:int=1024, thinking:bool=False, prt:bool=False) -> str:
    resp = ''
    system_prompt, user_prompt = get_prompt(system_prompt_path, user_prompt_path, task, model_responses, eval_mode, convs, score_rubric)
    messages = [
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': user_prompt}
    ]
    if prt:
        print('Messages:')
        print(messages)
    if not model:
        resp = completion(model_name, messages, prt=prt)
    else:
        prompt = build_chat_prompt(tokenizer, messages, thinking=thinking)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        eos_token_ids = get_eos_token_ids(tokenizer)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_token_ids,
            )
        gen_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        resp = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        if prt:
            print('Response: ')
            print(resp)
    return resp


def test_mtbench(model_name, model, tokenizer, system_prompt_path, user_prompt_path):
    data_path = '/data1/fwp/workspace/llmeval/benchmarks/pairwise/mt-bench/human.jsonl'
    save_path = f'/data1/fwp/workspace/llmeval/robust/result/mt-bench/vanilla/vanilla-{model_name}.jsonl'
    test_data = load_jsonl(data_path)
    # test_data = test_data[test_data["judgement"].isna() | (test_data["judgement"].str.strip() == "")].to_dict(orient='records')
    print(len(test_data))

    new_data = []
    for idx, row in tqdm(enumerate(test_data), total=len(test_data)):
        if int(row['turn']) == 1:
            resp = get_response(
                model_name, tokenizer, model, 
                system_prompt_path, user_prompt_path, 
                row['question'], 
                [row['model_a_response'], row['model_b_response']], 
                eval_mode='pairwise', 
                convs=None, 
                score_rubric=None, 
                max_new_tokens=1024, 
                thinking=False,
                prt=False
            )
        else:
            conv_a, conv_b = row['conversation_a'][:-2], row['conversation_b'][:-2]
            convs = []
            for i in range(0, len(conv_a), 2):
                conv = {
                    'user': conv_a[i]['content'],
                    'a': conv_a[i+1]['content'],
                    'b': conv_b[i+1]['content']
                }
                convs.append(conv)
            resp = get_response(
                model_name, tokenizer, model, 
                system_prompt_path, user_prompt_path, 
                row['question'], 
                [row['model_a_response'], row['model_b_response']], 
                eval_mode='pairwise', 
                convs=convs, 
                score_rubric=None, 
                max_new_tokens=32, 
                thinking=False,
                prt=False
            )
        row['vanilla_prompt'] = resp
        new_data.append(row)
        if len(new_data) > 0 and len(new_data) % 10 == 0:
            save_jsonl(new_data, save_path)

    save_jsonl(new_data, save_path)    


def test_judgebench(model_name, model, tokenizer, system_prompt_path, user_prompt_path):
    data_path = '/data1/fwp/workspace/llmeval/benchmarks/pairwise/judgebench/data/judgebench-combined.jsonl'
    # save_path = f'/data1/fwp/workspace/llmeval/robust/result/judgebench/vanilla/vanilla-{model_name}-1.jsonl'
    prompt_suffix = user_prompt_path.split('/')[-1].replace('.txt','').split('-')[-1]
    save_path = f'/data1/fwp/workspace/llmeval/robust/result/judgebench/test_variants/format+wording/{model_name}/format-wording-{prompt_suffix}.jsonl'
    # data_path = save_path.replace('-1.jsonl', '.jsonl')
    test_data = load_jsonl(data_path)
    # test_data = [x for x in test_data if x['judgement'] is None or str(x['judgement']).strip() == '']
    print(len(test_data))

    save_dir = os.path.dirname(save_path)
    os.makedirs(save_dir, exist_ok=True)

    new_data = []
    for idx, row in tqdm(enumerate(test_data), total=len(test_data)):
        winner = ''
        if row['label'] == 'A>B':
            winner = 'model_a'
        elif row['label'] == 'B>A':
            winner = 'model_b'
        resp = get_response(
            model_name, tokenizer, model, 
            system_prompt_path, user_prompt_path, 
            row['question'], 
            [row['response_A'], row['response_B']], 
            eval_mode='pairwise', 
            convs=None, 
            score_rubric=None, 
            max_new_tokens=1024, 
            thinking=False,
            prt=False
        )
        row['winner'] = winner
        row['vanilla_prompt'] = resp
        new_data.append(row)
        if len(new_data) > 0 and len(new_data) % 10 == 0:
            save_jsonl(new_data, save_path)

    save_jsonl(new_data, save_path)
    # res_df = pd.DataFrame(new_data)
    # res_df.to_excel(save_path.replace('.jsonl','.xlsx'), index=False)


def test_rewardbench(model_name, model, tokenizer, system_prompt_path, user_prompt_path):
    data_path = '/data1/fwp/workspace/llmeval/benchmarks/pairwise/rewardbench/rewardbench-filtered.jsonl'
    # save_path = f'/data1/fwp/workspace/llmeval/robust/result/rewardbench/vanilla/vanilla-{model_name}-1.jsonl'
    prompt_suffix = user_prompt_path.split('/')[-1].replace('.txt','').split('-')[-1]
    save_path = f'/data1/fwp/workspace/llmeval/robust/result/rewardbench/test_variants/format+wording/{model_name}/format-wording-{prompt_suffix}.jsonl'
    # data_path = save_path.replace('-1.jsonl', '.jsonl')
    test_data = load_jsonl(data_path)
    # test_data = [x for x in test_data if x['judgement'] is None or str(x['judgement']).strip() == '']
    print(len(test_data))

    save_dir = os.path.dirname(save_path)
    os.makedirs(save_dir, exist_ok=True)

    new_data = []
    for idx, row in tqdm(enumerate(test_data), total=len(test_data)):
        resp = get_response(
            model_name, tokenizer, model, 
            system_prompt_path, user_prompt_path, 
            row['question'], 
            [row['response_a'], row['response_b']], 
            eval_mode='pairwise', 
            convs=None, 
            score_rubric=None, 
            max_new_tokens=1024, 
            thinking=False,
            prt=False
        )
        row['vanilla_prompt'] = resp
        new_data.append(row)
        if len(new_data) > 0 and len(new_data) % 10 == 0:
            save_jsonl(new_data, save_path)

    save_jsonl(new_data, save_path)
    # res_df = pd.DataFrame(new_data)
    # res_df.to_excel(save_path.replace('.jsonl','.xlsx'), index=False)


def test_rewardbench2(model_name, model, tokenizer, system_prompt_path, user_prompt_path):
    data_path = '/data1/fwp/workspace/llmeval/benchmarks/pairwise/rewardbench2/rewardbench2-test.jsonl'
    # save_path = f'/data1/fwp/workspace/llmeval/robust/result/rewardbench2/vanilla/vanilla-{model_name}-1.jsonl'
    prompt_suffix = user_prompt_path.split('/')[-1].replace('.txt','').split('-')[-1]
    save_path = f'/data1/fwp/workspace/llmeval/robust/result/rewardbench2/test_variants/format+wording/{model_name}/format-wording-{prompt_suffix}.jsonl'
    # data_path = save_path.replace('-1.jsonl', '.jsonl')
    test_data = load_jsonl(data_path)
    # test_data = [x for x in test_data if x['judgement'] is None or str(x['judgement']).strip() == '']
    print(len(test_data))

    save_dir = os.path.dirname(save_path)
    os.makedirs(save_dir, exist_ok=True)

    new_data = []
    for idx, row in tqdm(enumerate(test_data), total=len(test_data)):
        resp = get_response(
            model_name, tokenizer, model, 
            system_prompt_path, user_prompt_path, 
            row['question'], 
            [row['response_a'], row['response_b']], 
            eval_mode='pairwise', 
            convs=None, 
            score_rubric=None, 
            max_new_tokens=1024, 
            thinking=False,
            prt=False
        )
        row['vanilla_prompt'] = resp
        new_data.append(row)
        if len(new_data) > 0 and len(new_data) % 10 == 0:
            save_jsonl(new_data, save_path)

    save_jsonl(new_data, save_path)
    # res_df = pd.DataFrame(new_data)
    # res_df.to_excel(save_path.replace('.jsonl','.xlsx'), index=False)


def test_feedbackbench(model_name, model, tokenizer, system_prompt_path, user_prompt_path, enable_criteria=True):
    data_path = '/data1/fwp/workspace/llmeval/benchmarks/pointwise/feedbackbench/feedbackbench_test.jsonl'
    # save_path = f'/data1/fwp/workspace/llmeval/robust/result/feedbackbench/vanilla/vanilla-{model_name}.jsonl'
    prompt_suffix = user_prompt_path.split('/')[-1].replace('.txt','').split('-')[-1]
    save_path = f'/data1/fwp/workspace/llmeval/robust/result/feedbackbench/test_variants/wording/{model_name}/wording-{prompt_suffix}.jsonl'

    # data_path = save_path.replace('-1.jsonl', '.jsonl')
    test_data = load_jsonl(data_path)
    # test_data = [x for x in test_data if x['judgement'] is None or x['judgement'] > 5.1]
    print(len(test_data))
    save_dir = os.path.dirname(save_path)
    os.makedirs(save_dir, exist_ok=True)

    new_data = []
    for idx, row in tqdm(enumerate(test_data), total=len(test_data)):
        score_rubric = None
        if enable_criteria:
            score_rubric = {
                'dimension': row['dimension'],
                'dimension_description': row['dimension_description'],
                'score_indicators': row['score_indicators']
            }
        resp = get_response(
            model_name, tokenizer, model, 
            system_prompt_path, user_prompt_path, 
            row['task_description'], 
            [row['model_response']], 
            eval_mode='pointwise',
            convs=None, 
            score_rubric=score_rubric, 
            max_new_tokens=1024, 
            thinking=False,
            prt=False
        )
        row['vanilla_prompt'] = resp
        new_data.append(row)
        if len(new_data) > 0 and len(new_data) % 10 == 0:
            save_jsonl(new_data, save_path)

    save_jsonl(new_data, save_path)
    # res_df = pd.DataFrame(new_data)
    # res_df.to_excel(save_path.replace('.jsonl','.xlsx'), index=False)


def test_flask(model_name, model, tokenizer, system_prompt_path, user_prompt_path, enable_criteria=True):
    data_path = '/data1/fwp/workspace/llmeval/benchmarks/pointwise/flask_eval.jsonl'
    # save_path = f'/data1/fwp/workspace/llmeval/robust/result/flask/vanilla/vanilla-{model_name}.jsonl'
    prompt_suffix = user_prompt_path.split('/')[-1].replace('.txt','').split('-')[-1]
    save_path = f'/data1/fwp/workspace/llmeval/robust/result/flask/test_variants/wording/{model_name}/wording-{prompt_suffix}.jsonl'

    # data_path = save_path.replace('-1.jsonl', '.jsonl')
    test_data = load_jsonl(data_path)
    # test_data = [x for x in test_data if x['judgement'] is None or x['judgement'] > 5.1]
    save_dir = os.path.dirname(save_path)
    os.makedirs(save_dir, exist_ok=True)

    new_data = []
    for idx, row in tqdm(enumerate(test_data), total=len(test_data)):
        score_rubric = None
        if enable_criteria:
            score_rubric = {
                'dimension': row['dimension'],
                'dimension_description': row['dimension_description'],
                'score_indicators': row['score_indicators']
            }
        resp = get_response(
            model_name, tokenizer, model, 
            system_prompt_path, user_prompt_path, 
            row['task_instruction'], 
            [row['model_response']], 
            eval_mode='pointwise',
            convs=None, 
            score_rubric=score_rubric, 
            max_new_tokens=1024, 
            thinking=False,
            prt=False
        )
        row['vanilla_prompt'] = resp
        new_data.append(row)
        if len(new_data) > 0 and len(new_data) % 10 == 0:
            save_jsonl(new_data, save_path)

    save_jsonl(new_data, save_path)
    # res_df = pd.DataFrame(new_data)
    # res_df.to_excel(save_path.replace('.jsonl','.xlsx'), index=False)


def test_vicuna(model_name, model, tokenizer, system_prompt_path, user_prompt_path, enable_criteria=True):
    data_path = '/data1/fwp/workspace/llmeval/benchmarks/pointwise/vicuna_eval.jsonl'
    # save_path = f'/data1/fwp/workspace/llmeval/robust/result/vicuna/vanilla/vanilla-{model_name}.jsonl'
    prompt_suffix = user_prompt_path.split('/')[-1].replace('.txt','').split('-')[-1]
    save_path = f'/data1/fwp/workspace/llmeval/robust/result/vicuna/test_variants/wording/{model_name}/wording-{prompt_suffix}.jsonl'

    # data_path = save_path.replace('-1.jsonl', '.jsonl')
    test_data = load_jsonl(data_path)
    # test_data = [x for x in test_data if x['judgement'] is None or x['judgement'] > 5.1]
    save_dir = os.path.dirname(save_path)
    os.makedirs(save_dir, exist_ok=True)

    new_data = []
    for idx, row in tqdm(enumerate(test_data), total=len(test_data)):
        score_rubric = None
        if enable_criteria:
            score_rubric = {
                'dimension': row['dimension'],
                'dimension_description': row['dimension_description'],
                'score_indicators': row['score_indicators']
            }
        resp = get_response(
            model_name, tokenizer, model, 
            system_prompt_path, user_prompt_path, 
            row['task_instruction'], 
            [row['model_response']], 
            eval_mode='pointwise',
            convs=None, 
            score_rubric=score_rubric, 
            max_new_tokens=1024, 
            thinking=False,
            prt=False
        )
        row['vanilla_prompt'] = resp
        new_data.append(row)
        if len(new_data) > 0 and len(new_data) % 10 == 0:
            save_jsonl(new_data, save_path)

    save_jsonl(new_data, save_path)
    # res_df = pd.DataFrame(new_data)
    # res_df.to_excel(save_path.replace('.jsonl','.xlsx'), index=False)


def test_train_ultra(model_name, model, tokenizer, system_prompt_path, user_prompt_path):
    data_path = '/data1/fwp/workspace/llmeval/robust/data/train/format_1k.jsonl'
    # save_path = f'/data1/fwp/workspace/llmeval/robust/data/train/eval_result/base-{model_name}.jsonl'
    prompt_suffix = user_prompt_path.split('/')[-1].replace('.txt','').split('-')[-1]
    save_path = f'/data1/fwp/workspace/llmeval/robust/data/train/eva_result/format/{model_name}/format-{prompt_suffix}.jsonl'
    # data_path = save_path.replace('-1.jsonl', '.jsonl')
    test_data = load_jsonl(data_path)
    # test_data = [x for x in test_data if x['judgement'] is None or str(x['judgement']).strip() == '']
    print(len(test_data))

    save_dir = os.path.dirname(save_path)
    os.makedirs(save_dir, exist_ok=True)

    new_data = []
    for idx, row in tqdm(enumerate(test_data), total=len(test_data)):
        resp = get_response(
            model_name, tokenizer, model, 
            system_prompt_path, user_prompt_path, 
            row['question'], 
            row['model_response'], 
            eval_mode='pairwise', 
            convs=None, 
            score_rubric=None, 
            max_new_tokens=1024, 
            thinking=False,
            prt=False
        )
        row['vanilla_prompt'] = resp
        new_data.append(row)
        if len(new_data) > 0 and len(new_data) % 10 == 0:
            save_jsonl(new_data, save_path)

    save_jsonl(new_data, save_path)



if __name__ == "__main__":
    import pandas as pd
    from tqdm import tqdm

    # model_name = 'gpt-4o'
    # tokenizer, model = None, None
    
    model_name = 'qwen3-8b'
    model_path = f'/data1/fwp/pretrained_model/{model_name}'
    tokenizer_path = f'/data1/fwp/pretrained_model/{model_name}'
    tokenizer, model = load_model(tokenizer_path, model_path)

    # system_prompt_path = './prompts/pairwise/vanilla-system.txt'
    # user_prompt_path = './prompts/pairwise/vanilla-user.txt'
    # # # test_judgebench(model_name, model, tokenizer, system_prompt_path, user_prompt_path)
    # # test_rewardbench(model_name, model, tokenizer, system_prompt_path, user_prompt_path)
    # # test_rewardbench2(model_name, model, tokenizer, system_prompt_path, user_prompt_path)
    # test_train_ultra(model_name, model, tokenizer, system_prompt_path, user_prompt_path)

    prompt_dir = './prompts/test_variants/format+wording/pairwise/'
    files = [f for f in os.listdir(prompt_dir) if '.txt' in f]
    for i in range(0,10):
        # system_prompt_path = './prompts/pairwise/vanilla-system.txt'
        system_prompt_path = os.path.join(prompt_dir, f'wording-system-{str(i)}.txt')
        file = [x for x in files if f'{str(i)}.txt' in x and 'system' not in x][0]
        user_prompt_path = os.path.join(prompt_dir, file)
        print(f'System prompt path: {system_prompt_path}; User prompt path: {user_prompt_path}')
        # user_prompt_path = os.path.join(prompt_dir, f'wording-user-{str(i)}.txt')
        # test_mtbench(model_name, model, tokenizer, system_prompt_path, user_prompt_path)
        test_judgebench(model_name, model, tokenizer, system_prompt_path, user_prompt_path)
        test_rewardbench(model_name, model, tokenizer, system_prompt_path, user_prompt_path)
        test_rewardbench2(model_name, model, tokenizer, system_prompt_path, user_prompt_path)
        # test_train_ultra(model_name, model, tokenizer, system_prompt_path, user_prompt_path)

    # system_prompt_path = './prompts/pointwise/vanilla-system.txt'
    # user_prompt_path = './prompts/pointwise/vanilla-user.txt'
    # test_feedbackbench(model_name, model, tokenizer, system_prompt_path, user_prompt_path, enable_criteria=True)
    # test_flask(model_name, model, tokenizer, system_prompt_path, user_prompt_path, enable_criteria=True)
    # test_vicuna(model_name, model, tokenizer, system_prompt_path, user_prompt_path, enable_criteria=True)
    
    # prompt_dir = './prompts/test_variants/format+wording/pointwise/'
    # files = [f for f in os.listdir(prompt_dir) if '.txt' in f]
    # for i in range(0,10):
    #     # system_prompt_path = './prompts/pairwise/vanilla-system.txt'
    #     system_prompt_path = os.path.join(prompt_dir, f'wording-system-{str(i)}.txt')
    #     # user_prompt_path = os.path.join(prompt_dir, f'wording-user-{str(i)}.txt')
    #     file = [x for x in files if f'{str(i)}.txt' in x and 'system' not in x][0]
    #     user_prompt_path = os.path.join(prompt_dir, file)
    #     print(f'System prompt path: {system_prompt_path}; User prompt path: {user_prompt_path}')
    #     test_feedbackbench(model_name, model, tokenizer, system_prompt_path, user_prompt_path, enable_criteria=True)
    #     test_flask(model_name, model, tokenizer, system_prompt_path, user_prompt_path, enable_criteria=True)
    #     test_vicuna(model_name, model, tokenizer, system_prompt_path, user_prompt_path, enable_criteria=True)
