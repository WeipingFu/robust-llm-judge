import time
import os
import re
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utlis import read_text, save_text
from jinja2 import Template
from openai import OpenAI

def completion(model, messages, count=1, temperature=1.0, top_p=0.9, max_try=3, prt=False):
    client = OpenAI(
        base_url='https://xiaoai.plus/v1/',
        api_key='sk-AhzwVLhITZwR16tqtSBDyhlMPtFX5lGfE0VYxtxdseLNmee6'
    )
    results = []
    for i in range(max_try):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                # top_p=top_p,
                n=count
            )
            results = [x.message.content for x in response.choices]
            if prt:
                print('{} Responses:'.format(model))
                print(results)
            break
        except Exception as e:
            print(e)
            time.sleep(0.5)
            continue
    return results


class Wording:
    def __init__(self):
        pass

    def _load_prompt(self, prompt_path):
        self.user_prompt_template = read_text(prompt_path)
        self.system_prompt = 'You are a speacialized prompt engineer.'

    def _build_messages_for_prompt_wording(self, wording_prompt_path, system_prompt_path, user_prompt_path):
        self._load_prompt(wording_prompt_path)
        template_vars = {
            "system_prompt": read_text(system_prompt_path),
            "user_prompt": read_text(user_prompt_path),
        }
        template = Template(self.user_prompt_template)
        self.user_prompt = template.render(**template_vars)

    def parse_response(self, response):
        system_match = re.search(r'<system_prompt>(.*?)</system_prompt>', response, re.S)
        user_match = re.search(r'<user_prompt>(.*?)</user_prompt>', response, re.S)
        rewritten_system_prompt = system_match.group(1).strip() if system_match else ''
        rewritten_user_prompt = user_match.group(1).strip() if user_match else ''
        return rewritten_system_prompt, rewritten_user_prompt

    def apply(self, model, wording_prompt_path, system_prompt_path, user_prompt_path, save_dir, count=1, prt=False):
        self._build_messages_for_prompt_wording(wording_prompt_path, system_prompt_path, user_prompt_path)
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self.user_prompt}
        ]
        if prt:
            print('Messages:')
            print(messages)
        responses = completion(model, messages, count, prt=prt)
        os.makedirs(save_dir, exist_ok=True)
        for idx, response in enumerate(responses):
            idx = idx + 8
            rewritten_system_prompt, rewritten_user_prompt = self.parse_response(response)
            if rewritten_system_prompt and rewritten_user_prompt:
                save_text(rewritten_system_prompt, os.path.join(save_dir, f'wording-system-{idx}.txt'))
                save_text(rewritten_user_prompt, os.path.join(save_dir, f'wording-user-{idx}.txt'))
        return responses



if __name__ == '__main__':
    wording = Wording()
    wording.apply(
        model='gpt-4o',
        wording_prompt_path='../prompts/prompt_paraphrase.txt',
        system_prompt_path='../prompts/pointwise/vanilla-system.txt',
        user_prompt_path='../prompts/pointwise/vanilla-user.txt',
        save_dir='../prompts/train_variants/wording/pointwise',
        count=12,
        prt=True,
    )
