import json

def load_jsonl(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = [json.loads(line) for line in f if line.strip()]
    return data

def save_jsonl(data_list, file_path, ensure_ascii=False):
    with open(file_path, 'w', encoding='utf-8') as f:
        for item in data_list:
            f.write(json.dumps(item, ensure_ascii=ensure_ascii) + '\n')


def read_text(path): 
    with open(path, 'r', encoding='utf-8') as f: 
        content = f.read()
    return str(content)

def save_text(data, path):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(str(data))
    
