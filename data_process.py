import os

from utlis import load_jsonl, save_jsonl


def build_pairwise_ultrafeedback(
    input_path='/Users/fuweiping/个人空间/DR/工作站/llmeval/adaptive/data/train_data/for_plan.jsonl',
    output_dir='/Users/fuweiping/个人空间/DR/工作站/llmeval/robust/data/train',
):
    data = load_jsonl(input_path)
    pairwise_data = [item for item in data if item.get('eval_type') == 'pairwise']

    unique_data = []
    seen_questions = set()
    for item in pairwise_data:
        question = item.get('question')
        if question in seen_questions:
            continue
        seen_questions.add(question)
        unique_data.append(item)

    count_k = len(unique_data) // 1000
    output_path = os.path.join(output_dir, f'pairwise_ultrafeedback_{count_k}k.jsonl')
    os.makedirs(output_dir, exist_ok=True)
    save_jsonl(unique_data, output_path)

    print(f'total data: {len(data)}')
    print(f'pairwise data: {len(pairwise_data)}')
    print(f'unique pairwise questions: {len(unique_data)}')
    print(f'save path: {output_path}')
    return unique_data, output_path


if __name__ == '__main__':
    build_pairwise_ultrafeedback()
