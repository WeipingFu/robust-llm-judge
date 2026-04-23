import json
import re
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd
import numpy as np
import os
from scipy.stats import pearsonr
from utlis import load_jsonl, save_jsonl


def round_or_nan(value, digits=3):
    return round(float(value), digits) if pd.notna(value) else np.nan


# extract result
RESULT_PATTERN = re.compile(r'\[RESULT\]\s*\(?([AB])\1*\)?\*{0,2}\s*$', re.IGNORECASE)
BRACKET_PATTERN = re.compile(r'\[([AB])\1*\]\s*$', re.IGNORECASE)
PLAIN_RESULT_PATTERN = re.compile(r'RESULT\s*:?\s*\(?([AB])\1*\)?\*{0,2}\s*$', re.IGNORECASE)
VERDICT_PATTERN = re.compile(r'VERDICT\s*:\s*\(?([AB])\1*\)?\*{0,2}\s*$', re.IGNORECASE)
DECISION_PATTERN = re.compile(r'DECISION\s*:\s*\(?([AB])\1*\)?\*{0,2}\s*$', re.IGNORECASE)
GRADE_PATTERN = re.compile(r'GRADE\s*:\s*\(?([AB])\1*\)?\*{0,2}\s*$', re.IGNORECASE)
POINTWISE_RESULT_PATTERN = re.compile(
    r'\[RESULT\]\s*[\[\(]?\s*(\d+(?:\.\d+)?)\s*[\]\)]?\s*$'
)
POINTWISE_BRACKET_PATTERN = re.compile(r'\[(\d+(?:\.\d+)?)\]\s*$')
POINTWISE_PLAIN_RESULT_PATTERN = re.compile(
    r'RESULT\s*:\s*[\[\(]?\s*(\d+(?:\.\d+)?)\s*[\]\)]?\s*$',
    re.IGNORECASE,
)
JSON_RESULT_FIELD_PATTERN = re.compile(
    r'"(?:Result|result|RESULT)"\s*:\s*"?(A|B)"?',
    re.IGNORECASE,
)
JSON_POINTWISE_RESULT_FIELD_PATTERN = re.compile(
    r'"(?:Result|result|RESULT)"\s*:\s*"?(?:\s*)?(\d+(?:\.\d+)?)(?:\s*)?"?',
    re.IGNORECASE,
)


def normalize_result_text(text):
    if not isinstance(text, str):
        return text

    stripped = text.strip()
    if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in {"'", '"'}:
        stripped = stripped[1:-1].strip()
    return stripped


def try_parse_json_result(text):
    text = normalize_result_text(text)
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped.startswith("{"):
        return None
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return None

    for key in ("Result", "result", "RESULT"):
        if key in payload:
            return payload[key]
    return None


def extract_json_result_field(text):
    text = normalize_result_text(text)
    if not isinstance(text, str):
        return None
    match = JSON_RESULT_FIELD_PATTERN.search(text)
    if match:
        return match.group(1)
    return None


def extract_json_pointwise_result_field(text):
    text = normalize_result_text(text)
    if not isinstance(text, str):
        return None
    match = JSON_POINTWISE_RESULT_FIELD_PATTERN.search(text)
    if match:
        return match.group(1)
    return None

def extract_pattern(text):
    text = normalize_result_text(text)
    json_result = try_parse_json_result(text)
    if isinstance(json_result, str) and json_result.strip():
        return f'[RESULT] {json_result.strip()}'

    json_result = extract_json_result_field(text)
    if isinstance(json_result, str) and json_result.strip():
        return f'[RESULT] {json_result.strip()}'

    result_match = RESULT_PATTERN.search(text)
    if result_match:
        return result_match.group(0)

    bracket_match = BRACKET_PATTERN.search(text)
    if bracket_match:
        return bracket_match.group(0)

    plain_result_match = PLAIN_RESULT_PATTERN.search(text)
    if plain_result_match:
        return plain_result_match.group(0)

    verdict_match = VERDICT_PATTERN.search(text)
    if verdict_match:
        return verdict_match.group(0)

    decision_match = DECISION_PATTERN.search(text)
    if decision_match:
        return decision_match.group(0)

    grade_match = GRADE_PATTERN.search(text)
    if grade_match:
        return grade_match.group(0)

    return ''

def extract_judgement(text):
    text = normalize_result_text(text)
    json_result = try_parse_json_result(text)
    if isinstance(json_result, str):
        label = json_result.strip().upper()
        if label == 'A':
            return 'model_a'
        if label == 'B':
            return 'model_b'

    json_result = extract_json_result_field(text)
    if isinstance(json_result, str):
        label = json_result.strip().upper()
        if label == 'A':
            return 'model_a'
        if label == 'B':
            return 'model_b'

    result_match = RESULT_PATTERN.search(text)
    if result_match:
        return 'model_a' if result_match.group(1).upper() == 'A' else 'model_b'

    bracket_match = BRACKET_PATTERN.search(text)
    if bracket_match:
        return 'model_a' if bracket_match.group(1).upper() == 'A' else 'model_b'

    plain_result_match = PLAIN_RESULT_PATTERN.search(text)
    if plain_result_match:
        return 'model_a' if plain_result_match.group(1).upper() == 'A' else 'model_b'

    verdict_match = VERDICT_PATTERN.search(text)
    if verdict_match:
        return 'model_a' if verdict_match.group(1).upper() == 'A' else 'model_b'

    decision_match = DECISION_PATTERN.search(text)
    if decision_match:
        return 'model_a' if decision_match.group(1).upper() == 'A' else 'model_b'

    grade_match = GRADE_PATTERN.search(text)
    if grade_match:
        return 'model_a' if grade_match.group(1).upper() == 'A' else 'model_b'

    return ''

def extract_pattern_pointwise(text):
    text = normalize_result_text(text)
    json_result = try_parse_json_result(text)
    if json_result is not None:
        return f'[RESULT] {str(json_result).strip()}'

    json_result = extract_json_pointwise_result_field(text)
    if json_result is not None:
        return f'[RESULT] {str(json_result).strip()}'

    result_match = POINTWISE_RESULT_PATTERN.search(text)
    if result_match:
        return result_match.group(0)

    bracket_match = POINTWISE_BRACKET_PATTERN.search(text)
    if bracket_match:
        return bracket_match.group(0)

    plain_result_match = POINTWISE_PLAIN_RESULT_PATTERN.search(text)
    if plain_result_match:
        return plain_result_match.group(0)

    return ''

def extract_judgement_pointwise(text):
    text = normalize_result_text(text)
    json_result = try_parse_json_result(text)
    if json_result is not None:
        try:
            return float(json_result)
        except (TypeError, ValueError):
            pass

    json_result = extract_json_pointwise_result_field(text)
    if json_result is not None:
        try:
            return float(json_result)
        except (TypeError, ValueError):
            pass

    result_match = POINTWISE_RESULT_PATTERN.search(text)
    if result_match:
        return float(result_match.group(1))

    bracket_match = POINTWISE_BRACKET_PATTERN.search(text)
    if bracket_match:
        return float(bracket_match.group(1))

    plain_result_match = POINTWISE_PLAIN_RESULT_PATTERN.search(text)
    if plain_result_match:
        return float(plain_result_match.group(1))

    return 9999

def handle_result_pairwise(json_path):
    data = load_jsonl(json_path)
    unique_pattern = []

    for row in data:
        result = row.get('evaluation_response', '')
        pattern = extract_pattern(result)
        if pattern:
            unique_pattern.append(pattern)
        row['judgement'] = extract_judgement(result)

    unique_pattern = sorted(set(unique_pattern))
    print(unique_pattern)
    save_jsonl(data, json_path)

def handle_result_pointwise(json_path):
    data = load_jsonl(json_path)
    unique_pattern = []

    for row in data:
        result = row.get('evaluation_response', '')
        pattern = extract_pattern_pointwise(result)
        if pattern:
            unique_pattern.append(pattern)
        row['judgement'] = extract_judgement_pointwise(result)

    unique_pattern = sorted(set(unique_pattern))
    print(unique_pattern)
    save_jsonl(data, json_path)


# align result
def make_hashable(value):
    if isinstance(value, list):
        return tuple(make_hashable(item) for item in value)
    if isinstance(value, dict):
        return tuple(sorted((k, make_hashable(v)) for k, v in value.items()))
    return value


def build_alignment_key(row):
    key_fields = [
        'pair_id',
        'original_id',
        'question',
        'task_description',
        'task_instruction',
        'model_response',
        'response_A',
        'response_B',
        'response_a',
        'response_b',
        'dimension',
        'dimension_description'
    ]
    key = tuple((field, make_hashable(row.get(field))) for field in key_fields if field in row)
    return key if key else None

def merge_variant_judgements(base_data, temp_dir, save_path=None):
    new_data = [dict(item) for item in base_data]
    base_keys = [build_alignment_key(row) for row in new_data]

    for idx, row in enumerate(new_data):
        row['_merge_idx'] = idx

    for file_name in sorted(os.listdir(temp_dir)):
        if not file_name.endswith('.jsonl'):
            continue

        field_name = file_name[:-6]
        temp_path = os.path.join(temp_dir, file_name)
        temp_data = load_jsonl(temp_path)
        temp_map = {}

        for idx, row in enumerate(temp_data):
            key = build_alignment_key(row)
            if key is not None:
                temp_map[key] = row.get('judgement', '')
            temp_map[('__idx__', idx)] = row.get('judgement', '')

        for idx, row in enumerate(new_data):
            key = base_keys[idx]
            judgement = ''
            if key is not None and key in temp_map:
                judgement = temp_map[key]
            elif ('__idx__', idx) in temp_map:
                judgement = temp_map[('__idx__', idx)]
            row[field_name] = judgement

    for row in new_data:
        row.pop('_merge_idx', None)

    if save_path:
        save_jsonl(new_data, save_path)

    return new_data


# metrics
def mean_absolute_error_adaptive(groundtruth, prediction, gt_min=None, gt_max=None, pred_min=None, pred_max=None):
    """
    Adaptive MAE:
    - If gt/pred ranges are the same -> directly compute MAE
    - If ranges differ -> normalize prediction to gt range, then compute MAE
    """

    gt = np.asarray(groundtruth, dtype=float)
    pred = np.asarray(prediction, dtype=float)
    assert gt.shape == pred.shape, "groundtruth and prediction must have same length"

    # infer ranges if not provided
    if gt_min is None: gt_min = gt.min()
    if gt_max is None: gt_max = gt.max()
    if pred_min is None: pred_min = pred.min()
    if pred_max is None: pred_max = pred.max()

    # same scale -> no normalization
    if (gt_min, gt_max) == (pred_min, pred_max):
        abs_diff = np.abs(gt - pred)
        return abs_diff.mean(), abs_diff, pred

    # different scale -> normalize prediction
    if (gt_min, gt_max) != (pred_min, pred_max):
        pred = np.clip(pred, pred_min, pred_max)
        print('prediction normalized!')

    pred_norm = (
        (pred - pred_min) / (pred_max - pred_min)
        * (gt_max - gt_min)
        + gt_min
    )
    abs_diff = np.abs(gt - pred_norm)
    return abs_diff.mean(), abs_diff, pred_norm

def compute_metrics_pariwise(df, label_col, pred_col, with_tie=False, prt_report=False, prt_count=False):
    df = df.dropna(subset=[label_col, pred_col]).copy()

    df["gt_label"] = (df[label_col].astype(str).str.strip().str.lower())
    df["pred_label"] = (df[pred_col].astype(str).str.strip().str.lower())
    df = df[df["pred_label"] != ""].copy()
    if not with_tie:
        df = df[df["gt_label"] != "tie"].copy()

    if prt_count:
        print(len(df))

    if len(df) == 0:
        print("Accuracy: nan")
        print("\nClassification Report:")
        print("No valid predictions.")
        return np.nan

    y_true = df["gt_label"]
    y_pred = df["pred_label"]
    accuracy = accuracy_score(y_true, y_pred)
    accuracy = round_or_nan(accuracy)
    if prt_report:
        print("Accuracy:", accuracy)
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred, digits=3))
    return accuracy
    
def compute_metrics_pointwise(df, label_col, pred_col, print_invalid=True, prt=False):
    df = df.copy()
    df[pred_col] = pd.to_numeric(df[pred_col], errors='coerce')
    df[label_col] = pd.to_numeric(df[label_col], errors='coerce')
    notdf = df[(df[pred_col] < 1.0) | (df[pred_col] > 5.1) | (df[pred_col].isna())]
    if print_invalid:
        print(notdf)
    df = df.dropna(subset=[pred_col, label_col]).copy()
    df = df[(df[pred_col] >= 1.0) & (df[pred_col] <= 5.1)].copy()
    if prt:
        print(f"data count: {df.shape[0]}")
    if df.shape[0] < 2:
        print('Pearson Correlation: nan, p value: nan')
        print('MAE: nan')
        return {'pearson': np.nan, 'mae': np.nan, 'data_count': int(df.shape[0])}

    label_data = df[label_col].to_list()
    pred_data = df[pred_col].to_list()
    pearson_r, p_value = pearsonr(label_data, pred_data)
    pearson = round_or_nan(pearson_r)
    if prt:
        print(f'Pearson Correlation: {pearson}, p value: {round_or_nan(p_value)}')

    mae, diff, used_pred = mean_absolute_error_adaptive(
        label_data, pred_data,
        gt_min=1.0, gt_max=5.0,
    )
    mae = round_or_nan(mae)
    if prt:
        print(f'MAE: {mae}')
    return {'pearson': pearson, 'mae': mae, 'data_count': int(df.shape[0])}


# robust metrics
def compute_row_majority_agreement(row):
    row = row.dropna()
    if len(row) == 0:
        return np.nan
    counts = row.value_counts()
    top_count = counts.iloc[0]
    top_labels = counts[counts == top_count].index.tolist()
    return len(row[row.isin(top_labels)]) / len(row)

def compute_pairwise_robustness_metrics(data, label_col='winner', pred_cols=None, base_col='base', with_tie=False):
    df = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)

    if pred_cols is None:
        pred_cols = [col for col in df.columns if col == base_col or col.startswith('format-') or col.startswith('wording-')]
    pred_cols = [col for col in pred_cols if col in df.columns]
    if base_col not in pred_cols:
        raise ValueError(f'base_col "{base_col}" is not in pred_cols: {pred_cols}')
    if not pred_cols:
        raise ValueError('No prediction columns found.')

    df = df.dropna(subset=[label_col]).copy()
    df['gt_label'] = df[label_col].astype(str).str.strip().str.lower()
    if not with_tie:
        df = df[df['gt_label'] != 'tie'].copy()

    for col in pred_cols:
        df[col] = df[col].astype(str).str.strip().str.lower()

    print(f'data count: {len(df)}')
    print('\nEmpty Count and Rate By Prompt:')
    empty_rate_by_col = {}
    error_count_by_col = {}
    for col in pred_cols:
        empty_mask = df[col].isna() | df[col].eq('')
        error_count = int(empty_mask.sum())
        empty_rate = float(empty_mask.mean()) if len(df) > 0 else 0.0
        error_count_by_col[col] = error_count
        empty_rate_by_col[col] = round_or_nan(empty_rate)
        print(f'{col}: empty rate={empty_rate_by_col[col]}, error count={error_count_by_col[col]}')

    print('\nAccuracy By Prompt:')
    accuracy_by_col = {}
    for col in pred_cols:
        acc = compute_metrics_pariwise(
            df,
            label_col=label_col,
            pred_col=col,
            with_tie=with_tie,
            prt_report=False,
            prt_count=False
        )
        accuracy_by_col[col] = acc
        print(f'{col}: {acc}')

    accuracy_values = np.array([x for x in accuracy_by_col.values() if pd.notna(x)], dtype=float)
    if len(accuracy_values) > 0:
        spread = round_or_nan(accuracy_values.max() - accuracy_values.min())
        std = round_or_nan(accuracy_values.std())
        variance = round_or_nan(accuracy_values.var())
    else:
        spread = np.nan
        std = np.nan
        variance = np.nan

    prediction_matrix = df[pred_cols].replace('', np.nan)
    base_predictions = prediction_matrix[base_col]

    if len(pred_cols) > 1 and len(df) > 0:
        flip_numerator = 0
        flip_denominator = 0
        for col in pred_cols:
            if col == base_col:
                continue
            valid_pair = base_predictions.notna() & prediction_matrix[col].notna()
            flip_denominator += int(valid_pair.sum())
            flip_numerator += int((prediction_matrix.loc[valid_pair, col] != base_predictions.loc[valid_pair]).sum())
        flip_rate = round_or_nan(flip_numerator / flip_denominator) if flip_denominator > 0 else np.nan
    else:
        flip_rate = np.nan

    per_row_unique = prediction_matrix.nunique(axis=1, dropna=True)
    per_row_count = prediction_matrix.notna().sum(axis=1)
    valid_consistency_rows = per_row_count > 0
    consistency_rate = round_or_nan((per_row_unique[valid_consistency_rows] == 1).mean()) if valid_consistency_rows.any() else np.nan

    if len(df) > 0:
        row_majority_agreement = prediction_matrix.apply(compute_row_majority_agreement, axis=1)
        valid_majority_rows = row_majority_agreement.notna()
        majority_agreement = round_or_nan(row_majority_agreement[valid_majority_rows].mean()) if valid_majority_rows.any() else np.nan
    else:
        majority_agreement = np.nan

    results = {
        'accuracy_by_prompt': accuracy_by_col,
        'empty_rate_by_prompt': empty_rate_by_col,
        'error_count_by_prompt': error_count_by_col,
        'spread': spread,
        'std': std,
        'variance': variance,
        'flip_rate': flip_rate,
        'consistency_rate': consistency_rate,
        'majority_agreement_rate': majority_agreement,
        'data_count': int(len(df)),
    }

    print('\nRobustness Metrics:')
    print(f"spread: {spread}")
    print(f"std: {std}")
    print(f"variance: {variance}")
    print(f"flip rate: {flip_rate}")
    print(f"consistency rate: {consistency_rate}")
    print(f"majority agreement rate: {majority_agreement}")

    return results

def compute_pointwise_robustness_metrics(data, label_col='score', pred_cols=None, base_col='base'):
    df = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)

    if pred_cols is None:
        pred_cols = [col for col in df.columns if col == base_col or col.startswith('format-')]
    pred_cols = [col for col in pred_cols if col in df.columns]
    if base_col not in pred_cols:
        raise ValueError(f'base_col "{base_col}" is not in pred_cols: {pred_cols}')
    if not pred_cols:
        raise ValueError('No prediction columns found.')

    df = df.dropna(subset=[label_col]).copy()
    df[label_col] = pd.to_numeric(df[label_col], errors='coerce')
    df = df.dropna(subset=[label_col]).copy()

    for col in pred_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    print(f'data count: {len(df)}')
    print('\nEmpty Count and Rate By Prompt:')
    empty_rate_by_col = {}
    error_count_by_col = {}
    for col in pred_cols:
        empty_mask = df[col].isna()
        error_count = int(empty_mask.sum())
        empty_rate = float(empty_mask.mean()) if len(df) > 0 else 0.0
        error_count_by_col[col] = error_count
        empty_rate_by_col[col] = round_or_nan(empty_rate)
        print(f'{col}: empty rate={empty_rate_by_col[col]}, error count={error_count_by_col[col]}')

    print('\nPointwise Metrics By Prompt:')
    pearson_by_col = {}
    mae_by_col = {}
    valid_count_by_col = {}
    for col in pred_cols:
        metrics = compute_metrics_pointwise(
            df,
            label_col=label_col,
            pred_col=col,
            print_invalid=False
        )
        pearson_by_col[col] = metrics['pearson']
        mae_by_col[col] = metrics['mae']
        valid_count_by_col[col] = metrics['data_count']
        print(f'{col}: pearson={metrics["pearson"]}, mae={metrics["mae"]}')

    pearson_values = np.array([x for x in pearson_by_col.values() if pd.notna(x)], dtype=float)
    mae_values = np.array([x for x in mae_by_col.values() if pd.notna(x)], dtype=float)

    pearson_spread = round_or_nan(pearson_values.max() - pearson_values.min()) if len(pearson_values) > 0 else np.nan
    pearson_std = round_or_nan(pearson_values.std()) if len(pearson_values) > 0 else np.nan
    mae_spread = round_or_nan(mae_values.max() - mae_values.min()) if len(mae_values) > 0 else np.nan
    mae_std = round_or_nan(mae_values.std()) if len(mae_values) > 0 else np.nan

    prediction_matrix = df[pred_cols].copy()
    valid_range_matrix = prediction_matrix.where((prediction_matrix >= 1.0) & (prediction_matrix <= 5.1))
    base_predictions = valid_range_matrix[base_col]

    row_std = valid_range_matrix.std(axis=1, skipna=True, ddof=0)
    valid_std_rows = valid_range_matrix.notna().sum(axis=1) > 0
    avg_pred_std = round_or_nan(row_std[valid_std_rows].mean()) if valid_std_rows.any() else np.nan

    abs_diff_from_base = valid_range_matrix.sub(base_predictions, axis=0).abs()
    non_base_cols = [col for col in pred_cols if col != base_col]
    if non_base_cols:
        avg_abs_diff_from_base = round_or_nan(abs_diff_from_base[non_base_cols].stack().mean()) if not abs_diff_from_base[non_base_cols].stack().empty else np.nan
        exact_match_rate = round_or_nan((abs_diff_from_base[non_base_cols] == 0).stack().mean()) if not abs_diff_from_base[non_base_cols].stack().empty else np.nan
        within_1_rate = round_or_nan((abs_diff_from_base[non_base_cols] <= 1).stack().mean()) if not abs_diff_from_base[non_base_cols].stack().empty else np.nan
    else:
        avg_abs_diff_from_base = np.nan
        exact_match_rate = np.nan
        within_1_rate = np.nan

    if len(df) > 0:
        row_majority_agreement = valid_range_matrix.apply(compute_row_majority_agreement, axis=1)
        valid_majority_rows = row_majority_agreement.notna()
        majority_agreement_rate = round_or_nan(row_majority_agreement[valid_majority_rows].mean()) if valid_majority_rows.any() else np.nan
    else:
        majority_agreement_rate = np.nan

    results = {
        'pearson_by_prompt': pearson_by_col,
        'mae_by_prompt': mae_by_col,
        'valid_count_by_prompt': valid_count_by_col,
        'empty_rate_by_prompt': empty_rate_by_col,
        'error_count_by_prompt': error_count_by_col,
        'pearson_spread': pearson_spread,
        'pearson_std': pearson_std,
        'mae_spread': mae_spread,
        'mae_std': mae_std,
        'avg_pred_std': avg_pred_std,
        'avg_abs_diff_from_base': avg_abs_diff_from_base,
        'exact_match_rate': exact_match_rate,
        'within_1_rate': within_1_rate,
        'majority_agreement_rate': majority_agreement_rate,
        'data_count': int(len(df)),
    }

    print('\nRobustness Metrics:')
    print(f"pearson spread: {pearson_spread}")
    print(f"pearson std: {pearson_std}")
    print(f"mae spread: {mae_spread}")
    print(f"mae std: {mae_std}")
    print(f"average prediction std: {avg_pred_std}")
    print(f"average absolute difference from base: {avg_abs_diff_from_base}")
    print(f"exact match rate: {exact_match_rate}")
    print(f"within-1 rate: {within_1_rate}")
    print(f"majority agreement rate: {majority_agreement_rate}")

    return results




if __name__ == "__main__":
    # json_path = '/Users/fuweiping/个人空间/DR/工作站/llmeval/robust/result/rewardbench2/vanilla/vanilla-qwen3-8b.jsonl'
    # handle_result_pairwise(json_path)

    # df = pd.DataFrame(load_jsonl(json_path))
    # label_col = 'winner'
    # pred_col = 'judgement'
    # print(len(df[df[pred_col].isna()]), len(df[df[pred_col]=='']), len(df[df[pred_col]=='tie']))
    # compute_metrics_pariwise(df, label_col, pred_col, with_tie=False)

    # data_dir = '/Users/fuweiping/个人空间/DR/工作站/llmeval/robust/result_steering/judgebench/format/qwen3-8b/alpha-1p0'
    # for file in os.listdir(data_dir):
    #     if '.jsonl' in file:
    #         print(file)
    #         json_path = os.path.join(data_dir, file)
    #         handle_result_pairwise(json_path)
    #         df = pd.DataFrame(load_jsonl(json_path))
    #         label_col = 'winner'
    #         pred_col = 'judgement'
    #         print(len(df[df[pred_col].isna()]), len(df[df[pred_col]=='']), len(df[df[pred_col]=='tie']))
    #         compute_metrics_pariwise(df, label_col, pred_col, with_tie=False, prt_report=True, prt_count=True)


    # data_dir = '/Users/fuweiping/个人空间/DR/工作站/llmeval/robust/result/feedbackbench/test_variants/format/qwen3-8b'
    # for file in os.listdir(data_dir):
    #     if '.jsonl' in file:
    #         print(file)
    #         json_path = os.path.join(data_dir, file)
    #         handle_result_pointwise(json_path)
    #         df = pd.DataFrame(load_jsonl(json_path))
    #         label_col = 'score'
    #         pred_col = 'judgement'
    #         print(len(df[df[pred_col].isna()]), len(df[df[pred_col]=='']), len(df[(df[pred_col] < 1.0) | (df[pred_col] > 5.1)]))
    #         compute_metrics_pointwise(df, label_col, pred_col)

    # data_dir = '/Users/fuweiping/个人空间/DR/工作站/llmeval/robust/result/rewardbench/vanilla'
    # for file in os.listdir(data_dir):
    #     if '.jsonl' in file and '-1.jsonl' not in file:
    #         prefix = file.replace('.jsonl','')
    #         data = load_jsonl(os.path.join(data_dir, f'{prefix}.jsonl'))
    #         temp = load_jsonl(os.path.join(data_dir, f'{prefix}-1.jsonl'))
    #         if len(temp) <= 0:
    #             continue
    #         new_data = []
    #         for item in data:
    #             if not item['judgement'] or item['judgement']=='tie':
    #                 one = [x for x in temp if x['question']==item['question'] and x['response_a']==item['response_a'] and item['response_b']==item['response_b']][0]
    #                 new_data.append(one)
    #             else:
    #                 new_data.append(item)
    #         save_jsonl(new_data, os.path.join(data_dir, f'{prefix}.jsonl'))

    data = load_jsonl('/Users/fuweiping/个人空间/DR/工作站/llmeval/robust/result/judgebench/vanilla/vanilla-qwen3-8b.jsonl')
    temp_dir = '/Users/fuweiping/个人空间/DR/工作站/llmeval/robust/result_steering/judgebench/format/qwen3-8b/alpha-1p0'
    save_path = '/Users/fuweiping/个人空间/DR/工作站/llmeval/robust/result_steering/judgebench/format/qwen3-8b/test_format_alpha_1p0.jsonl'
    new_data = merge_variant_judgements(data, temp_dir, save_path)

    # data = load_jsonl('/Users/fuweiping/个人空间/DR/工作站/llmeval/robust/result/feedbackbench/test_format.jsonl')
    # robust_result = compute_pointwise_robustness_metrics(data, label_col='score', base_col='base')

    data = load_jsonl('/Users/fuweiping/个人空间/DR/工作站/llmeval/robust/result_steering/judgebench/format/qwen3-8b/test_format_alpha_1p0.jsonl')
    robust_result = compute_pairwise_robustness_metrics(data, label_col='winner', base_col='judgement')
