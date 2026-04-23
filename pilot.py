import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from collections import Counter

device = "cuda"

# ====== 1. load model ======
model_name = "Qwen/Qwen2.5-7B-Instruct"  
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)
model.eval()


# ====== 2. utils ======
@torch.no_grad()
def get_hidden(prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model(**inputs, output_hidden_states=True, return_dict=True)
    hs = outputs.hidden_states  # tuple
    pos = inputs["input_ids"].shape[1] - 1  # last token
    return [h[0, pos, :].detach().cpu().numpy() for h in hs]  # list per layer


def build_dataset(my_data):
    """
    return:
        layer_data[layer] = (X, y)
    """
    layer_X = {}
    layer_y = {}

    for ins in tqdm(my_data):
        variants = ins["variants"]
        preds = [v["pred"] for v in variants if v["pred"] is not None]
        if len(preds) == 0:
            continue

        majority = Counter(preds).most_common(1)[0][0]

        for v in variants:
            if v["pred"] is None:
                continue

            label = 0 if v["pred"] == majority else 1  # stable=0, flip=1

            hs = get_hidden(v["prompt"])

            for l, h in enumerate(hs):
                if l == 0:
                    continue  # skip embedding

                if l not in layer_X:
                    layer_X[l] = []
                    layer_y[l] = []

                layer_X[l].append(h)
                layer_y[l].append(label)

    layer_data = {}
    for l in layer_X:
        X = np.stack(layer_X[l])
        y = np.array(layer_y[l])
        layer_data[l] = (X, y)

    return layer_data


# ====== 3. linear regression ======
def linear_probe(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    acc = clf.score(X_test, y_test)
    return acc


# ====== 4. projection ======
def projection_score(X, y):
    h_s = X[y == 0]
    h_f = X[y == 1]

    if len(h_s) == 0 or len(h_f) == 0:
        return None

    mu_s = h_s.mean(axis=0)
    mu_f = h_f.mean(axis=0)

    d = mu_s - mu_f
    proj_s = h_s @ d
    proj_f = h_f @ d

    # separation metric
    gap = abs(proj_s.mean() - proj_f.mean())
    std = proj_s.std() + proj_f.std()

    score = gap / (std + 1e-6)
    return score, proj_s, proj_f


# ====== 5. PCA  ======
def plot_pca(X, y, layer):
    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X)

    plt.figure()
    plt.scatter(X_2d[y==0,0], X_2d[y==0,1], alpha=0.5, label="stable")
    plt.scatter(X_2d[y==1,0], X_2d[y==1,1], alpha=0.5, label="flip")
    plt.legend()
    plt.title(f"Layer {layer}")
    plt.savefig(f"pca_layer_{layer}.png")
    plt.close()


# ====== 6. main ======
def run(my_data, layers_to_check=None):
    layer_data = build_dataset(my_data)
    results = []

    for l in sorted(layer_data.keys()):
        if layers_to_check and l not in layers_to_check:
            continue
        X, y = layer_data[l]

        if len(np.unique(y)) < 2:
            continue

        acc = linear_probe(X, y)
        proj = projection_score(X, y)
        if proj is None:
            continue

        score, proj_s, proj_f = proj
        print(f"Layer {l}: acc={acc:.4f}, proj_score={score:.4f}")

        plt.figure()
        plt.hist(proj_s, alpha=0.5, label="stable")
        plt.hist(proj_f, alpha=0.5, label="flip")
        plt.legend()
        plt.title(f"Layer {l}")
        plt.savefig(f"proj_layer_{l}.png")
        plt.close()

        plot_pca(X, y, l)

        results.append((l, acc, score))

    return results


# ====== 7. example ======
if __name__ == "__main__":

    my_data = [
        {
            "label": "model_b",
            "variants": [
                {"prompt": "...", "pred": "model_b"},
                {"prompt": "...", "pred": "model_a"},
            ]
        }
    ]

    results = run(my_data, layers_to_check=range(10, 36))

    print("\n=== summary ===")
    for l, acc, score in results:
        print(f"Layer {l}: acc={acc:.4f}, proj={score:.4f}")