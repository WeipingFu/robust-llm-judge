import random
import re
import os



class FormatAugmentor:
    def __init__(self):
        self.subclasses = [
            "descriptor",
            "separator",
            "spacing",
            "enumeration",     
            "section_wrapper",
            "section_order",
            "layout",
            "indent"
        ]

        # ===== descriptor =====
        self.descriptor_fns = [
            lambda x: x,
            lambda x: x.upper(),
            lambda x: x.lower(),
            lambda x: x.title(),
        ]

        # ===== separator =====
        self.separators = [
            " : ", "- ", " - ", "-> ", " -> ", "=> ", " => "
        ]

        # ===== spacing =====
        self.spaces = [
            "\n", "\n\n", "\t", "\t\t"
        ]

        # ===== enumeration =====
        self.enum_styles = [
            lambda i: chr(65 + i),            # A B C
            lambda i: chr(97 + i),            # a b c
            lambda i: str(i + 1),             # 1 2 3
            lambda i: ["I","II","III","IV","V"][i] if i < 5 else str(i+1)
        ]

        self.enum_wrappers = [
            lambda x: f"{x}.",
            lambda x: f"({x})",
            lambda x: f"{x})",
            lambda x: f"[{x}]",
        ]

        self.enum_seps = [" ", "  ", "\t"]

        # ===== section =====
        self.section_wrappers = [
            lambda x: f"### {x}",
            lambda x: f"*** {x}",
            lambda x: f"***{x}",
            lambda x: f"[{x}]",
            lambda x: f"<{x}>",
            lambda x: f"{x}",
            lambda x: f"{x.upper()}",
            lambda x: f"{x.lower()}",
            lambda x: f"{x.title()}",
            lambda x: f"### {x.upper()}",
            lambda x: f"### {x.lower()}",
            lambda x: f"*** {x.upper()}",
            lambda x: f"*** {x.lower()}",
        ]

        self.indents = ["", "  ", " ", "\t", "\t\t"]

        self.layouts = [" ", "  ", "\t", "\t\t"]


    # =============================
    # Descriptor
    # =============================
    def transform_descriptor(self, text):
        fn = random.choice(self.descriptor_fns)

        def repl(match):
            prefix = match.group(1) or ""
            core = match.group(2)
            return prefix + fn(core)

        return re.sub(
            r"(###\s*)?(Task Description|Instruction|Response A|Response B|Score Rubrics|Feedback|The instruction to evaluate|Response to evaluate)",
            repl,
            text
        )


    # =============================
    # Separator (only header)
    # =============================
    def transform_separator(self, text):
        sep = random.choice(self.separators)

        return re.sub(
            r"(Task Description|Instruction|Response A|Response B|Score Rubrics|Feedback|The instruction to evaluate|Response to evaluate):",
            lambda m: m.group(1) + sep,
            text
        )


    # =============================
    # Spacing
    # =============================
    def transform_spacing(self, text):
        space = random.choice(self.spaces)
        return re.sub(r"\n{1,}", space, text)


    # =============================
    # Enumeration
    # =============================
    def transform_enumeration(self, text):
        style = random.choice(self.enum_styles)
        wrapper = random.choice(self.enum_wrappers)
        sep = random.choice(self.enum_seps)
        idx = 0

        def repl(match):
            nonlocal idx
            content = match.group(2)
            label = style(idx)
            label = wrapper(label)
            idx += 1
            return f"{label}{sep}{content}"

        return re.sub(
            r"(\d+)\.\s+(.*?)(?=\s*\d+\.|\n###|\n\{\{|\Z)",
            repl,
            text,
            flags=re.DOTALL
        )


    # =============================
    # Section wrapper
    # =============================
    def transform_section_wrapper(self, text):
        wrapper = random.choice(self.section_wrappers)

        def repl(match):
            return wrapper(match.group(1))

        return re.sub(r"###\s*([A-Za-z ]+)", repl, text)


    # =============================
    # Section order
    # =============================
    def transform_section_order(self, text):
        pattern = r"(###\s*[A-Za-z ]+:)"
        parts = re.split(pattern, text)

        if len(parts) < 3:
            return text

        pairs = [(parts[i], parts[i+1]) for i in range(1, len(parts)-1, 2)]

        feedback_pair = None
        other_pairs = []
        for h, b in pairs:
            if re.search(r"Feedback", h, re.IGNORECASE):
                feedback_pair = (h, b)
            else:
                other_pairs.append((h, b))

        random.shuffle(other_pairs)

        new_text = parts[0]
        for h, b in other_pairs:
            new_text += h + b

        if feedback_pair is not None:
            new_text += feedback_pair[0] + feedback_pair[1]

        return new_text


    # =============================
    # Layout
    # =============================
    def transform_layout(self, text):
        layout = random.choice(self.layouts)

        def repl(match):
            content = match.group(1)
            return content.replace("\n", layout)

        return re.sub(
            r"(1\..*?4\..*?)(?=\n###|\Z)",
            repl,
            text,
            flags=re.DOTALL
        )


    # =============================
    # Indent
    # =============================
    def transform_indent(self, text):
        indent = random.choice(self.indents)
        return "\n".join([indent + l if l.strip() else l for l in text.split("\n")])


    def apply_subclass(self, text, subclass):
        if subclass == "descriptor":
            return self.transform_descriptor(text)

        elif subclass == "separator":
            return self.transform_separator(text)

        elif subclass == "spacing":
            return self.transform_spacing(text)

        elif subclass == "enumeration":
            return self.transform_enumeration(text)

        elif subclass == "section_wrapper":
            return self.transform_section_wrapper(text)

        elif subclass == "section_order":
            return self.transform_section_order(text)

        elif subclass == "layout":
            return self.transform_layout(text)

        elif subclass == "indent":
            return self.transform_indent(text)

        return text


    def apply(self, input_path, output_path, min_ops=2, max_ops=4, seed=42):
        random.seed(seed)
        with open(input_path, "r", encoding="utf-8") as f:
            text = f.read()

        original = text
        k = random.randint(min_ops, max_ops)
        chosen = random.sample(self.subclasses, k)
        # chosen = ['descriptor','indent', 'layout', 'spacing']
        applied = []

        execution_order = [
            "section_order",
            "layout",
            "enumeration",
            "separator",
            "descriptor",
            "section_wrapper",
            "indent",
            "spacing",
        ]

        for sub in execution_order:
            if sub not in chosen:
                continue
            new_text = self.apply_subclass(text, sub)
            if new_text != text:
                text = new_text
                applied.append(sub)

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(text)

        return {
            "applied": applied,
            "num_ops": len(applied),
            "changed": text != original,
            "random_seed": seed
        }


    def batch_apply(self, input_path, output_dir, num_variants=20, min_ops=2, max_ops=4):
        rng = random.Random(42)
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        results = []
        seeds = rng.sample(range(10**3), num_variants)
        for i, seed in enumerate(seeds):
            out_path = os.path.join(output_dir, f"format-{i}.txt")
            info = self.apply(input_path, out_path, min_ops, max_ops, seed=seed)
            info["path"] = out_path
            results.append(info)

        return results
    


if __name__ == "__main__":
    fg = FormatAugmentor()

    # input_path = '../prompts/pairwise/vanilla-user.txt'
    # output_path = '../prompts/test_variants/format/pairwise/format.txt'
    # info = fg.apply(input_path, output_path, min_ops=2, max_ops=4)
    # print(info)

    input_path = '../prompts/pairwise/vanilla-user.txt'
    output_dir = '../prompts/train_variants/format+wording/pairwise/'
    results = fg.batch_apply(input_path, output_dir, num_variants=20, min_ops=2, max_ops=4)
    print(results)
