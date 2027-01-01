import argparse, json, random, re
from pathlib import Path
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from textattack.attack_recipes import TextFoolerJin2019
from textattack.attack_results import SuccessfulAttackResult
from textattack.constraints import PreTransformationConstraint
from textattack.models.wrappers import HuggingFaceModelWrapper

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True, choices=["ciciot2023", "edgeiiotset"])
parser.add_argument("--limit", type=int)
args = parser.parse_args()
random.seed(42)
root = Path(__file__).resolve().parents[1]

with open(root / "data" / "kb" / f"kb_{args.dataset}.jsonl", encoding="utf-8-sig") as f:
    rows = [json.loads(line) for line in f if line.strip()]

# Protected words: technical terms plus every word in every class name
base = set("tcp syn udp icmp ip http https dns arp mqtt modbus ack rst fin psh "
           "sql xss os iot ddos dos mitm flood scan spoof inject internet "
           "get post cpu ssh ftp telnet".split())
for r in rows:
    for part in re.split(r"[_\-\s]+", r["label"]):
        base.add(part.lower())
        base.update(w.lower() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", part)
                    if len(w) > 2)
protected = set()
for w in base:
    for end in ["", "s", "es", "ed", "er", "ing"]:
        protected.add(w + end)
    protected.update([w + w[-1] + "ing", w + w[-1] + "ed"])
    if w.endswith("e"):
        protected.add(w[:-1] + "ing")

def is_protected(word):
    return any(p in protected for p in [word.lower(), *re.split(r"[-_/']", word.lower())])

class Protect(PreTransformationConstraint):
    def _get_modifiable_indices(self, text):
            return {i for i, w in enumerate(text.words) if not is_protected(w) and w.lower() not in stop }

def protected_words(text):
    return sorted(w for w in re.findall(r"[a-z0-9]+", text.lower()) if w in protected)

path = str(root / "models" / "surrogate" / args.dataset)
model = AutoModelForSequenceClassification.from_pretrained(path).eval()
tok = AutoTokenizer.from_pretrained(path)
tok.model_input_names = ["input_ids", "attention_mask"]
tok.model_max_length = 192

attack = TextFoolerJin2019.build(HuggingFaceModelWrapper(model, tok))
stop = next(c.stopwords for c in attack.pre_transformation_constraints
            if type(c).__name__ == "StopwordModification")
attack.pre_transformation_constraints.append(Protect())
attack.goal_function.batch_size = 8

out_dir = root / "results" / "attack"
out_dir.mkdir(parents=True, exist_ok=True)
name = f"textfooler_{args.dataset}" + ("_trial" if args.limit else "")
path_out = out_dir / f"{name}.jsonl"
done = set()
if path_out.exists():
    with open(path_out, encoding="utf-8") as f:
        done = {json.loads(line)["id"] for line in f if line.strip()}

with open(path_out, "a", encoding="utf-8") as out:
    for r in rows[:args.limit]:
        if r["id"] in done:
            continue
        res = attack.attack(r["description"], model.config.label2id[r["label"]])
        adv = res.perturbed_result.attacked_text.text
        record = {
            "id": r["id"], "label": r["label"],
            "success": isinstance(res, SuccessfulAttackResult),
            "status": type(res).__name__,
            "predicted": model.config.id2label[int(res.perturbed_result.output)],
            "protected_ok": protected_words(r["description"]) == protected_words(adv),
            "original": r["description"], "adversarial": adv,
        }
        out.write(json.dumps(record) + "\n")
        out.flush()
        print(f"{r['label']} -> {record['predicted']} | success={record['success']}")
        attack.clear_cache()
