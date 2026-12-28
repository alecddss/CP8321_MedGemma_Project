import argparse
import json
import math
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

# Predicts the ISUP grade (0-5) of each slide from its regions, for example: python train.py --input image
#
# The transformer model and its training setup are inspired by Grashei et al. 2026, "An end-to-end-trained
# vision-language model for native-language prostate pathology report generation" (https://arxiv.org/abs/2608.23143)
parser = argparse.ArgumentParser()
parser.add_argument("--input", choices=["text", "image"], default="text",
help="text (default): MedGemma reports; image: MedGemma image vectors")
parser.add_argument("--model", choices=["transformer", "attention"], default="transformer",
                    help="transformer (default): regions compared with each other, 6-class output; "
                         "attention: weighted average of the regions, one number rounded to a grade")
parser.add_argument("--seed", type=int, default=42, help="default: 42")
parser.add_argument("--epochs", type=int, help="default: 100")
parser.add_argument("--evaluate", action="store_true",
                    help="only test the saved model of these flags (input, model, seed); no training")
args = parser.parse_args()

# Settings
if args.model == "transformer":
    epochs, learning_rate, weight_decay = 100, 5e-4, 0.2
    region_keep = 0.8    
else:
    epochs, learning_rate, weight_decay = 100, 1e-3, 0.01
    region_keep = 1.0

epochs = args.epochs or epochs
batch_slides = 8
warmup = 0.1              # part of the training used to warm up the learning rate, then cosine decay to 0
val_size = 0.15           # part of the training slides used to choose the best epoch
max_tokens = 160          # per region report
text_layers, slide_layers = 2, 2
hidden, heads, feedforward = 256, 4, 1024
dropout = 0.1
distance_penalty = 8.0  

dataset_folder = Path("dataset")
output_folder = Path("outputs")
report_folder = output_folder / "reports"
embedding_folder = output_folder / "embeddings"
run_name = f"{args.input}_{args.model}_seed{args.seed}"
checkpoint = output_folder / f"{run_name}.pt"
tokenizer_file = output_folder / f"{run_name}_tokenizer.json"
if args.evaluate and not checkpoint.exists():
    parser.error(f"no saved model {checkpoint}; train it first with the same flags, without --evaluate")
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)


# ---------- Data ----------

# Used by every input and model
def load_split(split):
    """One entry per slide: its regions (report texts or image vectors), their positions and the ISUP grade."""
    slides, missing = [], 0
    for row in pd.read_csv(dataset_folder / f"{split}_slides.csv").itertuples():
        report_file = report_folder / split / f"{row.image_id}.csv"
        vector_file = embedding_folder / split / f"{row.image_id}.pt"
        if not report_file.exists() or (args.input == "image" and not vector_file.exists()):
            missing += 1
            continue
        report = pd.read_csv(report_file)
        xy = report[["x", "y"]].to_numpy(dtype=float)
        xy = (xy - xy.min(0)) / max((xy.max(0) - xy.min(0)).max(), 1)  # scaled to [0, 1] per slide
        regions = torch.load(vector_file).float() if args.input == "image" else report["description"].astype(str).tolist()
        slides.append({"slide_id": row.image_id, "grade": int(row.isup_grade), "regions": regions,
                       "xy": torch.tensor(xy, dtype=torch.float)})
    if missing:
        print(f"Warning: {missing} {split} slides left out, run: python report.py")
    return slides


# Used only with --input image
def standardize(train_slides, *other_splits):
    """Scale each of the 768 image values to mean 0 and standard deviation 1, measured on the training slides."""
    values = torch.cat([s["regions"] for s in train_slides])
    mean, std = values.mean(0), values.std(0) + 1e-6
    for slides in (train_slides, *other_splits):
        for s in slides:
            s["regions"] = (s["regions"] - mean) / std


# Used only with --input text (tokenizer setup inspired by Grashei et al. 2026)
def tokenize(train_slides, *other_splits):
    """Train a tokenizer on the training reports (or load the saved one), then turn every report into a row of token ids."""
    if args.evaluate:
        tokenizer = Tokenizer.from_file(str(tokenizer_file))
    else:
        tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
        tokenizer.normalizer = normalizers.NFC()
        tokenizer.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Whitespace(),
                                                           pre_tokenizers.Digits(individual_digits=True)])
        trainer = trainers.BpeTrainer(min_frequency=2, special_tokens=["[PAD]", "[UNK]", "[CLS]"])  # [PAD] has id 0
        tokenizer.train_from_iterator((text for s in train_slides for text in s["regions"]), trainer)
        tokenizer.save(str(tokenizer_file))
    cls_id = tokenizer.token_to_id("[CLS]")
    for slides in (train_slides, *other_splits):
        for s in slides:
            tokens = torch.zeros(len(s["regions"]), max_tokens, dtype=torch.long)
            for i, encoded in enumerate(tokenizer.encode_batch(s["regions"])):
                ids = [cls_id] + encoded.ids[:max_tokens - 1]
                tokens[i, :len(ids)] = torch.tensor(ids)
            s["regions"] = tokens
    return tokenizer


# Used by every input; drops regions only with --model transformer (attention keeps them all)
def subsample(slide):
    """Training only: a random subset of the slide's regions."""
    n = len(slide["regions"])
    keep = np.sort(rng.choice(n, max(1, round(n * region_keep)), replace=False))
    return {**slide, "regions": slide["regions"][keep], "xy": slide["xy"][keep]}


# ---------- Model ----------

# Used by TextEncoder (--input text) and SlideTransformer (--model transformer)
class Block(torch.nn.Module):
    """Transformer block; `bias` is added to the attention scores."""

    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = torch.nn.LayerNorm(hidden), torch.nn.LayerNorm(hidden)
        self.qkv, self.out = torch.nn.Linear(hidden, 3 * hidden), torch.nn.Linear(hidden, hidden)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(hidden, feedforward), torch.nn.GELU(),
                                       torch.nn.Linear(feedforward, hidden))
        self.drop = torch.nn.Dropout(dropout)

    def forward(self, x, padding, bias=0.0):
        b, n, _ = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, heads, hidden // heads).permute(2, 0, 3, 1, 4)
        mask = torch.zeros(b, 1, 1, n, device=x.device).masked_fill(padding[:, None, None, :], float("-inf")) + bias
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.to(q.dtype),
                                                  dropout_p=dropout if self.training else 0.0)
        x = x + self.drop(self.out(attended.transpose(1, 2).reshape(b, n, hidden)))
        return x + self.drop(self.mlp(self.norm2(x)))


# Used only with --input text, with both models
class TextEncoder(torch.nn.Module):
    """Turns the tokens of each region report into one vector (the output of its [CLS] token)."""

    def __init__(self, vocab_size):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, hidden, padding_idx=0)
        self.position = torch.nn.Parameter(torch.zeros(1, max_tokens, hidden))
        self.blocks = torch.nn.ModuleList(Block() for _ in range(text_layers))
        self.norm = torch.nn.LayerNorm(hidden)

    def forward(self, tokens):
        tokens = tokens[:, :(tokens != 0).sum(1).max()]  # cut the padding that no report needs
        x = self.embed(tokens) + self.position[:, :tokens.shape[1]]
        for block in self.blocks:
            x = block(x, tokens == 0)
        return self.norm(x)[:, 0]


# Used only with --model transformer (inspired by Grashei et al. 2026)
class SlideTransformer(torch.nn.Module):
    """Regions attend to each other, nearby regions more than distant ones; a [CLS] vector collects the slide."""

    def __init__(self, size):
        super().__init__()
        self.project = torch.nn.Sequential(torch.nn.Linear(size, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, hidden))
        self.cls = torch.nn.Parameter(torch.zeros(1, 1, hidden))
        self.blocks = torch.nn.ModuleList(Block() for _ in range(slide_layers))
        self.norm = torch.nn.LayerNorm(hidden)
        self.head = torch.nn.Linear(hidden, 6)  # one score per grade
        slopes = torch.tensor([2 ** (-8 * (i + 1) / heads) for i in range(heads)])  # each head has its own range
        self.register_buffer("slopes", slopes.view(1, heads, 1, 1))

    def forward(self, regions, padding, xy):
        x = torch.cat([self.cls.expand(len(regions), -1, -1), self.project(regions)], dim=1)
        padding = F.pad(padding, (1, 0), value=False)
        distance = F.pad(torch.cdist(xy, xy), (1, 0, 1, 0))  # distance 0 to [CLS]
        for block in self.blocks:
            x = block(x, padding, -distance_penalty * self.slopes * distance[:, None])
        return self.head(self.norm(x)[:, 0])


# Used only with --model attention
class AttentionPooling(torch.nn.Module):
    """Averages the regions with learned weights and predicts the grade as one number."""

    def __init__(self, size):
        super().__init__()
        self.attention = torch.nn.Sequential(torch.nn.Linear(size, 128), torch.nn.Tanh(), torch.nn.Linear(128, 1))
        self.head = torch.nn.Linear(size, 1)

    def forward(self, regions, padding, xy):
        scores = self.attention(regions).float().masked_fill(padding[..., None], float("-inf"))
        return self.head((torch.softmax(scores, dim=1) * regions).sum(1))


# Used by every input and model: picks the parts above that the flags ask for
class SlideClassifier(torch.nn.Module):
    def __init__(self, vocab_size=None):
        super().__init__()
        self.encoder = TextEncoder(vocab_size) if vocab_size else torch.nn.Identity()  # image vectors are ready to use
        size = hidden if vocab_size else 768
        self.slide_model = SlideTransformer(size) if args.model == "transformer" else AttentionPooling(size)
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, (torch.nn.Linear, torch.nn.Embedding)):
                torch.nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.zeros_(m.bias)
        for m in self.modules():
            if isinstance(m, torch.nn.ModuleList):  # start the blocks small, so deep models train stably
                for block in m:
                    for layer in (block.out, block.mlp[2]):
                        torch.nn.init.normal_(layer.weight, std=0.02 / math.sqrt(2 * len(m)))
        if isinstance(self.encoder, TextEncoder):
            torch.nn.init.normal_(self.encoder.position, std=0.01)
        if args.model == "transformer":
            torch.nn.init.normal_(self.slide_model.cls, std=0.02)
        else:
            torch.nn.init.constant_(self.slide_model.head.bias, 2.5)  # start at the average grade

    def forward(self, slides):
        """All regions of all slides are encoded together, then padded to the same number per slide."""
        vectors = self.encoder(torch.cat([s["regions"] for s in slides]).to(device))
        vectors = vectors.split([len(s["regions"]) for s in slides])
        regions = torch.nn.utils.rnn.pad_sequence(vectors, batch_first=True)
        xy = torch.nn.utils.rnn.pad_sequence([s["xy"] for s in slides], batch_first=True).to(device)
        counts = torch.tensor([len(v) for v in vectors], device=device)
        padding = torch.arange(regions.shape[1], device=device) >= counts[:, None]
        return self.slide_model(regions, padding, xy)


# ---------- Training and evaluation ----------

# Everything below is used by every input and model

def run_model(model, slides):
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
        return model(slides).float()


def compute_loss(outputs, grades):
    if args.model == "transformer":
        return F.cross_entropy(outputs, grades, weight=class_weights.to(outputs.device))
    return F.mse_loss(outputs[:, 0], grades.float())


def compute_metrics(grades, predictions):
    precision, recall, f1, _ = precision_recall_fscore_support(grades, predictions, labels=range(6), average="macro",
                                                               zero_division=0)
    return {"slides": len(grades), "qwk": cohen_kappa_score(grades, predictions, weights="quadratic"),
            "accuracy": accuracy_score(grades, predictions), "macro_precision": precision, "macro_recall": recall,
            "macro_f1": f1, "benign_correct": int(((grades == 0) & (predictions == 0)).sum()),
            "off_3_or_more": int((np.abs(grades - predictions) >= 3).sum()),
            "confusion_matrix": confusion_matrix(grades, predictions, labels=range(6)).tolist()}


def evaluate(model, slides, name, step):
    """Returns the loss, the metrics and a table with the prediction for every slide."""
    model.eval()
    with torch.no_grad():
        outputs = torch.cat([run_model(model, slides[i:i + batch_slides]).cpu()
                             for i in range(0, len(slides), batch_slides)])
    grades = torch.tensor([s["grade"] for s in slides])
    loss = compute_loss(outputs, grades).item()
    if args.model == "transformer":
        scores = (torch.softmax(outputs, dim=1) @ torch.arange(6.0)).numpy()  # average grade, by probability
        predictions = outputs.argmax(1).numpy()
    else:
        scores = outputs[:, 0].numpy()
        predictions = np.clip(np.round(scores), 0, 5).astype(int)
    m = compute_metrics(grades.numpy(), predictions)
    if writer:
        for key in ("qwk", "accuracy", "macro_f1"):
            writer.add_scalar(f"{name}/{key}", m[key], step)
        writer.add_scalar(f"{name}/loss", loss, step)
    print(f"  {name}: QWK {m['qwk']:.3f}, accuracy {m['accuracy']:.3f}, macro F1 {m['macro_f1']:.3f}, loss {loss:.3f}",
          flush=True)
    table = pd.DataFrame({"slide_id": [s["slide_id"] for s in slides], "isup_grade": grades.numpy(),
                          "score": scores, "prediction": predictions})
    return loss, m, table


train_slides, test_slides = load_split("train"), load_split("test")
train_slides, val_slides = train_test_split(train_slides, test_size=val_size, random_state=args.seed,
                                            stratify=[s["grade"] for s in train_slides])
print(f"{run_name}: {len(train_slides)} train, {len(val_slides)} validation, {len(test_slides)} test slides")

if args.input == "image":
    standardize(train_slides, val_slides, test_slides)
    model = SlideClassifier().to(device)
else:
    tokenizer = tokenize(train_slides, val_slides, test_slides)
    model = SlideClassifier(tokenizer.get_vocab_size()).to(device)
print(f"Model: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M weights, trained from scratch")

# Rare grades are drawn more often and count more in the loss (no effect while the grades are balanced)
grades = np.array([s["grade"] for s in train_slides])
rarity = len(grades) / np.bincount(grades, minlength=6)
class_weights = torch.tensor(rarity / rarity.mean(), dtype=torch.float)
draw_probability = rarity[grades] / rarity[grades].sum()

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
total_steps = epochs * math.ceil(len(train_slides) / batch_slides)
warmup_steps = int(warmup * total_steps)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: (
    (step + 1) / warmup_steps if step < warmup_steps
    else 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / (total_steps - warmup_steps)))))

writer = None if args.evaluate else SummaryWriter(f"runs/{run_name}")
best_loss = np.inf
for epoch in range(1, 1 if args.evaluate else epochs + 1):  # --evaluate: no epochs
    model.train()
    total_loss = 0
    order = rng.choice(len(train_slides), len(train_slides), p=draw_probability)
    for i in range(0, len(order), batch_slides):
        batch = [subsample(train_slides[j]) for j in order[i:i + batch_slides]]
        loss = compute_loss(run_model(model, batch), torch.tensor([s["grade"] for s in batch], device=device))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item() * len(batch)
    writer.add_scalar("train/loss", total_loss / len(order), epoch)
    print(f"Epoch {epoch}: train loss {total_loss / len(order):.3f}")
    val_loss, _, _ = evaluate(model, val_slides, "val", epoch)
    if val_loss < best_loss:
        best_loss = val_loss
        torch.save(model.state_dict(), checkpoint)
        print("  saved")

# The test slides are used once, with the best epoch
model.load_state_dict(torch.load(checkpoint, map_location=device))
_, m, table = evaluate(model, test_slides, "test", epochs)
if not args.evaluate:
    writer.close()
    table.to_csv(output_folder / f"{run_name}_predictions.csv", index=False)
    with open(output_folder / f"{run_name}_metrics.json", "w") as f:
        json.dump({"run": run_name, "input": args.input, "model": args.model, "seed": args.seed,
                   "epochs": epochs, **m}, f, indent=2)
print("Confusion matrix (rows = true grade, columns = predicted):")
print(np.array(m["confusion_matrix"]))
