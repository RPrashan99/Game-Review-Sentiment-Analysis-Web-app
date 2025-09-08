import pandas as pd
import kagglehub
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer
import torch

path = kagglehub.dataset_download("filipkin/steam-reviews")
print("Path to dataset files:", path)

csv_file = path + "/output.csv"

df = pd.read_csv(csv_file)

print("Unique labels before mapping:", df['is_positive'].unique())

label_map = {"positive": 1, "negative": 0}
df['is_positive'] = df['is_positive'].str.lower().map(label_map)

print(f"Null labels after mapping: {df['is_positive'].isna().sum()}")  # Should be 0

df.dropna(subset=['is_positive'], inplace=True)
df['is_positive'] = df['is_positive'].astype(int)
print(f"Data shape after cleaning: {df.shape}")

train_texts, val_texts, train_labels, val_labels = train_test_split(
    df['content'].tolist(), df['is_positive'].tolist(), test_size=0.2, random_state=42)
print(train_texts[:5])
print([type(t) for t in train_texts[:5]])

train_texts = [str(t) for t in train_texts]
val_texts = [str(t) for t in val_texts]

print(train_texts[:5])
print([type(t) for t in train_texts[:5]])

tokenizer = AutoTokenizer.from_pretrained('roberta-base',  add_prefix_space=True)

def tokenize(texts):
    return tokenizer(texts, padding=True, truncation=True, max_length=256)

train_encodings = tokenize(train_texts)
val_encodings = tokenize(val_texts)

print(df['is_positive'].unique())

counts_is_positive = df['is_positive'].value_counts()
print(counts_is_positive)

class ReviewDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item
    def __len__(self):
        return len(self.labels)
train_dataset = ReviewDataset(train_encodings, train_labels)
val_dataset = ReviewDataset(val_encodings, val_labels)

from transformers import AutoModelForSequenceClassification, Trainer, TrainingArguments
model = AutoModelForSequenceClassification.from_pretrained('roberta-base', num_labels=2)
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=64,
    warmup_steps=500,
    weight_decay=0.01,
    eval_strategy="epoch",
    logging_dir='./logs',
    logging_steps=10,
)
import evaluate
metric = evaluate.load("accuracy")
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = logits.argmax(axis=-1)
    return metric.compute(predictions=predictions, references=labels)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
)
trainer.train()
trainer.evaluate()


trainer.save_model(r"../model/sentiment-model")
tokenizer.save_pretrained(r"../model/sentiment-model")