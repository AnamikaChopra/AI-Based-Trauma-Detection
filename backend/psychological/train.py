train.py 




import pandas as pd
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import numpy as np
import os

# ================================
# STEP 1: Load Data
# ================================
print("Loading data...")
df = pd.read_csv("synthetic_data.csv")

# ================================
# STEP 2: Encode Labels
# ================================
le = LabelEncoder()
df['encoded'] = le.fit_transform(df['label'])
labels = list(le.classes_)
print(f"Labels found: {labels}")

# ================================
# STEP 3: Split Data
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    df['text'].tolist(),
    df['encoded'].tolist(),
    test_size=0.2,
    random_state=42
)
print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")

# ================================
# STEP 4: Tokenizer
# ================================
print("Loading DistilBERT tokenizer...")
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

# ================================
# STEP 5: Dataset Class
# ================================
class PsychDataset(Dataset):
    def __init__(self, texts, labels):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors='pt'
        )
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            'input_ids': self.encodings['input_ids'][idx],
            'attention_mask': self.encodings['attention_mask'][idx],
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }

# ================================
# STEP 6: Create DataLoaders
# ================================
train_dataset = PsychDataset(X_train, y_train)
test_dataset = PsychDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16)

# ================================
# STEP 7: Load Model
# ================================
print("Loading DistilBERT model...")
model = DistilBertForSequenceClassification.from_pretrained(
    'distilbert-base-uncased',
    num_labels=len(labels)
)

# ================================
# STEP 8: Training
# ================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

print("\nTraining started...")
EPOCHS = 3

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for batch in train_loader:
        optimizer.zero_grad()
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels_batch = batch['labels'].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels_batch
        )

        loss = outputs.loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {avg_loss:.4f}")

# ================================
# STEP 9: Save Model
# ================================
print("\nSaving model...")
os.makedirs("psych_model", exist_ok=True)
model.save_pretrained("psych_model")
tokenizer.save_pretrained("psych_model")

# Save label names
with open("psych_model/labels.txt", "w") as f:
    for label in labels:
        f.write(label + "\n")

print(" Model saved in 'psych_model' folder!")
print(f"Labels: {labels}")