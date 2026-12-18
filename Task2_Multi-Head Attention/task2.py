
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

np.random.seed(0)

X = np.random.rand(3, 4)

Wq = np.random.rand(4, 4)
Wk = np.random.rand(4, 4)
Wv = np.random.rand(4, 4)
Wo = np.random.rand(4, 4)

Q = X @ Wq
K = X @ Wk
V = X @ Wv

heads = []

for i in range(2):
    start = i * 2
    end = start + 2

    q = Q[:, start:end]
    k = K[:, start:end]
    v = V[:, start:end]

    scores = q @ k.T / np.sqrt(2)

    exp_scores = np.exp(scores - np.max(scores, axis=1, keepdims=True))
    weights = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    head_output = weights @ v
    heads.append(head_output)

    print(f"\nHead {i + 1}:")
    print(head_output)

concatenated = np.concatenate(heads, axis=1)
final_output = concatenated @ Wo

print("\nConcatenated Heads:")
print(concatenated)

print("\nFinal Output:")
print(final_output)

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModel.from_pretrained(
    "bert-base-uncased",
    attn_implementation="eager"
)

sentence = "The bank by the river was steep"
inputs = tokenizer(sentence, return_tensors="pt")

model.eval()

with torch.no_grad():
    outputs = model(**inputs, output_attentions=True)

tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
attention = outputs.attentions[0]

bank_index = tokens.index("bank")
bank_attention = attention[0, 0, bank_index, :]

print("\nTokens:")
print(tokens)

print("\nAttention for bank:")
for token, weight in zip(tokens, bank_attention):
    print(f"{token}: {weight.item():.6f}")
