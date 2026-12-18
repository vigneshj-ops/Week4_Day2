
import numpy as np
import matplotlib.pyplot as plt
from transformers import pipeline

# Encoder vs Decoder

print("ENCODER-ONLY vs DECODER-ONLY")
print("-" * 75)

print(f"{'Feature':<20} {'Encoder-only':<25} {'Decoder-only'}")
print("-" * 75)
print(f"{'How it reads':<20} {'Both directions':<25} {'Left to right'}")
print(f"{'Output':<20} {'Contextual embeddings':<25} {'Next token'}")
print(f"{'Best tasks':<20} {'Classification, NER':<25} {'Text generation'}")
print(f"{'Example models':<20} {'BERT, RoBERTa':<25} {'GPT, GPT-2'}")

# Sinusoidal Positional Encoding

positions = 10
dimensions = 8

pos = np.arange(positions)[:, np.newaxis]
i = np.arange(dimensions)[np.newaxis, :]

angle_rates = 1 / np.power(10000, (2 * (i // 2)) / dimensions)
angles = pos * angle_rates

encoding = np.zeros((positions, dimensions))

encoding[:, 0::2] = np.sin(angles[:, 0::2])
encoding[:, 1::2] = np.cos(angles[:, 1::2])

print("\nPositional Encoding:")
print(encoding)

plt.figure(figsize=(10, 6))
plt.imshow(encoding, cmap="viridis", aspect="auto")
plt.colorbar(label="Encoding Value")
plt.xlabel("Embedding Dimensions")
plt.ylabel("Token Positions")
plt.title("Sinusoidal Positional Encoding")
plt.xticks(range(dimensions))
plt.yticks(range(positions))
plt.tight_layout()
plt.savefig("positional_encoding.png")
plt.show()

# BERT Fill-Mask

print("\nBERT FILL-MASK")

fill_mask = pipeline(
    "fill-mask",
    model="google-bert/bert-base-uncased"
)

result = fill_mask("Paris is the [MASK] of France.")

for item in result[:3]:
    print(item["sequence"], item["score"])

# GPT-2 Text Generation

print("\nGPT-2 TEXT GENERATION")

generator = pipeline(
    "text-generation",
    model="openai-community/gpt2"
)

result = generator(
    "Artificial intelligence is",
    max_new_tokens=30,
    num_return_sequences=1,
    do_sample=False,
    pad_token_id=50256
)

print(result[0]["generated_text"])
