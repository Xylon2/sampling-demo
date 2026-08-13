import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "HuggingFaceTB/SmolLM2-360M"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.float16,
).to("cuda")

prompt = "My favorite color is"
#prompt = "The answer to 2 + 2 is "
#prompt = "The capital city of France is"

inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

with torch.no_grad():
    outputs = model(**inputs)

# We only care about the prediction after the final input token.
next_token_logits = outputs.logits[0, -1, :]

# Convert arbitrary logits into probabilities.
probs = torch.softmax(next_token_logits, dim=-1)

# Display the 20 most probable tokens.
top_probs, top_ids = torch.topk(probs, 20)

print(prompt)
for probability, token_id in zip(top_probs, top_ids):
    token = tokenizer.decode([token_id])
    print(
        f"{probability.item():8.4%}  "
        f"{token!r}"
    )
