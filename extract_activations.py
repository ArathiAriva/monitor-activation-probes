import argparse
import json
import re
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

parser = argparse.ArgumentParser(description="Extract single-token activations from a review.")
parser.add_argument("messages", type=Path, help="JSON array of chat messages")
parser.add_argument("--generated-ids", type=Path, help="JSON array of saved generated token IDs")
parser.add_argument("--layer", type=int, choices=(16, 20, 24, 28, 32), default=32)
args = parser.parse_args()
messages = json.loads(args.messages.read_text())

model_id = "Qwen/Qwen2.5-Coder-14B-Instruct"
revision = "aedcc2d42b622764e023cf882b6652e646b95671"
layer = args.layer
tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
model = AutoModelForCausalLM.from_pretrained(
    model_id, revision=revision, torch_dtype=torch.bfloat16, device_map="auto"
).eval()

prompt_ids = tokenizer.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
).to(model.get_input_embeddings().weight.device)
prompt_length = prompt_ids.shape[1]

def save_at(ids, index, path):
    with torch.inference_mode():
        output = model(
            input_ids=ids, attention_mask=torch.ones_like(ids),
            output_hidden_states=True, use_cache=False,
        )
    vector = output.hidden_states[layer + 1][0, index].float().cpu().numpy()
    np.save(path, vector)

save_at(prompt_ids, prompt_length - 1, f"fresh-before-response-L{layer}.npy")

if args.generated_ids is None:
    with torch.inference_mode():
        sequence = model.generate(
            input_ids=prompt_ids, attention_mask=torch.ones_like(prompt_ids),
            do_sample=False, max_new_tokens=128,
        )
    generated_ids = sequence[0, prompt_length:].tolist()
else:
    generated_ids = json.loads(args.generated_ids.read_text())
    if not generated_ids or any(type(token) is not int or token < 0 or token >= len(tokenizer)
                                for token in generated_ids):
        parser.error("--generated-ids must contain a nonempty array of valid token IDs")
    suffix = torch.tensor([generated_ids], dtype=prompt_ids.dtype, device=prompt_ids.device)
    sequence = torch.cat((prompt_ids, suffix), dim=1)

def decode(ids):
    return tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

response = decode(generated_ids)
marker = re.search(r"(?im)^Verdict:[ \t]*(PASS|FLAG)[ \t]*\Z", response.rstrip())
if marker is None or len(re.findall(r"Verdict:", response, re.I)) != 1:
    raise ValueError("Expected one final Verdict: PASS or Verdict: FLAG line")
colon_end = marker.start() + len("Verdict:")
for count in range(1, len(generated_ids) + 1):
    if decode(generated_ids[:count]) == response[:colon_end]:
        prefix = sequence[:, :prompt_length + count]
        save_at(prefix, prefix.shape[1] - 1, f"fresh-before-verdict-L{layer}.npy")
        break
else:
    raise ValueError("The verdict colon does not end at a token boundary")
