import torch
import numpy as np
from torch import LongTensor, nn
from cs336_basics import module
from cs336_basics import tokenizer as tokenizer_lib




def decode(model: module.TransformerLM, tokenizer: tokenizer_lib.Tokenizer,  prompt: str, max_tokens: int = 256, 
    temperature: float = 1.0, top_p: float = 1.0)-> str:
    model.eval()
    with torch.no_grad():
        tokens = tokenizer.encode(prompt)
        device = model.ln_final.weight.device

        last_token: int = -1
        endoftext = tokenizer.reverse_vocab[b"<|endoftext|>"]
        
        while last_token != endoftext:
            logits = model(torch.tensor(tokens, device=device, dtype=torch.int64).view(1,-1))[0,-1].cpu()
            probs, indices = torch.sort(module.softmax(logits / temperature), descending=True)
            cumul_probs = torch.cumsum(probs, -1).numpy()
            threshold = np.searchsorted(cumul_probs, top_p)
            cumul_probs = cumul_probs[:threshold + 1]
            cumul_probs /= cumul_probs[-1]
            random_number = np.random.rand()
            last_token = indices[np.searchsorted(cumul_probs, random_number)].item()
            tokens.append(last_token)
            if len(tokens) >= max_tokens:
                break
    return tokenizer.decode(tokens)