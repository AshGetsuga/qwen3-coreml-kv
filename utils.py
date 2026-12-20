import tokenizer
import torch
import numpy as np
import torch.nn as nn
from qwen3 import Qwen3Config, rope_cos_sin

def sync(DEVICE: str = "mps"):
     # MPS dispatches async — flush before stopping the clock
    if DEVICE == "mps":
        torch.mps.synchronize()

S = tokenizer.SPECIAL_TOKENS
def chat_ids(prompt):
    # Qwen3 non-thinking: <|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
    return ([S["<|im_start|>"]] + tokenizer.encode("user\n" + prompt) + [S["<|im_end|>"]]
            + tokenizer.encode("\n") + [S["<|im_start|>"]] + tokenizer.encode("assistant\n")
            + [S["<think>"]] + tokenizer.encode("\n\n") + [S["</think>"]] + tokenizer.encode("\n\n"))


def build_buffer(prompt:str, buffer_size: int):
    '''
    Pre-Built Buffer for prompt
    '''

    # Get Tokens for prompt -- Proper Template
    prompt_ids = chat_ids(prompt)

    buffer_tensor = torch.zeros(size=(1, buffer_size), dtype = torch.long)

    # Add Tokens to Buffer
    for id in range(len(prompt_ids)):
        buffer_tensor[:, id] = prompt_ids[id]

    return buffer_tensor, len(prompt_ids)

class Cache(nn.Module):

    # Decode attends to SINK first-prompt tokens + the last (WINDOW_SIZE - SINK) cached tokens + the current token.
    # Fixed so the decode model's K/V (L, H, WINDOW_SIZE, D) and mask (1, WINDOW_SIZE + 1) have static shapes.
    # Override per instance before prefill (cache.sink = ...; cache.window_size = ... - cache.sink); re-export decode after.
    SINK = 4
    WINDOW_SIZE = 512

    def __init__(self, input: str, context_len: int, dtype: torch.dtype, device: torch.device, qwen_config: Qwen3Config):
        '''
        Initializes Cache for
            input -- [B, T]
            K, V -- [B, Heads, T, Head_Dim]
            Cos 
            Sin
            Mask -- [T, T]
            Window Size -> int
        '''
        super().__init__()

        # Other Params
        self.dtype = dtype
        self.theta = 1e6
        self.device = device
        self.sink = self.SINK
        self.window_size = self.WINDOW_SIZE - self.sink # Sliding window attention, excluding the sink

        # Set Buffer for input prompt
        self.tokens, self.prompt_len = build_buffer(prompt = input, buffer_size = context_len)
        self.tokens = self.tokens.to(self.device)
        assert self.prompt_len >= self.sink, f"prompt ({self.prompt_len} tokens) shorter than the attention sink ({self.sink})"

        # Get Params from config
        self.heads, self.head_dim = qwen_config.num_key_value_heads, qwen_config.head_dim

        # KV Cache Tensor
        self.KV = torch.zeros(2, qwen_config.num_hidden_layers, self.heads, context_len, self.head_dim).to(dtype = self.dtype, device = self.device) # Dim 0 split between K and V

        # Cos, Sin
        self.cos, self.sin = rope_cos_sin(seq_len = context_len, head_dim = self.head_dim, theta = self.theta, device = self.device, dtype = self.dtype)

        # Mask
        self.mask = torch.full((context_len, context_len), torch.finfo(dtype).min, device = self.device, dtype = self.dtype).triu(1)

        # Index pointer 
        self.cur = self.prompt_len 
        # Pref-fill flag
        self.prefill = True


    def get(self):
        '''
        Get Entities
            Prefill
                T = len(tokens)
            Decode
                T = self.cur: self.cur + 1

            KV Shape: [2, Hidden Layers, Num Heads, Seq Len, Head Dim]
        '''
        if self.prefill: # Prefill

            x = self.tokens[:, :self.cur]
            k, v = self.KV[:, :, :, :self.cur, :][0], self.KV[:, :, :, :self.cur, :][1]
            
            cos, sin = self.cos[:self.cur, :].unsqueeze(0), self.sin[:self.cur, :].unsqueeze(0)
            mask = self.mask[:self.cur, :self.cur]
            return x, k, v, cos, sin, mask

        else:

            x = self.tokens[:, self.cur: self.cur + 1]

            if self.cur - self.sink >= self.window_size :
                slot = self.cur - self.sink# Specifically since KV cache has sink
                k, v = self.KV[:, :, :, slot - self.window_size:slot :][0], self.KV[:, :, :, slot- self.window_size:slot, :][1]

            else:

                k, v = self.KV[:, :, :, :self.window_size, :][0], self.KV[:, :, :, :self.window_size, :][1]

            # Attach Sink
            k, v = torch.cat((self.k_sink, k), dim = 2), torch.cat((self.v_sink, v), dim = 2)
            
            cos, sin = self.cos[self.cur, :], self.sin[self.cur, :]

            # Construct mask: window + sink + 1 (accounting for current token KV generated)
            # if self.cur > self.window_size: sink + self.cur > window size, so all pos allowed
            mask = torch.full((1, self.window_size + self.sink + 1), torch.finfo(self.dtype).min, device = self.device, dtype = self.dtype)
            
            mask[:, : self.cur] = 0
            mask[:, -1] = 0 # During forward pass, the current tok kv cache added to end; 

            return x, k, v, cos, sin, mask

    def update(self, x, k, v):
        '''
        Update Tokens, K and V cache

        KV Shape: [2, Hidden Layers, Num Heads, Seq Len, Head Dim]
        '''
        # Prefill
        if self.prefill:
            kv = torch.stack((k, v), dim = 0)

            # Attn Sink independently stored and attached for each step
            # Prompt - sink -> KV cache
            self.KV[:, :, :,  : self.cur - self.sink, :] = kv[:, :, :, self.sink :, :]

            # Store attn sinks
            self.k_sink, self.v_sink = (t[:, :, :self.sink, :].to(self.device, self.dtype) for t in (k, v))   # K/V may come from another device (Core ML -> CPU)

            # Tokens -> Cache
            self.tokens[:, self.cur] = x
            # No Pointer update for prefill
            self.prefill = False
            
        # Decode
        else:
            kv = torch.stack((k, v), dim = 0)
            slot = self.cur - self.sink
            self.KV[:, :, :, slot, :] = kv.squeeze(3)
            self.tokens[:, self.cur + 1] = x
        
            # Update internal pointer
            self.cur += 1