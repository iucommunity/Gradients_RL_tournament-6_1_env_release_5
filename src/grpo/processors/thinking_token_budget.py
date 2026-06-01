import torch
from transformers import LogitsProcessor

class ThinkingTokenBudgetProcessor(LogitsProcessor):
    def __init__(self, tokenizer, max_thinking_tokens=None):
        self.tokenizer = tokenizer
        self.max_thinking_tokens = max_thinking_tokens
        self.think_end_token = self.tokenizer.encode("</think>", add_special_tokens=False)[0]
        self.nl_token = self.tokenizer.encode("\n", add_special_tokens=False)[0]
        self.tokens_generated = 0
        self.stopped_thinking = False
        self.neg_inf = float('-inf')

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        self.tokens_generated += 1

        # budget=0 means disable thinking entirely
        if self.max_thinking_tokens == 0 and not self.stopped_thinking:
            scores[:] = self.neg_inf
            scores[0][self.nl_token] = 0
            scores[0][self.think_end_token] = 0
            self.stopped_thinking = True
            return scores

        if self.max_thinking_tokens is not None and not self.stopped_thinking:
            ratio = self.tokens_generated / self.max_thinking_tokens

            # Soft nudge in the last 5% of budget
            if ratio > 0.95:
                scores[0][self.nl_token] = scores[0][self.think_end_token] * (1 + ratio)
                scores[0][self.think_end_token] = scores[0][self.think_end_token] * (1 + ratio)

            # Hard stop at budget
            if self.tokens_generated >= self.max_thinking_tokens - 1:
                scores[:] = self.neg_inf
                if self.tokens_generated == self.max_thinking_tokens - 1:
                    scores[0][self.nl_token] = 0       # force \n first
                else:
                    scores[0][self.think_end_token] = 0  # then </think>
                    self.stopped_thinking = True

        return scores