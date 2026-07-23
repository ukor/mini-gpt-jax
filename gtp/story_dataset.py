class StoryDataset:
    def __init__(self, stories, maxlen, tokenizer):
        self.stories = stories
        self.maxlen = maxlen
        self.tokenizer = tokenizer
        self.end_token = tokenizer.encode(
            "<|endoftext|>", allowed_special={"<|endoftext|>"}
        )[0]

    def __len__(self):
        return len(self.stories)

    def __getitem__(self, index: int):
        story = self.stories[index]
        tokens = self.tokenizer.encode(story, allowed_special={"<|endoftext|>"})

        if len(tokens) > self.maxlen:
            tokens = tokens[: self.maxlen]

        tokens.extend([0] * (self.maxlen - len(tokens)))
        return tokens
