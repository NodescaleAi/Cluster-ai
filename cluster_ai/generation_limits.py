"""Conservative inference limits for constrained local devices."""

MAX_GENERATION_TOKENS = 4096
MAX_GENERATION_BATCH = 16
MAX_PROMPT_TOKENS = 65536


def validate_generation_request(prompt_tokens: int, max_new_tokens: int, batch_size: int) -> None:
    if type(prompt_tokens) is not int or not 1 <= prompt_tokens <= MAX_PROMPT_TOKENS:
        raise ValueError(f"prompt token count must be between 1 and {MAX_PROMPT_TOKENS}.")
    if type(max_new_tokens) is not int or not 0 <= max_new_tokens <= MAX_GENERATION_TOKENS:
        raise ValueError(f"max_new_tokens must be between 0 and {MAX_GENERATION_TOKENS}.")
    if type(batch_size) is not int or not 1 <= batch_size <= MAX_GENERATION_BATCH:
        raise ValueError(f"generation batch size must be between 1 and {MAX_GENERATION_BATCH}.")
