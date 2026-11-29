"""Shared SFT preprocessing selection; imports no model framework at module import."""


def load_preprocessing_components(model_name, auto_config, auto_tokenizer, auto_processor,
                                  revision=None, local_files_only=False):
    kwargs = {"trust_remote_code": True}
    if revision:
        kwargs["revision"] = revision
    if local_files_only:
        kwargs["local_files_only"] = True
    config = auto_config.from_pretrained(model_name, **kwargs)
    multimodal = str(getattr(config, "model_type", "")).startswith("qwen3_5")
    if multimodal:
        processor = auto_processor.from_pretrained(model_name, **kwargs)
        return processor.tokenizer, processor, True
    tokenizer = auto_tokenizer.from_pretrained(model_name, **kwargs)
    return tokenizer, tokenizer, False
