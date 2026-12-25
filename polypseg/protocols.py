"""Evaluation protocols: which datasets are trained on and tested on."""


def folds(mode, datasets):
    """Yield (fold name, training datasets, test datasets)."""
    if mode == "within_dataset":
        for name in datasets:
            yield name, [name], [name]
    elif mode == "leave_one_out":
        for held_out in datasets:
            yield held_out, [d for d in datasets if d != held_out], [held_out]
    elif mode == "pooled":
        yield "pooled", list(datasets), list(datasets)
    else:
        raise ValueError(f"unknown protocol mode: {mode}")
