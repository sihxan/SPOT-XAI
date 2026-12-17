"""Binary gates for attention residuals.

A changes attention's residual operand before the ordinary MLP.
B lets the ordinary MLP see x+a, then uses x+m for the selected positions.
All captured operands come from the current forward, including upstream gates.
"""

from contextlib import contextmanager


def first(output):
    return output[0] if isinstance(output, (tuple, list)) else output


def replace(output, value):
    if isinstance(output, tuple):
        return (value, *output[1:])
    if isinstance(output, list):
        return [value, *output[1:]]
    return value


def positions(value, mode):
    return value if mode == "all" else value[:, -1:, :]


def set_positions(original, value, mode):
    if mode == "all":
        assert original.shape == value.shape
        return value
    out = original.clone(memory_format=__import__("torch").preserve_format)
    assert out[:, -1:, :].shape == value.shape
    out[:, -1:, :] = value
    return out


@contextmanager
def binary_gate(
    layers, pattern, family, mode="last", attention_attr="self_attn", mlp_attr="mlp", allowed=None
):
    """Use a fresh prefill for each context. Gate 1 preserves the original BF16 computation."""
    import torch

    assert family in ["A", "B"] and mode in ["last", "all"]
    assert pattern and all(g in [0, 1] for g in pattern.values())
    assert set(pattern) <= set(range(len(layers)))
    if allowed is not None:
        assert set(pattern) <= set(allowed), "gate on a non-FA layer forbidden"
    state = {"x": {}, "m": {}, "shape": {}, "calls": {}, "family": family, "mode": mode}
    handles = []

    def count(i, name):
        k = (i, name)
        state["calls"][k] = state["calls"].get(k, 0) + 1
        assert state["calls"][k] == 1, "cache/decode/reused forward is forbidden"

    for i, g in pattern.items():
        layer = layers[i]

        def pre(module, args, kwargs, i=i):
            x = args[0] if args else kwargs["hidden_states"]
            assert x.ndim == 3 and x.shape[0] == 1 and x.shape[1] > 1, "fresh full prefill required"
            count(i, "input")
            state["shape"][i] = tuple(x.shape)
            state["x"][i] = positions(x, mode).clone(memory_format=torch.preserve_format)

        handles.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
        if family == "A":

            def ah(module, args, output, i=i, g=g):
                count(i, "attention")
                a = first(output)
                assert tuple(a.shape) == state["shape"][i]
                if g == 1:
                    return None
                changed = set_positions(a, torch.zeros_like(positions(a, mode)), mode)
                return replace(output, changed)

            handles.append(getattr(layer, attention_attr).register_forward_hook(ah))
        else:

            def mh(module, args, output, i=i):
                count(i, "MLP")
                m = first(output)
                assert tuple(m.shape) == state["shape"][i]
                state["m"][i] = positions(m, mode).clone(memory_format=torch.preserve_format)

            def bh(module, args, output, i=i, g=g):
                count(i, "output")
                y = first(output)
                if g == 1:
                    return None
                # No y-v or v-x subtraction: both operands are actual current values.
                selected = positions(state["x"][i], mode) + positions(state["m"][i], mode)
                return replace(output, set_positions(y, selected, mode))

            handles.append(getattr(layer, mlp_attr).register_forward_hook(mh))
            handles.append(layer.register_forward_hook(bh))
    try:
        yield state
        for i in pattern:
            expected = ["input", "attention"] if family == "A" else ["input", "MLP", "output"]
            assert all(state["calls"].get((i, n)) == 1 for n in expected)
    finally:
        for h in reversed(handles):
            h.remove()
