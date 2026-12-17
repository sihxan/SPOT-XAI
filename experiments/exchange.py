"""Decoder-input exchange for the 9B adapter. Use a single receiver at a time."""

from copy import copy


class Exchange:
    """Use actual vision output and check the decoder's first consumed tensor."""

    def __init__(self, scorer, items):
        self.s = scorer
        self.t = scorer.torch
        self.base = scorer.base
        self.visual = self.base.get_video_features
        self.pack = scorer.pack
        self.item = items
        self.args = {}
        self.outputs = {}
        self.positions = {}
        self.attention = {}
        for k, (f, t, c, layout, _) in items.items():
            args = self.pack(f, t, c)
            ids = args["input_ids"][0]
            video_id = self.base.config.video_token_id
            runs = self.t.where(ids == video_id)[0].tolist()
            wanted = [p for a, b in layout["spans"] for p in range(a, b)]
            assert runs == wanted and len(runs) == 11520
            with self.t.inference_mode():
                v = self.visual(
                    args["pixel_values_videos"], args["video_grid_thw"], return_dict=True
                )
            assert len(v.pooler_output) == 1 and v.pooler_output[0].shape[0] == 11520
            self.args[k] = args
            self.outputs[k] = v

    def decode(self, receiver, donor=None, index=None, restore=False):
        t = self.t
        args = self.args[receiver]
        f, text, c, layout, _ = self.item[receiver]
        inp = self.outputs[receiver].pooler_output[0]
        data = inp if donor is None else inp.clone()
        if donor is not None:
            a, b = 720 * index, 720 * (index + 1)
            src = self.outputs[donor].pooler_output[0]
            data[a:b] = src[a:b].to(data)
            assert t.equal(data[:a], inp[:a]) and t.equal(data[b:], inp[b:])
            assert t.equal(data[a:b], src[a:b].to(data))
            if restore:
                data[a:b] = inp[a:b]
                assert t.equal(data, inp)
        with t.inference_mode():
            embeds = self.base.get_input_embeddings()(args["input_ids"])
            mask = (
                (args["input_ids"] == self.base.config.video_token_id)
                .unsqueeze(-1)
                .expand_as(embeds)
            )
            expected = embeds.masked_scatter(mask, data.to(embeds))
        actual = 0
        visual_calls = 0

        def prefill(_module, _pos, kw):
            nonlocal actual
            val = kw["inputs_embeds"]
            if val.shape[1] != expected.shape[1]:
                return
            actual += 1
            assert t.equal(val, expected), "DECODER_EMBED_ROWS_DIFF"
            pos = kw.get("position_ids")
            att = kw.get("attention_mask")
            if receiver not in self.positions:
                self.positions[receiver] = None if pos is None else pos.detach().clone()
                self.attention[receiver] = None if att is None else att.detach().clone()
            else:
                for x, y in ((pos, self.positions[receiver]), (att, self.attention[receiver])):
                    assert (x is None and y is None) or (
                        x is not None and y is not None and t.equal(x, y)
                    )

        def patched(pixel_values_videos, video_grid_thw, **kwargs):
            nonlocal visual_calls
            visual_calls += 1
            assert t.equal(video_grid_thw, args["video_grid_thw"])
            assert t.equal(pixel_values_videos, args["pixel_values_videos"])
            answer = copy(self.outputs[receiver])
            answer.pooler_output = (data,)
            return answer

        def ready(in_frames, in_text, in_context):
            assert in_frames is f and in_text == text and in_context is c
            return dict(args)

        handle = self.base.language_model.register_forward_pre_hook(prefill, with_kwargs=True)
        self.base.get_video_features = patched
        self.s.pack = ready
        try:
            result, _ = self.s.generate(f, text, c)
        finally:
            self.s.pack = self.pack
            self.base.get_video_features = self.visual
            handle.remove()
        assert actual == visual_calls == 1, "EXPECTED_ONE_DECODER_PREFILL"
        return result
