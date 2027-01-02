import unittest
from unittest import mock

import torch
from torch import nn

from sglang.srt.layers.rotary_embedding import base, rope_variant
from sglang.srt.models.bailing_moe_linear import DsV3MLA
from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class _AiterRotaryEmbedding(nn.Module):
    """Like aiter's rotary embeddings, it has no forward_cuda."""

    def forward(self, positions, query, key, offsets=None):
        return query, key


class TestDsV3MLARotaryForward(CustomTestCase):
    def _build(self, rotary_emb):
        def init(attention, **kwargs):
            nn.Module.__init__(attention)
            attention.rotary_emb = rotary_emb

        with mock.patch.object(DeepseekV2AttentionMLA, "__init__", init):
            return DsV3MLA(rope_scaling={"factor": 1.0})

    def test_aiter_rotary_embedding_keeps_its_forward(self):
        rope = self._build(_AiterRotaryEmbedding()).rotary_emb
        self.assertEqual(rope.forward.__func__, _AiterRotaryEmbedding.forward)

    def test_sglang_rotary_embedding_on_hip_takes_forward_cuda(self):
        with (
            mock.patch.object(base, "_is_cpu", True),
            mock.patch.object(base, "publish_role", lambda: None),
            mock.patch.object(rope_variant, "_is_hip", True),
        ):
            rope = rope_variant.DeepseekScalingRotaryEmbedding(
                64, 64, 16, 10000, True, 1.0, torch.float32, device="cpu"
            )
        # Its own dispatch would run the native path on HIP.
        self.assertEqual(rope._forward_method, rope.forward_native)
        self.assertEqual(self._build(rope).rotary_emb.forward, rope.forward_cuda)


if __name__ == "__main__":
    unittest.main()
