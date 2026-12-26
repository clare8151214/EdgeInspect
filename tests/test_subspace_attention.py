"""Check the signed INT8 model against independently computed integer products."""

from unittest import TestCase, mock

import torch

from firmware.subspace_s3.attention_eval import attention, quantize
from firmware.subspace_s3.serial_eval import wait_for


class AttentionTest(TestCase):
    def test_serial_timeout_within_result(self):
        reply = b"SRESULT 0.6 0.5 1 100 200 300 400 cf00cdea\n"
        for split in range(len(reply)):
            port = mock.Mock()
            port.read_until.side_effect = [b"old line\n", reply[:split], b"", reply[split:]]
            self.assertEqual(wait_for(port, b"SRESULT", 1), reply.decode().strip())

    def test_zero_rows_and_columns(self):
        zeros = torch.zeros(2, 7, 64)
        for axis in (-1, 1):
            codes, scale = quantize(zeros, axis)
            self.assertTrue((codes == 0).all())
            self.assertTrue((scale > 0).all())
        for mode in ("fp32", "qk", "int8", "res"):
            self.assertTrue(torch.equal(attention(zeros, zeros, zeros, mode), zeros))

    def test_integer_products_for_261_tokens(self):
        gen = torch.Generator().manual_seed(11)
        q, k, v = torch.randn(3, 1, 261, 64, generator=gen)
        qi, qs = quantize(q, -1)
        ki, ks = quantize(k, -1)
        vi, vs = quantize(v, 1)
        for codes in (qi, ki, vi):
            self.assertTrue((codes.abs() <= 127).all())
        dots = qi.int() @ ki.int().transpose(1, 2)
        scores = (dots * (qs / 8)) * ks.transpose(1, 2)
        weights = torch.exp(scores - scores.amax(dim=2, keepdim=True))
        denom = weights.sum(dim=2, keepdim=True)
        torch.testing.assert_close(attention(q, k, v, "qk"), (weights @ v) / denom)
        p = (weights * 127 + 0.5).floor().int()
        low = ((weights * 127 - p) * 252 + 0.5).floor().int()
        self.assertTrue((low.abs() <= 126).all())
        for mode, values in (
            ("int8", p @ vi.int()),
            ("res", (p @ vi.int()) + (low @ vi.int()) / 252),
        ):
            ref = values * (vs / 127) / denom
            torch.testing.assert_close(attention(q, k, v, mode), ref)

    def test_compensate_small_attention_weights(self):
        # One large logit causes the other probabilities to round to zero.
        q = torch.ones(1, 4, 64)
        k = torch.zeros_like(q)
        k[:, 0] = 0.75
        v = torch.ones_like(q)
        v[:, 0] = 0
        ref = attention(q, k, v, "fp32")
        direct = attention(q, k, v, "int8")
        refined = attention(q, k, v, "res")
        self.assertTrue((direct == 0).all())
        self.assertLess((refined - ref).abs().max(), 0.00005)
        with self.assertRaises(ValueError):
            attention(q, k, v, "unknown")
