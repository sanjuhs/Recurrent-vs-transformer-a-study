"""Optional CPU reader checks. The mathematical demo needs no PyTorch."""

import math
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("learning tests require PyTorch") from exc

from curves import metrics
from learn import KINDS, Reader, evaluate, evaluation_bits, run, training_path, update


class ReaderTest(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        torch.manual_seed(1)

    def test_equation_17(self):
        state = torch.randn(2, 4, 4, dtype=torch.float64)
        k, a, w, v, target = torch.rand(5, 2, 4, dtype=state.dtype)
        k = torch.nn.functional.normalize(k, dim=-1)
        transition = torch.diag_embed(w) - k[:, :, None] * (a * k)[:, None, :]
        expected = state @ transition + v[:, :, None] * target[:, None, :]
        torch.testing.assert_close(update(state, k, a * k, w, v, target), expected)

    def test_queries_are_independent(self):
        signs = 2 * evaluation_bits(4) - 1
        self.assertEqual(len(torch.unique(signs, dim=0)), 16)
        for kind in KINDS:
            reader = Reader(4, 3, kind)
            state = reader.encode(signs)
            if kind != "attention":
                self.assertEqual(state.shape, (16, 3, 3))
            else:
                self.assertEqual([x.shape for x in state], [(16, 4, 3)] * 2)
            one_at_a_time = [reader.read(state, i) for i in range(4)]
            torch.testing.assert_close(reader(signs), torch.cat(one_at_a_time, dim=1))

    def test_recurrent_construction(self):
        with torch.no_grad():
            for n, width in ((4, 8), (12, 12), (32, 32)):
                reader = Reader(n, width, "delta")
                for param in reader.parameters():
                    param.zero_()
                reader.xi.fill_(1)
                reader.key[:-1].copy_(torch.eye(n, width))
                reader.queries.copy_(torch.eye(n, width))
                reader.value[-1, 0] = 1
                reader.out.weight[0, 0] = 1
                for bits in evaluation_bits(n).split(128):
                    signs = 2 * bits - 1
                    self.assertTrue(torch.equal(reader(signs).sign(), signs))

    def test_matched_encoders(self):
        signs = 2 * evaluation_bits(4) - 1
        torch.manual_seed(42)
        shared = Reader(4, 3, "delta")
        torch.manual_seed(42)
        bilinear = Reader(4, 3, "bilinear")
        torch.testing.assert_close(shared.encode(signs), bilinear.encode(signs))
        torch.testing.assert_close(shared.queries, bilinear.queries)
        with torch.no_grad():
            bilinear.query_out.copy_(shared.out.weight.expand(4, -1))
        torch.testing.assert_close(shared(signs), bilinear(signs))

    def test_tied_has_identical_initial_parameters(self):
        for n, width in ((4, 8), (12, 8), (32, 8), (32, 32)):
            torch.manual_seed(42)
            shared = Reader(n, width, "delta")
            torch.manual_seed(42)
            tied = Reader(n, width, "tied")
            self.assertEqual(sum(p.numel() for p in shared.parameters()),
                             sum(p.numel() for p in tied.parameters()))
            torch.testing.assert_close(shared.state_dict(), tied.state_dict(),
                                       rtol=0, atol=0)

    @torch.no_grad()
    def test_bilinear_and_tied_constructions(self):
        for kind in ("bilinear", "tied"):
            for n, width in ((4, 2), (9, 3), (12, 4), (32, 8)):
                reader = Reader(n, width, kind)
                for param in reader.parameters():
                    param.zero_()
                reader.xi.fill_(1)
                reader.alpha.fill_(2)
                reader.rate[-1].fill_(math.log(2))
                for i in range(n):
                    row, col = divmod(i, width)
                    reader.key[i, col] = reader.queries[i, col] = 1
                    reader.value[i, row] = 1
                    if kind == "bilinear":
                        reader.query_out[i, row] = 1
                for bits in evaluation_bits(n).split(128):
                    signs = 2 * bits - 1
                    self.assertTrue(torch.equal(reader(signs).sign(), signs))

    def test_checkpoints_leave_training_unchanged(self):
        bits = evaluation_bits(4)
        for kind in KINDS:
            seen = []
            for step, model in training_path(4, 3, kind, 1, [0, 1, 3]):
                seen.append(step)
                loss, errors = metrics(model, 2 * bits - 1)
                correct, old_loss = evaluate(model, bits)
                self.assertEqual(errors, bits.numel() - correct)
                self.assertAlmostEqual(loss, old_loss, places=5)
            self.assertEqual(seen, [0, 1, 3])
            separate = run(4, 3, kind, 1, steps=3)
            self.assertEqual(separate["correct"], correct)
            self.assertEqual(separate["log_loss_bits"], old_loss)

    def test_training_repeats(self):
        for kind in KINDS:
            first = run(4, 3, kind, 1, steps=3)
            self.assertEqual(first, run(4, 3, kind, 1, steps=3))
            self.assertEqual(first["queries"], 64)
            self.assertGreater(first["log_loss_bits"], 0)


if __name__ == "__main__":
    unittest.main()
