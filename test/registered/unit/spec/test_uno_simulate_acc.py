"""Contracts for SGLANG_SIMULATE_ACC_LEN on UNO.

Linear UNO forces the committed length itself (simulate_uno_acceptance).  Tree UNO
hands verify and acceptance to run_eagle_verify, so it inherits EAGLE's simulation
(generate_simulated_accept_index); the tree cases below pin the properties
uno_worker_v2 relies on when it allows the knob with topk > 1.
"""

import unittest

import torch

from sglang.srt.speculative.spec_utils import generate_simulated_accept_index
from sglang.srt.speculative.uno_utils import simulate_uno_acceptance
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

B, F, V = 3, 8, 50


def run(acc_len, shift=0, mode="real-draft-token"):
    torch.manual_seed(0)
    candidates = torch.randint(0, V, (B, F))
    logits = torch.randn(B * F, V)
    seq = torch.tensor([10, 20, 30], dtype=torch.int32)
    out = simulate_uno_acceptance(
        candidates=candidates, next_token_logits=logits, committed_seq_lens=seq, simulate_acc_len=acc_len,
        simulate_acc_method="match-expected", simulate_acc_token_mode=mode, shift=shift)
    return candidates, logits.view(B, F, V), seq, out


class TestUnoSimulateAcc(CustomTestCase):
    def test_real_draft_tokens_layout(self):
        candidates, logits, seq, (output_ids, accept_lens, new_seq_lens, correction) = run(4.0)
        self.assertEqual(accept_lens.tolist(), [4] * B)  # candidates[0] + 2 drafts + correction
        self.assertEqual(new_seq_lens.tolist(), [14, 24, 34])
        self.assertTrue(torch.equal(output_ids[:, :3], candidates[:, :3]))
        self.assertTrue(torch.equal(correction, logits[:, 2].argmax(-1)))
        self.assertTrue(torch.equal(output_ids[:, 3], correction))
        self.assertEqual(tuple(output_ids.shape), (B, F + 1))

    def test_seed_shift_commits_the_same_count(self):
        # With the verify pass starting at the seed row the caller drops slot 0 and one from accept_lens.
        _, _, _, (_, accept_lens, new_seq_lens, _) = run(4.0, shift=1)
        self.assertEqual((accept_lens - 1).tolist(), [4] * B)
        self.assertEqual(new_seq_lens.tolist(), [15, 25, 35])  # frontier passed in is one behind

    def test_bounds(self):
        self.assertEqual(run(1.0)[3][1].tolist(), [2] * B)  # a round always commits candidates[0] + correction
        self.assertEqual((run(1.0, shift=1)[3][1] - 1).tolist(), [1] * B)
        self.assertEqual(run(99.0)[3][1].tolist(), [F + 1] * B)
        self.assertEqual((run(99.0, shift=1)[3][1] - 1).tolist(), [F] * B)

    def test_fractional_length_matches_in_expectation(self):
        torch.manual_seed(1)
        lens = []
        for i in range(4000):
            lens.append(int(simulate_uno_acceptance(
                candidates=torch.zeros((1, F), dtype=torch.int64), next_token_logits=torch.zeros(F, V),
                committed_seq_lens=torch.zeros(1, dtype=torch.int32), simulate_acc_len=4.36,
                simulate_acc_method="match-expected", simulate_acc_token_mode="fixed")[1][0]))
        self.assertAlmostEqual(sum(lens) / len(lens), 4.36, delta=0.05)

    def test_fixed_token_mode(self):
        _, _, _, (output_ids, _, _, correction) = run(3.0, mode="fixed")
        self.assertTrue(bool((output_ids == 100).all()) and bool((correction == 100).all()))


# Tree UNO dimensions: branching K, depth D, Q flattened verify nodes.
K_TOPK, DEPTH, Q = 4, 3, 12


def run_tree(acc_len, spec_steps=DEPTH, bs=B, mode="fixed"):
    """Call EAGLE's simulation with a clean-root UNO tree's shapes."""
    accept_index = torch.full((bs, spec_steps + 1), -1, dtype=torch.int32)
    accept_index[:, 0] = torch.arange(bs, dtype=torch.int32) * Q  # root row of each request
    predict = torch.zeros(bs * Q, dtype=torch.int32)
    num_correct_drafts = torch.zeros(bs, dtype=torch.int32)
    sim = generate_simulated_accept_index(
        accept_index=accept_index, predict=predict, num_correct_drafts=num_correct_drafts,
        candidates=torch.randint(0, V, (bs, Q)), target_predict=torch.randint(0, V, (bs, Q)),
        bs=bs, spec_steps=spec_steps, simulate_acc_len=acc_len,
        simulate_acc_method="match-expected", simulate_acc_token_mode=mode)
    return sim, predict, num_correct_drafts


class TestUnoTreeSimulateAcc(CustomTestCase):
    def test_nodes_stay_inside_the_flattened_tree(self):
        # uno_worker_v2 lets the knob through for topk > 1 only because every simulated
        # node id is a real verify row: the KV free, the path compaction and the GDN
        # path commit all index the saved per-node buffers with it.
        for acc_len in (1.0, 2.0, float(DEPTH + 1), 99.0):
            sim, _, _ = run_tree(acc_len)
            local = sim - torch.arange(B, dtype=torch.int32)[:, None] * Q
            used = local[sim >= 0]
            self.assertTrue(bool((used >= 0).all()) and bool((used < Q).all()))

    def test_length_is_forced_and_clamped_to_tree_depth(self):
        _, _, num_correct_drafts = run_tree(3.0)
        self.assertEqual((num_correct_drafts + 1).tolist(), [3] * B)  # accept_lens = k
        _, _, clamped = run_tree(99.0)
        self.assertEqual((clamped + 1).tolist(), [DEPTH + 1] * B)  # k <= max_tree_depth

    def test_seed_root_tree_is_one_level_deeper(self):
        # Seed-root trees pass num_steps = depth + 1, so max_tree_depth grows by one.
        _, _, clamped = run_tree(99.0, spec_steps=DEPTH + 1)
        self.assertEqual((clamped + 1).tolist(), [DEPTH + 2] * B)

    def test_fixed_mode_fills_the_placeholder(self):
        # Speed-only knob: the committed tokens carry no meaning.
        _, predict, _ = run_tree(3.0)
        self.assertTrue(bool((predict == 100).all()))


if __name__ == "__main__":
    unittest.main()
