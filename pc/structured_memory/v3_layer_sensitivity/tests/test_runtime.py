import unittest

import numpy as np

from src.assets import CASES, DYNAMIC_ROOT, P0_ROOT, case_name, load_case_status
from src.block_selection import BLOCK_TOKENS, NUM_TOKENS, TOKEN_TO_BLOCK
from src.runtime import validate_budgets


class LayerBudgetTest(unittest.TestCase):
    def test_coordinate_contract(self):
        self.assertEqual(BLOCK_TOKENS.shape, (256, 16))
        for token in range(NUM_TOKENS):
            y, x = divmod(token, 64)
            expected = (y // 4) * 16 + x // 4
            self.assertEqual(int(TOKEN_TO_BLOCK[token]), expected)
            self.assertIn(token, BLOCK_TOKENS[expected])
        self.assertEqual(sorted(BLOCK_TOKENS.reshape(-1).tolist()), list(range(NUM_TOKENS)))

    def test_budget_validation(self):
        self.assertEqual(validate_budgets([256, 192, 160, 128]), (256, 192, 160, 128))
        for invalid in ([256] * 3, [256] * 5, [0, 256, 256, 256], [257, 256, 256, 256]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_budgets(invalid)

    def test_all_frozen_history_mask_mappings(self):
        for policy, frame, layer in CASES:
            with self.subTest(policy=policy, frame=frame, layer=layer):
                status = load_case_status(policy, frame, layer)
                k = np.load(DYNAMIC_ROOT / case_name(policy, frame, layer) / "trace_input_1.npy", mmap_mode="r")
                mask = np.load(P0_ROOT / policy / "masks" / f"consume_f{frame:03d}_o0_l{layer}.npy")
                self.assertEqual(mask.shape, (20480,))
                counts = mask.reshape(5, 4096).sum(axis=1)
                self.assertEqual(int(counts.sum()), status["mask_kept"])
                self.assertEqual(k.shape[-2], 4096 + int(counts.sum()) + 4096 + status["num_k_exclude_rope"])


if __name__ == "__main__":
    unittest.main()
