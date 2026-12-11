import unittest

from lob.simulation import preset_config


class PresetTests(unittest.TestCase):
    def test_flash_crash_has_more_informed_flow_than_calm(self):
        crash = preset_config("flash-crash", duration=30)
        calm = preset_config("calm", duration=30)
        self.assertGreater(crash.informed_signal_strength, calm.informed_signal_strength)
        self.assertEqual(calm.n_informed_traders, 0)
        self.assertGreater(crash.n_informed_traders, 0)

    def test_thin_market_quotes_wider_than_the_default(self):
        thin = preset_config("thin")
        default = preset_config("default")
        self.assertGreater(thin.mm_spread, default.mm_spread)
        self.assertEqual(thin.n_market_makers, 1)

    def test_unknown_preset_is_rejected(self):
        with self.assertRaises(ValueError):
            preset_config("moon")


if __name__ == "__main__":
    unittest.main()
