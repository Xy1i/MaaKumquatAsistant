"""从历史回放控制器取帧，核对已标定三选卡遮罩的正负例。"""

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_shop_vision import ImageReplayController, OUTPUT, TAPE, historical_image
from shop_overlay import selection_overlay


@unittest.skipUnless(TAPE.is_dir(), "Requires local historical images")
class ShopOverlayReplayTests(unittest.TestCase):
    def test_known_selection_overlays_and_normal_screens(self):
        positive = [
            "11-11-13-531126.jpg", "11-11-19-847710.jpg", "11-11-24-777810.jpg",
            "frames/11-11-14-155460.jpg", "frames/11-11-15-301808.jpg",
        ]
        negative = [
            "11-12-01-131843.jpg", "11-12-08-299534.jpg", "11-16-18-262389.jpg",
            "11-26-59-206410.jpg", "11-33-09-449597.jpg",
        ]
        controller = ImageReplayController(historical_image(positive[0]))
        self.assertTrue(controller.post_connection().wait().succeeded)
        report = []
        for expected, filenames in ((True, positive), (False, negative)):
            for filename in filenames:
                with self.subTest(filename=filename):
                    controller.image = historical_image(filename)
                    job = controller.post_screencap().wait()
                    self.assertTrue(job.succeeded)
                    actual = selection_overlay(job.get())
                    report.append({"image": filename, "expected": expected, "actual": actual})
                    self.assertEqual(actual, expected)
        self.assertEqual(controller.inputs, [])
        OUTPUT.mkdir(parents=True, exist_ok=True)
        (OUTPUT / "overlay.json").write_text(
            json.dumps({"cases": report, "inputs": []}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    unittest.main()
