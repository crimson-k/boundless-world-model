import unittest
from types import SimpleNamespace

import torch

from wan_video_action.rollout import rollout_history


class RecordingPipe:
    device = "cpu"
    torch_dtype = torch.float32

    def __init__(self):
        self.scheduler = SimpleNamespace(training=True)
        self.vae = SimpleNamespace(encode=lambda frames, **_: frames)
        self.calls = []

    def __call__(self, input_video, action, num_history_frames, **kwargs):
        assert not torch.is_grad_enabled()
        self.scheduler.training = False
        h = action[:, :num_history_frames, 0]
        torch.testing.assert_close(input_video[0, 0, :, 0, 0], h[0])
        self.calls.append((h[0].tolist(), kwargs["num_inference_steps"]))
        # Each generated pixel represents the corresponding source frame number.
        return action[..., 0][:, None, :, None, None]


class SelfForcingHistoryTest(unittest.TestCase):
    def test_anchored_history_and_action_alignment(self):
        for start, depth in [(1, 0), (73, 1), (145, 2), (153, 3)]:
            with self.subTest(start=start):
                pipe = RecordingPipe()
                original = pipe.scheduler
                actions = torch.arange(225).float()[None, :, None]
                history = rollout_history(pipe, torch.zeros(1, 1, 1, 1, 1),
                                          actions, start, 9, 81, 50)
                expected = [0] * 9 if start == 1 else [0, *range(start-8, start)]
                self.assertEqual(history.flatten().tolist(), expected)
                self.assertEqual(len(pipe.calls), depth)
                self.assertTrue(all(steps == 50 for _, steps in pipe.calls))
                self.assertIs(pipe.scheduler, original)
                self.assertTrue(original.training)
                self.assertFalse(history.requires_grad)


if __name__ == "__main__":
    unittest.main()
