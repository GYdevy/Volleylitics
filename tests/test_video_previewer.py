import unittest
from pathlib import Path
from types import SimpleNamespace

from video_previewer import (
    build_ffmpeg_pcm_command,
    build_ffplay_command,
    clamp_audio_volume,
    detect_audio_support,
)


class AudioSupportTests(unittest.TestCase):
    def test_detect_audio_support_reports_available_stream(self):
        support = detect_audio_support(
            Path("match.mp4"),
            which=lambda name: f"/tools/{name}",
            run=lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="1\n"),
        )

        self.assertTrue(support.available)
        self.assertEqual(support.ffplay_path, "/tools/ffplay")
        self.assertTrue(support.message.startswith("Audio ready"))

    def test_detect_audio_support_keeps_silent_recording_usable(self):
        support = detect_audio_support(
            Path("silent.mp4"),
            which=lambda name: f"/tools/{name}",
            run=lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=""),
        )

        self.assertFalse(support.available)
        self.assertIsNone(support.ffplay_path)
        self.assertTrue(support.message.startswith("No audio stream"))

    def test_detect_audio_support_handles_missing_ffmpeg_tools(self):
        support = detect_audio_support(Path("match.mp4"), which=lambda _name: None)

        self.assertFalse(support.available)
        self.assertIn("install FFmpeg", support.message)

    def test_ffplay_command_starts_at_displayed_timestamp(self):
        command = build_ffplay_command("ffplay", Path("match.mp4"), 123.4567)

        self.assertEqual(command[command.index("-ss") + 1], "123.457")
        self.assertEqual(command[command.index("-volume") + 1], "20")
        self.assertEqual(command[-1], "match.mp4")
        self.assertIn("-vn", command)
        self.assertIn("-nodisp", command)

    def test_audio_volume_is_clamped_to_ffplay_range(self):
        self.assertEqual(clamp_audio_volume(-1), 0)
        self.assertEqual(clamp_audio_volume(48.6), 49)
        self.assertEqual(clamp_audio_volume(250), 100)

        command = build_ffplay_command("ffplay", Path("match.mp4"), 0, 250)
        self.assertEqual(command[command.index("-volume") + 1], "100")

    def test_ffmpeg_pcm_command_seeks_and_uses_output_device_format(self):
        command = build_ffmpeg_pcm_command(
            "ffmpeg", Path("match.mp4"), 12.3456, 44_100, 2
        )

        self.assertEqual(command[command.index("-ss") + 1], "12.346")
        self.assertEqual(command[command.index("-ar") + 1], "44100")
        self.assertEqual(command[command.index("-ac") + 1], "2")
        self.assertEqual(command[-1], "pipe:1")


if __name__ == "__main__":
    unittest.main()
