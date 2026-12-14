
import unittest
from unittest.mock import patch, Mock

from EmotionDetection import emotion_detector


class TestEmotionDetector(unittest.TestCase):

    def setUp(self):
        self.emotions = {
            "anger": 0.01,
            "disgust": 0.02,
            "fear": 0.03,
            "joy": 0.90,
            "sadness": 0.04
        }

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_joy(self, mock_post):
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "emotionPredictions": [{"emotion": self.emotions}]
        }
        mock_post.return_value = mock_response

        result = emotion_detector("I am happy")
        self.assertEqual(result["dominant_emotion"], "joy")

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_anger(self, mock_post):
        emotions = self.emotions.copy()
        emotions["anger"] = 0.90
        emotions["joy"] = 0.01

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "emotionPredictions": [{"emotion": emotions}]
        }
        mock_post.return_value = mock_response

        result = emotion_detector("I am angry")
        self.assertEqual(result["dominant_emotion"], "anger")

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_sadness(self, mock_post):
        emotions = self.emotions.copy()
        emotions["sadness"] = 0.90
        emotions["joy"] = 0.01

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "emotionPredictions": [{"emotion": emotions}]
        }
        mock_post.return_value = mock_response

        result = emotion_detector("I am sad")
        self.assertEqual(result["dominant_emotion"], "sadness")

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_fear(self, mock_post):
        emotions = self.emotions.copy()
        emotions["fear"] = 0.90
        emotions["joy"] = 0.01

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "emotionPredictions": [{"emotion": emotions}]
        }
        mock_post.return_value = mock_response

        result = emotion_detector("I am afraid")
        self.assertEqual(result["dominant_emotion"], "fear")

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_disgust(self, mock_post):
        emotions = self.emotions.copy()
        emotions["disgust"] = 0.90
        emotions["joy"] = 0.01

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "emotionPredictions": [{"emotion": emotions}]
        }
        mock_post.return_value = mock_response

        result = emotion_detector("This is disgusting")
        self.assertEqual(result["dominant_emotion"], "disgust")

    def test_empty_input(self):
        result = emotion_detector("")
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
