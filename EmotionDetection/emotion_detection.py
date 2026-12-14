
"""Emotion detection using the IBM Watson NLP service."""

import requests


def emotion_detector(text_to_analyze):
    """Analyze text and return emotion scores and the dominant emotion."""

    if not text_to_analyze or not text_to_analyze.strip():
        return None

    url = (
        "https://sn-watson-emotion.labs.skills.network/"
        "v1/watson.runtime.nlp.v1/NlpService/EmotionPredict"
    )

    headers = {
        "grpc-metadata-mm-model-id":
            "emotion_aggregated-workflow_lang_en_stock"
    }

    payload = {
        "raw_document": {
            "text": text_to_analyze
        }
    }

    try:
        response = requests.post(
            url,
            json=payload,
            headers=headers,
            timeout=8
        )

        if response.status_code != 200:
            return None

        result = response.json()
        emotions = result["emotionPredictions"][0]["emotion"]

        required_emotions = [
            "anger",
            "disgust",
            "fear",
            "joy",
            "sadness"
        ]

        scores = {
            emotion: emotions[emotion]
            for emotion in required_emotions
        }

        dominant_emotion = max(scores, key=scores.get)
        scores["dominant_emotion"] = dominant_emotion

        return scores

    except requests.RequestException:
        return None
    except (KeyError, IndexError, ValueError, TypeError):
        return None
