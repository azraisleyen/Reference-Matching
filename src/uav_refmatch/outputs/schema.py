"""Read current instance lists and historical single-box records uniformly."""


def detections_of(prediction):
    if prediction.get("detections"):
        return prediction["detections"]
    if prediction.get("status") == "FOUND" and prediction.get("bbox_xyxy") is not None:
        return [
            dict(
                candidate_index=prediction.get("matched_candidate_index"),
                instance_id=prediction.get("instance_id"),
                bbox_xyxy=prediction["bbox_xyxy"],
                matched_memory_id=prediction.get("matched_memory_id"),
                dino_cosine=prediction.get("dino_cosine"),
                geometry=prediction.get("geometry"),
                memory_confirmation_attempted=prediction.get(
                    "memory_confirmation_attempted", False
                ),
            )
        ]
    return []


def memory_call_count(prediction):
    if prediction.get("detections"):
        return sum(
            int(d.get("memory_confirmation_attempted", False)) for d in prediction["detections"]
        )
    return int(prediction.get("memory_confirmation_attempted", False))
