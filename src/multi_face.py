"""Multi-face selection and simple identity assignment."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

from src.utils import FaceLandmarks, euclidean_distance


def select_primary_face(landmarks_list: Sequence[FaceLandmarks]) -> Optional[FaceLandmarks]:
    if not landmarks_list:
        return None
    return max(
        landmarks_list,
        key=lambda face: max(face.bbox[2], 1) * max(face.bbox[3], 1),
    )


def assign_face_ids(
    faces: Sequence[FaceLandmarks],
    previous_centers: Dict[int, Tuple[float, float]],
    max_distance: float = 120.0,
) -> Tuple[List[FaceLandmarks], Dict[int, Tuple[float, float]]]:
    next_centers: Dict[int, Tuple[float, float]] = {}
    used_previous: Set[int] = set()
    next_id = max(previous_centers.keys(), default=-1) + 1
    assigned: List[FaceLandmarks] = []

    for face in faces:
        center = (face.bbox[0] + face.bbox[2] / 2.0, face.bbox[1] + face.bbox[3] / 2.0)
        chosen_id = None
        chosen_distance = float("inf")
        for face_id, prev_center in previous_centers.items():
            if face_id in used_previous:
                continue
            distance = euclidean_distance(center, prev_center)
            if distance < chosen_distance and distance <= max_distance:
                chosen_id = face_id
                chosen_distance = distance
        if chosen_id is None:
            chosen_id = next_id
            next_id += 1
        used_previous.add(chosen_id)
        face.face_id = chosen_id
        next_centers[chosen_id] = center
        assigned.append(face)
    return assigned, next_centers
