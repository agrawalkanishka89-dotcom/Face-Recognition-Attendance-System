import numpy as np
import math

from src.supabase_client import get_supabase_client
from src.database import get_organization_id, get_students


# Duplicate detection thresholds
SIMILARITY_THRESHOLD = 0.70
MINIMUM_MARGIN = 0.05


def save_embeddings(student_id, embeddings):

    supabase = get_supabase_client()
    organization_id = get_organization_id()

    records = []

    for embedding in embeddings:

        records.append({
            "student_id": int(student_id),
            "organization_id": organization_id,
            "embedding": np.asarray(
                embedding,
                dtype=np.float32
            ).tolist()
        })

    if records:

        supabase.table("face_embeddings").insert(
            records
        ).execute()

    print("Face embeddings saved successfully!")


def load_embeddings():

    supabase = get_supabase_client()
    organization_id = get_organization_id()

    response = (
        supabase.table("face_embeddings")
        .select("student_id, embedding")
        .eq("organization_id", organization_id)
        .execute()
    )

    if not response.data:
        return None, None

    embeddings = np.array(
        [record["embedding"] for record in response.data],
        dtype=np.float32
    )

    student_ids = np.array(
        [str(record["student_id"]) for record in response.data]
    )

    return embeddings, student_ids


def find_duplicate_face(new_embeddings):

    """
    Checks whether newly captured face embeddings
    already belong to an existing person.

    Returns duplicate person's details if found.
    Otherwise returns None.
    """

    if new_embeddings is None or len(new_embeddings) == 0:
        return None

    saved_embeddings, saved_ids = load_embeddings()

    if saved_embeddings is None or saved_ids is None:
        return None

    new_embeddings = np.asarray(
        new_embeddings,
        dtype=np.float32
    )

    saved_embeddings = np.asarray(
        saved_embeddings,
        dtype=np.float32
    )

    saved_ids = saved_ids.astype(str)

    # Normalize embeddings for cosine similarity
    new_norms = np.linalg.norm(
        new_embeddings,
        axis=1,
        keepdims=True
    )

    saved_norms = np.linalg.norm(
        saved_embeddings,
        axis=1,
        keepdims=True
    )

    new_embeddings = new_embeddings / np.maximum(
        new_norms,
        1e-10
    )

    saved_embeddings = saved_embeddings / np.maximum(
        saved_norms,
        1e-10
    )

    # Get existing students
    students_df = get_students()

    student_names = dict(
        zip(
            students_df["ID"].astype(str),
            students_df["Name"].astype(str)
        )
    )

    # Count how many new samples match each existing person
    match_counts = {}
    match_scores = {}

    for new_embedding in new_embeddings:

        similarities = saved_embeddings @ new_embedding

        student_scores = {}

        for student_id in np.unique(saved_ids):

            student_similarities = similarities[
                saved_ids == student_id
            ]

            student_scores[student_id] = float(
                np.max(student_similarities)
            )

        sorted_scores = sorted(
            student_scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        if not sorted_scores:
            continue

        best_id, best_score = sorted_scores[0]

        # Similarity threshold
        if best_score < SIMILARITY_THRESHOLD:
            continue

        # Minimum difference from second-best person
        if len(sorted_scores) > 1:

            second_score = sorted_scores[1][1]

            if best_score - second_score < MINIMUM_MARGIN:
                continue

        match_counts[best_id] = (
            match_counts.get(best_id, 0) + 1
        )

        match_scores.setdefault(best_id, []).append(
            best_score
        )

    if not match_counts:
        return None

    # Find the person with maximum matching samples
    best_id = max(
        match_counts,
        key=match_counts.get
    )

    total_samples = len(new_embeddings)

    required_matches = max(
        3,
        math.ceil(total_samples * 0.20)
    )

    matched_samples = match_counts[best_id]

    # Require sufficient matching samples
    if matched_samples < required_matches:
        return None

    return {
        "student_id": best_id,
        "name": student_names.get(best_id, "Unknown"),
        "matched_samples": matched_samples,
        "total_samples": total_samples,
        "average_similarity": float(
            np.mean(match_scores[best_id])
        )
    }