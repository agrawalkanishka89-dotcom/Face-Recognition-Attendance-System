import numpy as np

from src.supabase_client import get_supabase_client


# ---------------------------------
# 1. Save Face Embeddings
# ---------------------------------

def save_embeddings(student_id, embeddings):

    supabase = get_supabase_client()

    records = []

    for embedding in embeddings:

        records.append({
            "student_id": int(student_id),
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


# ---------------------------------
# 2. Load Face Embeddings
# ---------------------------------

def load_embeddings():

    supabase = get_supabase_client()

    response = (
        supabase.table("face_embeddings")
        .select("student_id, embedding")
        .execute()
    )

    if not response.data:

        return None, None

    embeddings = np.array(
        [
            record["embedding"]
            for record in response.data
        ],
        dtype=np.float32
    )

    student_ids = np.array(
        [
            str(record["student_id"])
            for record in response.data
        ]
    )

    return embeddings, student_ids