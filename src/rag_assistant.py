
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
POLICY_DIR = PROJECT_ROOT / "data" / "policies"


def chunk_text(text, chunk_size=400, overlap=60):
    """
    Split policy text into overlapping chunks.

    Args:
        text: Policy document text.
        chunk_size: Maximum characters per chunk.
        overlap: Number of overlapping characters.

    Returns:
        List of dictionaries containing chunk text and start position.
    """
    chunks = []
    start = 0
    step = chunk_size - overlap

    while start + overlap < len(text):
        chunk = text[start:start + chunk_size]

        chunks.append({
            "start": start,
            "text": chunk
        })

        start += step

    return chunks


def load_policy_documents(chunk_size=400, overlap=60):
    """Load all policy text files and split them into chunks.

    Returns:
        List of policy chunk dictionaries.
    """
    all_chunks = []

    for file_path in sorted(POLICY_DIR.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8").strip()

        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)

        for index, chunk in enumerate(chunks):
            all_chunks.append({
                "source": file_path.name,
                "chunk_id": index,
                "start": chunk["start"],
                "text": chunk["text"]
            })

    return all_chunks


import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction


def create_vector_store(chunks, collection_name="tataplay_policies"):
    """
    Create an in-memory Chroma collection using cosine distance.
    Store policy chunks with their source metadata.
    """
    client = chromadb.Client()

    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    collection = client.create_collection(
        name=collection_name,
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"}
    )

    collection.add(
        ids=[
            f"{chunk['source']}_{chunk['chunk_id']}"
            for chunk in chunks
        ],
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[
            {
                "source": chunk["source"],
                "chunk_id": chunk["chunk_id"],
                "start": chunk["start"]
            }
            for chunk in chunks
        ]
    )

    return collection


def retrieve_policy_chunks(collection, question, k=3):
    """
    Retrieve the top k policy chunks and calculate cosine similarity.
    Similarity is calculated as 1 - cosine distance.
    """
    results = collection.query(
        query_texts=[question],
        n_results=k
    )

    retrieved = []

    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        retrieved.append({
            "source": metadata["source"],
            "similarity": 1 - distance,
            "text": document
        })

    return retrieved

def keyword_search(question, policy_files):
    """
    Retrieve the most relevant policy using TF-IDF keyword matching.
    """
    documents = [
        path.read_text(encoding="utf-8").strip()
        for path in policy_files
    ]

    vectorizer = TfidfVectorizer(stop_words="english")
    document_vectors = vectorizer.fit_transform(documents)
    question_vector = vectorizer.transform([question])

    scores = cosine_similarity(
        question_vector,
        document_vectors
    )[0]

    best_index = scores.argmax()

    return policy_files[best_index].name, scores[best_index]


from langchain_core.messages import SystemMessage, HumanMessage


SIMILARITY_THRESHOLD = 0.32

FALLBACK_RESPONSE = (
    "I could not find this information in the available TataPlay policies."
)



def answer_question(collection, question):
    """
    Answer a policy question using retrieved policy context.
    Refuse to answer when similarity is below the threshold.
    """
    retrieved = retrieve_policy_chunks(collection, question, k=3)

    best_similarity = retrieved[0]["similarity"]

    if best_similarity < SIMILARITY_THRESHOLD:
        return FALLBACK_RESPONSE

    policy_context = "\n\n".join(
        f"[{item['source']}]\n{item['text']}"
        for item in retrieved
    )

    messages = [
        SystemMessage(
            content=(
                "POLICY ASSISTANT. You must answer using only "
                "the supplied policy context. Do not invent facts. "
                "If the context does not contain the answer, "
                "say the information is unavailable."
            )
        ),
        HumanMessage(
            content=(
                f"CONTEXT:\n{policy_context}\n\n"
                f"QUESTION:\n{question}"
            )
        )
    ]

    from llm_client import call_llm

    return call_llm(
        messages,
        temperature=0.0,
        max_tokens=200
    )


import pandas as pd


def evaluate_retrieval(collection):
    """
    Evaluate top-1 and top-3 retrieval accuracy using policy_eval.csv.
    Save individual evaluation results to outputs/rag_eval.csv.
    """
    eval_path = PROJECT_ROOT / "data" / "raw" / "policy_eval.csv"
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    evaluation = pd.read_csv(eval_path)
    results = []

    for _, row in evaluation.iterrows():
        question = row["question"]
        expected_file = row["expected_file"]

        retrieved = retrieve_policy_chunks(collection, question, k=3)

        sources = [item["source"] for item in retrieved]
        similarities = [item["similarity"] for item in retrieved]

        answerable = pd.notna(expected_file)

        top1_correct = (
            answerable and sources[0] == expected_file
        )

        top3_correct = (
            answerable and expected_file in sources
        )

        results.append({
            "question": question,
            "expected_file": expected_file,
            "expected_fact": row["expected_fact"],
            "answerable": answerable,
            "top1_source": sources[0],
            "top1_similarity": similarities[0],
            "top3_sources": " | ".join(sources),
            "top1_correct": top1_correct,
            "top3_correct": top3_correct
        })

    result_df = pd.DataFrame(results)

    answerable_df = result_df[result_df["answerable"]]
    unanswerable_df = result_df[~result_df["answerable"]]

    keyword_correct = 0

    for _, row in answerable_df.iterrows():
        predicted_file, score = keyword_search(
            row["question"],
            sorted(POLICY_DIR.glob("*.txt"))
        )

        if predicted_file == row["expected_file"]:
            keyword_correct += 1

    print(
        "\nKeyword baseline accuracy:",
        f"{keyword_correct}/{len(answerable_df)}"
    )

    print(
        "Semantic top-1 accuracy:",
        f"{answerable_df['top1_correct'].sum()}/{len(answerable_df)}"
    )

    print("\n========== RAG RETRIEVAL EVALUATION ==========")

    print("Total questions:", len(result_df))
    print("Answerable questions:", len(answerable_df))
    print("Unanswerable questions:", len(unanswerable_df))

    print(
        "Top-1 accuracy:",
        f"{answerable_df['top1_correct'].sum()}/{len(answerable_df)}"
    )

    print(
        "Top-3 accuracy:",
        f"{answerable_df['top3_correct'].sum()}/{len(answerable_df)}"
    )

    print("\nAnswerable similarity statistics:")
    print(answerable_df["top1_similarity"].describe())

    print("\nUnanswerable similarity scores:")
    print(
        unanswerable_df[
            ["question", "top1_source", "top1_similarity"]
        ].to_string(index=False)
    )

    output_path = output_dir / "rag_eval.csv"
    result_df.to_csv(output_path, index=False)

    print("\nEvaluation saved to:", output_path)

    return result_df


def compare_chunk_sizes():
    """
    Compare retrieval and answer grounding for two chunk configurations.
    """
    eval_path = PROJECT_ROOT / "data" / "raw" / "policy_eval.csv"
    evaluation = pd.read_csv(eval_path)
    answerable = evaluation[evaluation["expected_file"].notna()]

    configurations = [
        (400, 60),
        (200, 30)
    ]

    print("\n========== CHUNK SIZE COMPARISON ==========")

    for chunk_size, overlap in configurations:
        chunks = load_policy_documents(chunk_size, overlap)

        collection = create_vector_store(
            chunks,
            collection_name=f"policies_{chunk_size}_{overlap}"
        )

        top3_fact_count = 0
        grounded_fact_count = 0

        for _, row in answerable.iterrows():
            question = row["question"]
            expected_fact = str(row["expected_fact"]).lower()

            retrieved = retrieve_policy_chunks(
                collection, question, k=3
            )

            context = " ".join(
                item["text"] for item in retrieved
            ).lower()

            if expected_fact in context:
                top3_fact_count += 1

            response = answer_question(collection, question)

            if expected_fact in response.lower():
                grounded_fact_count += 1

        print(f"\nChunk size: {chunk_size}")
        print("Overlap:", overlap)
        print("Total chunks:", len(chunks))
        print("Top-3 fact retrieval:", f"{top3_fact_count}/12")
        print("Grounded facts:", f"{grounded_fact_count}/12")


if __name__ == "__main__":
    compare_chunk_sizes()