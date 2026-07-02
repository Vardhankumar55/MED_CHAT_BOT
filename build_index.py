from sentence_transformers import SentenceTransformer
import chromadb
from datasets import load_dataset


DB_PATH='./chroma_db'
DATASET_NAME='medmcqa'
EMBEDDING_MODEL='all-MiniLM-L6-v2'
def build_index():
    print(f'fetching dataset ',{DATASET_NAME},' from Hugging Face')
    #this fetches dataset from internet
    dataset=load_dataset(DATASET_NAME,split='train').select(range(5000))
    embedder=SentenceTransformer(EMBEDDING_MODEL)
    client=chromadb.PersistentClient(path=DB_PATH)
    collection=client.get_or_create_collection(name="medical_qa",metadata={"hnsw:space":"cosine"})
    batch_size=500
    for i in range(0,len(dataset),batch_size):
        batch=dataset[i:i+batch_size]
        documents=[]
        metadatas=[]
        for q,exp,sub in zip(batch["question"],batch["exp"],batch["subject_name"]):
            explanation=exp if exp else "No detailed explanation provided."
            doc_text=f"Subject: {sub} \nQuestion: {q}\nExplanation: {explanation}"
            documents.append(doc_text)
            metadatas.append({"question":q,"subject":sub})
        ids=[f"id_{j}" for j in range(i,i+len(documents))]
        embeddings=embedder.encode(documents).tolist()
        collection.add(embeddings=embeddings,documents=documents,metadatas=metadatas,ids=ids)
        print(f"processed {i+len(documents)} items...")
if __name__== "__main__":
    build_index()