import chromadb
from sentence_transformers import SentenceTransformer
from transformers import pipeline

class MedicalRAG:
    def __init__(self):
        self.client=chromadb.PersistentClient(path="./chroma_db")
        self.collection=self.client.get_collection(name="medical_qa")
        self.embedder=SentenceTransformer("all-MiniLM-L6-v2")
        self.generator=pipeline("text-generation",model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",device_map="auto")
    def generate_answer(self,query):
        query_emb=self.embedder.encode([query]).tolist()
        res=self.collection.query(query_embeddings=query_emb,n_results=3)
        context="\n\n".join(res['documents'][0]) if res["documents"] else ""
        messages=[
            {"role": "system","content":"Answer the query based on  ONLY on the context provided."},
            {"role":"user","content":f"Context:\n{context}\n\nQuestion:{query}"}
        ]
        prompt=self.generator.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        #Generate answer
        output=self.generator(prompt,max_new_tokens=256,temperature=0.7)
        return output[0]["generated_text"][len(prompt):].strip()

