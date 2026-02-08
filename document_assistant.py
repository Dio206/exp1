import json
import os
import requests
from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from pypdf import PdfReader
from docx import Document as DocxDocument

class DocumentAssistant:
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2', ollama_model: str = 'llama3'):
        self.embedder = SentenceTransformer(model_name)
        self.ollama_model = ollama_model
        self.chunks = []
        self.embeddings = []

    #Извлекает текстовое содержимое из файлов форматов PDF и DOCX
    def _extract_text(self, file_path: str) -> str: 
        text = ""
        ext = os.path.splitext(file_path)[1].lower()
        if ext == '.pdf':
            reader = PdfReader(file_path)
            for page in reader.pages:
                text += page.extract_text() + " "
        elif ext == '.docx':
            doc = DocxDocument(file_path)
            for para in doc.paragraphs:
                text += para.text + "\n"
        return text

    
    #Выполняет чтение, разбиение документов на чанки и их векторную индексацию
    def index_documents(self, file_paths: List[str], chunk_size: int = 500, chunk_overlap: int = 50):
        all_text = ""
        for path in file_paths:
            all_text += self._extract_text(path)

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        self.chunks = text_splitter.split_text(all_text)
        self.embeddings = self.embedder.encode(self.chunks)

    
    #Поиск релевантных фрагментов и генерация ответа через локальную LLM Ollama
    def answer_query(self, query: str, k: int = 5) -> str:
        query_embedding = self.embedder.encode([query])
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]
        
        top_indices = similarities.argsort()[-k:][::-1]
        retrieved_chunks = [self.chunks[i] for i in top_indices]

        context = "\n---\n".join(retrieved_chunks)
        prompt = f"Используй только следующие фрагменты документов для ответа:\n{context}\n\nВопрос: {query}\nОтвет:"

        try:
            response = requests.post('http://localhost:11434/api/generate', 
                json={
                    "model": self.ollama_model,
                    "prompt": prompt,
                    "stream": False
                })
            return response.json().get('response', 'Ошибка получения ответа')
        except Exception as e:
            return f"Ошибка при вызове Ollama: {e}"

if __name__ == "__main__":
    files = ["A9RD3D4.pdf", "Polzovatelskoe_soglashenie.pdf", "University Success.docx"]
    assistant = DocumentAssistant()
    
    assistant.index_documents(files)
    
    questions = [
        "О чем это пользовательское соглашение?",
        "Какие основные правила успеха в университете?"
    ]
    
    results = []
    for q in questions:
        answer = assistant.answer_query(q)
        results.append({"query": q, "answer": answer})

    with open('results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)