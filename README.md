# Document Assistant (RAG)

Простой ассистент для поиска информации в документах (PDF, DOCX) с использованием локальной языковой модели.

### Технологии
* **Sentence-Transformers**: Генерация эмбеддингов (модель `all-MiniLM-L6-v2`).
* **LangChain**: Разбиение текста на смысловые фрагменты.
* **Ollama**: Локальный запуск LLM (Llama 3) для генерации ответов.
* **Scikit-learn**: Поиск релевантных фрагментов через косинусное сходство.

### Запуск
1. Убедитесь, что Ollama запущена и модель загружена: `ollama run llama3`.
2. Установите зависимости: `pip install sentence-transformers scikit-learn langchain-text-splitters pypdf python-docx requests`.
3. Запуск скрипта: `python document_assistant.py`.