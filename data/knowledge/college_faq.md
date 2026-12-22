# MIT-WPU Generative AI Lab: Practical Exam Notes (sample knowledge file)

## Exam logistics
- The lab practical exam carries 15 marks: LCA1 (Assignments 1, 2, 3) = 5 marks, LCA2 (Assignments 4, 5, 6) = 5 marks, LCA3 (Assignments 7, 8 and exam) = 5 marks.
- Students must show each implementation running and answer viva questions on theory.
- All assignments must be demonstrated in offline mode on the student's own laptop.

## Software used
- Python 3.10, Keras 3 with TensorFlow 2.18 for Labs 1 and 2.
- Hugging Face Transformers for Labs 3 and 4.
- Ollama runs the local LLM Qwen2.5-3B (3 billion parameters) for Labs 4 to 8.
- ChromaDB is the vector database and all-MiniLM-L6-v2 (384-dimensional embeddings) is the embedding model for Lab 8.
- Langflow 1.13 is the visual builder for agents in Labs 6, 7 and 8.

## Viva tips
- Be ready to explain the difference between an autoencoder and a VAE: the VAE learns a distribution and adds a KL-divergence term.
- For RAG, explain the two stages: retrieval (embed the query, find nearest chunks) and generation (LLM answers using those chunks).
