from pypdf import PdfReader

#open file 
reader = PdfReader("Sample_txt.pdf")

print("pdf loaded successfully")

#Count and display the total number of pages in the PDF
print(len(reader.pages))

#Acess the first page of the pdf 
page = reader.pages[0]

#extract the text from the page 
text = page.extract_text()

print(text)

#split the text to chunk 
chunks = text.split("\n")

print(chunks)
print(len(chunks))

from sentence_transformers import SentenceTransformer

#load the embedding model 
model = SentenceTransformer("all-MiniLM-L6-v2")

#convert chunk into embeddings
embeddings = model.encode(chunks)

#display total embeddings created
print(len(embeddings))

print(embeddings[0])

print(len(embeddings[0]))

#Ask a question 
question = input("Ask a question: ")

#convert question into an embedding 
question_embedding = model.encode([question])

from sklearn.metrics.pairwise import cosine_similarity

#compare question with all chunk embeddings 
similarities = cosine_similarity(question_embedding, embeddings)

#find most similar chunk 
best_match_index = similarities.argmax()

#Retrieve the most similar chunk 
best_chunk = chunks[best_match_index]

print("\nMost Relevent chunk: ")
print(best_chunk)


