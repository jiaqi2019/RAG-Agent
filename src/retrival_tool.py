from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.tools import tool
from process_doc import doc_splits

# 1. vector store and local embeddings
vectorstore = InMemoryVectorStore.from_documents(
    documents=doc_splits,
    embedding=HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
    ),
)
retriever = vectorstore.as_retriever()


# 2. Create a retriever tool


@tool
def retrieve_blog_posts(query: str) -> str:
    """Search and return information about Lilian Weng blog posts."""
    docs = retriever.invoke(query)
    return "\n\n".join([doc.page_content for doc in docs])


retriever_tool = retrieve_blog_posts


if __name__ == "__main__":
  res = retriever_tool.invoke({"query": "types of reward hacking"})
  print(res)
