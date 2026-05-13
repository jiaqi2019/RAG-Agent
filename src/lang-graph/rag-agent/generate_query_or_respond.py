from langgraph.graph import MessagesState
from langchain.chat_models import init_chat_model
from retrival_tool import retriever_tool
from model.deep_seek import deep_seek_model


def generate_query_or_respond(state: MessagesState):
    """Call the model to generate a response based on the current state. Given
    the question, it will decide to retrieve using the retriever tool, or simply respond to the user.
    """
    response = (
        deep_seek_model
        .bind_tools([retriever_tool]).invoke(state["messages"])
    )
    return {"messages": [response]}

if __name__ == "__main__":
    input = {"messages": [{"role": "user", "content": "hello!"}]}
    generate_query_or_respond(input)["messages"][-1].pretty_print()

    input = {
    "messages": [
        {
            "role": "user",
            "content": "What does Lilian Weng say about types of reward hacking?",
        }
    ]
    }
    generate_query_or_respond(input)["messages"][-1].pretty_print() 
