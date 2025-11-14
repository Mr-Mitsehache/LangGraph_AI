import gradio as gr
from graph.graph import build_graph
from langchain_core.messages import HumanMessage

# โหลด Agent (Graph) ของนาย
graph = build_graph()

# state สำหรับ Gradio
state_memory = {
    "messages": []
}

def chat(user_input):
    global state_memory

    # เพิ่มข้อความ User
    state_memory["messages"] = state_memory["messages"] + [HumanMessage(content=user_input)]

    # รัน Graph
    state_memory = graph.invoke(state_memory)

    # ดึงคำตอบ
    ai_msg = state_memory["messages"][-1].content

    return ai_msg

# สร้าง UI
with gr.Blocks(title="Softnix Agent") as demo:
    gr.Markdown("""
    # 🧠 Softnix Agent — LangGraph + Gemini
    รองรับ Normal, Tool, RAG, Task-Planning
    """)

    chatbot = gr.Chatbot(height=420)
    user_in = gr.Textbox(label="ถามฉันสิ...", placeholder="พิมพ์ข้อความที่นี่ แล้วกด Enter")

    def respond(message, chat_history):
        answer = chat(message)
        chat_history.append((message, answer))
        return "", chat_history

    user_in.submit(respond, [user_in, chatbot], [user_in, chatbot])

demo.launch()
