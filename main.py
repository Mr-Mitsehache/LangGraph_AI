from graph.graph import build_graph
from langchain_core.messages import HumanMessage

graph = build_graph()

# เริ่มต้น state ที่สมบูรณ์
state = {
    "messages": []
}

while True:
    user_input = input("You: ")

    # เพิ่มข้อความใหม่ลง state
    state["messages"] = state["messages"] + [HumanMessage(content=user_input)]

    # ส่ง state ให้ graph
    state = graph.invoke(state)

    # ดึงคำตอบล่าสุด
    ai_msg = state["messages"][-1]
    print("AI:", ai_msg.content)
