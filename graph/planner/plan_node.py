from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from ..nodes import llm_model, call_llm_with_messages

def plan_node(state):
    user_query = state["messages"][-1].content

    system = SystemMessage(
        content=(
            "คุณคือผู้ช่วย AI ที่ช่วยวางแผนการทำงานเป็นขั้นตอนอย่างละเอียด "
            "เช่น การเขียนบทความ การทำรายงาน หรือการทำงานที่ต้องแบ่งเป็นหลายส่วน "
            "ให้สร้างแผนเป็นลิสต์ step โดยสั้น กระชับ และเรียงลำดับงานให้ถูกต้อง"
        )
    )

    messages = [system, HumanMessage(content=f"งานคือ: {user_query}")]
    ai = llm_model.invoke("\n".join(m.content for m in messages))

    # แปลงผลให้กลายเป็น list step
    steps = []
    for line in ai.content.split("\n"):
        if line.strip():
            steps.append(line.strip("•- ").strip())

    return {
        "plan": steps,
        "current_step": 0,
        "all_results": [],
        "messages": state["messages"],
    }
