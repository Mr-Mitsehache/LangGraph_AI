from langchain_core.messages import AIMessage

def finish_node(state):
    all_steps = state["all_results"]
    final_answer = "\n\n".join(all_steps)

    # ส่งผลขั้นสุดท้ายกลับใน messages
    return {
        "messages": state["messages"] + [AIMessage(content=final_answer)]
    }
