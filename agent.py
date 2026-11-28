from langchain.agents import create_agent

import gradio as gr

from llm import create_llm
from facility_tools import (
    web_search_tool,
    classify_incident_priority,
    check_budget_approval,
    get_facility_sop_data,
)
from system_prompt import SYSTEM_PROMPT_LOCAL_TOOLS

from dotenv import load_dotenv

load_dotenv()

tools = [
    web_search_tool,
    classify_incident_priority,
    check_budget_approval,
    get_facility_sop_data,
]

llm = create_llm()

SYSTEM_PROMPT = SYSTEM_PROMPT_LOCAL_TOOLS

facility_agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=SYSTEM_PROMPT,
)


def run_agent(issue_description: str, affected_area: str, estimated_cost: str = ""):
    cost_part = (
        f"Estimated repair/procurement cost is ₹{estimated_cost}."
        if str(estimated_cost).strip()
        else "No estimated cost provided yet."
    )

    user_prompt = (
        f"Facility issue: {issue_description}. "
        f"Affected campus area/zone: {affected_area}. "
        f"{cost_part} "
        f"Classify the incident priority and SLA, check relevant campus SOPs "
        f"and escalation rules, verify budget approval requirements if applicable, "
        f"and provide clear, actionable decision-support guidance."
    )

    response = facility_agent.invoke(
        {"messages": [{"role": "user", "content": user_prompt}]}
    )

    print("\n\n\nACTUAL RESPONSE WITH TOOLS\n\n\n", response)

    return response["messages"][-1].content


def deploy_agent():
    with gr.Blocks(title="Campus Facility Decision-Support Agent") as iface:
        gr.Markdown("## Campus Facility Decision-Support Agent")
        gr.Markdown(
            "Triages campus infrastructure incidents, checks facility SOPs and escalation rules, "
            "and verifies budget approval tiers."
        )

        issue_description = gr.Textbox(
            label="Facility Issue / Incident Description",
            placeholder="Server room AC stopped cooling and temperature is rising",
        )
        affected_area = gr.Textbox(
            label="Affected Campus Area / Building",
            placeholder="Server Room / Academic Block A",
        )
        estimated_cost = gr.Textbox(
            label="Estimated Repair / Equipment Cost (INR - Optional)",
            placeholder="45000",
        )

        analyze_btn = gr.Button("Analyze Incident", variant="primary")
        output = gr.Textbox(label="Decision-Support Recommendation", lines=20)

        analyze_btn.click(
            fn=run_agent,
            inputs=[issue_description, affected_area, estimated_cost],
            outputs=output,
        )

    iface.launch()


if __name__ == "__main__":
    # response = run_agent(
    #     "AC failure",
    #     "Server Room",
    #     "45000",
    # )
    # print("\nCLEAN RESPONSE\n")
    # print(response)

    deploy_agent()
