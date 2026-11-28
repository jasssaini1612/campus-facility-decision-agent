import os
from dotenv import load_dotenv

from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun

from facility_rag import vector_store

load_dotenv()

# Tool to give our AI Agent capability to search the internet (e.g., vendor rates, weather alerts, equipment specs)
web_search_tool = DuckDuckGoSearchRun()


@tool
def classify_incident_priority(issue_description: str, affected_area: str) -> str:
    """
    Classifies a campus facility maintenance issue into a severity level (P1-P4)
    and returns the required SLA response time and escalation team.

    Input Parameters:
    issue_description (str) - Brief description of the facility problem, e.g.
        "main power breaker tripped", "server room AC stopped cooling",
        "water pipe leaking near electrical panel", "broken classroom chair".
    affected_area (str) - Campus location affected, e.g. "Server Room",
        "Academic Block A", "Chemistry Lab", "Hostel Block 2", "Admin Office".

    Returns:
    A structured assessment with Priority Level (P1 Critical, P2 High, P3 Medium, P4 Low),
    target response SLA, and immediate safety/escalation instructions.

    Example: classify_incident_priority(issue_description="AC failure", affected_area="Server Room")
    """
    desc = issue_description.lower()
    area = affected_area.lower()

    if any(k in desc for k in ["fire", "smoke", "spark", "gas leak", "flood", "burst", "power outage", "short circuit"]) or (
        "server" in area and any(k in desc for k in ["ac", "cooling", "overheat", "temperature"])
    ):
        return (
            "Priority: P1 (Critical) | Response SLA: 15 minutes | "
            "Action: Isolate hazard immediately, evacuate affected zone if unsafe, and alert Chief Campus Engineer & Safety Officer."
        )
    elif any(k in desc for k in ["ac", "hvac", "water", "leak", "wifi", "network", "elevator", "lift", "generator"]):
        return (
            "Priority: P2 (High) | Response SLA: 2 hours | "
            "Action: Dispatch on-duty technician, log work order, and notify Facility Supervisor."
        )
    elif any(k in desc for k in ["light", "fan", "projector", "door", "lock", "plumbing", "sink"]):
        return (
            "Priority: P3 (Medium) | Response SLA: 24 hours | "
            "Action: Schedule routine maintenance technician during standard campus working hours."
        )
    else:
        return (
            "Priority: P4 (Low) | Response SLA: 72 hours | "
            "Action: Add to scheduled preventive/cosmetic maintenance queue."
        )


@tool
def check_budget_approval(estimated_cost_inr: int, category: str) -> str:
    """
    Checks campus facility budget authorization rules and tells which authority
    must approve a repair or procurement based on the estimated cost in INR.

    Input Parameters:
    estimated_cost_inr (int) - Estimated repair or equipment cost in Indian Rupees (INR),
        e.g. 8000, 35000, 120000.
    category (str) - Maintenance domain, e.g. "Electrical", "HVAC", "Plumbing", "IT/Network", "Civil".

    Returns:
    Approval tier, required sign-off authority, and procurement workflow instructions.

    Example: check_budget_approval(estimated_cost_inr=45000, category="HVAC")
    """
    if estimated_cost_inr <= 10000:
        return f"Category: {category} | Amount: ₹{estimated_cost_inr:,} | Tier 1: Auto-approved by Junior Facility Engineer (petty maintenance fund)."
    elif estimated_cost_inr <= 50000:
        return f"Category: {category} | Amount: ₹{estimated_cost_inr:,} | Tier 2: Requires Facility Manager approval and 2 vendor quotes."
    elif estimated_cost_inr <= 200000:
        return f"Category: {category} | Amount: ₹{estimated_cost_inr:,} | Tier 3: Requires Estate Officer & Finance Dean approval with formal comparative statement."
    else:
        return f"Category: {category} | Amount: ₹{estimated_cost_inr:,} | Tier 4: Requires Registrar & Campus Purchase Committee approval (tender/e-procurement)."


@tool
def get_facility_sop_data(query: str) -> str:
    """
    Retrieves relevant sections of the Campus Facility Infrastructure SOP & Maintenance Handbook
    via vector similarity search.

    Input Parameters:
    query (str) - A facility topic or policy keyword to search for, e.g.
        "electrical safety", "HVAC server room", "escalation matrix", "preventive maintenance",
        "water leak procedure", "SLA response time". Keep it as a topic phrase, not an instruction.

    Returns:
    Matching SOP text chunks from the campus facility handbook.

    Example: get_facility_sop_data(query="HVAC server room")
    """
    response = vector_store.similarity_search(query, k=3)
    return "\n\n".join([doc.page_content for doc in response])


if __name__ == "__main__":
    print("--- Testing Web Search Tool ---")
    print(web_search_tool.invoke("standard server room temperature ASHRAE guidelines"))

    print("\n--- Testing Priority Classification Tool ---")
    print(classify_incident_priority.invoke({"issue_description": "AC failure", "affected_area": "Server Room"}))

    print("\n--- Testing Budget Approval Tool ---")
    print(check_budget_approval.invoke({"estimated_cost_inr": 45000, "category": "HVAC"}))

    print("\n--- Testing Facility SOP RAG Tool ---")
    print(get_facility_sop_data.invoke({"query": "escalation matrix"}))
