"""Issue-aware, deterministic officer playbooks; not proof of an actual repair."""
import re

# Explicitly authored guidance selected by predicted department and complaint terms.
# Never claim that real crews have been dispatched or a repair was completed.
PLAYBOOKS = {
    "Water Supply Officer": (
        (r"\b(contaminat\w*|muddy|dirty water|smell\w*|unsafe water)\b",
         "Investigate drinking-water quality",
         ["Arrange a water-quality inspection and sample testing.", "Identify and isolate the contamination source; coordinate safe temporary water provision if required.", "Verify water quality before restoring normal service."]),
        (r"\b(leak\w*|burst|broken (?:water )?(?:main|pipe)|overflow\w*)\b",
         "Investigate and repair a water-line fault",
         ["Locate the affected pipeline and assess the leak or burst.", "Have an authorized utility crew isolate and repair the affected section.", "Verify flow and check for further leaks before closing the case."]),
        (r"\b(disrupt\w*|no water|no running water|low (?:water )?pressure|supply|tap\w*|pump\w*)\b",
         "Restore water supply",
         ["Confirm the outage or low pressure with the water-service team.", "Inspect supply valves, pumps and distribution lines and repair the identified fault.", "Verify restored water flow at the affected area and communicate the outcome."]),
    ),
    "Electricity Officer": (
        (r"\b(spark\w*|exposed (?:electric )?wir\w*|fallen (?:power )?cable|electrocution|fire)\b",
         "Escalate an electrical safety hazard",
         ["Request immediate human review and notify the authorized electricity utility.", "Have qualified personnel secure the hazardous area and inspect the equipment.", "Restore service only after the utility confirms the area is safe."]),
        (r"\b(street\s?light\w*|street lights|bulb\w*)\b",
         "Inspect and restore street lighting",
         ["Identify affected lighting assets and request an authorized inspection.", "Replace or repair failed components as determined by the maintenance crew.", "Confirm lights operate safely and record the repair."]),
        (r"\b(outage\w*|power cuts?|electricity|voltage|transformer|meter\w*)\b",
         "Investigate the electricity service fault",
         ["Confirm the outage or voltage issue with the utility.", "Arrange a qualified crew to diagnose and repair the network or equipment.", "Verify stable service and update affected residents."]),
    ),
    "Road Maintenance Officer": (
        (r"\b(flood\w*|waterlog\w*)\b", "Assess flooded roadway",
         ["Arrange a road-safety inspection and coordinate drainage staff.", "Have the responsible crew address the blockage or drainage fault.", "Verify the road is passable and check for surface damage."]),
        (r"\b(pothole\w*|asphalt|crack\w*|damag\w*|broken|holes|pavement|repair)\b",
         "Inspect and repair road damage",
         ["Record the affected road segment and assess the damage.", "Arrange appropriate temporary traffic protection and road repair by the responsible crew.", "Inspect the repaired surface and confirm safe access before closure."]),
    ),
    "Sanitation Officer": (
        (r"\b(sewag\w*|sewer\w*|drain\w*|drainage)\b", "Clear blocked drainage or sewer",
         ["Inspect the affected drainage system and identify the blockage or overflow.", "Arrange authorized sanitation staff to clear or repair the system.", "Confirm normal drainage and appropriate cleanup."]),
        (r"\b(garbage|rubbish|waste|dustbin\w*|litter|dump\w*|collection)\b", "Restore waste collection and cleanup",
         ["Confirm the missed collection or waste accumulation location.", "Schedule a collection and cleanup crew; investigate the service gap.", "Verify the area is clean and restore regular collection."]),
    ),
    "Building Inspector": (
        (r"\b(unsafe|unstable|crack\w*|collapse\w*|dangerous)\b", "Escalate structural safety inspection",
         ["Request urgent review by a qualified building inspector.", "Assess structural safety and coordinate access restrictions if warranted.", "Document the inspection and required remedial measures."]),
        (r"\b(illegal|unauthori\w*|permit\w*|violation\w*|construction)\b", "Verify construction authorization",
         ["Review permits and approved building plans.", "Arrange a site inspection and document any verified violations.", "Refer findings for the appropriate authorized enforcement or remediation process."]),
    ),
    "Noise Pollution Officer": (
        (r"\b(noise|loud\w*|music|speaker\w*| honk\w*|sound|machinery)\b", "Investigate noise disturbance",
         ["Record the reported source, timing and recurrence.", "Arrange an authorized assessment of noise levels and applicable local standards.", "Work with the responsible party on mitigation and verify the outcome."]),
    ),
    "Public Health Officer": (
        (r"\b(mosquito\w*|stagnant water|pest\w*)\b", "Investigate mosquito breeding",
         ["Inspect the reported breeding sites.", "Coordinate the responsible vector-control team for source reduction and appropriate treatment.", "Reinspect the site and document the findings."]),
        (r"\b(food|poison\w*|contaminat\w*)\b", "Refer food-safety concern for inspection",
         ["Refer the report to authorized food-safety staff.", "Arrange an inspection and appropriate investigation of the reported source.", "Record verified findings and follow-up actions."]),
        (r"\b(outbreak|disease|illness|health hazard|unhygienic|hygiene)\b", "Escalate public-health assessment",
         ["Request qualified public-health review of the reported concern.", "Arrange appropriate site assessment and coordinate responsible service teams.", "Document confirmed findings and recommended follow-up."]),
    ),
    "Parks & Recreation Officer": (
        (r"\b(swing\w*|slide\w*|playground|bench\w*|broken|vandal\w*)\b", "Inspect and repair park equipment",
         ["Identify affected equipment and arrange a safety inspection.", "Have the responsible crew isolate unsafe equipment and repair or replace it.", "Reinspect equipment before reopening it for use."]),
        (r"\b(tree\w*|garden|grass|prun\w*|trimm\w*|park\w*)\b", "Arrange park maintenance",
         ["Inspect the reported park or garden maintenance requirement.", "Schedule appropriate grounds maintenance and repairs.", "Verify work completion and safe public access."]),
    ),
}

DEFAULT_STEPS = ["Confirm the complaint and its location with the indicated service team.",
                 "Arrange an officer assessment and agree on the appropriate corrective work.",
                 "Record verified work and notify the complainant before closing the case."]


def recommend_resolution(result):
    """Return a traceable recommendation, conditioned on ML routing + issue rule."""
    if result["policy"]["needs_review"]:
        return {"title": "Manual triage required", "steps": [
            "Verify the reported issue, location and responsible service.",
            "Have an operator confirm the department before dispatch or repair.",
            "Update the estimated timeline after the review."
        ], "source": "Low-confidence review policy"}
    department = result["department"]
    for pattern, title, steps in PLAYBOOKS.get(department, ()):
        if re.search(pattern, result["text"], flags=re.I):
            return {"title": title, "steps": list(steps), "source": "Department + issue-specific rule"}
    return {"title": "Investigate and plan corrective work",
            "steps": list(DEFAULT_STEPS), "source": "Department-level fallback"}
