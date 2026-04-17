import logging
import sys
import os
from src.screening.schema_routing import (
    validate_schema_routing,
    route_vessel_candidate,
    evaluate_chi_review_policy,
    get_schema_top_k
)

def run_routing_trace():
    run_dir = "reports/prebaseline_fixes/run_vessel_chi"
    os.makedirs(run_dir, exist_ok=True)
    trace_file = os.path.join(run_dir, "routing_trace.md")
    
    # Setup Logger
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format='%(levelname)s - %(message)s')
    
    trace_log = ["# Bank-Grade Decision Engine Routing Trace\n"]
    def log(msg):
        logger.info(msg)
        trace_log.append(f"{msg}\n")
        
    log("## Trace 1: Schema Validation (Empty vs LegalEntity vs Person)")
    
    try:
        log("Testing `validate_schema_routing(None)` -> Expect ValueError")
        validate_schema_routing(None)
    except ValueError as e:
        log(f"  [PASS] Blocked: {e}")
        
    try:
        log("Testing `validate_schema_routing('LegalEntity')` -> Expect ValueError")
        validate_schema_routing("LegalEntity")
    except ValueError as e:
        log(f"  [PASS] Blocked: {e}")
        
    log("Testing `validate_schema_routing('Person')` -> Expect SUCCESS")
    validate_schema_routing("Person")
    log(f"  [PASS] Allowed. Top-K assigned: {get_schema_top_k('Person')}\n")


    log("## Trace 2: Vessel Identifier Routing")
    v_queries = ["Eastern Glory", "IMO 9214276", "imo9214276"]
    for q in v_queries:
        log(f"Testing `route_vessel_candidate('{q}')`:")
        res = route_vessel_candidate(q)
        log(f"  [RESULT] Route taken: {res['route']} | Value mapped: {res['value']}")
    log("")
    
    
    log("## Trace 3: CHI Review-Only Engine Policy")
    queries = [
        {"desc": "Pure Latin Query", "q_script": "LAT", "c_script": "LAT"},
        {"desc": "Pure Chinese Query", "q_script": "CHI", "c_script": "CHI"},
        {"desc": "Mixed Query (LAT+CHI)", "q_script": "LAT,CHI", "c_script": "LAT"},
        {"desc": "Latin Query matching CHI candidate", "q_script": "LAT", "c_script": "CHI,LAT"}
    ]
    
    for q in queries:
        log(f"Testing Policy for '{q['desc']}' (Q_Script={q['q_script']}, C_Script={q['c_script']}):")
        res = evaluate_chi_review_policy(q['q_script'], q['c_script'])
        log(f"  [RESULT] Status: {res['status']}")
        log(f"  [RESULT] Auto-Approve Eligible: {res['auto_approve_eligible']}")
        if not res['auto_approve_eligible']:
            log(f"  [RESULT] Hard-Gate Reason: {res['reason']}")
            
    with open(trace_file, "w") as f:
        f.writelines(trace_log)
        
    logger.info(f"\nTrace complete. Saved to {trace_file}")

if __name__ == "__main__":
    run_routing_trace()
