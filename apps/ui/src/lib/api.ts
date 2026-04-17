const API_BASE =
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000/api/v1";

// ----------------------------
// Types
// ----------------------------
export type ReviewStatus = "OPEN" | "IN_REVIEW" | "CLEARED" | "REJECTED";
export type Decision = "MATCH" | "PARTIAL_MATCH" | "NO_MATCH";
export type RiskLevel = "HIGH" | "MEDIUM" | "LOW";

export interface CandidateHit {
  person_id: string;
  matched_name: string;
  dataset?: string;
  lexical_similarity: number;
  semantic_similarity: number;
  fuzzy_score: number;
  decision: Decision;
  is_alias?: boolean;
  alias_type?: string;
  primary_name?: string;
  collection_source?: string;
}

export interface VerifyNameResponse {
  query: Record<string, unknown>;
  decision: Decision;
  risk_level: RiskLevel;
  top_hits: CandidateHit[];
  explanation: Record<string, unknown>;
  case_id?: number;
  matches?: CandidateHit[];
}

export interface ApiErrorResponse {
  error_code: string;
  message: string;
  details?: Record<string, any>;
  request_id?: string;
}

export interface CaseResponse {
  id: number;
  full_name: string;
  country?: string;
  decision: Decision;
  risk_level: RiskLevel;

  review_status: ReviewStatus;
  reviewed_by?: string | null;
  reviewed_at?: string | null;

  final_decision?: Decision | null;
  final_risk_level?: RiskLevel | null;

  created_at: string;

  request_json: Record<string, unknown>;
  response_json: Record<string, unknown>;
}

export interface TimelineReview {
  case_id?: number | string;
  status?: ReviewStatus | string;
  final_decision?: Decision | null;
  final_risk_level?: RiskLevel | null;
  reason?: string | null;
  reviewed_by?: string | null;
  reviewed_at?: string | null;
  updated_at?: string | null;
}

export interface TimelineNote {
  id: number | string;
  case_id?: number | string;
  note: string;
  author?: string | null;
  created_at: string;
}

export interface TimelineResponse {
  case: CaseResponse | null;
  review: TimelineReview | null;
  notes: TimelineNote[];
}

// Backend /cases returns an array. Keep wrapper support as fallback.
type CasesListResponse =
  | CaseResponse[]
  | {
      cases?: CaseResponse[];
      items?: CaseResponse[];
      data?: CaseResponse[];
      [key: string]: unknown;
    };

// ----------------------------
// Helpers
// ----------------------------
async function jsonOrText(res: Response) {
  const ct = res.headers.get("content-type") || "";
  if (ct.includes("application/json")) return res.json();
  return res.text();
}

function httpError(res: Response, body: unknown) {
  const err = body as ApiErrorResponse;
  const msg = err?.message || (body as any)?.detail || res.statusText || "Request failed";
  const code = err?.error_code || "UNKNOWN_ERROR";
  
  const error = new Error(`${msg} (${code})`);
  (error as any).code = code;
  (error as any).status = res.status;
  (error as any).details = err?.details;
  return error;
}

// ----------------------------
// API
// ----------------------------
export interface VerifyNamePayload {
  full_name: string;
  country: string; // ISO-2 (e.g., "lk", "us")
  top_k: number;
}

export async function verifyName(
  payload: VerifyNamePayload
): Promise<VerifyNameResponse> {
  const res = await fetch(`${API_BASE}/verify-name`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  const body = await jsonOrText(res);
  if (!res.ok) throw httpError(res, body);
  return body as VerifyNameResponse;
}

export async function listCases(limit: number = 50): Promise<CaseResponse[]> {
  const res = await fetch(`${API_BASE}/cases?limit=${limit}`);
  const body = await jsonOrText(res);
  if (!res.ok) throw httpError(res, body);

  const data = body as CasesListResponse;

  // Your backend format
  if (Array.isArray(data)) return data;

  // fallback formats
  const cases = (data as any).cases || (data as any).items || (data as any).data || [];
  return Array.isArray(cases) ? cases : [];
}

export async function getLatestCase(): Promise<CaseResponse | null> {
  const cases = await listCases(1);
  return cases.length ? cases[0] : null;
}

export async function getCaseById(caseId: string | number): Promise<CaseResponse> {
  const res = await fetch(`${API_BASE}/cases/${caseId}`);
  const body = await jsonOrText(res);
  if (!res.ok) throw httpError(res, body);
  return body as CaseResponse;
}

export async function getCaseTimeline(
  caseId: string | number,
  limit: number = 20
): Promise<TimelineResponse> {
  const res = await fetch(`${API_BASE}/cases/${caseId}/timeline?limit=${limit}`);
  const body = await jsonOrText(res);

  if (!res.ok) {
    return { case: null, review: null, notes: [], audit_logs: [] };
  }

  return body as TimelineResponse;
}

// PATCH /cases/{case_id}/status
export async function setReviewStatus(
  caseId: string | number,
  status: ReviewStatus,
  reviewed_by?: string,
  justification?: string
) {
  const res = await fetch(`${API_BASE}/cases/${caseId}/status`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ status, reviewed_by, justification }),
  });

  const body = await jsonOrText(res);
  if (!res.ok) throw httpError(res, body);
  return body;
}

// POST /cases/{case_id}/final-decision
export async function submitFinalDecision(
  caseId: string | number,
  payload: {
    final_decision: Decision;
    final_risk_level: RiskLevel;
    reason?: string;
    reviewed_by?: string;
  }
) {
  const res = await fetch(`${API_BASE}/cases/${caseId}/final-decision`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  const body = await jsonOrText(res);
  if (!res.ok) throw httpError(res, body);
  return body;
}

// POST /cases/{case_id}/notes
export async function addCaseNote(
  caseId: string | number,
  note: string,
  author?: string
) {
  const res = await fetch(`${API_BASE}/cases/${caseId}/notes`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ note, author }),
  });

  const body = await jsonOrText(res);
  if (!res.ok) throw httpError(res, body);
  return body;
}