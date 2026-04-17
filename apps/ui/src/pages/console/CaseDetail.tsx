import { useEffect, useMemo, useState } from "react";
import { useParams, useNavigate } from "react-router-dom";
import { ConsoleLayout } from "@/components/console/ConsoleLayout";
import { StatusPill } from "@/components/console/StatusPill";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  ChevronLeft,
  Search,
  CheckCircle2,
  XCircle,
  Clock,
  User,
  Send,
  Shield,
  FileText,
  RotateCcw,
  Zap,
  Activity,
  ChevronRight
} from "lucide-react";
import { cn } from "@/lib/utils";

import {
  getCaseTimeline,
  setReviewStatus,
  submitFinalDecision,
  addCaseNote,
  type ReviewStatus,
  type Decision,
  type RiskLevel,
} from "@/lib/api";

import { ExplanationPanel } from "@/components/console/ExplanationPanel";
import { CandidateCard } from "@/components/console/CandidateCard";
import { ActivityFeed } from "@/components/console/ActivityFeed";
import { useToast } from "@/hooks/use-toast";

export default function CaseDetail() {
  const { toast } = useToast();
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [caseData, setCaseData] = useState<any>(null);
  const [review, setReview] = useState<any>(null);
  const [notes, setNotes] = useState<any[]>([]);
  const [auditLogs, setAuditLogs] = useState<any[]>([]);

  const [newNote, setNewNote] = useState("");
  const [finalDecision, setFinalDecision] = useState<Decision | "">("");
  const [finalRisk, setFinalRisk] = useState<RiskLevel | "">("");
  const [reason, setReason] = useState("");
  const [reopenJustification, setReopenJustification] = useState("");
  const [isReopening, setIsReopening] = useState(false);

  const fetchTimeline = async () => {
    if (!id) return;
    try {
      setLoading(true);
      setError(null);
      const data = await getCaseTimeline(id, 100);
      if (!data?.case) {
        setCaseData(null);
        return;
      }
      setCaseData(data.case);
      setReview(data.review);
      setNotes(data.notes || []);
      setAuditLogs(data.audit_logs || []);
    } catch (e: any) {
      setError(e?.message ?? "Failed to load case timeline");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchTimeline();
  }, [id]);

  if (loading) return <ConsoleLayout><div className="p-8 text-muted-foreground">Loading forensic-grade audit data...</div></ConsoleLayout>;
  if (error || !caseData) return <ConsoleLayout><div className="p-8 text-red-600">{error || "Case not found"}</div></ConsoleLayout>;

  const reviewStatus = (review?.status || caseData.review_status || "OPEN") as ReviewStatus;
  const isFinalized = ["CLEARED", "REJECTED"].includes(reviewStatus);
  const isInWork = ["IN_REVIEW", "PENDING_SUPERVISOR", "REOPENED"].includes(reviewStatus);

  const handleStatusChange = async (newStatus: ReviewStatus, justification?: string) => {
    if (!id) return;
    try {
      await setReviewStatus(id, newStatus, "analyst_1", justification);
      setIsReopening(false);
      setReopenJustification("");
      await fetchTimeline();
      toast({
        title: "Status Updated",
        description: `Case moved to ${newStatus}.`,
      });
    } catch (e: any) {
      toast({
        variant: "destructive",
        title: "Update Failed",
        description: e.message,
      });
    }
  };

  const handleSubmitFinalDecision = async () => {
    if (!id || !finalDecision || !finalRisk) return;
    try {
      await submitFinalDecision(id, {
        final_decision: finalDecision as Decision,
        final_risk_level: finalRisk as RiskLevel,
        reason: reason || undefined,
        reviewed_by: "analyst_1",
      });
      await fetchTimeline();
      toast({
        title: "Decision Submitted",
        description: "The case has been finalized successfully.",
      });
    } catch (e: any) {
      toast({
        variant: "destructive",
        title: "Submission Failed",
        description: e.message,
      });
    }
  };

  const handleAddNote = async () => {
    if (!newNote.trim() || !id) return;
    await addCaseNote(id, newNote.trim(), "analyst_1");
    setNewNote("");
    await fetchTimeline();
  };

  return (
    <ConsoleLayout>
      <div className="max-w-[1600px] mx-auto min-h-[calc(100vh-100px)] flex flex-col">
        {/* Sub-Header / Breadcrumb */}
        <div className="px-6 py-4 flex items-center justify-between border-b border-border/60 bg-white/50 backdrop-blur-md sticky top-0 z-10">
          <div className="flex items-center gap-4">
            <button onClick={() => navigate("/console/cases")} className="p-2 hover:bg-muted rounded-full transition-colors">
              <ChevronLeft className="h-5 w-5 text-muted-foreground" />
            </button>
            <div>
              <div className="flex items-center gap-2 mb-0.5">
                 <h1 className="text-lg font-bold tracking-tight">{caseData.full_name}</h1>
                 <span className="text-[10px] font-mono text-muted-foreground bg-muted px-1.5 py-0.5 rounded uppercase">Case #{caseData.id}</span>
              </div>
              <p className="text-xs text-muted-foreground">{caseData.country || 'Global'} • Created {new Date(caseData.created_at).toLocaleDateString()}</p>
            </div>
          </div>
          
          <div className="flex items-center gap-3">
            {!isFinalized ? (
              <>
                {reviewStatus === "OPEN" && (
                   <Button size="sm" onClick={() => handleStatusChange("IN_REVIEW")} className="rounded-xl shadow-sm">Start Review</Button>
                )}
                {isInWork && (
                   <Button size="sm" variant="outline" onClick={() => handleStatusChange("PENDING_SUPERVISOR")} className="rounded-xl border-purple-200 text-purple-700 hover:bg-purple-50">Escalate</Button>
                )}
              </>
            ) : (
              <div className="flex items-center gap-3">
                 {isReopening ? (
                    <div className="flex items-center gap-2">
                       <input 
                         placeholder="Reason for reopening..." 
                         className="text-xs border rounded-lg px-3 py-1.5 w-48 focus:ring-1 ring-primary outline-none"
                         value={reopenJustification}
                         onChange={(e) => setReopenJustification(e.target.value)}
                       />
                       <Button size="sm" disabled={!reopenJustification} onClick={() => handleStatusChange("REOPENED", reopenJustification)} className="rounded-xl">Confirm Reopen</Button>
                       <Button size="sm" variant="ghost" onClick={() => setIsReopening(false)} className="rounded-xl">Cancel</Button>
                    </div>
                 ) : (
                    <Button size="sm" variant="outline" onClick={() => setIsReopening(true)} className="rounded-xl border-indigo-200 text-indigo-700 hover:bg-indigo-50 flex items-center gap-2">
                      <RotateCcw className="h-3.5 w-3.5" />
                      Reopen Case
                    </Button>
                 )}
              </div>
            )}
          </div>
        </div>

        {/* 3-Column Content */}
        <div className="flex-1 grid grid-cols-12 gap-0 overflow-hidden">
          
          {/* COLUMN 1: RESULT SUMMARY (3/12) */}
          <div className="col-span-3 border-r border-border/60 bg-white p-6 space-y-8 overflow-y-auto">
             <section className="space-y-4">
                <h3 className="text-[11px] font-bold uppercase tracking-[0.2em] text-muted-foreground/80 flex items-center gap-2">
                  <Activity className="h-3.5 w-3.5" />
                  System Verdict
                </h3>
                <div className="space-y-3">
                   <div className="flex items-center justify-between p-3 bg-muted/20 border rounded-xl">
                      <span className="text-xs text-muted-foreground">Decision</span>
                      <StatusPill type="decision" value={caseData.decision} />
                   </div>
                   <div className="flex items-center justify-between p-3 bg-muted/20 border rounded-xl">
                      <span className="text-xs text-muted-foreground">Risk Level</span>
                      <StatusPill type="risk" value={caseData.risk_level} />
                   </div>
                   <div className="flex items-center justify-between p-3 bg-muted/20 border rounded-xl">
                      <span className="text-xs text-muted-foreground">Status</span>
                      <StatusPill type="review" value={reviewStatus} />
                   </div>
                </div>
             </section>

             <section className="space-y-4 pt-6 border-t">
                <h3 className="text-[11px] font-bold uppercase tracking-[0.2em] text-muted-foreground/80">Final Action</h3>
                <div className="space-y-4">
                   <div className="space-y-3">
                      <div className="space-y-1.5">
                        <label className="text-[10px] uppercase font-bold text-muted-foreground tracking-wider ml-1">Decision</label>
                        <Select value={finalDecision} onValueChange={(v) => setFinalDecision(v as Decision)} disabled={!isInWork}>
                          <SelectTrigger className="rounded-xl bg-muted/10">
                            <SelectValue placeholder="Select verdict..." />
                          </SelectTrigger>
                          <SelectContent>
                            <SelectItem value="MATCH">Match</SelectItem>
                            <SelectItem value="PARTIAL_MATCH">Partial Match</SelectItem>
                            <SelectItem value="NO_MATCH">No Match</SelectItem>
                          </SelectContent>
                        </Select>
                      </div>
                      <div className="space-y-1.5">
                        <label className="text-[10px] uppercase font-bold text-muted-foreground tracking-wider ml-1">Risk Tier</label>
                        <Select value={finalRisk} onValueChange={(v) => setFinalRisk(v as RiskLevel)} disabled={!isInWork}>
                          <SelectTrigger className="rounded-xl bg-muted/10">
                            <SelectValue placeholder="Select risk..." />
                          </SelectTrigger>
                          <SelectContent>
                            <SelectItem value="HIGH">High</SelectItem>
                            <SelectItem value="MEDIUM">Medium</SelectItem>
                            <SelectItem value="LOW">Low</SelectItem>
                          </SelectContent>
                        </Select>
                      </div>
                      <div className="space-y-1.5">
                        <label className="text-[10px] uppercase font-bold text-muted-foreground tracking-wider ml-1">Rationale</label>
                        <Textarea 
                          placeholder="Evidence-based reasoning..." 
                          className="rounded-xl bg-muted/10 min-h-[100px] text-sm"
                          value={reason}
                          onChange={(e) => setReason(e.target.value)}
                          disabled={!isInWork}
                        />
                      </div>
                   </div>
                   <Button 
                     className="w-full rounded-xl py-6 font-bold tracking-tight shadow-md" 
                     disabled={!isInWork || !finalDecision || !finalRisk}
                     onClick={handleSubmitFinalDecision}
                   >
                     Submit Decision
                   </Button>
                </div>
             </section>
          </div>

          {/* COLUMN 2: CANDIDATES & EXPLANATION (6/12) */}
          <div className="col-span-6 bg-slate-50/30 overflow-y-auto overflow-x-hidden border-r border-border/60">
             <div className="p-8 max-w-4xl mx-auto space-y-10">
                {/* Layered Explanation Panel */}
                <section>
                   <h3 className="text-sm font-bold text-foreground mb-6 flex items-center gap-2">
                     <Zap className="h-4 w-4 text-primary fill-primary" />
                     Reasoning Framework
                   </h3>
                   <ExplanationPanel explanation={caseData.response_json?.explanation || caseData.response_json?.explanation_legacy} />
                </section>

                {/* Candidate Grid */}
                <section className="space-y-6">
                   <div className="flex items-center justify-between">
                      <h3 className="text-sm font-bold text-foreground flex items-center gap-2">
                        <User className="h-4 w-4 text-muted-foreground" />
                        Screened Candidates
                        <span className="ml-1 text-xs font-normal text-muted-foreground bg-muted px-2 py-0.5 rounded-full">{caseData.response_json?.top_hits?.length || 0}</span>
                      </h3>
                      <div className="text-[10px] text-muted-foreground font-mono">Sorted by Forensic Confidence</div>
                   </div>
                   <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                      {(caseData.response_json?.top_hits || []).map((hit: any, idx: number) => (
                        <CandidateCard key={idx} candidate={hit} rank={idx + 1} />
                      ))}
                   </div>
                </section>

                {/* Raw Inspector */}
                <section className="pt-10 border-t border-border/40">
                   <Tabs defaultValue="response" className="w-full">
                     <TabsList className="bg-muted/40 p-1 rounded-xl h-auto mb-4">
                       <TabsTrigger value="response" className="text-[10px] uppercase font-bold tracking-widest px-4 py-2 rounded-lg data-[state=active]:bg-white data-[state=active]:shadow-sm">Response Trace</TabsTrigger>
                       <TabsTrigger value="request" className="text-[10px] uppercase font-bold tracking-widest px-4 py-2 rounded-lg data-[state=active]:bg-white data-[state=active]:shadow-sm">Original Request</TabsTrigger>
                     </TabsList>
                     <TabsContent value="response">
                       <pre className="text-[11px] font-mono p-5 bg-muted/20 border rounded-xl overflow-auto max-h-[400px]">
                         {JSON.stringify(caseData.response_json, null, 2)}
                       </pre>
                     </TabsContent>
                     <TabsContent value="request">
                       <pre className="text-[11px] font-mono p-5 bg-muted/20 border rounded-xl overflow-auto max-h-[400px]">
                         {JSON.stringify(caseData.request_json, null, 2)}
                       </pre>
                     </TabsContent>
                   </Tabs>
                </section>
             </div>
          </div>

          {/* COLUMN 3: ACTIVITY FEED (3/12) */}
          <div className="col-span-3 bg-white p-6 flex flex-col h-full overflow-hidden">
             <div className="flex items-center justify-between mb-6">
                <h3 className="text-[11px] font-bold uppercase tracking-[0.2em] text-muted-foreground/80 flex items-center gap-2">activity & audit</h3>
                <RotateCcw className="h-3.5 w-3.5 text-muted-foreground/40 cursor-pointer hover:text-muted-foreground transition-colors" />
             </div>
             
             <div className="flex-1 overflow-y-auto pr-2 custom-scrollbar">
                <ActivityFeed notes={notes} auditLogs={auditLogs} />
             </div>

             <div className="mt-6 pt-4 border-t border-border/60">
                <div className="relative group">
                   <Textarea 
                     placeholder="Apend note to timeline..." 
                     className="min-h-[80px] text-xs rounded-xl bg-muted/10 border-transparent focus:border-primary/20 focus:bg-white transition-all resize-none pr-10"
                     value={newNote}
                     onChange={(e) => setNewNote(e.target.value)}
                   />
                   <button 
                     disabled={!newNote.trim()}
                     onClick={handleAddNote}
                     className="absolute bottom-3 right-3 p-1.5 rounded-lg bg-primary/10 text-primary hover:bg-primary hover:text-white disabled:opacity-30 disabled:hover:bg-primary/10 transition-all shadow-sm"
                   >
                     <Send className="h-3.5 w-3.5" />
                   </button>
                </div>
             </div>
          </div>

        </div>
      </div>
    </ConsoleLayout>
  );
}